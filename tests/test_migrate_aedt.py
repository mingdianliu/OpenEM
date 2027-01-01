# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""HFSS projects: the text of nested blocks, the records that come out of it, and what is refused. The
projects here are written by this file and hold no more than the reader looks at."""

from __future__ import annotations

import pytest

from openem import migrate
from openem.migrate import NotSupported, Report, aedt, pyaedt
from openem.migrate.hfss_design import Place

AXES = "XYZ"


# -- projects written here

def text(name, *rows, **values) -> str:
    """A block: ``rows`` are blocks and lines in it, ``values`` its settings."""
    say = {bool: lambda v: str(v).lower(), str: lambda v: "'" + v.replace("'", "\\'") + "'"}
    lines = [f"{k}={say.get(type(v), str)(v)}" for k, v in values.items()]
    inner = "\n".join([*lines, *rows]).replace("\n", "\n\t")
    return f"$begin '{name}'\n\t{inner}\n$end '{name}'"


def three(pattern, at) -> dict:
    return {pattern.replace("*", c): v for c, v in zip(AXES, at)}


def operation(kind, number=0, *rows, faces=0, **values) -> str:
    where = [text("Topology", NumFaces=faces), f"StartFaceID={number + 1}"] if faces else []
    return text("Operation", text(f"{kind}Parameters", *rows, KernelVersion=12, **values),
                *([text("OperationIdentity", *where)] if where else []), OperationType=kind, ID=number,
                ReferenceCoordSystemID=1)


def part(name, *operations, material="vacuum", **more) -> str:
    return text("GeometryPart", text("Attributes", **{"Name": name, "Flags": "", "PartCoordinateSystem": 1,
                                                      "MaterialValue": f'"{material}"', **more}),
                text("Operations", *operations))


def box(name, number, at, size, **more) -> str:
    return part(name, operation("Box", number, faces=6, **three("*Position", at), **three("*Size", size)),
                **more)


def sheet(name, number, axis, at, size) -> str:
    return part(name, operation("Rectangle", number, faces=1, IsCovered=True, **three("*Start", at),
                                Width=size[0], Height=size[1], WhichAxis=axis))


def line(name, *ends) -> str:
    return text(name, *(text("GeometryPosition", IsAttachedToEntity=False, EntityID=-1,
                             PositionType="AbsolutePosition", **three("*Position", p)) for p in ends))


SETUP = text("Setup1", text("Sweeps", "NextUniqueID=1", text(
    "Sweep", IsEnabled=True, RangeType="LinearCount", RangeStart="8GHz", RangeEnd="12GHz", RangeCount=41)),
    Enabled=True, Frequency="10GHz")


def design(*parts, conditions=(), setups=(SETUP,), variables=(), name="small", drawing=(), rows=(),
           **values) -> str:
    return text(
        "HFSSModel", text("ModelSetup", text("Properties", *(
            f"VariableProp('{k}', 'UD', '', '{v}')" for k, v in variables)), text(
            "GeometryCore", text("GeometryOperations", text("ToplevelParts", *parts), *drawing), Units="mm")),
        text("BoundarySetup", text("Boundaries", *conditions)),
        text("AnalysisSetup", text("SolveSetups", *setups)), *rows,
        **{"Name": name, "SolutionType": "DrivenModal", **values})


def project(tmp_path, *designs, materials=()):
    path = tmp_path / "project.aedt"
    path.write_text(text("AnsoftProject", text("Definitions", text("Materials", *materials)), *designs,
                         Product="ElectronicsDesktop") + "\n", encoding="utf-8")
    return path


def records(tmp_path, *parts, materials=(), **more):
    report = Report()
    found = aedt.read(project(tmp_path, design(*parts, **more), materials=materials), report)
    return found, [f"{what}: {how}" for what, _, how in report.missing], report


SOLID = box("body", 6, ("0mm",) * 3, ("1mm",) * 3)


# -- the text

def test_blocks():
    top = aedt.blocks("""$begin 'AnsoftProject'
    Created='today, 10:00'
    Name='it\\'s'
    Number=3
    Share=2.5e-3
    On=true
    Empty=''
    'RLC Type'='Parallel'
    Faces(7, 8, 9)
    VariableProp('a', 'UD', '', '2*(b + 1mm), c')
    Picture[3: 1, 2, 3]
    $begin 'In'
        $begin 'Deep'
            Key=4
        $end 'Deep'
    $end 'In'
$end 'AnsoftProject'
""")
    assert top.values == {"Created": "today, 10:00", "Name": "it's", "Number": 3, "Share": 0.0025, "On": True,
                          "Empty": "", "RLC Type": "Parallel"}
    assert top.lists == [("Faces", [7, 8, 9]), ("VariableProp", ["a", "UD", "", "2*(b + 1mm), c"])]
    assert top.odd == [(11, "Picture[3: 1, 2, 3]")]
    assert top.at("In", "Deep").values == {"Key": 4} and top.find("Key") == 4
    assert top.at("No", "More").inner == []


@pytest.mark.parametrize("broken, why", (
    ("$begin 'A'\n$begin 'B'\n$end 'A'\n$end 'B'", "line 3: the block 'A' ends"),
    ("$begin 'A'\n$begin 'B'\n$end 'B'", "ends within the block 'A' of line 1"),
    ("$end 'A'", "line 1"), ("a picture", "no block in the file"), ("", "no block in the file")))
def test_a_broken_text(broken, why):
    with pytest.raises(aedt.AedtError, match=why):
        aedt.blocks(broken)


# -- the records

def test_the_same_design_as_a_script_and_as_a_project(tmp_path):
    """A parallel plate line with a dielectric, a lumped port, a resistor and a wall that conducts."""
    pytest.importorskip("gmsh")
    script = tmp_path / "design.py"
    script.write_text("""from ansys.aedt.core import Hfss
hfss = Hfss(solution_type="Modal", design="small")
hfss.modeler.model_units = "mm"
hfss["a"] = "4mm"
hfss.materials.add_material("foam").permittivity = 1.5
hfss.modeler.create_box(["0mm", "-a/2", "0mm"], ["20mm", "a", "2mm"], name="filling", material="foam")
hfss.modeler.create_rectangle("XY", ["0mm", "-a/2", "0mm"], ["20mm", "a"], name="ground")
hfss.modeler.create_rectangle("XY", ["0mm", "-a/2", "2mm"], ["20mm", "a"], name="strip")
hfss.modeler.create_rectangle("YZ", ["0mm", "-a/2", "0mm"], ["a", "2mm"], name="feed")
hfss.modeler.create_rectangle("YZ", ["20mm", "-a/2", "0mm"], ["a", "2mm"], name="end")
hfss.modeler.create_box(["-10mm", "-10mm", "-10mm"], ["40mm", "20mm", "20mm"], name="air")
hfss.assign_perfect_e("ground", name="E1")
hfss.assign_finite_conductivity("strip", material="copper", name="Cu")
hfss.assign_radiation_boundary_to_objects("air", name="Rad")
hfss.lumped_port("feed", integration_line=[["0mm", "0mm", "0mm"], ["0mm", "0mm", "2mm"]],
                 impedance="75ohm", name="P1")
hfss.assign_lumped_rlc_to_sheet("end", [["20mm", "0mm", "0mm"], ["20mm", "0mm", "2mm"]],
                                name="R", resistance="75ohm")
setup = hfss.create_setup("Setup1", Frequency="10GHz")
hfss.create_linear_count_sweep("Setup1", "GHz", 8, 12, 41)
""", encoding="utf-8")
    path = project(tmp_path, design(
        box("filling", 6, ("0mm", "-a/2", "0mm"), ("20mm", "a", "2mm"), material="foam"),
        sheet("ground", 40, "Z", ("0mm", "-a/2", "0mm"), ("20mm", "a")),
        sheet("strip", 50, "Z", ("0mm", "-a/2", "2mm"), ("20mm", "a")),
        sheet("feed", 60, "X", ("0mm", "-a/2", "0mm"), ("a", "2mm")),
        sheet("end", 70, "X", ("20mm", "-a/2", "0mm"), ("a", "2mm")),
        box("air", 80, ("-10mm",) * 3, ("40mm", "20mm", "20mm")), variables=[("a", "4mm")],
        conditions=(
            text("E1", "Faces(41)", ID=0, BoundType="Perfect E", InfGroundPlane=False),
            text("Cu", "Objects(50)", BoundType="Finite Conductivity", UseMaterial=True, Material="copper",
                 UseThickness=False, InfGroundPlane=False),
            text("Rad", "Faces(81, 82, 83, 84, 85, 86)", BoundType="Radiation", IsFssReference=False),
            text("P1", "Objects(60)", text("Modes", text("Mode1", line(
                "IntLine", ("0mm",) * 3, ("0mm", "0mm", "2mm")), ModeNum=1, UseIntLine=True)),
                BoundType="Lumped Port", DoDeembed=False, Impedance="75ohm"),
            text("R", "Faces(71)", line("CurrentLine", ("20mm", "0mm", "0mm"), ("20mm", "0mm", "2mm")),
                 "'RLC Type'='Parallel'", BoundType="Lumped RLC", UseResist=True, Resistance="75ohm",
                 UseInduct=False, Inductance="0nH", UseCap=False, Capacitance="0pF"))),
        materials=[text("foam", permittivity="1.5")])
    a, b = pyaedt.read(script, Report()), aedt.read(path, Report())
    assert [(s.kind, s.body, s.args) for s in a.steps] == [(s.kind, s.body, s.args) for s in b.steps]
    assert a.made_of == b.made_of and a.variables == b.variables and a.unit == b.unit and a.name == b.name
    one, two = migrate.read(script), migrate.read(path)
    assert one.description == two.description
    assert [p["impedance"] for p in two.description["ports"]] == [75]


O = ("0mm",) * 3
CENTER = three("*Center", O)


@pytest.mark.parametrize("kind, values, step, args", (
    ("Cylinder", {**CENTER, "WhichAxis": "Y", "Radius": "r", "Height": "3mm", "NumSides": "0"}, "cylinder",
     {"origin": [*O], "axis": "y", "radius": "r", "height": "3mm"}),
    ("Cone", {**CENTER, "WhichAxis": "Z", "Height": "3mm", "BottomRadius": "2mm", "TopRadius": "1mm"}, "cone",
     {"origin": [*O], "axis": "z", "bottom": "2mm", "top": "1mm", "height": "3mm"}),
    ("Sphere", {**CENTER, "Radius": "2mm"}, "sphere", {"origin": [*O], "radius": "2mm"}),
    ("Torus", {**CENTER, "WhichAxis": "X", "MajorRadius": "4mm", "MinorRadius": "1mm"}, "torus",
     {"origin": [*O], "axis": "x", "major": "4mm", "minor": "1mm"}),
    ("Circle", {**CENTER, "IsCovered": True, "WhichAxis": "X", "Radius": "4mm", "NumSegments": "0"}, "circle",
     {"origin": [*O], "axis": "x", "radius": "4mm"})))
def test_a_body(tmp_path, kind, values, step, args):
    found, missing, _ = records(tmp_path, part("it", operation(kind, 6, **values), material="copper"))
    assert missing == [] and [(s.kind, s.body, s.args) for s in found.steps] == [(step, "it", args)]
    assert found.made_of == {"it": "copper"}


def test_lines_regions_and_changes(tmp_path):
    corners = [("0mm", "0mm", "0mm"), ("2mm", "0mm", "0mm"), ("2mm", "1mm", "0mm"), ("0mm", "0mm", "0mm")]
    outline = (text("PolylinePoints", *(text("PLPoint", **dict(zip(AXES, p))) for p in corners)),
               text("PolylineSegments", *(text("PLSegment", SegmentType="Line") for _ in range(3))),
               text("PolylineXSection", XSectionType="None"))
    pads = "\n".join(f"'{e}{c}PaddingType'='Absolute Offset'\n'{e}{c}Padding'='{n}mm'"
                     for n, (c, e) in enumerate((c, e) for c in AXES for e in "+-"))
    found, missing, _ = records(
        tmp_path, part("plate", operation("Polyline", 6, *outline, IsPolylineCovered=True,
                                          IsPolylineClosed=True),
                       operation("VectorSweep", 20, DraftAngle="0deg", DraftType="Round",
                                 **three("SweepVector*", ("0mm", "0mm", "h"))),
                       operation("Translate", 21, **three("TranslateVector*", ("1mm", "0mm", "0mm"))),
                       operation("Rotate", 22, RotateAxis="Z", RotateAngle="30deg"),
                       operation("Mirror", 23, **three("MirrorBase*", O),
                                 **three("MirrorNormal*", ("1mm", "0mm", "0mm")))),
        part("Region", operation("Region", 30, pads)))
    assert missing == []
    assert [(s.kind, s.args) for s in found.steps] == [
        ("polygon", {"points": [[*p] for p in corners[:3]]}), ("extrude", {"by": ["0mm", "0mm", "h"]}),
        ("move", {"by": ["1mm", "0mm", "0mm"]}), ("turn", {"axis": "z", "angle": "30deg"}),
        ("mirror", {"at": [*O], "normal": ["1mm", "0mm", "0mm"]}),
        ("region", {"pads": [f"{n}mm" for n in range(6)], "percent": False})]


def test_sweeps_and_wave_ports(tmp_path):
    modes = text("Modes", *(text(f"Mode{n}", ModeNum=n, RenormImp="60ohm") for n in (1, 2)))
    port = text("P", "Faces(41)", modes, BoundType="Wave Port", NumModes=2, DoDeembed=False)
    plain = port.replace("\tRenormImp='60ohm'\n", "").replace("'P'", "'Q'")
    sweeps = text("Sweeps", text("A", RangeType="LinearStep", RangeStart="1GHz", RangeEnd="2GHz",
                                 RangeStep="0.1GHz"),
                  text("B", text("SweepRanges", text("Sub", RangeType="SinglePoints", RangeStart="3GHz"))),
                  text("C", IsEnabled=False, RangeType="LinearCount", RangeStart="5GHz"))
    found, missing, report = records(
        tmp_path, sheet("s", 40, "X", O, ("1mm", "1mm")), conditions=(port, plain), rows=(text("Solutions"),),
        setups=(text("One", sweeps, Frequency="2GHz"), text("Two", Enabled=False)))
    assert missing == []
    assert [(c.kind, c.name, c.args) for c in found.conditions] == [
        ("wave port", "P", {"impedance": "60ohm", "line": None, "modes": 2, "renormalize": True}),
        ("wave port", "Q", {"impedance": 50, "line": None, "modes": 2, "renormalize": False})]
    assert found.conditions[0].places == [Place("s")]
    (setup,) = found.setups
    assert setup.sweeps == [("1GHz", "2GHz", None, "0.1GHz"), ("3GHz", "3GHz", None, None)]
    assert "not read: Solutions" in str(report) and str(report).count("switched off") == 2


# -- what is refused

CUT = operation("Subtract", 9)


@pytest.mark.parametrize("parts, more, why", (
    ([part("body", operation("Box", 6, **three("*Position", O), **three("*Size", O)), CUT)], {},
     "body: its operation Subtract"),
    ([part("body", CUT)], {}, "its operation Subtract"),
    ([box("body", 6, O, O, PartCoordinateSystem=4)], {}, "a coordinate system of its own"),
    ([part("body", operation("Sphere", 6, **CENTER, Radius="1mm", Squeezed=2))], {},
     "its operation Sphere: its setting Squeezed = 2 is not known"),
    ([part("body", operation("Sphere", 6, **CENTER))], {}, "the file does not say its Radius"),
    ([part("body", operation("Cylinder", 6, **CENTER, WhichAxis="Z", Radius="1mm", Height="1mm",
                             NumSides=6))], {}, "its setting NumSides = 6"),
    ([box("body", 6, O, O, MaterialValue="mine")], {}, "its material is mine"),
    ([SOLID], {"drawing": (text("OperandParts", box("used", 90, O, O)),)},
     "used: a part among the OperandParts"),
    ([SOLID], {"drawing": (text("UserDefinedModels", text("M")),)}, "3D components"),
    ([SOLID], {"conditions": (text("E", "Faces(7, 8)", BoundType="Perfect E"),)},
     "it lies on 2 of the 6 faces of body"),
    ([SOLID], {"conditions": (text("E", "Faces(99)", BoundType="Perfect E"),)}, "number 99 of the faces"),
    ([SOLID], {"conditions": (text("E", "Edges(7)", BoundType="Perfect E"),)}, "its setting Edges"),
    ([SOLID], {"conditions": (text("E", BoundType="Perfect E"),)}, "does not say where it lies"),
    ([SOLID], {"conditions": (text("E", "Objects(6)", BoundType="Perfect E", InfGroundPlane=True),)},
     "InfGroundPlane = True"),
    ([SOLID], {"conditions": (text("W", "Objects(6)", BoundType="Plane Incident Wave"),)},
     "Plane Incident Wave W: a condition of this kind"),
    ([SOLID], {"conditions": (text("T", "Objects(6)", BoundType="Lumped Port", Impedance="50ohm"),)},
     "a port without modes"),
    ([SOLID], {"rows": (text("Elsewhere", text("E", "Objects(6)", BoundType="Perfect E")),)},
     "E: a body or a condition in a part of the project where none is known"),
    ([SOLID], {"rows": (text("Elsewhere", box("lost", 90, O, O)),)},
     "GeometryPart: a body or a condition in"),
    ([SOLID], {"SolutionType": "Transient"}, "solution: of the type Transient"),
    ([SOLID], {"GlobalMaterialEnv": "water"}, "it is made of water"),
    ([SOLID], {"setups": (text("S", text("Sweeps", text("A", RangeType="LogScale", RangeStart="1GHz"))),)},
     "a range of the type LogScale")))
def test_refused(tmp_path, parts, more, why):
    _, missing, _ = records(tmp_path, *parts, **more)
    assert len(missing) == 1 and why in missing[0]
    assert missing[0].startswith(("line ", "solution", "the space"))


def test_a_refused_part_stops_the_conversion(tmp_path):
    pytest.importorskip("gmsh")
    with pytest.raises(NotSupported, match="its operation Subtract"):
        migrate.read(project(tmp_path, design(SOLID, part("hole", CUT))))


def test_materials(tmp_path):
    lossy = text("foam", permittivity="1.5", dielectric_loss_tangent="0.01",
                 magnetic_loss_tangent="0.2")
    tensor = text("slab", text("permittivity", property_type="AnisoProperty"), permeability="1")
    unused = text("other", text("permittivity", property_type="AnisoProperty"))
    bodies = (box(name, number, O, O, material=of)
              for name, number, of in (("a", 6, "foam"), ("b", 20, "slab"), ("c", 40, "copper")))
    found, missing, _ = records(tmp_path, *bodies, materials=(lossy, tensor, unused))
    assert found.materials == {"foam": {"permittivity": "1.5", "loss_tangent": "0.01"},
                               "slab": {"permeability": "1"}}
    assert len(missing) == 2
    assert "magnetic_loss_tangent of 0.2" in missing[0]
    assert "permittivity is not a single number" in missing[1]


def test_bodies_that_are_only_drawn(tmp_path):
    found, missing, report = records(tmp_path, SOLID, box("note", 20, O, O, Flags="NonModel#"))
    assert missing == [] and list(found.made_of) == ["body"] and "does not count it" in str(report)


def test_one_of_several_designs(tmp_path):
    other = design(SOLID, SOLID.replace("'body'", "'more'"), name="B")
    path = project(tmp_path, design(SOLID, name="A"), other)
    with pytest.raises(aedt.AedtError, match="the designs A, B"):
        aedt.read(path, Report())
    with pytest.raises(aedt.AedtError, match="no design 'C'"):
        aedt.read(path, Report(), "C")
    assert list(aedt.read(path, Report(), "B").made_of) == ["body", "more"]
    with pytest.raises(ValueError, match="only an HFSS project"):
        migrate.read(tmp_path / "x.java", design="A")
