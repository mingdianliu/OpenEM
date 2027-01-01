# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""HFSS projects: the text of nested blocks, the records that come out of it, and what is refused. The
projects here are written by this file, in the form in which the program writes them, and hold no more than
the reader looks at."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest

from openem import migrate, spec
from openem.migrate import NotSupported, Report, aedt, hfss, pyaedt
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


def operation(kind, number=0, *rows, faces=0, all_faces=None, body=None, called=None, block="Operation",
              identity=(), head=None, **values) -> str:
    """One with the number ``number``, of the body ``body`` (by default the one it draws). ``faces`` new faces
    get the numbers that follow those two, and the body has ``all_faces`` of them in the end."""
    where = [text("Topology", NumFaces=faces if all_faces is None else all_faces), *identity,
             f"StartFaceID={number + 2 if faces else -1}", f"NumNewFaces={faces}"]
    return text(block, text(f"{kind}Parameters", *rows, KernelVersion=12, **values),
                *([text("OperationIdentity", *where)] if block == "Operation" else []),
                **{"OperationType": called or kind, "ID": number, "ReferenceCoordSystemID": 1,
                   "ParentPartID": number + 1 if body is None else body, "IsSuppressed": False,
                   **(head or {})})


def new_face(number, at) -> str:
    """What a file says about a face that an operation made."""
    return text("GeomTopolBasedOperationIdentityHelper", text("NewFaces", text(
        "Face", text("FaceGeomTopol", "FaceTopol(1, 4, 4, 4)", text(
            "FaceGeometry", f"FcUVMid({', '.join(map(str, at))})", Area=1)), ID=number)))


def part(name, *operations, material="vacuum", suppressed="False", **more) -> str:
    return text("GeometryPart", text("Attributes", **{"Name": name, "Flags": "", "PartCoordinateSystem": 1,
                                                      "MaterialValue": f'"{material}"', **more}),
                text("PhysicsAttributes", SuppressedForPhysics=suppressed), text("Operations", *operations))


def drawn_box(number, at, size, **more) -> str:
    return operation("Box", number, faces=6, **three("*Position", at), **three("*Size", size), **more)


def box(name, number, at, size, **more) -> str:
    """A box whose number is ``number + 1``, and those of its faces are the six that follow."""
    return part(name, drawn_box(number, at, size), **more)


def cover(number, body) -> str:
    return operation("Local", number, faces=1, body=body, called="CoverLines", LocalOpPart=body).replace(
        "'LocalParameters'", "'LocalOperationParameters'")


def sheet(name, number, axis, at, size) -> str:
    """A rectangle with the number ``number + 1``, whose face has the number ``number + 4``."""
    return part(name, operation("Rectangle", number, all_faces=0, **three("*Start", at), Width=size[0],
                                Height=size[1], WhichAxis=axis), cover(number + 2, number + 1))


def takes(kind, number, body, *tools, all_faces=None, **more) -> str:
    """``kind``: Unite, Subtract or Intersect."""
    return operation(kind, number, f"ToolParts({', '.join(map(str, tools))})", body=body, all_faces=all_faces,
                     called={"Subtract": "Substract"}.get(kind, kind), KeepOriginals=False,
                     TurnOnNBodyBoolean=False, BlankPart=body, NumToolParts=len(tools), **more)


def mark(number, body, how="CloneTo", **values) -> str:
    return operation(how, number, body=body, block="CloneToOperation", ClonedEntity=body,
                     CreateNewObjects=True, **values)


def copied(number, of, at, faces=(), which=0) -> str:
    """A copy of the body ``of``, taken at the mark ``at``. ``faces`` are the numbers of the original's."""
    pairs = ", ".join(f"'{old}'='{number + 2 + n}'" for n, old in enumerate(faces))
    return operation("CloneFrom", number, faces=len(faces), identity=[
        text("CloneFromOperationIdentityHelper", f"CloneFaces({pairs})")], head={"PlaceHolderOpnId": at},
        SourceID=of, WhichClone=which)


def line(name, *ends, **more) -> str:
    return text(name, *(text("GeometryPosition", **{"IsAttachedToEntity": False, "EntityID": -1,
                             "PositionType": "AbsolutePosition", **three("*Position", p), **more})
                        for p in ends))


SETUP = text("Setup1", text("Sweeps", "NextUniqueID=1", text(
    "Sweep", IsEnabled=True, RangeType="LinearCount", RangeStart="8GHz", RangeEnd="12GHz", RangeCount=41)),
    IsEnabled=True, Frequency="10GHz")


def design(*parts, conditions=(), setups=(SETUP,), variables=(), name="small", drawing=(), rows=(),
           **values) -> str:
    return text(
        "HFSSModel", text("ModelSetup", text("Properties", *(
            f"VariableProp('{k}', 'UD', '', '{v}')" for k, v in variables)), text(
            "GeometryCore", text("GeometryOperations", text("ToplevelParts", *parts), *drawing), Units="mm")),
        text("BoundarySetup", text("Boundaries", *conditions)),
        text("AnalysisSetup", text("SolveSetups", *setups)), *rows,
        **{"Name": name, "SolutionType": "DrivenModal", **values})


def project(tmp_path, *designs, materials=(), tables=(), after=""):
    path = tmp_path / "project.aedt"
    path.write_text(text("AnsoftProject", text("ProjectDatasets", text("DatasetDefinitions", *tables)),
                         text("Definitions", text("Materials", *materials)), *designs,
                         Product="ElectronicsDesktop") + "\n" + after, encoding="utf-8")
    return path


def records(tmp_path, *parts, materials=(), tables=(), **more):
    report = Report()
    found = aedt.read(project(tmp_path, design(*parts, **more), materials=materials, tables=tables), report)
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
    VariableProp('o', 'UD', '', '0in', oa(i=true, Min='0.1in', Max='0.3in'))
    Numbers[3: 1, 2, 3]
    None[0:]
    Off='False'
    Pairs('7'='72', '8'='73')
    $begin 'In'
        $begin 'Deep'
            Key=4
        $end 'Deep'
    $end 'In'
$end 'AnsoftProject'
""")
    assert top.values == {"Created": "today, 10:00", "Name": "it's", "Number": 3, "Share": 0.0025, "On": True,
                          "Empty": "", "RLC Type": "Parallel", "Off": False}
    assert top.lists == [("Faces", [7, 8, 9]), ("VariableProp", ["a", "UD", "", "2*(b + 1mm), c"]), (
        "VariableProp", ["o", "UD", "", "0in", "oa(i=true, Min='0.1in', Max='0.3in')"]),
        ("Numbers", [1, 2, 3]), ("None", [])]
    assert top.list("Numbers") == [1, 2, 3] and top.list("Gone") == []
    assert top.odd == [(15, "Pairs('7'='72', '8'='73')")]
    assert top.at("In", "Deep").values == {"Key": 4} and top.find("Key") == 4
    assert top.at("No", "More").inner == []


@pytest.mark.parametrize("broken, why", (
    ("$begin 'A'\n$begin 'B'\n$end 'A'\n$end 'B'", "line 3: the block 'A' ends"),
    ("$begin 'A'\n$begin 'B'\n$end 'B'", "ends within the block 'A' of line 1"),
    ("$end 'A'", "line 1"), ("a picture", "no block in the file"), ("", "no block in the file")))
def test_a_broken_text(broken, why):
    with pytest.raises(aedt.AedtError, match=why):
        aedt.blocks(broken)


def test_a_line_without_end():
    with pytest.raises(aedt.AedtError, match="line 2 has 1000004 characters"):
        aedt.blocks("$begin 'A'\n\tA='" + "(" * 1_000_000 + "'\n$end 'A'")


ATTACHED = "$begin 'Files'\nNumFiles= 1\nbody.x_b\n**ABC**\n$end 'Other'\n"


def test_files_that_follow_the_project(tmp_path):
    path = project(tmp_path, design(SOLID), after=ATTACHED)
    assert list(aedt.read(path, Report()).made_of) == ["body"]


def test_an_archive(tmp_path, monkeypatch):
    """The project is read out of the zip file. What else is in there, whatever its name, is left alone."""
    plain = project(tmp_path, design(SOLID), after=ATTACHED)
    path = tmp_path / "project.aedtz"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(plain, "$PROJECTDIR/project.aedt")
        z.writestr("../../outside.txt", "no")
        z.writestr("$RESULTSDIR/fields", "0" * 1000)
    before = sorted(p.name for p in tmp_path.parent.rglob("*"))
    assert aedt.read(path, Report()).steps == aedt.read(plain, Report()).steps
    assert before == sorted(p.name for p in tmp_path.parent.rglob("*"))
    for size in (100, len(plain.read_bytes()) - 1):           # a small archive can hold a large text
        monkeypatch.setattr(aedt, "LARGEST", size)
        for p in (path, plain):
            with pytest.raises(aedt.AedtError, match="more than"):
                aedt.read(p, Report())


def test_archives_that_cannot_be_read(tmp_path):
    path = tmp_path / "project.aedtz"
    path.write_bytes(b"PK no archive")
    with pytest.raises(aedt.AedtError, match="cannot be unpacked"):
        aedt.read(path, Report())
    for names in ((), ("a.aedt", "b.aedt")):
        with zipfile.ZipFile(path, "w") as z:
            for n in names:
                z.writestr(n, "x")
        with pytest.raises(aedt.AedtError, match=f"holds {len(names)} projects"):
            aedt.read(path, Report())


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
        rows=(text("Solutions", text("None")),),
        conditions=(
            text("E1", "Faces(44)", ID=0, BoundType="Perfect E", InfGroundPlane=False),
            text("Cu", "Objects(51)", BoundType="Finite Conductivity", UseMaterial=True, Material="copper",
                 Conductivity="58000000", Permeability="0.999991", UseThickness=False, InfGroundPlane=False),
            text("Rad", "Faces(82, 83, 84, 85, 86, 87)", BoundType="Radiation", IsFssReference=False),
            text("P1", "Objects(61)", "ReporterFilter(true)", text("Modes", text("Mode1", line(
                "IntLine", ("0mm",) * 3, ("0mm", "0mm", "2mm")), ModeNum=1, UseIntLine=True)),
                BoundType="Lumped Port", DoDeembed=False, Impedance="75ohm"),
            text("R", "Faces(74)", line("CurrentLine", (20, 0, 0), (20, 0, 2), IsAttachedToEntity=True,
                                        hasXYZ=True, PositionType="EdgeCenter"),
                 "'RLC Type'='Parallel'", BoundType="Lumped RLC", UseResist=True, Resistance="75ohm",
                 UseInduct=False, Inductance="0nH", UseCap=False, Capacitance="0pF"))),
        materials=[text("foam", permittivity="1.5")])
    a, b = pyaedt.read(script, Report()), aedt.read(path, Report())
    assert [(s.kind, s.body, s.args) for s in a.steps] == [(s.kind, s.body, s.args) for s in b.steps]
    assert b.conditions[-1].args["line"] == [[20, 0, 0], [20, 0, 2]]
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
    ("Circle", {**CENTER, "WhichAxis": "X", "Radius": "4mm", "NumSegments": "0"}, "circle",
     {"origin": [*O], "axis": "x", "radius": "4mm"})))
def test_a_body(tmp_path, kind, values, step, args):
    found, missing, _ = records(tmp_path, part("it", operation(kind, 6, **values), *(
        [cover(8, 7)] if kind == "Circle" else []), material="copper"))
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
        tmp_path, part("plate", operation("Polyline", 6, *outline, IsPolylineClosed=True), cover(8, 7),
                       operation("VectorSweep", 20, DraftAngle="0deg", DraftType="Round",
                                 **three("SweepVector*", ("0mm", "0mm", "h"))),
                       operation("Translate", 21, TargetID=7, called="Move",
                                 **three("TranslateVector*", ("1mm", "0mm", "0mm"))),
                       operation("Rotate", 22, TargetID=7, RotateAxis="Z", RotateAngle="30deg"),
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
    port = text("P", "Faces(44)", modes, BoundType="Wave Port", WavePortType="Modal", NumModes=2,
                DoDeembed=False, DeembedDist="0mm", PECCapPartID=-1, ImpedanceType="Impedance")
    plain = port.replace("\tRenormImp='60ohm'\n", "").replace("'P'", "'Q'")
    ends = text("T", "Objects(41)", "TerminalIDList(4, 5)", ID=3, BoundType="Wave Port",
                WavePortType="Terminal", NumModes=2, DoDeembed=True, DeembedDist="5mm")
    wires = [text(n, "Faces(99)", BoundType="Terminal", ParentBndID=3, TerminalResistance="40ohm")
             for n in "ab"]
    sweeps = text("Sweeps", text("A", RangeType="LinearStep", RangeStart="0GHz", RangeEnd="2GHz",
                                 RangeStep="0.1GHz", MinSolvedFreq="0.1GHz"),
                  text("B", text("SweepRanges", text("Sub", RangeType="SinglePoints", RangeStart="3GHz")),
                       RangeType="SinglePoints", RangeStart="2.5GHz"),
                  text("C", IsEnabled=False, RangeType="LinearCount", RangeStart="5GHz"))
    found, missing, report = records(
        tmp_path, sheet("s", 40, "X", O, ("1mm", "1mm")), conditions=(*wires, port, plain, ends),
        rows=(text("RadField", text("FarFieldSetups", text("Infinite Sphere1"))),
              text("Solutions", text("A"))),
        setups=(text("One", sweeps, Frequency="2GHz"), text("Two", IsEnabled=False)))
    assert missing == []
    assert [(c.kind, c.name, c.args) for c in found.conditions] == [
        ("wave port", "P", {"impedance": "60ohm", "line": None, "modes": 2, "renormalize": True}),
        ("wave port", "Q", {"impedance": 50, "line": None, "modes": 2, "renormalize": False}),
        ("wave port", "T", {"impedance": "40ohm", "line": None, "modes": 2, "renormalize": True,
                            "shift": "5mm", "terminals": ["a", "b"]})]
    assert found.conditions[0].places == [Place("s")]
    (setup,) = found.setups
    assert setup.lowest == "0.1GHz"
    assert setup.sweeps == [("0GHz", "2GHz", None, "0.1GHz"), ("2.5GHz", "2.5GHz", None, None),
                            ("3GHz", "3GHz", None, None)]
    assert "not read: RadField" in str(report) and str(report).count("switched off") == 2


# -- bodies made of others

def block(name, number, at, size, *more, top=True) -> str:
    return part(name, drawn_box(number, at, size), *more)


def test_bodies_that_take_up_others(tmp_path):
    """A copy is like the original was when it was taken, and the order of the parts in the file does not say
    when that was. Where the program keeps a tool, the file names the copy that it made of it."""
    unit = ("1mm",) * 3
    found, missing, _ = records(
        tmp_path, part("plate", drawn_box(10, O, ("9mm", "9mm", "1mm")), takes("Subtract", 20, 11, 31),
                       takes("Unite", 21, 11, 41, 51)),
        part("pin", drawn_box(60, O, unit), mark(70, 61), operation(
            "Translate", 71, TargetID=61, called="Move", **three("TranslateVector*", ("5mm", "0mm", "0mm")))),
        drawing=(text("OperandParts", part("pin_1", copied(30, 61, 70)), part(
            "bar", drawn_box(40, O, unit), mark(
                42, 41, "DuplicateAroundAxis", WhichAxis="Z", AngleStr="40deg", NumClones=3)),
            part("bar_2", copied(50, 41, 42, which=1))),))
    assert missing == [] and found.made_of == {"plate": "vacuum", "pin": "vacuum"}
    assert [(s.kind, s.body, {k: v for k, v in s.args.items() if k not in ("origin", "size")})
            for s in found.steps] == [
        ("box", "plate", {}), ("box", "pin", {}), ("copy", "pin_1#31", {"of": "pin"}),
        ("subtract", "plate", {"others": ["pin_1#31"], "keep": False}), ("box", "bar#41", {}),
        ("copy", "bar_2#51", {"of": "bar#41"}), ("turn", "bar_2#51", {"axis": "z", "angle": "2*(40deg)"}),
        ("unite", "plate", {"others": ["bar#41", "bar_2#51"], "keep": False}),
        ("move", "pin", {"by": ["5mm", "0mm", "0mm"]})]


def drawn(tmp_path, *parts, **more) -> tuple:
    """The bodies of a design as Gmsh has them, and where its conditions lie: ``(middle, size)`` for each."""
    pytest.importorskip("gmsh")
    report, where = Report(), []

    class Look(hfss._Model):
        def _put(self, c, what, faces, kind, name=None):
            low, high = hfss.bodies.extent(self.shape, 2, faces)
            where.append(((low + high) / 2, high - low))

    found = aedt.read(project(tmp_path, design(*parts, **more)), report)
    model = Look(found, report, 1, None, None)
    model.description()
    return where, [f"{what}: {how}" for what, _, how in report.missing], model


def wall(name, *faces) -> str:
    return text(name, f"Faces({', '.join(map(str, faces))})", BoundType="Perfect E")


def test_faces_with_numbers(tmp_path):
    """The order in which the faces of a box and a cylinder are numbered, and that numbers go along with
    copies, turns and unions. Two guides make a corner, and one of them is a turned copy of the other."""
    size = ("20mm", "9mm", "4mm")
    parts = (part("tee", drawn_box(10, ("0mm", "-4.5mm", "0mm"), size),
                  mark(20, 11, "DuplicateAroundAxis", WhichAxis="Z", AngleStr="90deg", NumClones=2),
                  takes("Unite", 21, 11, 31, all_faces=10)),
             part("rod", operation("Cylinder", 40, faces=3, **three("*Center", ("30mm", "0mm", "0mm")),
                                   WhichAxis="X", Radius="2mm", Height="5mm", NumSides="0")))
    arm = part("tee_1", copied(30, 11, 20, faces=range(12, 18)))
    sides = [wall(f"E{n}", n) for n in (*range(12, 18), 32, 37, 42, 43, 44)]
    where, missing, _ = drawn(tmp_path, *parts, drawing=(text("OperandParts", arm),), conditions=sides)
    assert missing == []
    top = ((7.75, 7.75, 4), (24.5, 24.5, 0))                  # of both, which is one face now
    expected = [top, ((7.75, 7.75, 0), (24.5, 24.5, 0)), ((10, -4.5, 2), (20, 0, 4)),
                ((0, -2.25, 2), (0, 4.5, 4)), ((12.25, 4.5, 2), (15.5, 0, 4)), ((20, 0, 2), (0, 9, 4)), top,
                ((0, 20, 2), (9, 0, 4)),
                ((32.5, 0, 0), (5, 4, 4)), ((30, 0, 0), (0, 4, 4)), ((35, 0, 0), (0, 4, 4))]
    np.testing.assert_allclose(where, expected, atol=1e-6)


def test_faces_that_an_operation_makes(tmp_path):
    """A box with a slot has new faces, and the file says where. A slot through the whole box cuts two faces
    in two, and then the number does not say which piece is meant."""
    size, slot = ("10mm",) * 3, drawn_box(40, ("4mm", "-1mm", "5mm"), ("2mm", "12mm", "9mm"))
    body = part("block", drawn_box(10, O, size), takes(
        "Subtract", 20, 11, 41, all_faces=10, faces=3, identity=[new_face(22, (5, 5, 5))]))
    where, missing, _ = drawn(tmp_path, body, drawing=(text("OperandParts", part("slot", slot)),),
                              conditions=(wall("floor", 22), wall("top", 12), wall("side", 17),
                                          wall("lost", 23)))
    np.testing.assert_allclose(where, [((5, 5, 5), (2, 10, 0)), ((10, 5, 5), (0, 10, 10))], atol=1e-6)
    assert len(missing) == 2
    assert "in several pieces" in missing[0] and "does not say where the face 23" in missing[1]


def test_a_sheet_along_a_line(tmp_path):
    """Drawn from the end of the line at which it lies to the other one, whichever way the line runs."""
    for first, last in ((0, 1), (1, 0)):
        ends = [("0mm", "1mm", "0mm"), ("15mm", "1mm", "0mm"), ("30mm", "1mm", "0mm")]
        path = part("path", operation("Polyline", 50, text("PolylinePoints", *(
            text("PLPoint", **dict(zip(AXES, p))) for p in ends[::1 if first == 0 else -1])),
            IsPolylineClosed=False))
        trace = part("trace", operation("Rectangle", 10, all_faces=0,
                                        **three("*Start", ("30mm", "0mm", "0mm")), Width="2mm",
                                        Height="1mm", WhichAxis="X"), cover(12, 11),
                     operation("PathSweep", 20, body=11, called="SweepAlongPath", ProfileID=11, PathID=51,
                               DraftAngle="0deg", DraftType="Round", TwistAngle="0deg"), material="foam")
        _, missing, model = drawn(tmp_path, trace, drawing=(text("OperandParts", path),))
        assert missing == ["material foam: of body trace: the file does not say its properties: give them "
                           "(materials=, or --material NAME=PERMITTIVITY,LOSS_TANGENT)"]
        low, high = hfss.bodies.extent(model.shape, 3, [0])
        np.testing.assert_allclose((low, high), ((0, 0, 0), (30, 2, 1)), atol=1e-6)
    bent = path.replace("Y='1mm'", "Y='5mm'", 1)
    other = SOLID.replace("'body'", "'other'")
    _, missing, _ = drawn(tmp_path, trace, other, drawing=(text("OperandParts", bent),))
    assert any("a line that is not straight" in m for m in missing)


# -- what is refused

CUT = takes("Subtract", 9, 7, 91)
USED = text("OperandParts", box("used", 90, O, ("1mm",) * 3))


@pytest.mark.parametrize("parts, more, why", (
    ([block("body", 6, O, O, CUT)], {}, "it takes the body 91, which is not among those that were used up"),
    ([block("body", 6, O, O, CUT), box("other", 90, O, O)], {}, "it takes the body 91, which is not among"),
    ([part("body", CUT, drawn_box(6, O, O))], {}, "its operation Substract"),
    ([block("body", 6, O, O, CUT.replace("BlankPart=7", "BlankPart=8"))], {"drawing": (USED,)},
     "with which bodies"),
    ([block("body", 6, O, O, CUT)], {"drawing": (USED.replace("KernelVersion=12", "Odd=12"),)},
     ": used, and there its operation Box: its setting Odd = 12 is not known"),
    ([block("body", 6, O, O, operation("MoveEdges", 9, body=7))], {}, "its operation MoveEdges"),
    ([part("body", operation("NativeBody", 6, SourceFile="a.x_b"))], {}, "the format of a CAD kernel only"),
    ([part("body", copied(6, 91, 95))], {}, "of what it is a copy"),
    ([block("body", 6, O, O, mark(9, 7).replace("CreateNewObjects=true", "CreateNewObjects=false"))], {},
     "copies that become one body with it"),
    ([part("body", operation("Rectangle", 6, **three("*Start", O), Width="1mm", Height="1mm",
                             WhichAxis="Z"))], {}, "an outline without an area"),
    ([box("body", 6, O, O, PartCoordinateSystem=4)], {}, "a coordinate system of its own"),
    ([box("body", 6, O, O, SurfaceMaterialValue='"rough"')], {}, "its surface is made of"),
    ([part("body", operation("Sphere", 6, **CENTER, Radius="1mm", Squeezed=2))], {},
     "its operation Sphere: its setting Squeezed = 2 is not known"),
    ([part("body", operation("Sphere", 6, **CENTER))], {}, "the file does not say its Radius"),
    ([part("body", operation("Cylinder", 6, **CENTER, WhichAxis="Z", Radius="1mm", Height="1mm",
                             NumSides=6))], {}, "its setting NumSides = 6"),
    ([box("body", 6, O, O, MaterialValue="mine")], {}, "its material is mine"),
    ([SOLID], {"drawing": (text("OddParts", box("used", 90, O, O)),)}, "used: a part among the OddParts"),
    ([SOLID, part("lid", operation("ExternalBody", 60))], {"drawing": (
        text("UserDefinedModels", text("M")),)},
     "bodies that a program draws (1): their bodies lid are in the file"),
    ([SOLID], {"conditions": (text("E", "Faces(99)", BoundType="Perfect E"),)}, "it lies on the face 99"),
    ([SOLID], {"conditions": (text("E", "Objects(99)", BoundType="Perfect E"),)},
     "the body 99, which is not there"),
    ([SOLID], {"conditions": (text("E", "Edges(7)", BoundType="Perfect E"),)}, "its setting Edges"),
    ([SOLID], {"conditions": (text("E", BoundType="Perfect E"),)}, "does not say where it lies"),
    ([SOLID], {"conditions": (text("E", "Objects(7)", BoundType="Perfect E", InfGroundPlane=True),)},
     "InfGroundPlane = True"),
    ([SOLID], {"conditions": (text("T", "Faces(8)", BoundType="Terminal", ParentBndID=9),)}, "Terminal T"),
    ([SOLID], {"conditions": (text("W", "Objects(7)", BoundType="Plane Incident Wave"),)},
     "Plane Incident Wave W: a condition of this kind"),
    ([SOLID], {"conditions": (text("T", "Objects(7)", BoundType="Lumped Port", Impedance="50ohm"),)},
     "a port without modes"),
    ([SOLID], {"conditions": (text("P", "Objects(7)", ID=1, BoundType="Wave Port", WavePortType="Terminal",
                                   NumModes=2),)}, "not one for each mode"),
    ([SOLID], {"rows": (text("ArrayDefinition", text("ArrayObject")),)}, "a finite array"),
    ([SOLID], {"rows": (text("CableSetup", text("CableManager", text("Harneses", text("H")))),)},
     "a cable harness"),
    ([SOLID], {"rows": (text("TemperatureSettings", IncludeTemperatureDependence="True"),)},
     "the temperature"),
    ([SOLID], {"rows": (text("Elsewhere", text("E", "Objects(7)", BoundType="Perfect E")),)},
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
    assert missing[0].startswith(("line ", "solution", "the space", "the temperature"))


def test_kinds_of_designs_that_are_not_solved_here(tmp_path):
    with pytest.raises(aedt.AedtError, match="of the kind SBR"):
        aedt.read(project(tmp_path, design(SOLID, SolutionType="SBR+")), Report())
    other = (text("Q3DModel", Name="a"), text("2DExtractorModel", Name="b"), text("DataInstances"))
    with pytest.raises(aedt.AedtError, match="no HFSS design, but designs of the kind 2DExtractor, Q3D$"):
        aedt.read(project(tmp_path, *other), Report())
    circle = [part(f"a{n}", drawn_box(n, O, O), mark(n + 2, n + 1), takes("Unite", n + 3, n + 1, 41 - n))
              for n in (10, 20)]
    records(tmp_path, SOLID, drawing=(text("OperandParts", *circle),))       # made of each other: no matter


def test_a_refused_part_stops_the_conversion(tmp_path):
    pytest.importorskip("gmsh")
    with pytest.raises(NotSupported, match="it takes the body 91"):
        migrate.read(project(tmp_path, design(SOLID, block("hole", 36, O, O, takes("Subtract", 9, 37, 91)))))


def test_a_design_without_a_port(tmp_path):
    """The report says what to add, and with that the description builds: an open model and a closed one."""
    pytest.importorskip("gmsh")
    open_sides = text("Rad", "Faces(82, 83, 84, 85, 86, 87)", BoundType="Radiation", IsFssReference=False)
    air = box("air", 80, ("-20mm",) * 3, ("60mm",) * 3)
    ball = box("ball", 6, O, ("10mm",) * 3, material="copper")
    closed = [box("line", 6, O, ("40mm", "10mm", "10mm")),
              box("core", 20, ("0mm", "4mm", "4mm"), ("40mm", "2mm", "2mm"), material="copper")]
    for more, word in ((design(air, ball, conditions=(open_sides,)), "plane wave"), (design(*closed), "wave port")):
        out = migrate.read(project(tmp_path, more))
        (said,) = [r for r in out.report.remarks if "nothing drives the design" in r]
        assert word in said and not out.description.get("ports")
        with pytest.raises(spec.SpecError, match="nothing drives"):
            spec.build(out.description)
        spec.build({**out.description, **json.loads("{" + said[said.index('"'):] + "}")})


def test_materials(tmp_path):
    lossy = text("foam", permittivity="1.5", dielectric_loss_tangent="0.01",
                 magnetic_loss_tangent="0.2")
    tensor = text("slab", text("permittivity", property_type="AnisoProperty", component1="2", component2="2",
                               component3="3"), permeability="1")
    even = text("even", text("permittivity", property_type="AnisoProperty", component1="2", component2="2",
                             component3="2"), conductivity="pwl($flat, Freq)")
    steep = text("steep", conductivity="pwl($steep,Freq)", permittivity="1 + 2*Freq")
    tables = [text(f"${name}", text("Coordinates", "DimUnits[2: '', '']", *(
        text("Coordinate", f"CoordPoint[2: {x}, {y}]") for x, y in ((1e9, 5), (2e9, last)))))
        for name, last in (("flat", 5), ("steep", 6))]
    unused = text("other", text("permittivity", property_type="AnisoProperty"))
    bodies = (box(name, number, O, O, material=of)
              for name, number, of in (("a", 6, "foam"), ("b", 20, "slab"), ("c", 40, "copper"), (
                  "d", 60, "even"), ("e", 80, "steep")))
    found, missing, _ = records(tmp_path, *bodies, tables=tables,
                                materials=(lossy, tensor, unused, even, steep))
    assert found.materials == {"foam": {"permittivity": "1.5", "loss_tangent": "0.01"},
                               "slab": {"permeability": "1"}, "steep": {},
                               "even": {"permittivity": "2", "conductivity": 5}}
    assert len(missing) == 4
    assert "magnetic_loss_tangent of 0.2" in missing[0]
    assert "permittivity is not a single number" in missing[1]
    assert "steep: its permittivity is not" in missing[2] and "steep: its conductivity is not" in missing[3]


def test_bodies_that_are_only_drawn(tmp_path):
    found, missing, report = records(tmp_path, SOLID, box("note", 20, O, O, Flags="NonModel#"),
                                     box("off", 40, O, O, suppressed="True"))
    assert missing == [] and list(found.made_of) == ["body"]
    assert "does not count it" in str(report) and "it is switched off" in str(report)


def test_one_of_several_designs(tmp_path):
    other = design(SOLID, box("more", 20, ("2mm",) * 3, ("1mm",) * 3), name="B")
    path = project(tmp_path, design(SOLID, name="A"), other)
    with pytest.raises(aedt.AedtError, match="the designs A, B"):
        aedt.read(path, Report())
    with pytest.raises(aedt.AedtError, match="no design 'C'"):
        aedt.read(path, Report(), "C")
    assert list(aedt.read(path, Report(), "B").made_of) == ["body", "more"]
    with pytest.raises(ValueError, match="only an HFSS project"):
        migrate.read(tmp_path / "x.java", design="A")
