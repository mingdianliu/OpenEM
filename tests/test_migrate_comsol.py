# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""COMSOL models as descriptions. The models are small ones written here, in the form in which COMSOL saves
them.

Faces and domains are found with Gmsh, so these tests are left out where it is missing."""

from __future__ import annotations

import json

import numpy as np
import pytest

from openem import migrate, spec
from openem.migrate.__main__ import main
from openem.migrate.comsol import ComsolError
from openem.migrate.solids import Solids
from openem.nb import backend
from openem.ui import studio
from test_migrate import wrap

pytest.importorskip("gmsh")

C = 'model.component("comp1")'
G = f'{C}.geom("geom1")'
E = f'{C}.physics("emw")'


def start(unit="mm", dimension=3) -> list:
    return ['model.component().create("comp1", true);', f'{C}.geom().create("geom1", {dimension});',
            f'{G}.lengthUnit("{unit}");', f'{C}.physics().create("emw", "ElectromagneticWaves", "geom1");']


def made(what, tag, kind, **settings) -> list:
    """The lines that create a feature and set it."""
    return [f'{what}.create("{tag}", "{kind}");', *(
        f'{what}.feature("{tag}").set("{k}", {java(v)});' for k, v in settings.items())]


def java(v) -> str:
    if isinstance(v, (list, tuple)):
        return "new String[]{" + ", ".join(f'"{x}"' for x in v) + "}"
    return f'"{v}"' if isinstance(v, str) else str(v).lower()


def block(tag, low, high) -> list:
    return made(G, tag, "Block", size=[b - a for a, b in zip(low, high)], pos=low)


def plate(tag, plane, at, low, size) -> list:
    """A rectangle on a work plane."""
    axis = {"xy": "z", "yz": "x", "zx": "y"}[plane]
    return (made(G, tag, "WorkPlane", quickplane=plane, **{f"quick{axis}": str(at)})
            + [f'{G}.feature("{tag}").geom().create("r1", "Rectangle");',
               f'{G}.feature("{tag}").geom().feature("r1").set("size", {java(size)});',
               f'{G}.feature("{tag}").geom().feature("r1").set("pos", {java(low)});'])


def within(tag, low, high, dimension=2) -> list:
    """A selection of what lies in a box."""
    near = {f"{a}{end}": str(v + s * 1e-3) for end, v3, s in (("min", low, -1), ("max", high, 1))
            for a, v in zip("xyz", v3)}
    return [f'{C}.selection().create("{tag}", "Box");',
            f'{C}.selection("{tag}").set("entitydim", "{dimension}");',
            f'{C}.selection("{tag}").set("condition", "inside");',
            *(f'{C}.selection("{tag}").set("{k}", "{v}");' for k, v in near.items())]


def material(tag, on, **settings) -> list:
    return [
        f'{C}.material().create("{tag}", "Common");',
        f'{C}.material("{tag}").label("{tag}");',
        f'{C}.material("{tag}").selection().{on};',
        *(
            f'{C}.material("{tag}").propertyGroup("def").set("{k}", {java([v])});'
            for k, v in settings.items()
        ),
    ]


def condition(tag, kind, on, **settings) -> list:
    return [f'{E}.create("{tag}", "{kind}", 2);', f'{E}.feature("{tag}").selection().{on};',
            *(f'{E}.feature("{tag}").set("{k}", {java(v)});' for k, v in settings.items())]


def study(frequencies="range(1[GHz],1[GHz],5[GHz])") -> list:
    return ['model.study().create("std1");', 'model.study("std1").create("freq", "Frequency");',
            f'model.study("std1").feature("freq").set("plist", "{frequencies}");']


def read(tmp_path, *parts, **options):
    path = tmp_path / "model.java"
    path.write_text(wrap(*(line for part in parts for line in part)), encoding="utf-8")
    return migrate.read(path, **options)


def line(more=()) -> tuple:
    """A strip on a board in a closed box, with a lumped port at either end of the board."""
    return (start(), block("blk1", (0, -5, 0), (20, 5, 1)), block("blk2", (-5, -5, 0), (25, 5, 6)),
            plate("wp1", "xy", 1, (0, -1), (20, 2)), plate("wp2", "yz", 0, (-1, 0), (2, 1)),
            plate("wp3", "yz", 20, (-1, 0), (2, 1)),
            within("strip", (0, -1, 1), (20, 1, 1)), within("end1", (0, -1, 0), (0, 1, 1)),
            within("end2", (20, -1, 0), (20, 1, 1)), within("board", (0, -5, 0), (20, 5, 1), 3),
            material("air", "all()", relpermittivity="1"),
            material("laminate", 'named("board")', relpermittivity="3.5"),
            condition("pec2", "PerfectElectricConductor", 'named("strip")'),
            condition("lport1", "LumpedPort", 'named("end1")', PortExcitation="on"),
            condition("lport2", "LumpedPort", 'named("end2")'), more, study())


def named(description, name) -> dict:
    return next(o for o in description["objects"] if o["name"].startswith(name))


# -- a whole model --------------------------------------------------------------------------------

def test_a_line_with_two_ports(tmp_path):
    out = read(tmp_path, *line())
    d = out.description
    built = spec.build(json.loads(json.dumps(d)))             # it is data that openem takes
    assert d["frequency"] == {"min": 1, "max": 5, "points": 5, "unit": "GHz"}
    assert d["domain"] == {"center": [10, 0, 3], "size": [30, 10, 6]}
    assert d["boundaries"] == {a: ["pec", "pec"] for a in "xyz"}
    board, strip = named(d, "laminate"), named(d, "metal")
    assert (board["center"], board["size"]) == ([10, 0, 0.5], [20, 10, 1])
    assert d["materials"][board["material"]]["permittivity"] == 3.5
    assert (strip["center"], strip["size"], strip["material"]) == ([10, 0, 1], [20, 2, 0], "pec")
    assert [(p["center"], p["size"], p["voltage_axis"]) for p in d["ports"]] == [
        ([0, 0, 0.5], [0, 2, 1], "z"), ([20, 0, 0.5], [0, 2, 1], "z")]
    assert d["drive"] == ["port 1"] and len(built.ports) == 2


def together(tmp_path, first: dict, second: dict, **options):
    """The line with both of its ports excited."""
    more = [f'{E}.feature("{tag}").set("{k}", {java(v)});' for tag, settings in (
        ("lport1", first), ("lport2", {"PortExcitation": "on", **second})) for k, v in settings.items()]
    return read(tmp_path, *line(more), band=(1e9, 2e9), **options)


def test_ports_that_are_excited_together_keep_their_voltages_and_phases(tmp_path):
    out = together(tmp_path, {"V0": "2[V]"}, {"V0": "1[V]", "Thetap": "-pi/2"})
    assert out.description["drive"] == {"together": [
        {"port": "port 1", "amplitude": 1, "phase": 0}, {"port": "port 2", "amplitude": 0.5, "phase": -90}]}
    assert spec.build(out.description).drive == ["port 1", "port 2"]
    assert "taken to point the same way" in str(out.report)      # the file leaves this open


def test_voltages_that_point_against_each_other_differ_by_half_a_period(tmp_path):
    up, down = ({"PortType": "UserDefined", "ahPort": ["0", "0", s]} for s in ("1", "-1"))
    out = together(tmp_path, up, {**down, "Thetap": "30[deg]"})
    assert [feed["phase"] for feed in out.description["drive"]["together"]] == [0, -150]
    with pytest.raises(migrate.NotSupported, match="which way the voltages"):
        together(tmp_path, up, {})                               # one direction is given, the other is not
    assert together(tmp_path, up, {}, partial=True).description["drive"] == ["port 1", "port 2"]


def test_the_report_has_every_feature(tmp_path):
    text = str(read(tmp_path, *line()).report)
    for word in ("blk1", "blk2", "wp1", "laminate", "pec2", "lport1", "lport2", "freq", "middle (10, 0, 1)"):
        assert word in text, word
    assert "not supported" not in text


def test_the_command_line(tmp_path, capsys):
    from openem.migrate.__main__ import main
    path, out = tmp_path / "line.java", tmp_path / "line.json"
    path.write_text(wrap(*(x for part in line() for x in part)), encoding="utf-8")
    assert main([str(path), "-o", str(out), "--band", "2", "3", "11"]) == 0
    assert "converted" in capsys.readouterr().out
    assert json.loads(out.read_text())["frequency"] == {"min": 2, "max": 3, "points": 11, "unit": "GHz"}


# -- what is not taken over -----------------------------------------------------------------------

def test_what_is_not_supported_is_an_error_that_names_all_of_it(tmp_path):
    more = condition("x1", "PerfectlyUnknown", 'named("strip")') + condition(
        "x2", "AlsoUnknown", 'named("end1")'
    )
    with pytest.raises(migrate.NotSupported) as e:
        read(tmp_path, *line(more))
    assert "x1" in str(e.value) and "x2" in str(e.value) and "partial" in str(e.value)
    out = read(tmp_path, *line(more), partial=True)
    assert len(out.report.missing) == 2 and len(out.description["ports"]) == 2


@pytest.mark.parametrize("dimension", [1, 2])
def test_plane_models_are_refused(tmp_path, dimension):
    with pytest.raises(NotImplementedError) as e:
        read(tmp_path, start(dimension=dimension), study())
    assert f"{dimension}D" in str(e.value)


def test_a_study_without_frequencies_asks_for_them(tmp_path):
    parts = line()[:-1]
    bare = ['model.study().create("std1");', 'model.study("std1").create("freq", "Frequency");']
    with pytest.raises(ComsolError) as e:
        read(tmp_path, *parts, bare)
    assert "band" in str(e.value)
    assert read(tmp_path, *parts, bare, band=(1e9, 2e9)).description["frequency"]["max"] == 2


def test_frequencies_without_a_unit_are_in_ghz(tmp_path):
    assert read(tmp_path, *line()[:-1], study("2 3")).description["frequency"] == {
        "min": 2, "max": 3, "points": 2, "unit": "GHz"}


def test_numbers_set_before_the_geometry_was_changed_are_not_guessed(tmp_path):
    parts = [*line()[:-2], condition("pec3", "PerfectElectricConductor", "set(new int[]{3})"),
             block("blk3", (5, 2, 1), (6, 3, 2)), study()]
    with pytest.raises((ComsolError, migrate.NotSupported)) as e:
        read(tmp_path, *parts)
    assert "pec3" in str(e.value) and "before the geometry" in str(e.value)


# -- numbers --------------------------------------------------------------------------------------

def faces_by_number(tmp_path, *shapes) -> list:
    """The middle of each face, in the order of the numbers."""
    from openem.migrate.comsol_geometry import build
    from openem.migrate.expressions import Names
    from openem.migrate.java import calls
    from openem.migrate.tree import grow
    model, _, _ = grow(calls(wrap(*start(), *(x for s in shapes for x in s))))
    built = build(model.all("component")["comp1"].all("geom")["geom1"], model, Names())
    return [[round(v, 6) for v in built.shape.faces[i]["center"]] for i in built.numbers[2]]


def test_the_numbers_of_the_faces_of_a_block(tmp_path):
    assert faces_by_number(tmp_path, block("blk1", (0, 0, 0), (2, 2, 2))) == [
        [0, 1, 1], [1, 0, 1], [1, 1, 0], [1, 1, 2], [1, 2, 1], [2, 1, 1]]


def test_the_numbers_of_two_blocks_on_each_other(tmp_path):
    assert faces_by_number(
        tmp_path, block("blk1", (0, 0, 0), (2, 2, 2)), block("blk2", (0, 0, 2), (2, 2, 4))
    ) == [
        [0, 1, 1],
        [1, 0, 1],
        [1, 1, 0],
        [0, 1, 3],
        [1, 0, 3],
        [1, 1, 2],
        [1, 1, 4],
        [1, 2, 1],
        [1, 2, 3],
        [2, 1, 1],
        [2, 1, 3],
    ]


def numbers_of(tmp_path, turn=0) -> str:
    """The list that ``comsol_numbers.java`` writes for the two blocks and the sheets of :func:`line`;
    ``turn``: the numbers of the faces moved on by this many."""
    from openem.migrate.comsol_geometry import build
    from openem.migrate.expressions import Names
    from openem.migrate.java import calls
    from openem.migrate.tree import grow
    model, _, _ = grow(calls(wrap(*(x for part in line() for x in part))))
    built = build(model.all("component")["comp1"].all("geom")["geom1"], model, Names())
    lines = []
    for dim in (2, 3):
        order = list(built.numbers[dim])
        order = order[turn:] + order[:turn] if dim == 2 else order
        for n, i in enumerate(order, 1):
            row = built.shape.of(dim)[i]
            box = [v for pair in zip(row["low"], row["high"]) for v in pair]
            lines.append(" ".join(map(repr, [dim, n, *box, row["measure"]])))
    return "\n".join(lines)


def test_a_list_of_numbers_from_comsol_goes_before_the_rule(tmp_path):
    parts = line(condition("pec3", "PerfectElectricConductor", "set(new int[]{5})"))

    def picked(numbers=None):
        out = read(tmp_path, *parts, numbers=numbers)
        return next(how for what, _, how in out.report.entries if "pec3" in what), str(out.report)
    by_rule, text = picked()
    assert "rule of its own" in text
    path = tmp_path / "numbers.txt"
    path.write_text(numbers_of(tmp_path))
    same, text = picked(path)
    assert same == by_rule and "COMSOL's own" in text and "rule of its own" not in text
    path.write_text(numbers_of(tmp_path, turn=1))
    assert picked(path)[0] != by_rule
    path.write_text("\n".join(numbers_of(tmp_path).splitlines()[1:]))
    with pytest.raises(ComsolError) as e:
        picked(path)
    assert "faces" in str(e.value)


# -- bodies from files ----------------------------------------------------------------------------

def in_file(path, *boxes, mm=1.0) -> None:
    """A STEP file with boxes given by their corners in units of ``mm``; one that is flat is a sheet."""
    with Solids() as s:
        for low, high in boxes:
            low, high = (np.array(v) * mm for v in (low, high))
            if np.all(high > low):
                s.occ.addBox(*low, *(high - low))
            else:
                a, b = (np.eye(3)[k] * (high - low) for k in np.flatnonzero(high > low))
                s.polygon([low, low + a, low + a + b, low + b])
        s.occ.synchronize()
        s.gmsh.write(str(path))


def bare(description) -> dict:
    """A description without its title, and with its bodies in the order of their places."""
    out = {k: v for k, v in description.items() if k != "title"}
    return {**out, "objects": sorted(
        ({k: v for k, v in o.items() if k != "name"} for o in out["objects"]), key=lambda o: str(o))}


@pytest.mark.parametrize("unit, mm", [("mm", 1.0), ("m", 1000.0), ("um", 1e-3)])
def test_an_imported_body_is_found_beside_the_project(tmp_path, unit, mm):
    """Whatever the unit of the model: a STEP file says its own."""
    def model(first):
        return (start(unit), first, block("blk2", (-5, -5, 0), (25, 5, 6)),
                within("board", (0, -5, 0), (20, 5, 1), 3), within("end", (0, -5, 0), (0, 5, 1)),
                material("air", "all()", relpermittivity="1"),
                material("laminate", 'named("board")', relpermittivity="3.5"),
                condition("lport1", "LumpedPort", 'named("end")', PortExcitation="on"), study())
    drawn = read(tmp_path, *model(block("blk1", (0, -5, 0), (20, 5, 1))))
    there = model(made(G, "imp1", "Import", filename="C:\\\\drawings\\\\board.mphbin"))
    with pytest.raises(ComsolError) as e:
        read(tmp_path, *there)
    assert "board.mphbin" in str(e.value) and "--shape imp1=" in str(e.value) and "--geometry" in str(e.value)
    in_file(tmp_path / "board.step", ((0, -5, 0), (20, 5, 1)), mm=mm)
    brought = read(tmp_path, *there)
    assert str(bare(brought.description)) == str(bare(drawn.description))
    assert "board.step" in str(brought.report)
    (tmp_path / "board.step").rename(tmp_path / "other.step")
    named_file = read(tmp_path, *there, shapes={"imp1": tmp_path / "other.step"})
    assert bare(named_file.description) == bare(brought.description)


def test_a_file_in_place_of_a_feature_that_is_not_supported(tmp_path):
    """A sweep uses up the profile that it draws along a curve."""
    parts = list(line())
    parts[1] = plate("wp0", "yz", 0, (-5, 0), (10, 1)) + made(G, "swe1", "Sweep") + [
        f'{G}.feature("swe1").selection("input").set("wp0");']
    with pytest.raises(ComsolError) as e:
        read(tmp_path, *parts)
    assert "--shape swe1=" in str(e.value)
    in_file(tmp_path / "swept.step", ((0, -5, 0), (20, 5, 1)))
    brought = read(tmp_path, *parts, shapes={"swe1": tmp_path / "swept.step"})
    assert bare(brought.description) == bare(read(tmp_path, *line()).description)


def test_the_whole_geometry_from_a_file(tmp_path, capsys):
    """Solids that touch and sheets, which the file holds side by side: cut against each other they are what
    the steps of the project draw, with the same numbers."""
    parts = line(condition("pec3", "PerfectElectricConductor", "set(new int[]{5})"))
    drawn, path = read(tmp_path, *parts), tmp_path / "all.step"
    in_file(path, ((0, -5, 0), (20, 5, 1)), ((-5, -5, 0), (25, 5, 6)), ((0, -1, 1), (20, 1, 1)),
            ((0, -1, 0), (0, 1, 1)), ((20, -1, 0), (20, 1, 1)))
    brought = read(tmp_path, *parts, shapes={"geometry": path})
    assert bare(brought.description) == bare(drawn.description)
    told = {what: how for what, _, how in drawn.report.entries if "pec3" in what}
    assert told == {what: how for what, _, how in brought.report.entries if "pec3" in what}
    assert main([str(tmp_path / "model.java"), "--geometry", str(path)]) == 0
    assert "all.step" in capsys.readouterr().out
    for given, said in (({"blk7": path}, ("blk7", "blk1")),
                        ({"geometry": tmp_path / "none.step"}, ("none.step",))):
        with pytest.raises(ComsolError) as e:
            read(tmp_path, *parts, shapes=given)
        assert all(word in str(e.value) for word in said)


# -- shapes ---------------------------------------------------------------------------------------

def volume(mesh) -> float:
    a, b, c = (np.array(mesh["vertices"])[np.array(mesh["faces"])[:, i]] for i in range(3))
    return float((a * np.cross(b, c)).sum() / 6)


def test_what_is_outside_the_model_in_its_box_is_a_conductor(tmp_path):
    """A hollow guide with a step: the box around it holds more than the guide."""
    out = read(
        tmp_path,
        start(),
        block("blk1", (0, 0, 0), (30, 20, 10)),
        block("blk2", (30, 5, 0), (60, 15, 10)),
        material("air", "all()", relpermittivity="1"),
        within("in", (0, 0, 0), (0, 20, 10)),
        within("out", (60, 5, 0), (60, 15, 10)),
        condition("port1", "Port", 'named("in")', PortType="Rectangular", PortExcitation="on"),
        condition("port2", "Port", 'named("out")', PortType="Rectangular"),
        study("range(16,1,18)"),
    )
    d = out.description
    spec.build(d)
    solid = [o for o in d["objects"] if o["material"] == "pec"]
    points = np.random.default_rng(0).uniform([0, 0, 0], [60, 20, 10], (2000, 3))
    inside = np.zeros(len(points), bool)
    for o in solid:
        inside |= np.asarray(spec._geometry(spec.normalize(d)["objects"][d["objects"].index(o)], 1.0).inside(
            *points.T))
    guide = (points[:, 0] < 30) | (points[:, 1] > 5) & (points[:, 1] < 15)
    assert np.array_equal(inside, ~guide)
    assert d["boundaries"] == {"x": ["pml", "pml"], "y": ["pec", "pec"], "z": ["pec", "pec"]}
    assert [p["type"] for p in d["ports"]] == ["wave", "wave"]
    assert [p["direction"] for p in d["ports"]] == ["+", "-"]


def open_model(*shapes, unit="mm", size=40, frequencies="range(1[GHz],1[GHz],5[GHz])") -> tuple:
    """A strip with a gap that a port feeds, in air with an absorbing outside, and more in it."""
    h = size / 2
    return (start(unit), block("blk1", (-h, -h, -h), (h, h, h)),
            plate("wp1", "xy", 0, (-0.25 * size, -0.025 * size), (0.2 * size, 0.05 * size)),
            plate("wp2", "xy", 0, (-0.05 * size, -0.025 * size), (0.1 * size, 0.05 * size)),
            plate("wp3", "xy", 0, (0.05 * size, -0.025 * size), (0.2 * size, 0.05 * size)),
            *shapes, material("air", "all()", relpermittivity="1"),
            within("arm1", (-0.25 * size, -0.025 * size, 0), (-0.05 * size, 0.025 * size, 0)),
            within("arm2", (0.05 * size, -0.025 * size, 0), (0.25 * size, 0.025 * size, 0)),
            within("gap", (-0.05 * size, -0.025 * size, 0), (0.05 * size, 0.025 * size, 0)),
            condition("pec2", "PerfectElectricConductor", 'named("arm1")'),
            condition("pec3", "PerfectElectricConductor", 'named("arm2")'),
            condition("lport1", "LumpedPort", 'named("gap")', PortExcitation="on"),
            *(x for i, (low, high) in enumerate((((-h, -h, -h), (-h, h, h)), ((h, -h, -h), (h, h, h)),
                                                 ((-h, -h, -h), (h, -h, h)), ((-h, h, -h), (h, h, h)),
                                                 ((-h, -h, -h), (h, h, -h)), ((-h, -h, h), (h, h, h))))
              for x in (within(f"out{i}", low, high),
                        condition(f"sctr{i}", "Scattering", f'named("out{i}")'))), study(frequencies))


def test_a_scattering_condition_is_an_open_side(tmp_path):
    d = read(tmp_path, *open_model()).description
    spec.build(d)
    assert d["boundaries"] == {a: ["pml", "pml"] for a in "xyz"}
    assert (d["ports"][0]["size"], d["ports"][0]["voltage_axis"]) == ([4, 2, 0], "x")
    # the two arms float in the air and touch no other face of the model
    assert sorted((o["center"], o["size"]) for o in d["objects"] if o["material"] == "pec") == [
        ([-6, 0, 0], [8, 2, 0]), ([6, 0, 0], [8, 2, 0])]


def test_a_drawing_in_metres_is_the_same_model(tmp_path):
    """Rounding must not make new small features out of large coordinates."""
    mm = spec.build(read(tmp_path, *open_model()).description).sim.grid.num_cells
    metres = spec.build(read(tmp_path, *open_model(unit="m", size=0.04)).description).sim.grid.num_cells
    assert list(mm) == list(metres)


def test_a_tube_without_a_thickness_becomes_a_closed_body(tmp_path):
    tube = made(G, "cyl1", "Cylinder", r="4", h="10", pos=["0", "0", "5"])
    parts = open_model(tube, within("wall", (-4, -4, 5), (4, 4, 15)))
    sides = condition("pec4", "PerfectElectricConductor", 'named("sides")')
    pick = [
        f'{C}.selection().create("ends", "Union");',
        f'{C}.selection("ends").set("entitydim", "2");',
        f'{C}.selection("ends").set("input", new String[]{{"low", "high"}});',
        f'{C}.selection().create("sides", "Difference");',
        f'{C}.selection("sides").set("entitydim", "2");',
        f'{C}.selection("sides").set("add", new String[]{{"wall"}});',
        f'{C}.selection("sides").set("subtract", new String[]{{"ends"}});',
    ]
    d = read(
        tmp_path,
        *parts[:-1],
        within("low", (-4, -4, 5), (4, 4, 5)),
        within("high", (-4, -4, 15), (4, 4, 15)),
        pick,
        sides,
        parts[-1],
    ).description
    spec.build(d)
    wall = named(d, "wall")
    assert volume(wall) == pytest.approx(np.pi * (4**2 - 3.2**2) * 10, rel=0.01)    # it grows inwards
    # steps leave no hole in a wall that is |nx| + |ny| + |nz| cells thick
    assert d["mesh"]["max_step"][wall["name"]] == pytest.approx(0.8 / np.sqrt(2), rel=0.03)
    assert d["mesh"]["conformal"]


def test_a_coaxial_port_closes_its_cable(tmp_path):
    """A rod over a ground plane, fed by a cable from below; the air goes on around the cable."""
    shapes = (made(G, "cyl1", "Cylinder", r="0.5", h="16", pos=["0", "0", "-4"])
              + made(G, "cyl2", "Cylinder", r="1.7", h="4", pos=["0", "0", "-4"])
              + plate("wp1", "xy", 0, (-10, -10), (20, 20)))
    numbers = {"rod1": ((-0.5, -0.5, -4), (0.5, 0.5, 0)), "rod2": ((-0.5, -0.5, 0), (0.5, 0.5, 12))}
    d = read(
        tmp_path,
        start(),
        block("blk1", (-20, -20, -20), (20, 20, 20)),
        shapes,
        *(within(k, *v, 3) for k, v in numbers.items()),
        within("fill", (-1.7, -1.7, -4), (1.7, 1.7, 0), 3),
        [
            f'{C}.selection().create("rods", "Union");',
            f'{C}.selection("rods").set("entitydim", "3");',
            f'{C}.selection("rods").set("input", new String[]{{"rod1", "rod2"}});',
            f'{C}.selection().create("solved", "Complement");',
            f'{C}.selection("solved").set("entitydim", "3");',
            f'{C}.selection("solved").set("input", new String[]{{"rods"}});',
            f'{E}.selection().named("solved");',
        ],
        material("air", "all()", relpermittivity="1"),
        material("teflon", 'named("fill")', relpermittivity="2.1"),
        within("all", (-10, -10, -4), (10, 10, 0)),
        within("face", (-1.7, -1.7, -4), (1.7, 1.7, -4)),
        within("in", (-0.5, -0.5, -4), (0.5, 0.5, 0)),
        within("lid", (-1.7, -1.7, 0), (1.7, 1.7, 0)),
        [
            f'{C}.selection().create("metal", "Difference");',
            f'{C}.selection("metal").set("entitydim", "2");',
            f'{C}.selection("metal").set("add", new String[]{{"all"}});',
            f'{C}.selection("metal").set("subtract", new String[]{{"face", "in", "lid"}});',
        ],
        condition("pec2", "PerfectElectricConductor", 'named("metal")'),
        within("tip", (-0.5, -0.5, -4), (0.5, 0.5, -4)),
        [
            f'{C}.selection().create("ring", "Difference");',
            f'{C}.selection("ring").set("entitydim", "2");',
            f'{C}.selection("ring").set("add", new String[]{{"face"}});',
            f'{C}.selection("ring").set("subtract", new String[]{{"tip"}});',
        ],
        condition("lport1", "LumpedPort", 'named("ring")', PortType="Coaxial"),
        within("out", (-20, -20, 20), (20, 20, 20)),
        condition("sctr1", "Scattering", 'named("out")'),
        study(),
    ).description
    spec.build(d)
    parts = {name: named(d, name) for name in ("end", "gap", "pin")}
    assert (parts["gap"]["radius"], parts["pin"]["radius"]) == (1.7, 0.5)
    assert d["materials"][parts["gap"]["material"]]["permittivity"] == 2.1
    assert d["ports"][0]["center"][:2] == [0, 0] and d["ports"][0]["center"][2] < -4
    rods = [
        o
        for o in d["objects"]
        if o["shape"] == "cylinder" and o["material"] == "pec" and "of" not in o["name"]
    ]
    assert {(o["radius"], o["axis"]) for o in rods} == {(0.5, "z")}


def test_a_curved_body_is_seen_from_outside_and_its_hollow_from_inside(tmp_path):
    """A ball with a hollow in it, as two bodies or as one with a hollow."""
    ball = made(G, "sph1", "Sphere", r="6", pos=["0", "0", "10"])
    hole = made(G, "sph2", "Sphere", r="3", pos=["1", "0", "10"])
    d = read(
        tmp_path,
        *open_model(ball, hole)[:-1],
        within("inner", (-2, -3, 7), (4, 3, 13), 3),
        within("both", (-6, -6, 4), (6, 6, 16), 3),
        material("resin", 'named("both")', relpermittivity="4"),
        material("foam", 'named("inner")', relpermittivity="2"),
        study(),
    ).description
    spec.build(d)
    n = spec.normalize(d)
    points = np.random.default_rng(0).uniform([-8, -8, 2], [8, 8, 18], (4000, 3))
    found = np.ones(len(points))
    for o in n["objects"]:
        if o["material"] not in ("pec", "air"):
            found[np.asarray(spec._geometry(o, 1.0).inside(*points.T))] = n["materials"][o["material"]][
                "permittivity"]
    outer = np.linalg.norm(points - [0, 0, 10], axis=1)
    inner = np.linalg.norm(points - [1, 0, 10], axis=1)
    clear = (abs(outer - 6) > 0.02) & (abs(inner - 3) > 0.02)
    want = np.where(inner < 3, 2.0, np.where(outer < 6, 4.0, 1.0))
    assert np.array_equal(found[clear], want[clear])


def test_an_absorbing_layer_ends_the_domain_where_it_begins(tmp_path):
    parts = list(open_model(size=40))
    parts[1] = (made(G, "blk1", "Block", size=["60", "60", "60"], base="center", layer=["10"])
                + [f'{G}.feature("blk1").set("layer{side}", true);' for side in (
                    "left", "right", "front", "back", "bottom", "top")])
    parts = [p for p in parts if not any("Scattering" in x or '"out' in x for x in p)]
    pick = within("core", (-20, -20, -20), (20, 20, 20), 3) + [
        f'{C}.selection().create("shell", "Complement");', f'{C}.selection("shell").set("entitydim", "3");',
        f'{C}.selection("shell").set("input", new String[]{{"core"}});',
        f'{C}.coordSystem().create("pml1", "PML");', f'{C}.coordSystem("pml1").selection().named("shell");']
    d = read(tmp_path, *parts[:-1], pick, parts[-1]).description
    spec.build(d)
    assert d["boundaries"] == {a: ["pml", "pml"] for a in "xyz"}
    assert d["domain"]["size"] == [40, 40, 40]


# -- resonances ------------------------------------------------------------------------------------

def eigen(tag="std1", **settings) -> list:
    return ['model.study().create("%s");' % tag, f'model.study("{tag}").create("eig", "Eigenfrequency");',
            *(f'model.study("{tag}").feature("eig").set("{k}", {java(v)});' for k, v in settings.items())]


def cavity(size, *more) -> tuple:
    """A box of air with walls of copper."""
    return (start(), block("blk1", (0, 0, 0), size), material("air", "all()", relpermittivity="1"),
            [f'{C}.material().create("copper", "Common");',
             f'{C}.material("copper").selection().geom("geom1", 2);',
             f'{C}.material("copper").selection().all();',
             f'{C}.material("copper").propertyGroup("def").set("electricconductivity", "5.8e7[S/m]");'],
            condition("imp1", "Impedance", "all()"), *more)


def test_the_eigenfrequency_and_the_quality_factor_of_a_cavity(tmp_path, monkeypatch):
    """Against the closed form of the TM110 mode of a box with walls of copper."""
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path / "work")
    a, b, h = 30.0, 23.0, 17.0
    out = read(tmp_path, *cavity((a, b, h), eigen(shift="8[GHz]", neigsactive=True, neigs=1)),
               band=(7.5e9, 9e9))
    d = out.description
    assert d["resonances"] == {} and "drive" not in d and "left out" in str(out.report)
    walls = [o for o in d["objects"] if o["name"].startswith("wall")]
    assert len(walls) == 6 and {o["material"] for o in walls} == {"copper"}
    studio.run(d, tmp_path)
    found, = studio.results(tmp_path)["rings"]
    f = 299.792458 / 2 * np.hypot(1 / a, 1 / b) * 1e9
    assert found["frequency_hz"] == pytest.approx(f, rel=2e-3)
    # energy eps E^2 a b h / 8; the loss Rs / 2 times the squared magnetic field on the six walls
    rs = np.sqrt(np.pi * f * 4e-7 * np.pi / 5.8e7)
    kx, ky, k = np.pi / a, np.pi / b, 2 * np.pi * f / 299_792_458e3
    hx, hy = ky / k / 376.730313, kx / k / 376.730313
    lost = rs / 2 * (2 * hx**2 * a * h / 2 + 2 * hy**2 * b * h / 2 + 2 * (hx**2 + hy**2) * a * b / 4) * 1e-6
    q = 2 * np.pi * f * 8.8541878128e-12 * a * b * h * 1e-9 / 8 / lost
    assert found["quality_factor"] == pytest.approx(q, rel=0.03)


def test_a_link_without_a_target_is_the_first_material_of_the_model(tmp_path):
    shared = ['model.material().create("mat1", "Common");', 'model.material("mat1").label("Teflon");',
              'model.material("mat1").propertyGroup("def").set("relpermittivity", new String[]{"2.1"});',
              'model.material().create("mat2", "Common");', f'{C}.material().create("matlnk1", "Link");']
    parts = cavity((30, 23, 17), eigen(shift="6[GHz]"))
    d = read(tmp_path, *parts[:2], shared, *parts[3:]).description
    assert d["background"] != "air" and d["materials"][d["background"]]["permittivity"] == 2.1


def test_a_study_solves_for_the_component_whose_physics_is_on(tmp_path):
    """The steps of its study are copied from the first one."""
    first = cavity((30, 23, 17), eigen(shift="8[GHz]"), ['model.sol("sol1").runAll();'])
    second = [line.replace('"comp1"', '"comp2"').replace('"geom1"', '"geom2"').replace('"emw"', '"emw2"')
              for part in cavity((40, 23, 17)) for line in part]
    copied = ['model.study().create("std2");', 'model.study("std2").feature().copy("eig", "std1/eig");',
              'model.study("std2").feature("eig").setSolveFor("/physics/emw", false);']
    one, two = (read(tmp_path, *first, second, copied, ['model.sol("sol2").runAll();'], study=n).description
                for n in (1, 2))
    assert one["resonances"] == two["resonances"] == {}
    assert two["domain"]["size"][0] - one["domain"]["size"][0] == pytest.approx(10)


def test_the_band_of_a_study_for_eigenfrequencies(tmp_path):
    def band(**settings):
        return read(tmp_path, *cavity((30, 23, 17), eigen(**settings))).description["frequency"]

    around, above = band(shift="8[GHz]"), band(shift="8[GHz]", eigwhich="lr")
    assert around["min"] * around["max"] == pytest.approx(64) and around["max"] == pytest.approx(8 * 2**0.5)
    assert (above["min"], above["max"]) == (7.6, 12)
    assert band(eigmethod="region", eigsr="7[GHz]", eiglr="9[GHz]") == {
        "min": 7, "max": 9, "points": 101, "unit": "GHz"}
    with pytest.raises(ComsolError, match="give the band"):
        band(neigs=3)


def test_ports_load_what_rings(tmp_path):
    out = read(tmp_path, *line()[:-1], eigen(shift="3[GHz]"))
    assert len(out.description["ports"]) == 2 and "drive" not in out.description
    spec.build(out.description)
    assert "loaded" in str(out.report)


@pytest.mark.parametrize("kind", ["Frequencymodal", "FrequencyAdaptive"])
def test_the_quick_sweeps_are_sweeps(tmp_path, kind):
    """With their eigenfrequencies as a step in between, or without."""
    sweep = [f'model.study("std1").create("fast", "{kind}");',
             'model.study("std1").feature("fast").set("plist", "range(1[GHz],0.5[GHz],3[GHz])");']
    for first in (eigen(shift="1[GHz]"), ['model.study().create("std1");']):
        d = read(tmp_path, *line()[:-1], first, sweep).description
        assert d["frequency"] == {"min": 1, "max": 3, "points": 5, "unit": "GHz"}
        assert d["drive"] == ["port 1"] and "resonances" not in d


def cell(*more, size=(4, 4), low="5[GHz]", air=6, glass=6) -> tuple:
    """Air on glass (index 1.5) in a box of this size at one frequency, around z = 0."""
    a, b = size
    return (start(), block("blk1", (0, 0, -glass), (a, b, 0)), block("blk2", (0, 0, 0), (a, b, air)),
            [f'{G}.run();'], within("below", (0, 0, -glass), (a, b, 0), 3),
            material("air", "all()", relpermittivity="1"),
            material("glass", 'named("below")', relpermittivity="2.25"), *more, study("30[GHz]"),
            ['model.sol("sol1").runAll();'])


def shares(d, tmp_path, monkeypatch) -> dict:
    """Run a description with a plane wave: monitor -> share of the power in all orders."""
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path / "work")
    studio.run(d, tmp_path)
    return {m["monitor"]: float(np.sum(m["power"])) for m in studio.results(tmp_path)["diffraction"]}


def fresnel(angle, kind, n=1.5) -> float:
    """The share that glass returns."""
    c = np.cos(np.radians(angle))
    t = np.sqrt(1 - (np.sin(np.radians(angle)) / n) ** 2)
    return ((c - n * t) / (c + n * t) if kind == "TE" else (n * c - t) / (n * c + t)) ** 2


@pytest.mark.parametrize("kind, towards, field", [("TE", "0", "y"), ("TM", "0", "x"), ("TM", "90[deg]", "y")])
def test_a_periodic_structure_is_a_cell_lit_by_a_plane_wave(tmp_path, monkeypatch, kind, towards, field):
    lit = made(E, "ps1", "PeriodicStructure", alpha1_inc="40[deg]", alpha2_inc=towards, LinearPol=kind)
    lit[0] = lit[0].replace('");', '", 3);')
    d = read(tmp_path, *cell(lit)).description
    assert d["boundaries"] == {"x": ["periodic"] * 2, "y": ["periodic"] * 2, "z": ["pml"] * 2}
    wave = d["sources"][0]
    assert (wave["axis"], wave["direction"], wave["polarization"], wave["angle"], wave["towards"]) == (
        "z", "-", field, 40, "xy"[towards != "0"])
    got = shares(d, tmp_path, monkeypatch)
    assert got["reflected"] == pytest.approx(fresnel(40, kind), abs=2e-3)
    assert got["transmitted"] == pytest.approx(1 - fresnel(40, kind), abs=4e-3)


def test_a_frequency_goes_into_a_table_in_the_unit_of_its_column(tmp_path):
    """The index of a material over the wavelength in micrometres, 10 mm at 30 GHz."""
    N = f'{C}.material("glass").propertyGroup("RefractiveIndex")'
    table = 'new String[][]{{"9000", "1.4"}, {"10000", "1.5"}, {"11000", "1.7"}}'
    index = (f'{C}.material("glass").propertyGroup().create("RefractiveIndex", "RefractiveIndex");',
             f'{N}.func().create("int1", "Interpolation");', f'{N}.func("int1").set("funcname", "nr");',
             f'{N}.func("int1").set("table", {table});',
             f'{N}.func("int1").set("argunit", new String[]{{"um"}});', f'{N}.set("n", "nr(c_const/freq)");',
             f'{E}.feature("wee1").set("DisplacementFieldModel", "RefractiveIndex");')
    d = read(tmp_path, *cell(list(index), condition("sctr1", "Scattering", "all()"))).description
    assert d["materials"]["glass"]["permittivity"] == pytest.approx(
        np.interp(299792.458 / 30, (9000, 10000, 11000), (1.4, 1.5, 1.7)) ** 2)


def test_a_wave_equation_with_its_own_permittivity(tmp_path):
    own = made(E, "wee2", "WaveEquationElectric", DisplacementFieldModel="LossTangentDF",
               epsilonPrimDF_mat="userdef", epsilonPrimDF="2+emw.freq/30[GHz]", tanDelta_mat="userdef",
               tanDelta="0.01")
    own[0] = own[0].replace('");', '", 3);')
    d = read(tmp_path, *cell(own + [f'{E}.feature("wee2").selection().named("below");'],
                             condition("sctr1", "Scattering", "all()"))).description
    assert d["materials"]["glass"] == {"permittivity": pytest.approx(3), "loss_tangent": pytest.approx(0.01)}


def outside(*field) -> list:
    return [f'{E}.prop("BackgroundField").set("SolveFor", "scatteredField");',
            f'{E}.prop("BackgroundField").set("Eb", {java(field)});']


def test_a_wave_from_outside_falls_on_a_body(tmp_path):
    model = (start(), block("blk1", (-20, -20, -20), (20, 20, 20)), block("blk2", (-4, -4, -4), (4, 4, 4)),
             [f'{G}.run();'], within("body", (-4, -4, -4), (4, 4, 4), 3),
             material("air", "all()", relpermittivity="1"),
             material("glass", 'named("body")', relpermittivity="2.25"),
             condition("sctr1", "Scattering", "all()"), study("5[GHz]"))
    d = read(tmp_path, *model[:-1], outside("0", "0", "3*exp(j*emw.k0*x)"), model[-1]).description
    assert d["sources"] == [{"type": "plane_wave", "axis": "x", "direction": "-", "polarization": "z",
                             "box": "auto"}]
    spec.build(d)
    for other in (("0", "0", "exp(-j*emw.k0*x/2)"), ("0", "0", "exp(-j*emw.k0*(x+y)/sqrt(2))"),
                  ("0", "1", "exp(-j*emw.k0*x)"), ("0", "0", "cos(emw.k0*x)")):
        with pytest.raises(migrate.NotSupported, match="from outside"):
            read(tmp_path, *model[:-1], outside(*other), model[-1])


@pytest.mark.parametrize("turn", [0, 30, -20, 120])
def test_a_line_that_runs_across_the_axes_has_turned_ports(tmp_path, turn):
    """A strip over the floor of a closed box, turned about z, with a port from either end to the floor."""
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))

    def around(tag, low, high):
        corners = np.array([(c * x - s * y, s * x + c * y, z) for x in (low[0], high[0])
                            for y in (low[1], high[1]) for z in (low[2], high[2])])
        return within(tag, corners.min(axis=0), corners.max(axis=0))

    turned = made(G, "rot1", "Rotate", rot=str(turn))
    turned.insert(1, f'{G}.feature("rot1").selection("input").set("wp1", "wp2", "wp3");')
    d = read(tmp_path, start(), block("blk1", (-15, -15, 0), (15, 15, 8)),
             plate("wp1", "xy", 1, (-10, -1), (20, 2)), plate("wp2", "yz", -10, (-1, 0), (2, 1)),
             plate("wp3", "yz", 10, (-1, 0), (2, 1)), turned,
             [f'{G}.run();'], around("strip", (-10, -1, 1), (10, 1, 1)),
             around("end1", (-10, -1, 0), (-10, 1, 1)), around("end2", (10, -1, 0), (10, 1, 1)),
             material("air", "all()", relpermittivity="1"),
             condition("pec2", "PerfectElectricConductor", 'named("strip")'),
             condition("lport1", "LumpedPort", 'named("end1")', PortExcitation="on"),
             condition("lport2", "LumpedPort", 'named("end2")'), study()).description
    for p, side in zip(d["ports"], (-1, 1)):
        assert p["voltage_axis"] == "z" and p["center"] == pytest.approx([side * 10 * c, side * 10 * s, 0.5])
        # the width runs along (-s, c); before the turn it lies along x or y
        wide = 0 if p["size"][0] > 0 else 1
        assert sorted(p["size"]) == pytest.approx([0, 1, 2])
        t = np.radians(p.get("turn", 0))
        along = np.array([(np.cos(t), np.sin(t)), (-np.sin(t), np.cos(t))][wide])
        assert abs(along @ (-s, c)) == pytest.approx(1) and abs(t) <= np.pi / 4
    spec.build(d)


def test_the_index_by_the_formula_of_sellmeier(tmp_path):
    """Fused silica at 1.55 um, where its index is 1.4440."""
    S = f'{C}.material("glass").propertyGroup("DispersionModelSellmeierStandard")'
    numbers = ("0.6961663", "0.4079426", "0.8974794", "0.004679148", "0.013512063", "97.934002538")
    parts = [x for x in cell([
        f'{C}.material("glass").propertyGroup().create("DispersionModelSellmeierStandard", '
        '"DispersionModelSellmeierStandard", "Sellmeier");', f'{S}.set("ODsma", {java(numbers)});',
        f'{C}.material("glass").propertyGroup("def").set("relpermittivity", new String[]{{}});'],
        condition("sctr1", "Scattering", "all()"))]
    parts[-2] = study("c_const/1.55[um]")
    d = read(tmp_path, *parts).description
    assert d["materials"]["glass"]["permittivity"] == pytest.approx(1.4440 ** 2, abs=1e-4)


def test_a_body_made_larger_has_faces_of_their_own_size(tmp_path):
    """The kernel turns the faces of a stretched body into splines, which are larger than the faces."""
    parts = list(line())
    parts[1] = [*block("blk1", (0, -2.5, 0), (10, 2.5, 0.5)), *made(G, "sca1", "Scale", isotropic="2"),
                f'{G}.feature("sca1").selection("input").set("blk1");']
    assert bare(read(tmp_path, *parts).description) == bare(read(tmp_path, *line()).description)


def test_an_extrusion_downwards(tmp_path):
    down = (plate("wp9", "xy", 2, (-1, -1), (2, 3)), made(G, "ext1", "Extrude", distance=["-1.5"]),
            [f'{G}.run();'], within("body", (-1, -1, 0.5), (1, 2, 2), 3))
    glass = material("glass", 'named("body")', relpermittivity="2.25")
    d = read(tmp_path, *open_model(*down), glass).description
    box, = [o for o in d["objects"] if o["material"] == "glass"]
    assert box["size"] == pytest.approx([2, 3, 1.5]) and box["center"] == pytest.approx([0, 0.5, 1.25])
