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
from openem.migrate.comsol import ComsolError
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
