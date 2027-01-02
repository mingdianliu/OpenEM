# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""COMSOL models as descriptions. The models are small ones written here, in the form in which COMSOL saves
them.

Faces and domains are found with Gmsh, so these tests are left out where it is missing."""

from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pytest

from openem import em, migrate, rf, spec
from openem.migrate import bodies, comsol
from openem.migrate.__main__ import main
from openem.migrate.comsol import ComsolError
from openem.migrate.solids import Solids
from openem.nb import backend
from openem.scene import waves
from openem.ui import studio
from test_migrate import wrap

pytest.importorskip("gmsh")

FINER = comsol.FINER


@pytest.fixture(autouse=True)
def _usual_cells(monkeypatch):
    """The cells before a small model is made finer all over, for which there is a test."""
    monkeypatch.setattr(comsol, "FINER", ())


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


def of_type(kind, parts) -> list:
    """The same lines with a physics of another type."""
    return [[x.replace('"ElectromagneticWaves"', f'"{kind}"') for x in part] for part in parts]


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


def condition(tag, kind, on, dimension=2, **settings) -> list:
    return [f'{E}.create("{tag}", "{kind}", {dimension});', f'{E}.feature("{tag}").selection().{on};',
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


def test_the_first_mesh_holds_narrow_conductors_and_the_run_narrow_resonances(tmp_path):
    """A second strip, 0.4 mm wide, gets the cells that the builder asks for, and no more is asked. The
    frequencies are 10 MHz apart, so the run may take 200 ns."""
    parts = line()
    out = read(tmp_path, *parts[:4], plate("wp4", "xy", 1, (5, 3), (10, 0.4)), *parts[4:-1],
               within("thin", (5, 3, 1), (15, 3.4, 1)),
               condition("pec3", "PerfectElectricConductor", 'named("thin")'),
               study("range(1[GHz],10[MHz],5[GHz])"))
    d, built = out.description, spec.build(out.description)
    thin = next(o["name"] for o in d["objects"] if o["size"] == [10, 0.4, 0])
    assert d["mesh"]["min_cells"][thin][1] == 4 and not built.mesh_asks
    assert d["mesh"]["max_step"][thin][2] == pytest.approx(0.1)          # its field reaches as far as it is wide
    alone = json.loads(json.dumps(d))
    del alone["mesh"]["min_cells"], alone["run"]
    before = spec.build(alone)
    assert before.mesh_asks["min_cells"][thin][1] == 4
    assert any("Set mesh.min_cells" in text for text in before.warnings)
    assert d["run"]["time"] == pytest.approx(2e-7) and before.sim.run_time < 2e-7
    said = [text for text in out.report.remarks if repr(thin) in text and "million cells" in text]
    assert len(said) == 1 and " x ".join(map(str, built.sim.grid.num_cells)) in said[0]
    assert "before the warnings on its mesh were followed" in said[0]
    assert any("200 ns" in text for text in out.report.remarks)


def test_a_model_at_one_frequency_may_ring_for_long(tmp_path):
    """A thousand periods, and nothing for the modes of a closed box, which has a time of its own."""
    parts = line()
    out = read(tmp_path, *parts[:-1], study("5[GHz]"))
    assert out.description["run"]["time"] == pytest.approx(2e-7)
    assert "1000 periods" in str(out.report)
    assert "run" not in read(tmp_path, *cavity((30, 23, 17), eigen(shift="6[GHz]"))).description


def test_a_small_model_is_made_finer_all_over(tmp_path, monkeypatch):
    """By as much as the work that its runs may take allows, and the report says so."""
    def work(d):
        sim = spec.build(d).sim
        return math.prod(sim.grid.num_cells) * sim.run_time / sim.dt

    usual = read(tmp_path, *line()).description
    monkeypatch.setattr(comsol, "FINER", FINER)
    most = migrate.MOST_WORK
    for r in (2, 1.5, 1):
        out = read(tmp_path, *line(), work=most)
        d, said = out.description, [text for text in out.report.remarks if "times finer" in text]
        assert d["mesh"]["cells_per_wavelength"] == 20 * r and work(d) <= most
        most = 0.99 * work(d)                                # too little for this, enough for the next
        for name, three in usual["mesh"]["min_cells"].items():
            assert d["mesh"]["min_cells"][name] == [math.ceil(r * n) for n in three]
        for name, three in usual["mesh"].get("max_step", {}).items():
            assert np.array(d["mesh"]["max_step"][name]) == pytest.approx(np.array(three) / r, rel=2e-3)
        if r == 1:
            assert d == usual and not said
        else:
            assert len(said) == 1 and " x ".join(map(str, spec.build(d).sim.grid.num_cells)) in said[0]


def test_the_command_for_a_first_quick_run(tmp_path, monkeypatch, capsys):
    """The report of a model that was made finer names the option that leaves its usual cells."""
    usual = read(tmp_path, *line()).description
    monkeypatch.setattr(comsol, "FINER", FINER)
    path, out = tmp_path / "model.java", tmp_path / "model.json"
    for more, cells in (([], 40), (["--quick"], 20)):
        assert main([str(path), "-o", str(out), *more]) == 0
        made, said = json.loads(out.read_text()), capsys.readouterr().out
        assert made["mesh"]["cells_per_wavelength"] == cells and ("with --quick" in said) == (not more)
    assert made["mesh"] == usual["mesh"]


@pytest.mark.parametrize("radius, long, step", [(4, 20, [1, 1, 1]), (1, 20, [0.375] * 3), (4, 60, [1, 1, 3]),
                                                (40, 20, None)])
def test_cells_across_round_metal(tmp_path, radius, long, step):
    """Eight across it, but no more than eight in one of the usual cells, which have 3 mm here, and along it where it
    ends inside the model."""
    wide = 30 if radius < 30 else 50
    d = read(tmp_path, start(), block("blk1", (-wide, -wide, -30), (wide, wide, 30)),
             made(G, "cyl1", "Cylinder", r=str(radius), h=str(long), pos=["0", "0", str(-long / 2)]),
             material("air", "all()", relpermittivity="1"), material("copper", "set(2)", relpermittivity="1",
                                                                      electricconductivity="6e7[S/m]"),
             study("range(1[GHz],1[GHz],5[GHz])")).description
    rod = next(o["name"] for o in d["objects"] if o["shape"] == "cylinder")
    assert d["mesh"].get("max_step", {}).get(rod) == (step and pytest.approx(step, rel=2e-3))


@pytest.mark.parametrize("size, step", [((6, 5, 20), None), ((1, 2, 20), [0.375, 0.375, 0.375]),
                                        ((1, 2, 5), None)])
def test_cells_across_a_post_with_flat_sides(tmp_path, size, step):
    """As across a round one of its thickness; only a body that is long and thin both ways is a post."""
    d = read(tmp_path, start(), block("blk1", (-30, -30, -30), (30, 30, 30)),
             block("blk2", (0, 0, 0), size), material("air", "all()", relpermittivity="1"),
             within("post", (0, 0, 0), size, 3),
             material("copper", 'named("post")', electricconductivity="6e7[S/m]"),
             study("range(1[GHz],1[GHz],5[GHz])")).description
    post = named(d, "copper")["name"]
    assert d["mesh"].get("max_step", {}).get(post) == (step and pytest.approx(step, rel=2e-3))


@pytest.mark.parametrize("size, step", [((6, 4), [0.75, 0.5]), ((2, 1), [0.375, 0.375]), ((12, 6), None)])
def test_cells_across_a_small_sheet(tmp_path, size, step):
    """An eighth of it or of a usual cell, which has 3 mm here: below an eighth of the 60 mm of the wave."""
    d = read(tmp_path, start(), block("blk1", (-30, -30, -30), (30, 30, 30)),
             plate("wp1", "xy", 0, (0, 0), size),
             material("air", "all()", relpermittivity="1"), within("cap", (0, 0, 0), (*size, 0)),
             condition("pec2", "PerfectElectricConductor", 'named("cap")'),
             study("range(1[GHz],1[GHz],5[GHz])")).description
    cap, = (o["name"] for o in d["objects"] if o["material"] == "pec" and 0 in o["size"])
    found = d["mesh"].get("max_step", {}).get(cap)
    assert (found and found[:2]) == (step and pytest.approx(step, rel=2e-3))


def test_the_width_of_a_strip_along_the_axes():
    fork = [(0, 0), (2.5, 0), (2.5, 10), (1.5, 10), (1.5, 2), (1, 2), (1, 10), (0, 10)]
    for turned in (fork, fork[::-1], [(v, u) for u, v in fork]):
        assert bodies.strip(turned, 1e-9) == pytest.approx(1)            # a prong, not the slot of 0.5
    assert bodies.strip([(0, 0), (10, 0), (10, 2), (5, 2), (5, 2.1), (0, 2.1)], 1e-9) == np.inf
    assert bodies.strip([(0, 0), (10, 0), (10, 1), (5, 1), (5, 1.1), (0, 1.1)], 1e-9) == pytest.approx(1)


def test_the_width_of_a_strip_with_round_sides():
    turn = np.linspace(0, 2 * np.pi, 361)[:-1]
    circle = np.column_stack([np.cos(turn), np.sin(turn)])
    arc = np.concatenate([10 * circle[:300], 9 * circle[299::-1]])
    wide = [[-20, -20], [20, -20], [20, 20], [-20, 20]]
    assert bodies.slender([arc], 1e-6) == pytest.approx(1, rel=0.02)
    assert bodies.slender([10 * circle, 9 * circle], 1e-6) == pytest.approx(1, rel=0.001)   # a closed ring
    assert bodies.slender([wide, arc], 1e-6) == pytest.approx(1, rel=0.02)                   # a slot
    for shape in ([circle], [wide, circle], [wide]):         # a disc, a hole for a pin, a plate
        assert bodies.slender(shape, 1e-6) == np.inf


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
    assert "the strength of the sources" in str(out.report)
    usual = {"V0": "1[V]", "Pin": "1[W]"}                    # a saved model writes them out
    assert "the strength of the sources" not in str(together(tmp_path, usual, usual).report)


def test_voltages_that_point_against_each_other_differ_by_half_a_period(tmp_path):
    up, down = ({"PortType": "UserDefined", "ahPort": ["0", "0", s]} for s in ("1", "-1"))
    out = together(tmp_path, up, {**down, "Thetap": "30[deg]"})
    assert [feed["phase"] for feed in out.description["drive"]["together"]] == [0, -150]
    with pytest.raises(migrate.NotSupported, match="which way the voltages"):
        together(tmp_path, up, {})                               # one direction is given, the other is not
    assert together(tmp_path, up, {}, partial=True).description["drive"] == ["port 1", "port 2"]


def test_a_port_around_a_rod_that_was_cut_out_of_the_model(tmp_path):
    """The model has no space inside the rod, and its port is the strip of the rod's surface between the two
    arms. The rod that takes the place of the hole is opened there."""
    d = read(tmp_path, start(), made(G, "blk1", "Block", size=[20, 20, 30], base="center"),
             made(G, "cyl1", "Cylinder", r="1", h="16", pos=[0, 0, -8]),
             [f'{G}.feature("cyl1").setIndex("layername", "Layer 1", 0);',
              f'{G}.feature("cyl1").setIndex("layer", "7.5", 0);',
              *(f'{G}.feature("cyl1").set("layer{at}", {v});' for at, v in (
                  ("side", "false"), ("bottom", "true"), ("top", "true")))],
             [f'{G}.create("dif1", "Difference");',
              f'{G}.feature("dif1").selection("input").set("blk1");',
              f'{G}.feature("dif1").selection("input2").set("cyl1");'],
             within("gap", (-1, -1, -0.5), (1, 1, 0.5)),
             material("foam", "all()", relpermittivity="1.5"),
             condition("sctr1", "Scattering", "set(new int[]{1, 2, 3, 4, 5, 10})"),
             condition("lport1", "LumpedPort", 'named("gap")', PortType="UserDefined", ahPort=["0", "0", "1"]),
             study()).description
    rod, gap = named(d, "pec"), named(d, "gap of port 1")
    assert (rod["shape"], rod["length"], rod["material"]) == ("cylinder", 16, "pec")
    assert gap["size"] == [2, 2, 1] and d["materials"][gap["material"]]["permittivity"] == 1.5
    assert d["objects"].index(gap) > d["objects"].index(rod)
    built = spec.build(d)
    port, = built.ports
    assert port.size == pytest.approx([2 ** 0.5 * 1e3, 2 ** 0.5 * 1e3, 1e3])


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


def test_models_on_a_line_or_with_a_field_that_turns_along_z_are_refused(tmp_path):
    with pytest.raises(NotImplementedError, match="1D"):
        read(tmp_path, start(dimension=1), study())
    with pytest.raises(NotImplementedError, match="turns along z"):
        read(tmp_path, drawing(rectangle("r1", (0, 0), (40, 20))),
             [f'{E}.prop("outofplanewavenumber").set("kz", "100[rad/m]");'],
             material("air", "all()", relpermittivity="1"), study())


def test_a_study_without_frequencies(tmp_path):
    """For radio frequencies it is at the one that COMSOL begins with, for light it asks for them."""
    parts = line()[:-1]
    bare = ['model.study().create("std1");', 'model.study("std1").create("freq", "Frequency");']
    out = read(tmp_path, *parts, bare)
    assert out.description["frequency"] == {"min": 1, "max": 1, "points": 1, "unit": "GHz"}
    assert "gives no frequency" in str(out.report)
    with pytest.raises(ComsolError, match="band"):
        read(tmp_path, *of_type("ElectromagneticWavesFrequencyDomain", parts), bare)
    assert read(tmp_path, *parts, bare, band=(1e9, 2e9)).description["frequency"]["max"] == 2


def test_a_parameter_that_sets_the_frequencies_alone(tmp_path):
    """A study goes through it, so that the frequencies are those of all its values. Where it sets something
    else too, such as a size, the description has the one value of the parameter list."""
    def swept(*more):
        return ['model.param().set("x", "1");', 'model.param().set("f", "x*2[GHz]");',
                *(f'model.param().set("{k}", "{v}");' for k, v in more)]
    sweep = ['model.study("std1").create("param", "Parametric");', *(
        f'model.study("std1").feature("param").setIndex("{k}", "{v}", 0);'
        for k, v in (("pname", "x"), ("plistarr", "10^{range(0,0.25,1)}"), ("punit", "")))]
    out = read(tmp_path, swept(), *line()[:-1], [*study("f"), *sweep])
    assert out.description["frequency"] == {"min": 2, "max": 20, "points": 5, "unit": "GHz"}
    assert "x sets nothing but the frequencies" in str(out.report)
    drifts = [x.replace('"3.5"', '"3.5+0.1*freq/1[GHz]"') for part in line()[:-1] for x in part]
    assert read(tmp_path, swept(), drifts, [*study("f"), *sweep]).description["frequency"]["points"] == 1
    taller = [[x.replace('"30", "10", "6"', '"30", "10", "top"') for x in part] for part in line()[1:-1]]
    other = read(tmp_path, swept(("top", "6*x")), start(), *taller, [*study("f"), *sweep])
    assert other.description["frequency"]["points"] == 1 and "no sweep over x" in str(other.report)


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


# -- single steps of the geometry -----------------------------------------------------------------

def built(*parts, **options):
    """The finished geometry of a model."""
    from openem.migrate.comsol_geometry import build
    from openem.migrate.expressions import Names
    from openem.migrate.java import calls
    from openem.migrate.tree import grow
    model, _, _ = grow(calls(wrap(*(x for part in parts for x in part))))
    return build(model.all("component")["comp1"].all("geom")["geom1"], model, Names(), **options)


def test_the_outline_of_a_rectangle_on_a_work_plane():
    """Four edges and no face, in the place of the plane."""
    shape = built(start(), plate("wp1", "zx", 3, (1, 2), (4, 5)),
                  [f'{G}.feature("wp1").geom().feature("r1").set("type", "curve");']).shape
    assert (len(shape.domains), len(shape.faces), len(shape.edges)) == (0, 0, 4)
    assert shape.corners.min(axis=0).tolist() == pytest.approx([2, 3, 1])
    assert shape.corners.max(axis=0).tolist() == pytest.approx([7, 3, 5])


def test_a_curve_with_a_formula_goes_through_its_points():
    """A turn and a half of a spiral r = 1 + s: its length, and the area inside a closed turn of a circle."""
    def curve(x, y, high):
        plane = f'{G}.feature("wp1").geom()'
        return [*made(G, "wp1", "WorkPlane"), *made(plane, "pc1", "ParametricCurve"),
                f'{plane}.feature("pc1").set("parmax", "{high}");',
                f'{plane}.feature("pc1").set("coord", new String[]{{"{x}", "{y}"}});']

    shape = built(start(), curve("(1+s)*cos(s)", "(1+s)*sin(s)", "3*pi")).shape
    u, v = 1, 1 + 3 * math.pi
    length = [(r * math.sqrt(1 + r * r) + math.asinh(r)) / 2 for r in (u, v)]
    assert sum(row["measure"] for row in shape.edges) == pytest.approx(length[1] - length[0], rel=1e-6)
    shape = built(start(), curve("2*cos(s)", "2*sin(s)", "2*pi"),
                  made(f'{G}.feature("wp1").geom()', "csol1", "ConvertToSolid"),
                  [f'{G}.feature("wp1").geom().feature("csol1").selection("input").set("pc1");']).shape
    assert [row["measure"] for row in shape.faces] == pytest.approx([4 * math.pi], rel=1e-6)


def test_a_body_with_a_sheet_in_it_is_cut():
    """A block with a sheet through its middle, without the corner that another block covers."""
    shape = built(
        start(), block("blk1", (0, 0, 0), (4, 4, 4)), plate("wp1", "xy", 2, (1, 1), (2, 2)),
        made(G, "uni1", "Union"), [f'{G}.feature("uni1").selection("input").set("blk1", "wp1");'],
        block("blk2", (2, 2, 1), (5, 5, 5)), made(G, "dif1", "Difference"),
        [f'{G}.feature("dif1").selection("input").set("uni1");',
         f'{G}.feature("dif1").selection("input2").set("blk2");']).shape
    assert [row["measure"] for row in shape.domains] == pytest.approx([64 - 12])
    sheet = [row["measure"] for row in shape.faces
             if min(row["low"][2], row["high"][2]) == pytest.approx(2) == max(row["low"][2], row["high"][2])]
    assert sheet == pytest.approx([3])


def test_ignored_corners_leave_the_numbers_of_the_faces(tmp_path):
    """The edges and corners get other numbers then, which are not guessed."""
    less = [f'{G}.create("igv1", "IgnoreVertices");',
            f'{G}.feature("igv1").selection("input").set("fin(1)", 3);']
    parts = list(line(condition("pec3", "PerfectElectricConductor", "set(new int[]{5})")))
    parts.insert(len(parts) - 1, less)
    with_numbers = built(*parts)
    assert list(with_numbers.numbers[2]) == list(built(*(p for p in parts if p is not less)).numbers[2])
    assert set(with_numbers.numbers[0]) == set(with_numbers.numbers[1]) == {None}
    from openem.migrate.comsol_selections import SelectionError, Selections
    from openem.migrate.expressions import Names
    from openem.migrate.tree import Node
    chosen = Selections(with_numbers, Node("component"), Names())
    assert len(chosen.numbers([1, 2], 2)) == 2
    with pytest.raises(SelectionError, match="which part of dimension 1 has the number 2 is not known"):
        chosen.numbers([2], 1)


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


@pytest.mark.parametrize("port", [dict(PortType="UserDefined", ahPort=["0", "0", "1"], hPort="1", wPort="6"),
                                  dict(PortType="Via")])
@pytest.mark.parametrize("drawn", ["Cylinder", "Block"])
def test_a_strip_around_a_gap_in_a_rod(tmp_path, drawn, port):
    """The rod is a hole in the air, all in one, and the port goes around its middle: what is fed there are two
    rods with the gap between them. The voltage of a via goes from one of its ends to the other."""
    parts = [(-10, 9.5), (-0.5, 1), (0.5, 9.5)]              # where each begins along z, and how long it is
    rods = [x for n, (z, h) in enumerate(parts) for x in (
        made(G, f"rod{n}", "Cylinder", r="1", h=str(h), pos=["0", "0", str(z)]) if drawn == "Cylinder" else
        block(f"rod{n}", (-1, -1, z), (1, 1, z + h)))]
    hole = made(G, "dif1", "Difference") + [
        f'{G}.feature("dif1").selection("input").set("blk1");',
        f'{G}.feature("dif1").selection("input2").set("rod0", "rod1", "rod2");']
    d = read(tmp_path, start(), block("blk1", (-15, -15, -20), (15, 15, 20)), rods, hole,
             material("air", "all()", relpermittivity="1"), within("gap", (-1, -1, -0.5), (1, 1, 0.5)),
             condition("lport1", "LumpedPort", 'named("gap")', **port), study()).description
    rod, gap = (named(d, n) for n in ("pec", "gap"))
    assert [o["name"] for o in d["objects"]].index("gap") > [o["name"] for o in d["objects"]].index(rod["name"])
    port, = d["ports"]
    assert port["voltage_axis"] == "z" and port["size"][2] == 1 and port["center"] == [0, 0, 0]
    if drawn == "Cylinder":
        assert (rod["length"], gap["length"], gap["radius"], gap["material"]) == (20, 1, 1, "air")
    else:
        assert (rod["size"], gap["size"], gap["material"]) == ([2, 2, 20], [2, 2, 1], "air")
    assert gap["center"] == [0, 0, 0]
    bodies = spec.build(d).sim.structures                    # the port is in no metal
    for point in itertools.product(*([1e3 * (c + v * size) for v in (-0.49, 0, 0.49)]
                                     for c, size in zip(port["center"], port["size"]))):
        assert [s for s in bodies if s.geometry.inside(*point)][-1].medium != em.PEC


def test_a_via_that_is_no_rod_along_an_axis(tmp_path):
    """Two sides of a block that meet: their outline lies across no axis."""
    with pytest.raises(migrate.NotSupported, match="the direction of its voltage is not along x, y or z"):
        read(tmp_path, start(), block("blk1", (-15, -15, -15), (15, 15, 15)),
             block("blk2", (-1, -1, -1), (1, 1, 1)), material("air", "all()", relpermittivity="1"),
             within("corner", (-1, -1, -1), (1, -1, 1)), within("side", (-1, -1, -1), (-1, 1, 1)),
             [f'{C}.selection().create("both", "Union");', f'{C}.selection("both").set("entitydim", "2");',
              f'{C}.selection("both").set("input", new String[]{{"corner", "side"}});'],
             condition("lport1", "LumpedPort", 'named("both")', PortType="Via"), study())


def test_an_open_end_of_a_via_is_closed_under_its_source(tmp_path):
    """Two plates with a via between them. The upper plate is a ring around the via, and the source inside the
    via would end at nothing there."""
    out = read(tmp_path, start(), block("blk1", (-15, -15, -15), (15, 15, 15)),
               made(G, "cyl1", "Cylinder", r="2", h="10", pos=["0", "0", "-5"]),
               plate("wp1", "xy", -5, (-6, -6), (12, 12)), plate("wp2", "xy", 5, (-6, -6), (12, 12)),
               material("air", "all()", relpermittivity="1"),
               within("lower", (-6, -6, -5), (6, 6, -5)), within("upper", (-6, -6, 5), (6, 6, 5)),
               within("disc", (-2, -2, 5), (2, 2, 5)), within("rod", (-2, -2, -5), (2, 2, 5)),
               within("foot", (-2, -2, -5), (2, 2, -5)),
               [f'{C}.selection().create("{new}", "Difference");' for new in ("ring", "side")],
               [line for new, add, less in (("ring", "upper", "disc"), ("side", "rod", 'disc", "foot'))
                for line in (f'{C}.selection("{new}").set("entitydim", "2");',
                             f'{C}.selection("{new}").set("add", new String[]{{"{add}"}});',
                             f'{C}.selection("{new}").set("subtract", new String[]{{"{less}"}});')],
               condition("pec2", "PerfectElectricConductor", 'named("lower")'),
               condition("pec3", "PerfectElectricConductor", 'named("ring")'),
               condition("lport1", "LumpedPort", 'named("side")', PortType="Via"), study())
    assert "closed here" in str(out.report)
    built = spec.build(out.description)
    assert out.description["ports"][0]["voltage_axis"] == "z"
    assert not any("does not touch a conductor" in w for w in built.warnings)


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


@pytest.mark.parametrize("low, end", [(-6, -4.84), (-4.9, -4.9)])
def test_a_coaxial_port_closes_its_cable(tmp_path, low, end):
    """A rod over a ground plane, fed by a cable from below; the air goes on around the cable. The wall behind
    the port ends at the height of a foot that stands close by, without a thin cell between the two."""
    shapes = (block("foot", (12, 12, low), (15, 15, -3))
              + made(G, "cyl1", "Cylinder", r="0.5", h="16", pos=["0", "0", "-4"])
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
        within("stand", (12, 12, low), (15, 15, -3), 3),
        material("resin", 'named("stand")', relpermittivity="4"),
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
    grid = spec.build(d).sim.grid.boundaries
    parts = {name: named(d, name) for name in ("end", "gap", "pin")}
    assert parts["end"]["center"][2] - parts["end"]["length"] / 2 == pytest.approx(end)
    assert np.diff(grid.z).min() > 50                        # um, and the gap is 420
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


@pytest.mark.parametrize("names", [("one", "two"), ("two", "one")])
def test_a_corner_that_is_an_absorbing_layer_goes_on_as_what_it_touches_most(tmp_path, names):
    """It touches two bodies in one face each, and the face to the first one is the larger."""
    wide, short = names
    parts = (start(), block("blk1", (0, 0, 0), (30, 20, 17)), block("blk2", (30, 0, 0), (40, 5, 17)),
             block("blk3", (30, 5, 0), (40, 20, 17)), within("first", (0, 0, 0), (30, 20, 17), 3),
             within("second", (30, 0, 0), (40, 5, 17), 3), within("corner", (30, 5, 0), (40, 20, 17), 3),
             material("air", "all()", relpermittivity="1"),
             material(wide, 'named("first")', relpermittivity="2"),
             material(short, 'named("second")', relpermittivity="3"),
             [f'{C}.coordSystem().create("pml1", "PML");',
              f'{C}.coordSystem("pml1").selection().named("corner");'],
             eigen(shift="6[GHz]"))
    d = read(tmp_path, *parts).description
    assert d["background"] == wide and [o["material"] for o in d["objects"]] == [short]
    assert named(d, short)["size"][:2] == [10, 5]


# -- resonances ------------------------------------------------------------------------------------

def eigen(tag="std1", **settings) -> list:
    return ['model.study().create("%s");' % tag, f'model.study("{tag}").create("eig", "Eigenfrequency");',
            *(f'model.study("{tag}").feature("eig").set("{k}", {java(v)});' for k, v in settings.items())]


def cavity(size, *more, at=None) -> tuple:
    """A box of air with walls of copper, drawn as two domains that meet at x = ``at``."""
    parts = block("blk1", (0, 0, 0), size) if at is None else (
        block("blk1", (0, 0, 0), (at, *size[1:])) + block("blk2", (at, 0, 0), size))
    return (start(), parts, material("air", "all()", relpermittivity="1"),
            [f'{C}.material().create("copper", "Common");',
             f'{C}.material("copper").selection().geom("geom1", 2);',
             f'{C}.material("copper").selection().all();',
             f'{C}.material("copper").propertyGroup("def").set("electricconductivity", "5.8e7[S/m]");'],
            condition("imp1", "Impedance", "all()"), *more)


@pytest.mark.parametrize("at", [None, 12.0])
def test_the_eigenfrequency_and_the_quality_factor_of_a_cavity(tmp_path, monkeypatch, at):
    """Against the closed form of the TM110 mode of a box with walls of copper. Drawn as two domains it is the
    same box: the copper is selected on the face between them too, where the field is solved on both sides."""
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path / "work")
    a, b, h = 30.0, 23.0, 17.0
    out = read(tmp_path, *cavity((a, b, h), eigen(shift="8[GHz]", neigsactive=True, neigs=1), at=at),
               band=(7.5e9, 9e9))
    d = out.description
    assert ("so the face stays open; face 6 middle (12, 11.5, 8.5) size (0, 23, 17)" in str(out.report)
            ) == (at is not None)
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


@pytest.mark.parametrize("hollow", [False, True])
def test_a_round_cavity_rings_as_by_its_formula(tmp_path, monkeypatch, hollow):
    """The TM010 mode of a round box, which is a hole in the block of metal around it. Drawn as a tube with a
    rod in it, the hole is two bodies. With these cells it rings .05 percent too low, and with a wall in steps
    .4 percent too high."""
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path / "work")
    parts = [made(G, f"cyl{i}", "Cylinder", r=str(r), h="9") for i, r in enumerate((14, 6)[:1 + hollow], 1)]
    d = read(tmp_path, start(), *parts, material("air", "all()", relpermittivity="1"),
             eigen(shift="8[GHz]", neigsactive=True, neigs=1), band=(7.4e9, 9e9)).description
    assert d["mesh"]["conformal"] and "pec" in [o["material"] for o in d["objects"]]
    d["mesh"]["cells_per_wavelength"] = 40
    studio.run(d, tmp_path)
    found, = studio.results(tmp_path)["rings"]
    assert found["frequency_hz"] == pytest.approx(2.404826 * 299.792458e9 / (2 * np.pi * 14), rel=1.5e-3)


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


def test_a_study_of_a_plane_component_beside_a_solid_one(tmp_path):
    solid = [x.replace('"comp1"', '"comp2"').replace('"geom1"', '"geom2"').replace('"emw"', '"emw2"')
             for part in line()[:-1] for x in part]
    *plane, run = open_box(enters("sctr0", "EField", E0i=("0", "0", "1")))
    off = ['model.study("std1").feature("freq").setSolveFor("/physics/emw2", false);']
    want = read(tmp_path, *plane, run).description
    assert bare(read(tmp_path, *plane, solid, run, off).description) == bare(want)


def test_what_a_study_switches_off(tmp_path):
    """Single features, where every step of the study that solves for the wave leaves them out, and a step
    that solves for something else."""
    def step(name, **settings):
        return [f'model.study("std1").feature("{name}").set("{k}", {java(v)});' for k, v in settings.items()]

    off = dict(disabledphysics=["emw/lport2", "emw/away1"])
    other = ['model.study("std1").create("time", "Transient");']
    idle = ['model.study("std1").feature("time").setSolveFor("/physics/emw", false);']
    second = ['model.study("std1").create("freq2", "Frequency");', *step("freq2", plist="2[GHz]")]

    def model(*more) -> tuple:
        return read(tmp_path, *line(), *more)

    both, one = model(), model(step("freq", useadvanceddisable="on", **off))
    assert len(both.description["ports"]) == 2 and len(one.description["ports"]) == 1
    assert str(one.report).count("the study switches it off") == 1
    assert model(step("freq", **off)).description == both.description           # listed, but not in use
    assert len(model(second, step("freq", useadvanceddisable="on", **off)).description["ports"]) == 2
    assert "it does not solve for the electromagnetic wave" in str(model(other, idle).report)
    with pytest.raises(migrate.NotSupported, match="a study of the type Transient"):
        model(other)


def test_a_permittivity_for_each_axis(tmp_path):
    """On the diagonal of a tensor; what stands beside it, or along axes that are turned, is refused."""
    def made(values, *more) -> dict:
        given = [f'{C}.material("mat1").propertyGroup("def").set("relpermittivity", {java(values)});']
        return read(tmp_path, *cavity((30, 23, 17), eigen(shift="6[GHz]"))[:2],
                    block("blk2", (0, 0, 0), (10, 23, 17)), material("air", "all()", relpermittivity="1"),
                    within("part", (0, 0, 0), (10, 23, 17), 3),
                    material("mat1", 'named("part")', relpermittivity="2"), given, *more,
                    eigen(shift="6[GHz]")).description

    assert made(["2.1", "0", "0", "0", "2.5", "0", "0", "0", "3"])["materials"]["mat1"] == {
        "permittivity": [2.1, 2.5, 3.0]}
    assert made(["2.1", "2.5", "3"])["materials"]["mat1"]["permittivity"] == [2.1, 2.5, 3.0]
    assert made(["2.1", "2.1", "2.1"])["materials"]["mat1"]["permittivity"] == 2.1
    with pytest.raises(migrate.NotSupported, match="depends on the direction"):
        made(["2.1", "0.2", "0", "0.2", "2.5", "0", "0", "0", "3"])
    with pytest.raises(migrate.NotSupported, match="those of the coordinate system sys2"):
        made(["2.1", "2.5", "3"], [f'{E}.feature("wee1").set("coordinateSystem", "sys2");'])


def test_a_copy_of_the_first_wave_equation_takes_its_place(tmp_path):
    own = [f'{E}.feature("wee1").set("epsilonr_mat", "userdef");',
           f'{E}.feature("wee1").set("epsilonr", "2");']
    copy = [f'{E}.feature().duplicate("wee2", "wee1");', f'{E}.feature("wee2").set("epsilonr", "3");']

    def made(*more) -> dict:
        d = read(tmp_path, *cavity((30, 23, 17), eigen(shift="6[GHz]"))[:-1], own, *more,
                 eigen(shift="6[GHz]")).description
        return d["materials"][d["background"]]["permittivity"]

    assert made() == 2 and made(copy) == 3
    assert made(copy, [f'{E}.feature("wee2").active(false);']) == 2


@pytest.mark.parametrize("tie", [
    'study("std{0}").createAutoSequences("all")', 'sol("sol{0}").study("std{0}")'])
def test_the_study_that_is_solved_and_not_the_last_one(tmp_path, tie):
    """Both are made before the first one is solved."""
    solved = [[f"model.{tie.format(n)};", f'model.sol("sol{n}").runAll();'] for n in (1, 2)]
    studies = eigen("std1", shift="6[GHz]") + eigen("std2", shift="9[GHz]")
    parts = (*cavity((30, 23, 17))[:-1], studies, *solved)
    for n, middle in ((1, 6), (2, 9)):
        band = read(tmp_path, *parts, study=n).description["frequency"]
        assert band["min"] < middle < band["max"] and not band["min"] < 15 - middle < band["max"]
    other = ['model.study().create("std3");',
             'model.study("std3").create("uq", "UncertaintyQuantification");',
             f"model.{tie.format(3)};", 'model.sol("sol3").runAll();']
    assert read(tmp_path, *parts, other, study=2).description
    with pytest.raises(migrate.NotSupported, match="std3, uq: a study of the type UncertaintyQuantification"):
        read(tmp_path, *parts, other, study=3)


@pytest.mark.parametrize("whole", [1, 0])
def test_a_feature_goes_behind_the_one_that_was_built_last(tmp_path, whole):
    """The mirror is made while the sequence stands at the If, so that it lies between that and its end."""
    half = ['model.param().set("whole", "%d");' % whole, *block("blk1", (0, 0, 0), (30, 23, 17)),
            f'{G}.run("blk1");', f'{G}.runPre("fin");', f'{G}.create("if1", "If");',
            f'{G}.feature().createAfter("endif1", "EndIf", "if1");',
            f'{G}.feature("if1").set("condition", "whole");',
            *made(G, "mir1", "Mirror", keep=True, axis=[1, 0, 0]),
            f'{G}.feature("mir1").selection("input").set("blk1");', f'{G}.run("fin");',
            *block("blk2", (0, 23, 0), (30, 30, 17))]
    first, _, *rest = cavity((30, 23, 17), eigen(shift="8[GHz]"))
    size = read(tmp_path, first, half, *rest).description["domain"]["size"]      # with the walls around it
    assert size[0] - size[1] == pytest.approx(30 if whole else 0, abs=0.01)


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


@pytest.mark.parametrize("kind, towards, field", [
    ("TE", "0", "y"), ("TM", "0", "x"), ("TM", "90[deg]", "y"), ("TE", "30[deg]", "s"),
    ("TM", "200[deg]", "p"), ("TM", "pi/2", "y")])
def test_a_periodic_structure_is_a_cell_lit_by_a_plane_wave(tmp_path, monkeypatch, kind, towards, field):
    lit = made(E, "ps1", "PeriodicStructure", alpha1_inc="2*pi/9", alpha2_inc=towards, LinearPol=kind)
    lit[0] = lit[0].replace('");', '", 3);')
    d = read(tmp_path, *cell(lit)).description
    assert d["boundaries"] == {"x": ["periodic"] * 2, "y": ["periodic"] * 2, "z": ["pml"] * 2}
    wave = d["sources"][0]
    assert (wave["axis"], wave["direction"], wave["polarization"], wave["angle"], wave["towards"]) == (
        "z", "-", field, 40, {"0": "x", "90[deg]": "y", "30[deg]": 30, "200[deg]": 200, "pi/2": "y"}[towards])
    got = shares(d, tmp_path, monkeypatch)
    assert got["reflected"] == pytest.approx(fresnel(40, kind), abs=2e-3)
    assert got["transmitted"] == pytest.approx(1 - fresnel(40, kind), abs=4e-3)


def hexagon(*more, side=4.0, air=6, glass=6) -> tuple:
    """The same with a cell that is a hexagon, two of its sides along x."""
    h = side * 3**.5 / 2
    corners = [(side, 0), (side / 2, h), (-side / 2, h), (-side, 0), (-side / 2, -h), (side / 2, -h)]
    parts = []
    for n, (low, high) in enumerate(((-glass, 0), (0, air)), 1):
        plane = f'{G}.feature("wp{n}").geom()'
        parts += [*made(G, f"wp{n}", "WorkPlane", quickplane="xy", quickz=str(low)),
                  f'{plane}.create("pol1", "Polygon");', f'{plane}.feature("pol1").set("source", "vectors");',
                  *(f'{plane}.feature("pol1").set("{a}", "{" ".join(str(p[i]) for p in corners)}");'
                    for i, a in enumerate("xy")),
                  *made(G, f"ext{n}", "Extrude", distance=[str(high - low)]),
                  f'{G}.feature("ext{n}").selection("input").set("wp{n}");']
    return (start(), parts, *more[:-1], [f'{G}.run();'],
            within("below", (-side, -h, -glass), (side, h, 0), 3),
            material("air", "all()", relpermittivity="1"),
            material("glass", 'named("below")', relpermittivity="2.25"), more[-1], study("30[GHz]"),
            ['model.sol("sol1").runAll();'])


@pytest.mark.parametrize("kind, towards, field", [("TE", "0", "y"), ("TM", "12[deg]", "p")])
def test_a_periodic_structure_of_hexagons(tmp_path, monkeypatch, kind, towards, field):
    """The cell becomes the rectangle of two hexagons, and glass returns what the formulas of Fresnel say."""
    lit = made(E, "ps1", "PeriodicStructure", alpha1_inc="40[deg]", alpha2_inc=towards, LinearPol=kind)
    lit[0] = lit[0].replace('");', '", 3);')
    d, report = (out := read(tmp_path, *hexagon(lit))).description, str(out.report)
    assert d["boundaries"] == {"x": ["periodic"] * 2, "y": ["periodic"] * 2, "z": ["pml"] * 2}
    assert d["domain"]["size"][:2] == pytest.approx([12, 4 * 3**.5])
    assert [o["shape"] for o in d["objects"]] == ["box"]
    assert d["sources"][0]["polarization"] == field
    assert "2 of its cells" in report and "counted from the side" in report
    got = shares(d, tmp_path, monkeypatch)
    assert got["reflected"] == pytest.approx(fresnel(40, kind), abs=2e-3)
    assert got["transmitted"] == pytest.approx(1 - fresnel(40, kind), abs=4e-3)


@pytest.mark.parametrize("no", [False, "0"])                 # as in a Java file, and as in a saved model
def test_a_body_in_a_cell_of_hexagons_stands_in_both(tmp_path, no):
    """A half ball of metal that the air leaves out at its floor, stands in every one."""
    ball = [*made(G, "sph1", "Sphere", r="2"), f'{G}.create("dif1", "Difference");',
            f'{G}.feature("dif1").selection("input").set("ext2");',
            f'{G}.feature("dif1").selection("input2").set("sph1");']
    lit = made(E, "ps1", "PeriodicStructure", addListenerPort=no)
    lit[0] = lit[0].replace('");', '", 3);')
    parts = [[x for x in part if "ext1" not in x and '"wp1"' not in x] for part in hexagon(ball, lit)]
    d = read(tmp_path, *parts).description
    assert d["boundaries"]["z"] == ["pec", "pml"]
    at = sorted((np.sum(spec.bounds(o), axis=0) / 2)[:2].round(1).tolist() for o in d["objects"])
    assert {o["material"] for o in d["objects"]} == {"pec"}
    assert at == [[-6, -3.5], [-6, 3.5], [0, 0], [6, -3.5], [6, 3.5]]


@pytest.mark.parametrize("lit, hand", [
    (made(E, "ps1", "PeriodicStructure", alpha1_inc="40[deg]", Polarization="CircularPol"), "right"),
    (made(E, "ps1", "PeriodicStructure", alpha1_inc="40[deg]", Polarization="CircularPol",
          CircularPol="lhcp"), "left"),
    ({"Polarization": "CircularPol"}, "right"),
    ({"Polarization": "CircularPol", "CircularPol": "lhcp"}, "right"),
    ({"Polarization": "CircularPol", "CircularPol": "rhcp"}, "left"),
    ({"Eampl": ("i*cos(40[deg])", "-1", "-i*sin(40[deg])")}, "right"),
    ({"Eampl": ("-i*cos(40[deg])", "-1", "i*sin(40[deg])")}, "left")])
def test_a_wave_that_turns_falls_on_a_cell(tmp_path, lit, hand):
    """A periodic structure gives the wave that falls in; a port gives the one that it sends back, whose hand
    is the other one."""
    if isinstance(lit, dict):
        faces = (((0, 0, 6), (4, 4, 6)), ((0, 0, -6), (4, 4, -6)), ((0, 0, -6), (0, 4, 6)),
                 ((4, 0, -6), (4, 4, 6)), ((0, 0, -6), (4, 0, 6)), ((0, 4, -6), (4, 4, 6)))
        lit = [*(line for n, (a, b) in enumerate(faces) for line in within(f"face{n}", a, b, 2)),
               *condition("port1", "Port", 'named("face0")', PortType="Periodic", alpha1_inc="40[deg]",
                          **lit),
               *condition("port2", "Port", 'named("face1")', PortType="Periodic"),
               *(line for n in range(2, 6) for line in condition(
                   f"pc{n}", "PeriodicCondition", f'named("face{n}")', PeriodicType="Floquet",
                   Floquet_source="FromPeriodicPort"))]
    else:
        lit[0] = lit[0].replace('");', '", 3);')
    d = read(tmp_path, *cell(lit)).description
    wave = d["sources"][0]
    assert (wave["direction"], wave["polarization"], wave["angle"], wave["towards"]) == ("-", hand, 40, "x")


def test_ports_of_a_round_guide_with_a_direction_of_their_field(tmp_path):
    """Two ports on one face, each with two points that say where its field points."""
    ends = [((8, 0, z), (12, 20, z)) for z in (0, 20)], [((0, 8, z), (20, 12, z)) for z in (0, 20)]
    ports = []
    for n, (z, side) in enumerate(((0, "in"), (0, "in"), (20, "out"), (20, "out")), 1):
        ports += within(f"pair{n}", *ends[n % 2][z > 0], 0)
        ports += condition(f"port{n}", "Port", f'named("{side}")', PortType="Circular",
                           PortExcitation="on" if n == 1 else "off")
        ports += [f'{E}.feature("port{n}").create("cportv1", "CircularPortReferenceAxis", 0);',
                  f'{E}.feature("port{n}").feature("cportv1").selection().named("pair{n}");']
    model = (start(), made(G, "cyl1", "Cylinder", r=10, h=20, pos=(10, 10, 0)), [f'{G}.run();'],
             within("in", (0, 0, 0), (20, 20, 0)), within("out", (0, 0, 20), (20, 20, 20)),
             material("air", "all()", relpermittivity="1"), ports, study("10[GHz]"))
    d = read(tmp_path, *model).description
    assert [p["polarization"] for p in d["ports"]] == [0, 90, 0, 90]
    assert [p["direction"] for p in d["ports"]] == ["+", "+", "-", "-"] and d["drive"] == ["port 1"]
    spec.build(d)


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


def test_a_metal_at_optical_frequencies(tmp_path):
    parts = (start("nm"), block("blk1", (0, 0, 0), (200, 200, 400)),
             block("blk2", (0, 0, 180), (200, 200, 210)), [f"{G}.run();"],
             material("air", "all()", relpermittivity="1"))
    film = 'named("film")'
    out = read(tmp_path, *parts, within("film", (0, 0, 180), (200, 200, 210), 3),
               material("silver", film, relpermittivity="-16-0.5*i"), study("500[THz]"))
    assert out.description["materials"]["silver"] == {"permittivity": -16.0, "permittivity_imag": 0.5}
    assert "those of free charges" not in str(out.report)           # one frequency: nothing to add
    parts += (within("film", (0, 0, 180), (200, 200, 210), 3),)
    out = read(tmp_path, *parts, material("silver", film, relpermittivity="-16"), study("500[THz]"))
    assert out.description["materials"]["silver"] == {"permittivity": -16.0, "permittivity_imag": 0.0}
    with pytest.raises(migrate.NotSupported, match=r"a relative permittivity of -16\+0.5j; .* a loss or without"):
        read(tmp_path, *parts, material("silver", film, relpermittivity="-16+0.5*i"), study("500[THz]"))


def over_a_band(*more, band="range(20[GHz],5[GHz],40[GHz])") -> tuple:
    return tuple(part if part != study("30[GHz]") else study(band) for part in cell(*more))


def equation(**settings) -> list:
    """The wave equation of the glass."""
    own = made(E, "wee2", "WaveEquationElectric", **settings)
    return [own[0].replace('");', '", 3);'), *own[1:], f'{E}.feature("wee2").selection().named("below");']


OPEN = condition("sctr1", "Scattering", "all()")


def test_a_permittivity_that_changes_over_the_band_is_a_table(tmp_path):
    """One that hardly does keeps its value at the middle, and a loss tangent that stays is one."""
    def glass(eps, tan="0.01") -> tuple:
        out = read(tmp_path, *over_a_band(equation(
            DisplacementFieldModel="LossTangentDF", epsilonPrimDF_mat="userdef", epsilonPrimDF=eps,
            tanDelta_mat="userdef", tanDelta=tan), OPEN))
        spec.build({**out.description, "resonances": {}})
        return out.description["materials"]["glass"], str(out.report)

    found, told = glass("2+freq/30[GHz]")
    f, real, imag = np.array(found["permittivity_table"]).T
    assert len(f) == 21 and f[0] == 20 and f[-1] == 40
    assert np.allclose(real, 2 + f / 30) and np.allclose(imag, 0.01 * (2 + f / 30))
    assert "a table of its permittivity at 21 frequencies of the band, from 2.6667+0.0267i at 20 GHz" in told
    found, told = glass("2+0.001*freq/30[GHz]")
    assert found == {"permittivity": pytest.approx(2.001), "loss_tangent": pytest.approx(0.01)}
    assert "its values at the middle of the band" in told
    found, _ = glass("2", "0.01*freq/30[GHz]")
    f, real, imag = np.array(found["permittivity_table"]).T
    assert np.allclose(real, 2) and np.allclose(imag, 0.02 * f / 30)
    assert glass("2")[0] == {"permittivity": 2.0, "loss_tangent": 0.01}


def test_charges_that_are_free_or_bound(tmp_path):
    """Rows of the wave equation in a model over the frequency, and features below it in one over time."""
    f = 30e9 * np.array([2 / 3, 1, 4 / 3])
    w, wp, w1, rate = 2 * np.pi * f, 2 * np.pi * 50e9, 2 * np.pi * 90e9, 2 * np.pi * 4e9
    d = read(tmp_path, *cell(equation(DisplacementFieldModel="DrudeLorentzDispersionModel", omegap="2*pi*50[GHz]")
                             + [f'{E}.feature("wee2").setIndex("f", 1, 0, 0);'], OPEN)).description
    assert d["materials"]["glass"] == {"permittivity": pytest.approx(1 - 25 / 9), "permittivity_imag": 0}
    rows = [x for n, (f1, own, damp) in enumerate([(1, "0", "2*pi[rad]*4[GHz]"), (0.5, "2*pi*90[GHz]", "0")])
            for x in (f'{E}.feature("wee2").create("dlp{n}", "DrudeLorentzPolarization", 3);',
                      f'{E}.feature("wee2").feature("dlp{n}").set("item.f", {f1});',
                      f'{E}.feature("wee2").feature("dlp{n}").set("item.omega0", "{own}");',
                      f'{E}.feature("wee2").feature("dlp{n}").set("item.damp", "{damp}");')]
    d = read(tmp_path, *over_a_band(equation(
        DisplacementFieldModel="DrudeLorentzDispersionModel", omegap="2*pi*50[GHz]",
        epsilonInf=["3", "0", "0", "0", "3", "0", "0", "0", "3"]) + rows, OPEN)).description
    table = np.array(d["materials"]["glass"]["permittivity_table"])
    want = 3 - wp**2 / (w**2 + 1j * w * rate) + 0.5 * wp**2 / (w1**2 - w**2)
    got = [np.interp(f * 1e-9, table[:, 0], table[:, i]) for i in (1, 2)]
    assert np.allclose(got[0], want.real) and np.allclose(got[1], want.imag)
    with pytest.raises(migrate.NotSupported, match="a feature of the type SomethingElse"):
        read(tmp_path, *cell(equation(DisplacementFieldModel="DrudeLorentzDispersionModel", omegap="1[GHz]") + [
            f'{E}.feature("wee2").create("more", "SomethingElse", 3);'], OPEN))


def test_a_function_with_its_values_in_a_file(tmp_path):
    """It is asked for only where the function is used."""
    def given(name):
        return ['model.func().create("int1", "Interpolation");', 'model.func("int1").set("source", "file");',
                f'model.func("int1").set("filename", "C:\\\\data\\\\{name}");',
                'model.func("int1").set("funcname", "eps_of");', 'model.func("int1").setIndex("argunit", "Hz", 0);']

    own = equation(DisplacementFieldModel="RelativePermittivity", epsilonr_mat="userdef",
                   epsilonr="eps_of(emw.freq)-0.1*i")
    (tmp_path / "eps.txt").write_text("% f, eps\n20e9 2\n30e9, 3\n\n40e9\t5 % the last\n", encoding="utf-8")
    (tmp_path / "three.txt").write_text("20e9 2 1\n30e9 3 1\n", encoding="utf-8")
    d = read(tmp_path, *cell(given("eps.txt"), own, OPEN)).description
    assert d["materials"]["glass"] == {"permittivity": 3.0, "loss_tangent": pytest.approx(0.1 / 3)}
    with pytest.raises(migrate.NotSupported, match=r"eps_of\(\) are in the file 'none.txt', which is not beside"):
        read(tmp_path, *cell(given("none.txt"), own, OPEN))
    with pytest.raises(migrate.NotSupported, match="'three.txt', which does not hold two columns"):
        read(tmp_path, *cell(given("three.txt"), own, OPEN))
    assert "glass" in read(tmp_path, *cell(given("none.txt"), OPEN)).description["materials"]


def test_a_material_by_a_variable_of_its_domains(tmp_path):
    def variable(on) -> list:
        return [f'{C}.variable().create("var1");', f'{C}.variable("var1").selection().geom("geom1", 3);',
                f'{C}.variable("var1").selection().named("{on}");', f'{C}.variable("var1").set("dense", "1+2");']

    own = equation(DisplacementFieldModel="RelativePermittivity", epsilonr_mat="userdef", epsilonr="dense")
    above = within("above", (0, 0, 0), (4, 4, 6), 3)
    d = read(tmp_path, *cell(above, variable("below"), own, OPEN)).description
    assert d["materials"]["glass"] == {"permittivity": 3.0}
    with pytest.raises(migrate.NotSupported, match="unknown name 'dense'"):
        read(tmp_path, *cell(above, variable("above"), own, OPEN))


def test_a_field_that_comes_in_through_an_open_side_is_not_left_out_in_silence(tmp_path):
    parts = (start(), block("blk1", (-20, -20, -20), (20, 20, 20)), [f'{G}.run();'],
             material("air", "all()", relpermittivity="1"))
    for enters in ("EField", "GaussianBeam"):
        with pytest.raises(migrate.NotSupported, match=f"comes in through an open side, {enters}"):
            read(tmp_path, *parts, condition("sctr1", "Scattering", "all()", IncidentField=enters),
                 study("5[GHz]"))
    out = read(tmp_path, *parts, condition("sctr1", "Scattering", "all()", IncidentField="NoIncidentField"),
               study("5[GHz]"))
    assert out.description["boundaries"] == {a: ["pml", "pml"] for a in "xyz"}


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


# -- a wave in space without end --------------------------------------------------------------------

BEM = "ElectromagneticWavesBoundaryElements"
AROUND = [f"{E}.selection().set();", f"{E}.selection().allVoids();"]


def by_angle(**settings) -> list:
    return [f'{E}.prop("BackgroundField").set("{k}", {java(v)});' for k, v in {
        "SolveFor": "scatteredField", "WaveType": "LinearPolByAngle", **settings}.items()]


def cut(plane) -> list:
    return [f'{E}.prop("Toolbar").runCommand("{plane}SymmetryPlane");']


@pytest.mark.parametrize("kind", [BEM, "ElectromagneticWavesAsymptoticScattering"])
def test_a_conductor_in_space_without_end(tmp_path, kind):
    """The body is no domain of the physics, and nothing is drawn around it: the description has half a
    wavelength of air on all sides. The half that a plane of symmetry leaves in COMSOL is the whole here."""
    model = of_type(kind, (start(), made(G, "sph1", "Sphere", r="6"), [f"{G}.run();"],
                           AROUND if kind == BEM else [], by_angle(), cut("PMCZX"), study("5[GHz]")))
    d = read(tmp_path, *model).description
    sphere, = d["objects"]
    assert (sphere["shape"], sphere["radius"], sphere["material"]) == ("sphere", 6, "pec")
    assert d["boundaries"] == {a: ["pml", "pml"] for a in "xyz"} and "background" not in d
    assert d["domain"]["size"] == pytest.approx([12 + 299.792458 / 5] * 3)
    assert d["sources"] == [{"type": "plane_wave", "axis": "x", "direction": "+", "polarization": "z",
                             "box": "auto"}]
    assert [m["type"] for m in d.get("monitors", [])] == ([] if kind == BEM else ["far_field"])
    wide = read(tmp_path, *model[:-1], study("range(1[GHz],0.1[GHz],3[GHz])")).description
    assert [len(m["frequencies"]) for m in wide.get("monitors", [])] == ([] if kind == BEM else [8])
    spec.build(d)
    half = [*model[:1], *of_type(kind, [made(G, "blk1", "Block", size=["6", "6", "6"])]), *model[2:]]
    with pytest.raises(migrate.NotSupported, match="does not reach as far on one side of it"):
        read(tmp_path, *half)
    with pytest.raises((migrate.NotSupported, ComsolError), match="count the half"):
        read(tmp_path, *model[:-1], condition("pec2", "PerfectElectricConductor", "set(new int[]{3})"),
             model[-1])


def test_bodies_and_the_space_around_them_have_their_materials(tmp_path):
    """Without a selection the physics is on the bodies and on the space around. A dipole lights them."""
    bar = made(G, "cyl1", "Cylinder", r="20", h="120", pos=["0", "-60", "0"], axistype="y")
    parts = (start("nm"), bar, [f"{G}.run();"], within("bar", (-20, -60, -20), (20, 60, 20), 3),
             material("water", "allVoids()", relpermittivity="1.77"),
             material("metal", 'named("bar")', relpermittivity="-38-10.9j"),
             [f'{E}.feature("wee1").set("DisplacementFieldModel", "RelativePermittivity");'],
             condition("ffc1", "FarFieldCalculation", "all()"), study("520"))
    lit = by_angle(WaveType="ElectricPointDipole", pQ=["0", "4e-24[C*m]", "0"], r0=["0", "-80[nm]", "0"])
    d = read(tmp_path, *of_type("ElectromagneticWavesBEM", (*parts[:-1], lit, parts[-1]))).description
    assert d["frequency"]["min"] == pytest.approx(520e3)     # of an optical physics: in THz
    assert d["background"] == "water" and d["materials"]["water"] == {"permittivity": 1.77}
    bar, = d["objects"]
    assert bar["material"] == "metal" and d["materials"]["metal"] == {
        "permittivity": -38, "permittivity_imag": 10.9}
    assert d["sources"] == [{"type": "dipole", "center": [0, -80, 0], "polarization": "y"}]
    assert d["monitors"][0]["type"] == "far_field"
    spec.build(d)
    far = by_angle(WaveType="ElectricPointDipole", pQ=["0", "1[C*m]", "0"], r0=["0", "-8[um]", "0"])
    with pytest.raises(migrate.NotSupported, match="outside the box"):
        read(tmp_path, *of_type("ElectromagneticWavesBEM", (*parts[:-1], far, parts[-1])))


def test_a_rod_with_a_port_in_space_without_end(tmp_path):
    """Three blocks in a row: the two arms have the surface of a metal and are bodies of it, and the port goes
    around the one between them. Its type is known from the height that only one of them has."""
    arms = (((-60, -2, -2), (-2, 2, 2)), ((2, -2, -2), (60, 2, 2)))
    inside = [within(f"arm{i}", *arm, 3) for i, arm in enumerate(arms)]
    faces = [[f'{C}.selection().create("skin{i}", "Adjacent");',
              f'{C}.selection("skin{i}").set("input", new String[]{{"arm{i}"}});'] for i in (0, 1)]
    around = [x for i, (low, high) in enumerate((((-2, -2, -2), (2, 2, -2)), ((-2, -2, 2), (2, 2, 2)),
                                                 ((-2, -2, -2), (2, -2, 2)), ((-2, 2, -2), (2, 2, 2))))
              for x in within(f"side{i}", low, high)]
    d = read(tmp_path, *of_type(BEM, (
        start(), block("blk1", *arms[0]), block("blk2", (-2, -2, -2), (2, 2, 2)), block("blk3", *arms[1]),
        [f"{G}.run();"], *inside, *faces, around,
        [f'{C}.selection().create("gap", "Union");',
         f'{C}.selection("gap").set("entitydim", "2");',
         f'{C}.selection("gap").set("input", new String[]{{"side0", "side1", "side2", "side3"}});'],
        AROUND, condition("lport1", "LumpedPort", 'named("gap")', hPort="4[mm]", wPort="16[mm]",
                          ahPort=["1", "0", "0"]),
        *(condition(f"imp{i}", "Impedance", f'named("skin{i}")') for i in (0, 1)),
        material("air", "allVoids()", relpermittivity="1"),
        [*material("copper", 'geom("geom1", 2)', electricconductivity="5.998e7[S/m]"),
         f'{C}.material("copper").selection().all();'], study("1[GHz]")))).description
    assert sorted((o["center"][0], o["size"][0], o["material"]) for o in d["objects"]
                  if o["material"] == "copper") == [(-31, 58, "copper"), (31, 58, "copper")]
    port, = d["ports"]
    assert port["voltage_axis"] == "x" and port["size"][0] == 4 and port["center"] == [0, 0, 0]
    assert not any(s.geometry.inside(0, 0, 0) for s in spec.build(d).sim.structures)


def test_a_model_that_goes_on_in_the_space_around_it(tmp_path):
    """The faces where the two waves meet are where the absorber begins: what a scattering condition says."""
    parts = list(open_model())
    own = [p for p in parts if not any("sctr" in x for x in p)]
    outer = [f'{C}.selection().create("outer", "Union");', f'{C}.selection("outer").set("entitydim", "2");',
             f'{C}.selection("outer").set("input", {java([f"out{i}" for i in range(6)])});']
    second = f'{C}.physics("embe")'
    joined = [f'{C}.physics().create("embe", "{BEM}", "geom1");', f"{second}.selection().set();",
              f"{second}.selection().allVoids();",
              f'{C}.multiphysics().create("elfc1", "ElectricFieldCoupling", 2);',
              f'{C}.multiphysics("elfc1").set("E_src_physics", "emw");',
              f'{C}.multiphysics("elfc1").set("E_dst_physics", "embe");',
              f'{C}.multiphysics("elfc1").selection().named("outer");']
    assert read(tmp_path, *own[:-1], outer, joined, own[-1]).description == read(
        tmp_path, *parts).description
    more = [f'{second}.create("pec2", "PerfectElectricConductor", 2);']
    with pytest.raises(migrate.NotSupported, match="features of its own"):
        read(tmp_path, *own[:-1], outer, joined, more, own[-1])


def test_a_pulse_from_outside_in_a_plane_model(tmp_path):
    """A wave in time, with the band by hand: the pulse is the plane wave along x."""
    model = of_type("ElectromagneticWavesTimeExplicit", (
        drawing(made(G, "c1", "Circle", r="2.5"), made(G, "c2", "Circle", r="0.7"), [
            f'{G}.create("dif1", "Difference");', f'{G}.feature("dif1").selection("input").set("c1");',
            f'{G}.feature("dif1").selection("input2").set("c2");'], unit="m"),
        material("air", "all()", relpermittivity="1"),
        condition("bf1", "BackgroundField", "all()", polarization2D="z", centerFrequency="200[MHz]",
                  offset="2.5"),
        condition("sctr1", "Scattering", "set(1, 2, 5, 8)", 1),
        ['model.study().create("std1");', 'model.study("std1").create("time", "Transient");']))
    d = read(tmp_path, *model, band=(1e8, 3e8, 3)).description
    assert d["sources"] == [{"type": "plane_wave", "axis": "x", "direction": "+", "polarization": "z",
                             "box": "auto"}]
    assert d["boundaries"] == {"x": ["pml", "pml"], "y": ["pml", "pml"], "z": ["periodic", "periodic"]}
    hole = next(o for o in d["objects"] if o["material"] == "pec" and o["shape"] == "cylinder")
    assert (hole["radius"], hole["axis"]) == (0.7, "z")
    # a saved model writes out what nobody has set, too
    written = [f'{E}.feature("bf1").set("{k}", "{v}");' for k, v in {
        "waveDirection2D": "+x", "WaveType": "ModulatedGaussianPulse", "waveImpedance": "Z0_const"}.items()]
    assert read(tmp_path, *model[:-1], written, model[-1], band=(1e8, 3e8, 3)).description == d
    for old, new in (('"polarization2D", "z"', '"polarization2D", "y"'), ('2D", "+x"', '2D", "-x"')):
        with pytest.raises(migrate.NotSupported, match="a pulse from outside"):
            read(tmp_path, *[[x.replace(old, new) for x in p] for p in (*model[:-1], written, model[-1])],
                 band=(1e8, 3e8, 3))


@pytest.mark.parametrize("step, settings, starts", [
    ("Array", {"fullsize": ("3", "1"), "displ": ("10", "0")}, [0, 10, 20]),
    ("Move", {"displx": "4", "disply": "0"}, [4]),                 # to where the other part of the body was
    ("Mirror", {"pos": ("10", "0"), "axis": ("1", "0")}, [16]),
])
def test_the_parts_of_a_body_are_found_where_it_went(tmp_path, step, settings, starts):
    """A material on what one rectangle became, which was united with another and then moved or repeated."""
    def part(tag, x, width):
        return [*rectangle(tag, (x, 0), (x + width, 5)),
                f'{G}.feature("{tag}").set("contributeto", "c{tag}");',
                f'{G}.selection().create("c{tag}", "CumulativeSelection");']
    d = read(tmp_path, drawing(
        rectangle("r0", (-5, -5), (40, 10)), part("r1", 0, 4), part("r2", 4, 6), [
            f'{G}.create("uni1", "Union");', f'{G}.feature("uni1").selection("input").set("r1", "r2");',
            f'{G}.create("s1", "{step}");', f'{G}.feature("s1").selection("input").set("uni1");',
            *(f'{G}.feature("s1").set("{k}", {java(v)});' for k, v in settings.items())]),
        material("air", "all()", relpermittivity="1"),
        material("glass", 'named("geom1_cr1_dom")', relpermittivity="2.25"),
        material("sapphire", 'named("geom1_cr2_dom")', relpermittivity="9"),
        study("5[GHz]")).description
    width = {"glass": 4, "sapphire": 6}
    got = {m: sorted(round(o["center"][0] - o["size"][0] / 2, 6) for o in d["objects"]
                     if o["material"] == m) for m in width}
    assert all(o["size"][0] == width[o["material"]] for o in d["objects"] if o["material"] in width)
    assert got == {"glass": starts, "sapphire": [v - 6 if step == "Mirror" else v + 4 for v in starts]}


def study_in_time(length="1[ns]", most="12[GHz]", without="freq<8[GHz]") -> list:
    """A study in time whose result is turned into one over the frequencies, without some of them."""
    steps = {"time": ("Transient", {"tlist": f"range(0,0.01,1)*{length}"}),
             "tffft": ("TimeToFreqFFT", {"fftendtime": length, "fftmaxfreq": most}),
             "cmbsol": ("CombineSolution", {"soloper": "remsol", "remsolfromexprexc": without})}
    return ['model.study().create("std1");', *(
        v for tag, (kind, more) in steps.items() for v in made('model.study("std1")', tag, kind, **more))]


def test_a_coaxial_line_solved_in_time(tmp_path, monkeypatch):
    """A bead of glass in the line, against the closed form. The band is that of the study, and the lumped
    ports at the ends of the line are ports for its wave."""
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)

    def model(ohm, **more):
        return of_type("TransientElectromagneticWaves", (
            drawing(rectangle("r1", (1, 0), (2, 15)), rectangle("r2", (1, 6), (2, 9)), around=0),
            edges("low", (1, 0), (2, 0)), edges("high", (1, 15), (2, 15)),
            [v for v in within("bead", (1, 6, 0), (2, 9, 0)) if '"zm' not in v],
            material("air", "all()", relpermittivity="1"),
            material("glass", 'named("bead")', relpermittivity="2.25"),
            condition("lport1", "LumpedPort", 'named("low")', 1, V0="sin(2*pi*t*10[GHz])", Zref=ohm, **more),
            condition("lport2", "LumpedPort", 'named("high")', 1, Zref=ohm, **more),
            study_in_time("0.5[ns]", "20[GHz]", "freq<5[GHz] || freq>15[GHz]")))
    ohm = 376.730313668 / 2 / np.pi * np.log(2)
    out = read(tmp_path, *model("Z0_const/2/pi*log(2)"))
    d = out.description
    assert d["frequency"] == {"min": 6, "max": 14, "points": 5, "unit": "GHz"}
    assert [(p["type"], p["direction"]) for p in d["ports"]] == [("wave", "+"), ("wave", "-")]
    assert [p["impedance"] for p in d["ports"]] == pytest.approx([ohm, ohm])
    built = spec.build(d)
    data = rf.solve(built.sim, built.ports, built.freqs, drive=built.drive, verbose=False)
    g, turn = -0.2, np.exp(-2j * np.pi * built.freqs / 299792458e3 * 1.5 * 3)
    first = built.ports[0].name
    for port, exact in zip(built.ports, (g * (1 - turn ** 2) / (1 - g ** 2 * turn ** 2),
                                         (1 - g ** 2) * turn / (1 - g ** 2 * turn ** 2))):
        assert np.max(np.abs(np.abs(data.s_param(port.name, first)) - np.abs(exact))) < 0.03
    other = read(tmp_path, *model("50[ohm]"))
    assert other.description == d and "against the 41.56 ohm of the line itself" in str(other.report)
    assert read(tmp_path, *model("50[ohm]", PortType="Coaxial")).description == d     # the type written out


def test_a_pulse_through_an_open_side(tmp_path):
    """It gives the model of the same study over the frequencies. An equation that only records the pulse for
    the results is left out; one that the wave needs is not."""
    def model(field, *more):
        return of_type("TransientElectromagneticWaves", (*open_box(
            [f'{C}.func().create("an1", "Analytic");', f'{C}.func("an1").set("funcname", "pulse");',
             f'{C}.func("an1").set("expr", "exp(-((t-0.3)/0.05)^2)*cos(60*t)");',
             f'{C}.func("an1").set("args", "t");', f'{C}.func("an1").set("argunit", new String[]{{"ns"}});',
             f'{C}.func("an1").set("fununit", "V/m");'],
            enters("sctr0", "EField", E0i=("0", "0", field)), *more)[:-1], study_in_time()))
    over = of_type("ElectromagneticWaves", (*open_box(enters("sctr0", "EField", E0i=("0", "0", "1")))[:-1],
                                            study("range(8[GHz],1[GHz],12[GHz])")))
    want = bare(read(tmp_path, *over).description)
    records = [f'{E}.create("ge1", "GlobalEquations", -1);',
               f'{E}.feature("ge1").set("name", new String[]{{"Ein"}});']
    out = read(tmp_path, *model("pulse(t)", records))
    assert bare(out.description) == want and "no feature of the physics uses Ein" in str(out.report)
    with pytest.raises(migrate.NotSupported, match="equations for Ein, which .*sctr0.* uses"):
        read(tmp_path, *model("Ein", records))
    with pytest.raises(migrate.NotSupported, match="zero at all times"):
        read(tmp_path, *model("0*pulse(t)"))


@pytest.mark.parametrize("shape, settings, voltage, band", [
    # a spectrum of exp(-(2 pi sigma (f - 10 GHz))^2 / 2), which is a tenth 6.83 GHz to either side
    ("GaussianPulse", {"location": "0.25[ns]", "sigma": "0.05[ns]"}, "p(t)*sin(2*pi*t*10[GHz])[V]",
     (3.2, 16.8, 101)),
    # the rate of change of a step is a pulse of its own: 30 u^2 (1 - u)^2 over its zone, whose spectrum is
    # a tenth at 1.549 over the width of the zone, 15.5 GHz, in steps of a tenth of 1 / 0.5 ns
    ("Step", {"location": "0.2[ns]", "smooth": "0.1[ns]"}, "p(t)", (0.2, 15.49, 77)),
    # two such steps 0.1 ns apart: that spectrum times sin(pi f 0.1 ns), last a tenth of its largest at 28.1
    ("Rectangle", {"lower": "0.1[ns]", "upper": "0.2[ns]", "smooth": "0.05[ns]"}, "p(t)", (0.2, 28.15, 141)),
    ("Step", {"location": "0.5[ns]", "smooth": "0.1[ns]"}, "p(t)", None),            # not over at the end
])
def test_the_band_of_a_pulse(tmp_path, shape, settings, voltage, band):
    """Where a study in time says nothing of frequencies, they are those of its pulse."""
    model = of_type("TransientElectromagneticWaves", (
        drawing(rectangle("r1", (1, 0), (2, 15)), around=0), edges("low", (1, 0), (2, 0)),
        edges("high", (1, 15), (2, 15)), material("air", "all()", relpermittivity="1"),
        [f'{C}.func().create("p1", "{shape}");', f'{C}.func("p1").set("funcname", "p");',
         *(f'{C}.func("p1").set("{k}", "{v}");' for k, v in settings.items())],
        condition("lport1", "LumpedPort", 'named("low")', 1, V0=voltage),
        condition("lport2", "LumpedPort", 'named("high")', 1),
        ['model.study().create("std1");', 'model.study("std1").create("time", "Transient");',
         'model.study("std1").feature("time").set("tunit", "ns");',
         'model.study("std1").feature("time").set("tlist", "range(0,0.005,0.5)");']))
    if band is None:
        with pytest.raises(migrate.NotSupported, match="says nothing about the frequencies"):
            read(tmp_path, *model)
        return
    out = read(tmp_path, *model)
    f = out.description["frequency"]
    assert (f["min"], f["max"], f["points"]) == pytest.approx(band, rel=0.02) and f["unit"] == "GHz"
    assert "the pulse of lport1 has at least 10%" in str(out.report)


def test_the_shapes_of_pulses():
    """A step keeps its middle and its zone, a rectangle its area, a bell its integral or its peak."""
    node = {k: dict(more) for k, (_, more) in comsol.SHAPES.items()}
    step, box, bell = (comsol.SHAPES[k][0] for k in ("Step", "Rectangle", "GaussianPulse"))
    one = {**node["Step"], "location": 2.0, "to": 3.0, "smooth": 1.0}
    assert [step(x, **one) for x in (1.5, 2.0, 2.5)] == [0, 1.5, 3] and step(2.1, **one) > step(2.0, **one)
    sharp = {**one, "smoothactive": False}
    assert step(2.0, **sharp) == 3 and step(1.999, **sharp) == 0
    x = np.linspace(-5, 5, 4001)
    area = [np.trapezoid([f(v, **more) for v in x], x) for f, more in (
        (box, {**node["Rectangle"], "amplitude": 2.0}), (bell, {**node["GaussianPulse"], "integral": 3.0}))]
    assert area == pytest.approx([2, 3], rel=1e-5)
    assert bell(0.5, **{**node["GaussianPulse"], "location": 0.5, "normalization": "peak", "peak": 7.0}) == 7


def test_a_command_that_is_not_known_is_refused(tmp_path):
    more = [f'{E}.feature("lport1").runCommand("splitByConnectivity");']
    with pytest.raises(migrate.NotSupported, match="the command splitByConnectivity"):
        read(tmp_path, *line(more))


def on_glass(*first, field=("emw.Ex", "emw.Ey", "emw.Ez")) -> list:
    """A body of metal on glass, in the wave that a first physics finds in the glass without the body."""
    other = f'{C}.physics("emw2")'
    sides = [within("sides", a, b, 2) for a, b in (
        ((-20, -20, -20), (-20, 20, 20)), ((20, -20, -20), (20, 20, 20)),
        ((-20, -20, -20), (20, -20, 20)), ((-20, 20, -20), (20, 20, 20)))]
    for n, rows in enumerate(sides):
        sides[n] = [r.replace('"sides"', f'"side{n}"') for r in rows]
    return [start(), block("blk1", (-20, -20, -20), (20, 20, 0)), block("blk2", (-20, -20, 0), (20, 20, 20)),
            block("blk3", (-3, -3, 0), (3, 3, 4)), [f'{G}.run();'],
            within("below", (-20, -20, -20), (20, 20, 0), 3), within("body", (-3, -3, 0), (3, 3, 4), 3),
            within("top", (-20, -20, 20), (20, 20, 20), 2), *sides,
            material("air", "all()", relpermittivity="1"), material("glass", 'named("below")',
                                                                    relpermittivity="2.25"),
            condition("port1", "Port", 'named("top")', PortType="Periodic", Polarization="LinearPol",
                      LinearPol="TM", alpha1_inc="30[deg]"),
            *(condition(f"pc{n}", "PeriodicCondition", f'named("side{n}")', PeriodicType="Floquet",
                        Floquet_source="FromPeriodicPort") for n in range(4)),
            *first,
            [f'{C}.physics().create("emw2", "ElectromagneticWaves", "geom1");',
             f'{other}.create("sctr1", "Scattering", 2);', f'{other}.feature("sctr1").selection().all();',
             f'{other}.create("pec2", "DomainPerfectElectricConductor", 3);',
             f'{other}.feature("pec2").selection().named("body");',
             f'{other}.create("ffi1", "FarFieldDomainInhomogeneous", 3);',
             f'{other}.prop("BackgroundField").set("SolveFor", "scatteredField");',
             f'{other}.prop("BackgroundField").set("Eb", {java(list(field))});'], study("5[GHz]")]


def index_two(where) -> list:
    """A wave equation of the first physics with its own permittivity."""
    return [f'{E}.create("wee2", "WaveEquationElectric", 3);',
            f'{E}.feature("wee2").selection().named("{where}");',
            f'{E}.feature("wee2").set("epsilonr_mat", "userdef");',
            f'{E}.feature("wee2").set("epsilonr", "4");']


def test_the_wave_in_layers_is_solved_first_and_then_scattered(tmp_path):
    done = read(tmp_path, *on_glass())
    d = done.description
    assert d["sources"] == [{"type": "plane_wave", "axis": "z", "direction": "-", "polarization": "x",
                             "angle": 30, "towards": "x", "box": "auto"}]
    assert [m["type"] for m in d["monitors"]] == ["far_field"]
    built = spec.build(d)
    layers = built.far_fields[0]["layers"]
    assert layers["axis"] == 2 and layers["edges"] == [0.0]
    assert np.allclose(layers["permittivity"], [[2.25, 1.0]])


@pytest.mark.parametrize("model, message", [
    (on_glass(condition("pec1", "PerfectElectricConductor", 'named("top")')),
     "in the wave before the bodies"),
    (on_glass(index_two("below")), "not those around the bodies"),
    (on_glass(index_two("body")), "other than layers"),
])
def test_a_first_wave_that_is_not_one_in_the_same_layers_is_refused(tmp_path, model, message):
    with pytest.raises(migrate.NotSupported, match=message):
        read(tmp_path, *model)


def test_two_waves_that_do_not_build_on_each_other_are_refused(tmp_path):
    with pytest.raises(NotImplementedError, match="more than one electromagnetic wave"):
        read(tmp_path, *on_glass(field=("emw.Ex", "0", "0")))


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


# -- two dimensions -------------------------------------------------------------------------------

def drawing(*shapes, unit="mm", around=None, field=None) -> list:
    """The start of a model of two dimensions: a plane one whose ``field`` is "inplane" or "outofplane", or
    one around an axis whose field runs ``around`` it so many times."""
    return [*start(unit, 2), *([f"{G}.axisymmetric(true);"] if around is not None else []),
            *(line for shape in shapes for line in shape),
            *([f'{E}.prop("components").set("components", "{field}");'] if field else []),
            *([f'{E}.prop("outofplanewavenumber").set("mFloquet", {around});'] if around else [])]


def rectangle(tag, low, high) -> list:
    return made(G, tag, "Rectangle", size=[b - a for a, b in zip(low, high)], pos=low)


def edges(tag, low, high) -> list:
    """A selection of the edges that lie in a rectangle."""
    return [v for v in within(tag, (*low, 0), (*high, 0), 1) if '"zm' not in v]


def test_a_plane_guide_with_a_plate_across_it(tmp_path, monkeypatch):
    """A hollow guide seen from above, its field out of the plane, against the closed form for a plate."""
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    wide, thick, long = 22.86, 5.0, 40.0
    d = read(tmp_path, drawing(rectangle("r1", (0, 0), (long, wide)),
                               rectangle("r2", (18, 0), (18 + thick, wide)), field="outofplane"),
             edges("left", (0, 0), (0, wide)), edges("right", (long, 0), (long, wide)),
             [v for v in within("plate", (18, 0, 0), (18 + thick, wide, 0)) if '"zm' not in v],
             material("air", "all()", relpermittivity="1"),
             material("glass", 'named("plate")', relpermittivity="2.5"),
             condition("port1", "Port", 'named("left")', 1, PortType="Rectangular", PortExcitation="on"),
             condition("port2", "Port", 'named("right")', 1, PortType="Rectangular"),
             study("range(9[GHz],0.5[GHz],11[GHz])")).description
    assert d["boundaries"]["z"] == ["pec", "pec"] and [p["direction"] for p in d["ports"]] == ["+", "-"]
    built = spec.build(d)
    assert min(built.sim.grid.num_cells) <= 2
    data = rf.solve(built.sim, built.ports, built.freqs, drive=built.drive, verbose=False)
    k = 2 * np.pi * built.freqs / 299792458e3                      # in 1/mm
    b0, b1 = np.sqrt(k ** 2 - (np.pi / wide) ** 2), np.sqrt(2.5 * k ** 2 - (np.pi / wide) ** 2)
    g, p = (b0 - b1) / (b0 + b1), np.exp(-1j * b1 * thick)
    first = built.ports[0].name
    for port, exact in zip(built.ports, (g * (1 - p ** 2) / (1 - g ** 2 * p ** 2),
                                         (1 - g ** 2) * p / (1 - g ** 2 * p ** 2))):
        assert np.max(np.abs(np.abs(data.s_param(port.name, first)) - np.abs(exact))) < 0.03


def horn(*more) -> tuple:
    """A horn around an axis on a round guide whose port lies inside the model, over a layer that absorbs."""
    outline = [["5", "0"], ["5", "12"], ["12", "24"], ["0", "24"], ["0", "0"]]
    return (drawing(made(G, "r1", "Rectangle", size=[30, 70], pos=[0, -20]),
                    [f'{G}.create("pol1", "Polygon");', f'{G}.feature("pol1").set("source", "table");',
                     *(f'{G}.feature("pol1").setIndex("table", "{v}", {n}, {m});'
                       for n, row in enumerate(outline) for m, v in enumerate(row))], around=1),
            edges("foot", (0, 0), (5, 0)), edges("guide", (5, 0), (5, 12)), edges("flare", (5, 12), (12, 24)),
            edges("below", (0, -20), (30, -20)), edges("above", (0, 50), (30, 50)),
            edges("beside", (30, -20), (30, 50)), material("air", "all()", relpermittivity="1"),
            condition("port1", "Port", 'named("foot")', 1, PortType="Circular", PortSlit=True),
            condition("pec2", "PerfectElectricConductor", 'named("guide")', 1),
            condition("pec3", "PerfectElectricConductor", 'named("flare")', 1),
            *(condition(f"sctr{n}", "Scattering", f'named("{on}")', 1)
              for n, on in enumerate(("below", "above", "beside"))),
            [f'{E}.create("ffd1", "FarFieldDomain", 2);'], *more, study("20[GHz]"))


def test_a_horn_around_an_axis_with_its_port_inside(tmp_path):
    """A quarter between the walls that the standing wave allows, whose port ends the guide on a plate."""
    d = read(tmp_path, *horn()).description
    assert d["boundaries"] == {"x": ["pec", "pml"], "y": ["pmc", "pml"], "z": ["pml", "pml"]}
    (port,), (far,) = d["ports"], d["monitors"]
    assert (port["center"], port["size"]) == ([2.5, 2.5, 0], [5, 5, 0])
    assert port["direction"] == "+" and port["closed"] is True
    assert far["type"] == "far_field" and far["whole"] is True
    metal = [o for o in d["objects"] if o["material"] == "pec"]
    low, high = (pick([spec.bounds(o)[n] for o in metal], axis=0) for n, pick in ((0, np.min), (1, np.max)))
    assert low[2] == pytest.approx(0, abs=1) and high[2] == pytest.approx(24, abs=1)
    assert 12 <= high[0] < 13.5 and low[0] == pytest.approx(-high[0], abs=0.1)


def test_a_port_in_the_middle_of_a_guide_does_not_say_where_it_leads(tmp_path):
    more = [*rectangle("r3", (0, -9), (5, 0)), ]
    parts = list(horn())
    parts[0] = [*parts[0][:-1], *more, parts[0][-1]]
    parts[2] = edges("guide", (5, -9), (5, 12))
    with pytest.raises(migrate.NotSupported, match="on which side its guide lies"):
        read(tmp_path, *parts)


def drawn(*shapes):
    """A drawing, carried out and lifted by one."""
    return carried_out(drawing(*shapes))


def carried_out(lines: list):
    """The finished geometry of a model."""
    from openem.migrate.comsol_geometry import build
    from openem.migrate.expressions import Names
    from openem.migrate.java import calls
    from openem.migrate.tree import grow
    model, _, _ = grow(calls(wrap(*lines)))
    return build(model.all("component")["comp1"].all("geom")["geom1"], model, Names())


def modelled(*shapes):
    """Bodies, carried out."""
    return carried_out([*start(), *(line for shape in shapes for line in shape)])


def areas(built, name) -> list:
    """The areas of the parts of an object, whether it is still there or went into another one."""
    rows = built.objects.get(name) or built.used.get(name) or []
    return sorted(round(built.shape.domains[i]["measure"], 6) for d, i in rows if d == 3)


def picked(tag, *names) -> list:
    listed = ", ".join(f'"{n}"' for n in names)
    return [f'{G}.feature("{tag}").selection("input").set({listed});']


@pytest.mark.parametrize("face, corner", [
    (4, (4, 1, 12)), (3, (2, 0, 7)), (2, (0, 6, 2)), (1, (7, 1, 0)), (5, (12, 3, 2)), (6, (2, 10, 4))])
def test_a_drawing_on_a_face_of_a_block(face, corner):
    """A rectangle of 1 x 2 from the point (1, 2) of the plane on, whose origin is the middle of the face."""
    plane = made(G, "wp1", "WorkPlane", planetype="faceparallel")
    plane.append(f'{G}.feature("wp1").selection("face").set("blk1", {face});')
    made_of = modelled(block("blk1", (0, 0, 0), (12, 10, 12)),
                       [*plane, *made(G + '.feature("wp1").geom()', "r1", "Rectangle", size=[1, 2], pos=[1, 2])])
    (_, i), = made_of.objects["wp1"]
    found = made_of.shape.faces[i]
    size = {1: (1, 2, 0), 4: (1, 2, 0), 3: (2, 0, 1), 6: (2, 0, 1), 2: (0, 1, 2), 5: (0, 1, 2)}[face]
    assert found["low"] == pytest.approx(corner, abs=1e-6)
    assert np.subtract(found["high"], found["low"]) == pytest.approx(size, abs=1e-6)


@pytest.mark.parametrize("formula, area", [
    ("sq1*(c1-c2)", 3 * np.pi / 4), ("sq1*c1-c2", 3 * np.pi / 4), ("c2+sq1", 4 + 3 * np.pi / 4),
    ("c1-(sq1+c2)", 9 * np.pi / 4)])
def test_figures_put_together_by_a_formula(formula, area):
    parts = (made(G, "c1", "Circle", r=2), made(G, "c2", "Circle", r=1),
             made(G, "sq1", "Square", size=2, pos=[0, -2]))
    built = drawn(*parts, made(G, "co1", "Compose", formula=formula, intbnd=False),
                  picked("co1", "c1", "c2", "sq1"))
    assert areas(built, "co1") == [pytest.approx(area, rel=1e-6)] and len(built.shape.domains) == 1


def test_an_arc_between_two_points():
    """A lens of two arcs of the radius 2 around (0, 0) and (2, 2), once with and once against the clock."""
    def arc(tag, **more):
        return made(G, tag, "CircularArc", specify="endsangle1", **more)
    for back in ({"point1": [0, 2], "point2": [2, 0], "angle1": 180},
                 {"point1": [2, 0], "point2": [0, 2], "angle1": 270, "clockwise": True}):
        built = drawn(arc("ca1", point1=[2, 0], point2=[0, 2], angle1=0), arc("ca2", **back),
                      made(G, "csol1", "ConvertToSolid"), picked("csol1", "ca1", "ca2"))
        assert areas(built, "csol1") == [pytest.approx(2 * np.pi - 4, rel=1e-6)]


def test_a_bent_curve_whose_points_are_set_one_by_one():
    """Four quarters of a circle, as curves of the second order with the usual weights; a coordinate that is
    not set is zero."""
    def quarter(tag, *rows):
        return [f'{G}.create("{tag}", "QuadraticBezier");', *(
            f'{G}.feature("{tag}").setIndex("p", {v}, {i}, {j});' for i, row in enumerate(rows)
            for j, v in enumerate(row) if v)]
    built = drawn(quarter("qb1", (3, 3, 0), (0, 3, 3)), quarter("qb2", (0, -3, -3), (3, 3, 0)),
                  quarter("qb3", (-3, -3, 0), (0, -3, -3)), quarter("qb4", (0, 3, 3), (-3, -3, 0)),
                  made(G, "csol1", "ConvertToSolid"), picked("csol1", "qb1", "qb2", "qb3", "qb4"))
    assert areas(built, "csol1") == [pytest.approx(9 * np.pi, rel=1e-4)]


def test_a_polygon_that_crosses_itself():
    built = drawn(made(G, "pol1", "Polygon", source="vectors", x="0 2 2 0", y="0 2 0 2"))
    assert areas(built, "pol1") == [pytest.approx(1)] * 2 and len(built.shape.domains) == 2


def test_what_curves_enclose_becomes_faces():
    """A circle in another one: the disc and the ring around it."""
    circle = [made(G, f"c{r}", "Circle", r=r, type="curve") for r in (1, 2)]
    built = drawn(*circle, made(G, "csol1", "ConvertToSolid"), picked("csol1", "c1", "c2"))
    assert areas(built, "csol1") == [pytest.approx(np.pi, rel=1e-6), pytest.approx(3 * np.pi, rel=1e-6)]


@pytest.mark.parametrize("more", [{}, {"chirality": "left"}, {"endcaps": "perpspine"}])
def test_a_helix(more):
    """Its volume is the area of the disc times the way on which it moves straight ahead: around the axis for
    a disc in a plane with the axis, along the line for one across it."""
    built = modelled(made(G, "hel1", "Helix", turns=1.25, rmaj=5, rmin=0.5, axialpitch=3, **more))
    body, = built.shape.domains
    way = np.hypot(10 * np.pi, 3) if "endcaps" in more else 10 * np.pi
    assert body["measure"] == pytest.approx(np.pi * 0.25 * 1.25 * way, rel=2e-4)
    # it starts at (5, 0, 0) and ends a quarter of a turn further on, 3.75 above
    side = -1 if more.get("chirality") == "left" else 1
    ends = [f for f in built.shape.faces if f["form"] == "Plane"]
    assert [f["measure"] for f in ends] == pytest.approx([np.pi / 4] * 2, rel=1e-6)
    assert sorted(np.round([f["center"] for f in ends], 6).tolist()) == [[0, side * 5, 3.75], [5, 0, 0]]


def test_a_bent_wire_goes_on_from_a_helix_without_a_step():
    """An arc of the same wire on the end of a helix: one body, whose round end has no edge left on it."""
    built = modelled(made(G, "hel1", "Helix", turns=1, rmaj=5, rmin=0.5, axialpitch=3),
                     made(G, "tor1", "Torus", rmaj=2.5, rmin=0.5, angle=180, pos=[2.5, 0, 3]),
                     made(G, "uni1", "Union", intbnd=False), picked("uni1", "hel1", "tor1"))
    assert len(built.shape.domains) == 1 and sum(f["form"] == "Plane" for f in built.shape.faces) == 2


def _layer(tmp_path, at="xy", **settings):
    """A plate in open space, covered by a layer that is thin against the wave."""
    return read(tmp_path, *open_model(plate("wp4", at, 10, (-4, -4), (8, 8)))[:-1],
                within("sheet", (-4, -4, 10), (4, 4, 10)) if at == "xy" else within(
                    "sheet", (10, -4, -4), (10, 4, 4)),
                [f'{C}.variable().create("var1");', 'model.param().set("tau", "50[ps]");',
                 f'{C}.variable("var1").set("sigma", "drude(emw.omega)");',
                 f'{C}.func().create("an1", "Analytic");', f'{C}.func("an1").set("funcname", "drude");',
                 f'{C}.func("an1").set("expr", "S0/(1+j*w*tau)");', f'{C}.func("an1").set("args", "w");',
                 'model.param().set("S0", "integrate(6[mS/s^2]*t,t,0[s],1[s])");'],
                condition("trans1", "TransitionBoundaryCondition", 'named("sheet")', **settings), study())


def test_a_thin_layer_is_a_film(tmp_path):
    """Graphene with the conductivity of free charges by a formula: 1 / S0 in ohm and tau / S0 in henry. The
    parameter is an integral, 3 mS."""
    own = dict(epsilonr_mat="userdef", murbnd_mat="userdef", sigmabnd_mat="userdef")
    d = _layer(tmp_path, d="1[nm]", sigmabnd="sigma/1[nm]", **own).description
    film, = (o for o in d["objects"] if "sheet_resistance" in d["materials"].get(o["material"], {}))
    assert film["size"] == [8, 8, 0] and film["center"] == [0, 0, 10]
    assert d["materials"][film["material"]] == pytest.approx(
        {"sheet_resistance": 1000 / 3, "sheet_inductance": 5e-8 / 3}, rel=1e-6)
    spec.build(d)
    empty = _layer(tmp_path, d="0.1[mm]", epsilonr="1", **own)
    assert "a layer of nothing" in str(empty.report)


def test_a_layer_that_is_no_film_is_a_body_of_its_thickness(tmp_path):
    own = dict(epsilonr_mat="userdef", murbnd_mat="userdef", sigmabnd_mat="userdef")
    out = _layer(tmp_path, d="0.4[mm]", epsilonr="4-0.04*j", **own)
    plate, = (o for o in out.description["objects"] if o["material"] == "trans1")
    assert plate["shape"] == "box" and plate["center"] == [0, 0, 10] and plate["size"] == [8, 8, 0.4]
    assert out.description["materials"]["trans1"] == {"permittivity": 4, "loss_tangent": 0.01}
    assert "a body 0.4 mm thick" in str(out.report)
    spec.build(out.description)


def test_a_line_with_a_thickness():
    """The same distance on both sides of each part of the line, also at its corner."""
    out = bodies.ribbon(np.array([(0.0, 0.0), (4.0, 0.0), (4.0, 3.0)]), 0.2)
    assert np.allclose(out, [(0, 0.1), (3.9, 0.1), (3.9, 3), (4.1, 3), (4.1, -0.1), (0, -0.1)])


@pytest.mark.parametrize("outline, width", [
    ([(0, 0), (8, 0), (8, 1), (3, 1), (3, 5), (0, 5)], 1), ([(0, 0), (8, 0), (8, 3), (0, 3)], 24 / 11),
    ([(2 * np.cos(t), 2 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 72, endpoint=False)], 2)])
def test_the_narrowest_part_of_a_flat_shape(outline, width):
    assert bodies.narrowest(outline, 1e-6) == pytest.approx(width, rel=2e-3)


def test_a_film_gets_cells_across_its_narrowest_part(tmp_path):
    own = dict(epsilonr_mat="userdef", murbnd_mat="userdef", sigmabnd_mat="userdef")
    out = _layer(tmp_path, d="1[nm]", sigmabnd="1e6[S/m]", **own)
    d = out.description
    film, = (o for o in d["objects"] if "sheet_resistance" in d["materials"].get(o["material"], {}))
    grid = spec.build(d).sim.grid
    lines = np.asarray(grid.boundaries.x)
    assert any(f"at {film['name']!r} the model has" in text and " x ".join(map(str, grid.num_cells)) in text
               for text in out.report.remarks)
    there = lines[np.abs(lines / 1e3 - film["center"][0]) < film["size"][0] / 2]
    assert np.diff(there).max() <= 1e3 * film["size"][0] / 4


def test_a_thin_bent_wire_gets_cells_that_do_not_miss_it(tmp_path):
    """A ring of a wire of 0.2 mm of radius, where the cells of the wave are larger: four across the wire."""
    d = read(tmp_path, *open_model(made(G, "tor1", "Torus", rmaj=3, rmin=0.2, pos=[0, 0, 10]))[:-1],
             within("ring", (-3.2, -3.2, 9.8), (3.2, 3.2, 10.2), 3),
             material("copper", 'named("ring")', electricconductivity="5.8e7[S/m]"), study()).description
    ring, = (o for o in d["objects"] if o["material"] == "copper")
    assert ring["shape"] == "mesh" and d["mesh"]["max_step"][ring["name"]] == pytest.approx(0.1, rel=0.03)
    z = np.asarray(spec.build(d).sim.grid.boundaries.z) / 1000
    there = (z[1:] > 9.8) & (z[:-1] < 10.2)
    assert np.diff(z)[there].max() < 0.105 and np.diff(z).max() > 1


@pytest.mark.parametrize("length, step", [(4, 1), (1.2, None), (8, None)])
def test_a_line_that_gets_wider_in_steps_has_cells_across_its_parts(tmp_path, length, step):
    """A line of 2 mm with a wide part, where a cell of the wave in the board is 1.6 mm: four across what is
    between one and four of them, here the width of the line and the wide part if it is 4 mm long."""
    hat = [(0, 0), (4, 0), (4, 1), (3, 1), (3, 3), (1, 3), (1, 1), (0, 1)]
    assert [bodies.shortest(hat, d) for d in (0, 1)] == [2, 1]
    parts = list(line())
    parts[3] = parts[3] + plate("wp4", "xy", 1, (10 - length / 2, -4), (length, 8))
    parts[6] = within("strip", (0, -4, 1), (20, 4, 1))
    d = read(tmp_path, *parts).description
    sheet, = (o for o in d["objects"] if o["shape"] == "polygon")
    steps = d["mesh"]["max_step"][sheet["name"]]
    assert steps[1] == 0.5 and (steps[0] == step if step else steps[0] >= 3)
    x = np.asarray(spec.build(d).sim.grid.boundaries.x) / 1000
    there = (x[1:] > 10 - length / 2) & (x[:-1] < 10 + length / 2)
    assert step is None or np.diff(x)[there].max() <= 1.001


@pytest.mark.parametrize("unite", [True, False])
def test_a_loft_between_the_faces_of_two_bodies(unite):
    """The stump of a pyramid between a small block and a large one above it."""
    def end(name, body, number) -> list:
        return [f'{G}.feature("loft1").selection("{name}").set("{body}", {number});']
    built = modelled(made(G, "blk1", "Block", size=[2, 2, 1], pos=[-1, -1, -1]),
                     made(G, "blk2", "Block", size=[4, 4, 1], pos=[-2, -2, 2]),
                     made(G, "loft1", "Loft", unite=unite), end("startprofile", "blk1", 4),
                     end("endprofile", "blk2", 1))        # of a block, 1 is the bottom and 4 the top
    assert sorted(d["measure"] for d in built.shape.domains) == pytest.approx([4, 16, 2 / 3 * (4 + 16 + 8)])
    assert len(built.objects["loft1"]) == (3 if unite else 1)


def test_a_loft_between_two_discs_and_between_faces_that_do_not_fit():
    """The stump of a cone; a square turned by 45 degrees over another, where it is not clear which corners
    belong together; and a square under a triangle."""
    def over(shape) -> list:
        return [*made(G, "wp1", "WorkPlane"), *made(G + '.feature("wp1").geom()', "c1", "Circle", r=2),
                *made(G, "wp2", "WorkPlane", quickz=3), *shape(G + '.feature("wp2").geom()'),
                *made(G, "loft1", "Loft"), f'{G}.feature("loft1").selection("profile").set("wp1", "wp2");']
    built = modelled(over(lambda g: made(g, "c1", "Circle", r=1)))
    assert [d["measure"] for d in built.shape.domains] == [pytest.approx(7 * np.pi, rel=1e-6)]
    with pytest.raises(Exception, match="with 4 corners to one with 3"):
        modelled(over(lambda g: made(g, "pol1", "Polygon", source="vectors", x="0 1 0", y="0 0 1")))
    square = [line.replace('"Circle"', '"Square"').replace('"r", 2', '"size", 2') for line in over(
        lambda g: made(g, "sq1", "Square", size=2, rot=45, base="center"))]
    with pytest.raises(Exception, match="which corners"):
        modelled(square, [f'{G}.feature("wp1").geom().feature("c1").set("base", "center");',
                          f'{G}.run();'])


def _turned(*drawn, angle=360) -> list:
    """What lies in the plane y = 0 of a work plane, turned around the z axis."""
    return [*made(G, "wp1", "WorkPlane", quickplane="xz"),
            *(line.replace(f"{G}.", f'{G}.feature("wp1").geom().', 1) for shape in drawn for line in shape),
            *made(G, "rev1", "Revolve", angtype="specang", angle1=0, angle2=angle),
            f'{G}.feature("rev1").set("pos", new String[]{{"0", "0"}});',
            f'{G}.feature("rev1").set("axis", new String[]{{"0", "1"}});',
            f'{G}.feature("rev1").selection("input").set("wp1");']


@pytest.mark.parametrize("angle", [360, 200, 90])
def test_faces_side_by_side_are_turned_into_bodies_side_by_side(angle):
    built = modelled(_turned(rectangle("r1", (1, 0), (2, 1)), rectangle("r2", (2, 0), (3, 1)), angle=angle))
    assert sorted(d["measure"] for d in built.shape.domains) == pytest.approx(
        [3 * np.pi * angle / 360, 5 * np.pi * angle / 360])


def test_a_face_with_a_point_on_the_axis_is_turned():
    """Half a disc with a mark at its middle: a ball."""
    built = modelled(_turned(made(G, "c1", "Circle", r=2, angle=180, rot=-90),
                             made(G, "pt1", "Point", p=[0, 0]),
                             [f'{G}.create("uni1", "Union");', f'{G}.feature("uni1").selection("input")'
                                                              '.set("c1", "pt1");']))
    assert [d["measure"] for d in built.shape.domains] == [pytest.approx(32 / 3 * np.pi, rel=1e-6)]


def test_a_sphere_around_other_bodies():
    built = modelled(made(G, "blk1", "Block", size=[2, 4, 4]),
                     made(G, "sph1", "Sphere", definedby="bounding", centerdef="manual", pos=[0, 0, 0],
                          margin=1),
                     [f'{G}.feature("sph1").selection("input").set("blk1");'])
    assert sorted(d["measure"] for d in built.shape.domains) == pytest.approx(
        [32, 4 / 3 * np.pi * 7 ** 3 - 32], rel=1e-6)
    with pytest.raises(Exception, match="where its centre is given"):
        modelled(made(G, "blk1", "Block"), made(G, "sph1", "Sphere", definedby="bounding", margin=1),
                 [f'{G}.feature("sph1").selection("input").set("blk1");'])


def test_a_polygon_with_points_that_are_there_twice():
    """Steps, one of which has no height, and a last point that is the first."""
    built = drawn(made(G, "pol1", "Polygon", source="vectors", x="0 0 1 1 2 2 0", y="0 2 2 2 2 0 0"))
    assert areas(built, "pol1") == [4] and len(built.shape.domains) == 1


def test_copies_at_the_values_of_a_range():
    built = drawn(rectangle("r1", (0, 0), (1, 1)),
                  made(G, "mov1", "Move", displx="range(-3/2,1,3/2)*2", disply="1"), picked("mov1", "r1"))
    assert sorted(d["center"][0] for d in built.shape.domains) == pytest.approx([-2.5, -0.5, 1.5, 3.5])
    assert all(d["center"][1] == pytest.approx(1.5) for d in built.shape.domains)


def test_an_object_is_followed_through_steps_that_no_selection_names():
    """A figure that goes into a union, of which a difference takes a piece away."""
    built = drawn(made(G, "r1", "Rectangle", size=[3, 1], selresult=True), rectangle("r2", (3, 0), (5, 1)),
                  made(G, "uni1", "Union", intbnd=True), picked("uni1", "r1", "r2"),
                  rectangle("r3", (2, 0), (4, 1)), made(G, "dif1", "Difference"), picked("dif1", "uni1"),
                  [f'{G}.feature("dif1").selection("input2").set("r3");'])
    assert areas(built, "r1") == [2] and areas(built, "dif1") == [1, 2]
    assert "uni1" not in built.used and "r2" not in built.used


@pytest.mark.parametrize("angles, wave", [
    ({}, ("x", "+", "z")), ({"anglePitch": "90[deg]"}, ("z", "-", "x")),
    ({"angleYaw": "pi/2"}, ("y", "+", "z")), ({"angleRoll": "90[deg]"}, ("x", "+", "y")),
    ({"anglePitch": "90[deg]", "angleYaw": "90[deg]"}, ("z", "-", "y"))])
def test_a_wave_from_outside_that_is_given_by_angles(tmp_path, angles, wave):
    model = (start(), block("blk1", (-20, -20, -20), (20, 20, 20)), block("blk2", (-4, -4, -4), (4, 4, 4)),
             [f'{G}.run();'], within("body", (-4, -4, -4), (4, 4, 4), 3),
             material("air", "all()", relpermittivity="1"),
             material("glass", 'named("body")', relpermittivity="2.25"),
             condition("sctr1", "Scattering", "all()"))

    def lit(**more):
        field = {"SolveFor": "scatteredField", "WaveType": "LinearPolByAngle", **more}
        return [f'{E}.prop("BackgroundField").set("{k}", {java(v)});' for k, v in field.items()]
    (found,) = read(tmp_path, *model, lit(**angles), study("5[GHz]")).description["sources"]
    assert (found["axis"], found["direction"], found["polarization"]) == wave
    # the direction of travel and the field of a wave along none of them, as the axes say that were turned
    for tilted in ({"angleYaw": "20[deg]"}, {"angleYaw": "200[deg]", "angleRoll": "90[deg]"},
                   {"anglePitch": "-25[deg]", "angleYaw": "110[deg]"}, {"angleYaw": "45[deg]"}):
        d = read(tmp_path, *model, lit(**tilted), study("5[GHz]")).description
        source = spec.build(d).sim.sources[0]
        yaw, pitch, roll = (np.radians(float(tilted.get(k, "0").split("[")[0]))
                            for k in ("angleYaw", "anglePitch", "angleRoll"))
        level, up = np.array([np.cos(yaw), np.sin(yaw), 0]), np.array([0, 0, 1])
        assert np.allclose(waves.travel(source), np.cos(pitch) * level - np.sin(pitch) * up)
        field = np.sin(pitch) * level + np.cos(pitch) * up if not roll else [np.sin(yaw), -np.cos(yaw), 0]
        assert abs(np.dot(waves.polarization(source), field)) == pytest.approx(1)
    for other in ({"angleRoll": "20[deg]"}, {"angleYaw": "20[deg]", "angleRoll": "20[deg]"}):
        with pytest.raises(migrate.NotSupported, match="whose field is"):
            read(tmp_path, *model, lit(**other), study("5[GHz]"))


def test_files_with_bodies_go_with_three_dimensions(tmp_path):
    model = (drawing(rectangle("r1", (0, 0), (20, 20)), field="outofplane"),
             material("air", "all()", relpermittivity="1"), study("5[GHz]"))
    for given in ({"geometry": "all.step"}, {"r1": "one.step"}, {"geometry": "all.mphtxt"}):
        with pytest.raises(ComsolError, match="three dimensions"):
            read(tmp_path, *model, shapes=given)


@pytest.mark.parametrize("field, lit", [("outofplane", ("0", "0", "1")), ("inplane", ("0", "1", "0"))])
def test_a_wave_from_outside_in_a_plane_model_passes_a_rod(tmp_path, monkeypatch, field, lit):
    """A round rod of glass in a wave along x, against the series of Mie for a cylinder."""
    from scipy.special import h1vp, hankel1, jv, jvp

    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    radius, side, n = 6.0, 36.0, 1.5
    d = read(tmp_path, drawing(rectangle("r1", (-side / 2, -side / 2), (side / 2, side / 2)),
                               made(G, "c1", "Circle", r=str(radius)), field=field),
             [v for v in within("rod", (-radius, -radius, 0), (radius, radius, 0)) if '"zm' not in v],
             edges("left", (-side / 2, -side / 2), (-side / 2, side / 2)),
             edges("right", (side / 2, -side / 2), (side / 2, side / 2)),
             edges("below", (-side / 2, -side / 2), (side / 2, -side / 2)),
             edges("above", (-side / 2, side / 2), (side / 2, side / 2)),
             material("air", "all()", relpermittivity="1"),
             material("glass", 'named("rod")', relpermittivity=str(n**2)),
             *(condition(f"sctr{k}", "Scattering", f'named("{on}")', 1)
               for k, on in enumerate(("left", "right", "below", "above"))),
             outside(*(f"{e}*exp(-j*emw.k0*x)" for e in lit)), study("10[GHz]")).description
    assert d["boundaries"]["z"] == ["periodic", "periodic"]
    pol = d["sources"][0]["polarization"]
    assert pol == ("z" if field == "outofplane" else "y")
    d["mesh"]["cells_per_wavelength"] = 24
    data = backend.run(spec.build(d).sim, task_name="rod", verbose=False)["field"]
    found = (data.Ez if field == "outofplane" else data.Hz).squeeze(drop=True)
    turns = np.radians(np.arange(5, 360, 10))

    def ring(r) -> np.ndarray:
        return np.array([complex(found.interp(x=1e3 * r * np.cos(t), y=1e3 * r * np.sin(t))) for t in turns])
    k = 2 * np.pi * 10e9 / 299792458e3
    x, m, orders = k * radius, n, np.arange(-12, 13)[:, None]
    p, q = (1, m) if field == "outofplane" else (m, 1)         # the continuous slope is that of E or of H
    back = (p * jv(orders, m * x) * jvp(orders, x) - q * jvp(orders, m * x) * jv(orders, x)) / (
        p * jv(orders, m * x) * h1vp(orders, x) - q * jvp(orders, m * x) * hankel1(orders, x))
    wave = 1j**orders * np.exp(1j * orders * turns)
    inside, beyond = 8.0, 16.0                               # of the box, outside which there is no wave
    near = (wave * (jv(orders, k * inside) - back * hankel1(orders, k * inside))).sum(axis=0)
    far = -(wave * back * hankel1(orders, k * beyond)).sum(axis=0)
    strength = np.vdot(near, ring(inside)) / np.vdot(near, near)
    assert np.abs(ring(inside) / strength - near).max() < 0.05 * np.abs(near).max()
    assert np.abs(ring(beyond) / strength - far).max() < 0.05 * np.abs(far).max()


def flat(tag, low, high) -> list:
    """A selection of the domains of a plane model that lie in a rectangle."""
    return [v for v in within(tag, (*low, 0), (*high, 0)) if '"zm' not in v]


def test_resonances_with_a_wave_vector_between_the_cells(tmp_path, monkeypatch):
    """An empty cell rings at c |k + G| / (2 pi), with every G that fits into the cell in whole waves."""
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path / "work")
    ends = {"left": ((0, 0), (0, 10)), "right": ((10, 0), (10, 10)), "below": ((0, 0), (10, 0)),
            "above": ((0, 10), (10, 10))}
    out = read(tmp_path, drawing(rectangle("r1", (0, 0), (10, 10)), field="outofplane"),
               *(edges(name, *at) for name, at in ends.items()),
               material("air", "all()", relpermittivity="1"),
               ['model.param().set("q", "2*pi/10[mm]");'],
               *(condition(f"pc{i}", "PeriodicCondition", f'named("{on}")', 1, PeriodicType="Floquet",
                           kFloquet=["0.3*q", "0.2*q", "0"]) for i, on in enumerate(ends)),
               eigen(shift="15[GHz]", neigsactive=True, neigs=3), band=(6e9, 27e9))
    d = out.description
    assert d["boundaries"]["phase"] == {"x": 108, "y": 72} and d["resonances"] == {}
    studio.run(d, tmp_path)
    found = sorted(r["frequency_hz"] for r in studio.results(tmp_path)["rings"])
    exact = sorted(29.9792458e9 * np.hypot(.3 + m, .2 + n) for m, n in ((0, 0), (-1, 0), (0, -1)))
    assert found == pytest.approx(exact, rel=3e-3)


def open_box(*more, sides=("left", "right", "below", "above"), field="outofplane", glass=True) -> tuple:
    """A plane model of 180 mm by 240 mm, open all around, whose right half is glass: conditions sctr0 to sctr3
    on its sides, and what ``more`` sets, in front of a study at 10 GHz."""
    ends = {"left": ((0, 0), (0, 240)), "right": ((180, 0), (180, 240)), "below": ((0, 0), (180, 0)),
            "above": ((0, 240), (180, 240))}
    return (drawing(rectangle("r1", (0, 0), (180, 240)), rectangle("r2", (90, 0), (180, 240)), field=field),
            *(edges(name, *at) for name, at in ends.items()), flat("half", (90, 0), (180, 240)),
            material("air", "all()", relpermittivity="1"),
            *([material("glass", 'named("half")', relpermittivity="2.25")] if glass else []),
            *(condition(f"sctr{k}", "Scattering", f'named("{on}")', 1) for k, on in enumerate(sides)),
            *more, study("10[GHz]"))


def enters(tag, kind, **settings) -> list:
    """A field that comes in through the sides of the condition ``tag``."""
    return [f'{E}.feature("{tag}").set("{k}", {java(v)});'
            for k, v in {"IncidentField": kind, **settings}.items()]


@pytest.mark.parametrize("field, lit", [("outofplane", ("0", "0", "1")), ("inplane", ("0", "1", "0"))])
def test_a_beam_through_an_open_side_falls_on_glass(tmp_path, monkeypatch, field, lit):
    """Straight on, where glass sends back ((n - 1) / (n + 1))^2 of a wide beam."""
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    out = read(tmp_path, *open_box(enters("sctr0", "GaussianBeam", w0="50[mm]", Eg0=lit), field=field))
    d = out.description
    beam, = d["sources"]
    assert (beam["type"], beam["axis"], beam["direction"], beam["uniform"]) == ("gaussian_beam", "x", "+", "z")
    assert beam["waist"] == 50 and beam["polarization"] == ("z" if field == "outofplane" else "y")
    assert beam["center"][0] + beam["focus"] == pytest.approx(0) and beam["center"][1] == 120
    built = spec.build(d)
    assert not built.warnings
    data = backend.run(built.sim, task_name="beam", verbose=False)
    power = {m["name"]: float(data[m["name"]].flux.values[0]) for m in d["monitors"] if m["type"] == "flux"}
    assert power["reflected"] == pytest.approx(-0.04, abs=0.002)
    assert power["through x+"] == pytest.approx(0.96, abs=0.01)
    assert abs(power["through y-"]) + abs(power["through y+"]) < 0.005


def test_a_beam_at_an_angle_from_a_point_of_reference(tmp_path):
    """The waist is 30 mm behind the point of reference along a beam that comes down at 20 degrees."""
    lean = np.radians(20)
    way = ("sin(20[deg])", "emw.ny*(-cos(20[deg]))", "0")
    beam = [*enters("sctr3", "GaussianBeam", w0="40[mm]", p0="30[mm]", inputQuantity="Power", kdir=way,
                    Eg0NN=("0", "0", "1")),
            f'{E}.feature("sctr3").create("rpnt1", "ReferencePoint", 0);',
            f'{E}.feature("sctr3").feature("rpnt1").set("refPosDefinition", "UserDefined");',
            f'{E}.feature("sctr3").feature("rpnt1").set("refPos", {java(("60[mm]", "200[mm]", "0"))});']
    d = read(tmp_path, *open_box(beam, glass=False)).description
    got, = d["sources"]
    assert (got["axis"], got["direction"], got["towards"]) == ("y", "-", "x")
    assert got["angle"] == pytest.approx(20) and got["polarization"] == "z"
    waist = np.add(got["center"][:2], got["focus"] * np.array([np.sin(lean), -np.cos(lean)]))
    assert waist == pytest.approx([60 + 30 * np.sin(lean), 200 - 30 * np.cos(lean)], abs=1e-3)
    assert got["center"][1] > 240                                # it starts outside of the model
    spec.build(d)


def test_a_field_all_over_a_side_is_a_plane_wave_and_a_port_that_listens_a_monitor(tmp_path):
    listens = condition("port1", "Port", 'named("right")', 1, PortType="Numeric", PortExcitation="off")
    d = read(tmp_path, *open_box(enters("sctr0", "EField", E0i=("0", "0", "1")), listens,
                                 sides=("left", "below", "above"))).description
    wave, = d["sources"]
    assert [wave[k] for k in ("type", "axis", "direction", "polarization")] == ["plane_wave", "x", "+", "z"]
    assert wave["position"] < 0 and not d.get("ports")
    assert {"reflected", "port 1", "field"} <= {m["name"] for m in d["monitors"]}
    spec.build(d)


def _bell(at="120[mm]", waist="50[mm]", field="exp(-((y-{})/{})^2)") -> list:
    """A port on the left side that gives its field itself."""
    return condition("port1", "Port", 'named("left")', 1, E0=["0", "0", field.format(at, waist)])


def test_a_port_with_a_field_of_its_own_is_a_beam(tmp_path):
    """As the beam of an open side with the same waist in its middle; a field that is even is a plane wave."""
    rest = ("right", "below", "above")
    d = read(tmp_path, *open_box(_bell(), sides=rest)).description
    assert d["sources"] == read(tmp_path, *open_box(enters(
        "sctr0", "GaussianBeam", w0="50[mm]", Eg0=("0", "0", "1")))).description["sources"]
    d = read(tmp_path, *open_box(_bell("80.3[mm]", "31[mm]"), sides=rest)).description
    beam, = d["sources"]
    assert beam["waist"] == pytest.approx(31) and beam["center"][1] == pytest.approx(80.3)
    assert "ports" not in d and {m["name"] for m in d["monitors"]} >= {"reflected", "through x+"}
    even = read(tmp_path, *open_box(_bell(field="2"), sides=rest)).description
    assert even["sources"][0]["type"] == "plane_wave"
    for field in ("exp(-abs(y-{})/{})", "sin(pi*y/(2*{}))"):
        with pytest.raises(migrate.NotSupported, match="neither even nor that of a Gaussian beam"):
            read(tmp_path, *open_box(_bell(field=field), sides=rest))
    read(tmp_path, *open_box(_bell() + [f'{E}.feature("port1").set("beta", "emw.k");'], sides=rest))
    with pytest.raises(migrate.NotSupported, match="its propagation constant is not that of a wave straight"):
        read(tmp_path, *open_box(_bell() + [f'{E}.feature("port1").set("beta", "0.9*emw.k");'], sides=rest))
    off = [f'{E}.feature("port1").set("PortExcitation", "off");']
    with pytest.raises(migrate.NotSupported, match="a field of its own that only listens"):
        read(tmp_path, *open_box(_bell() + off, sides=rest))


def test_a_beam_through_a_slanted_layer(tmp_path, monkeypatch):
    """A layer of 3 mm on a line at 45 degrees through the model, against the formula for a plate, taken over
    the directions in the beam: a waist of 40 mm with a wave of 30 mm."""
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    size, eps, thick = 180, 6.0, 3.0
    ends = {"left": ((0, 0), (0, size)), "right": ((size, 0), (size, size)), "below": ((0, 0), (size, 0)),
            "above": ((0, size), (size, size))}
    parts = [drawing(rectangle("r1", (0, 0), (size, size)), made(
        G, "pol1", "Polygon", source="vectors", x=f"0 {size} {size}", y=f"0 0 {size}"), field="outofplane"),
        *(edges(name, *at) for name, at in ends.items()),
        edges("whole", (0, 0), (size, size)), material("air", "all()", relpermittivity="1"),
        [f'{C}.selection().create("slant", "Difference");', f'{C}.selection("slant").set("entitydim", "1");',
         f'{C}.selection("slant").set("add", "whole");',
         f'{C}.selection("slant").set("subtract", {java(["left", "right", "below", "above"])});'],
        *(condition(f"sctr{k}", "Scattering", f'named("{on}")', 1) for k, on in enumerate([*ends][1:])),
        condition("trans1", "TransitionBoundaryCondition", 'named("slant")', 1, d=f"{thick}[mm]",
                  epsilonr_mat="userdef", murbnd_mat="userdef", sigmabnd_mat="userdef", epsilonr=f"{eps}"),
        _bell("90[mm]", "40[mm]"), study("10[GHz]")]
    d = read(tmp_path, *parts).description
    layer, = (o for o in d["objects"] if o["material"] == "trans1")
    there = np.array(layer["vertices"])
    assert np.ptp(there @ [-1, 1]) / np.sqrt(2) == pytest.approx(thick, rel=1e-6)
    assert there.min() < 0 and there.max() > size                        # on into the absorber
    data = backend.run(spec.build(d).sim, task_name="slanted", verbose=False)
    power = {m["name"]: float(data[m["name"]].flux.values[0]) for m in d["monitors"] if m["type"] == "flux"}

    k = 2 * np.pi * 10e9 / 299792458e3
    lean = np.linspace(-0.5, 0.5, 1001)
    strength = np.exp(-(k * np.sin(lean) * 40 / 2) ** 2 * 2) * np.cos(lean)
    along = k * np.sin(lean + np.pi / 4)
    out, in_it = np.sqrt(k**2 - along**2), np.sqrt(eps * k**2 - along**2)
    r, turn = (out - in_it) / (out + in_it), np.exp(-2j * in_it * thick)
    back = np.abs(r * (1 - turn) / (1 - r**2 * turn)) ** 2
    back = float((back * strength).sum() / strength.sum())
    assert 0.2 < back < 0.8
    assert power["through x+"] == pytest.approx(1 - back, abs=0.01)
    assert abs(power["through y-"] + power["through y+"]) == pytest.approx(back, abs=0.01)


@pytest.mark.parametrize("more, why", [
    ([enters(f"sctr{k}", "EField", E0i=("0", "0", "1")) for k in (0, 1)], "beside another source"),
    ([enters("sctr0", "EField", E0i=("0", "0", "1"), kdir=("cos(0.3)", "sin(0.3)", "0"))], "at an angle"),
    ([enters("sctr0", "EField", E0i=("0", "0", "1"), kdir=("-1", "0", "0"))], "from another side"),
    ([enters("sctr0", "EField", E0i=("0", "1", "1"))], "not along one of the axes"),
    ([enters("sctr0", "EField", E0i=("0", "0", "exp(-(y/10[mm])^2)"))], "the side cut off"),
    ([enters("sctr0", "EField", E0i=("0", "0", "sin(pi*y/240[mm])"))], "neither even nor that of a Gaussian"),
    ([enters("sctr0", "HField", H0i=("0", "0", "1"))], "by its electric field"),
    ([enters("sctr0", "GaussianBeam", Eg0=("0", "0", "1"))], "without a waist")])
def test_fields_from_an_open_side_that_are_refused(tmp_path, more, why):
    with pytest.raises(migrate.NotSupported, match=why):
        read(tmp_path, *open_box(*more))


def steps(*kinds) -> list:
    """A study of steps, each ``(type, settings)``."""
    return ['model.study().create("std1");', *(
        v for n, (kind, settings) in enumerate(kinds)
        for v in made('model.study("std1")', f"step{n}", kind, **settings))]


def test_a_mode_analysis_of_a_cross_section(tmp_path):
    """A hollow guide filled with two materials, one of them on half of its height, whose first mode has a
    closed form: the field of a guide whose walls are 22.86 mm apart, TE10, in layers."""
    a, b = 22.86, 10.16
    parts = (drawing(rectangle("r1", (0, 0), (a, b))), material("air", "all()", relpermittivity="2.25"))
    d = read(tmp_path, *parts, steps(("ModeAnalysis", {"modeFreq": "10[GHz]", "neigs": 2, "shift": "1.3"}))
             ).description
    assert d["modes"] == {"axis": "z", "number": 2, "near_index": 1.3}
    assert not {"ports", "drive", "sources", "resonances"} & set(d)
    studio.run(d, tmp_path)
    first = studio.results(tmp_path)["modes"]["modes"][0]
    k0 = 2 * np.pi * 10e9 / 299792458e3
    assert first["index"][0] == pytest.approx(np.sqrt(2.25 - (np.pi / a / k0) ** 2), rel=2e-3)
    out = read(tmp_path, *parts, steps(("ModeAnalysis", {"neigs": 2})))
    assert out.description["frequency"]["max"] == 1 and "gives no frequency" in str(out.report)
    assert out.description["modes"] == {"axis": "z", "number": 2}
    out = read(tmp_path, *parts, steps(("ModeAnalysis", {})), band=(8e9, 9e9))
    assert out.description["frequency"]["max"] == 9
    with pytest.raises(NotImplementedError, match="not a plane cross-section"):
        read(tmp_path, start(), block("blk1", (0, 0, 0), (a, b, 9)),
             material("air", "all()", relpermittivity="1"), steps(("ModeAnalysis", {})))


def silver(**looked_for) -> tuple:
    """Air over a metal at 400 nm, with a port for the wave along its surface at each end."""
    ends = {"left": ((0, -1400), (0, 1000)), "right": ((1500, -1400), (1500, 1000))}
    return (drawing(rectangle("r1", (0, 0), (1500, 1000)), rectangle("r2", (0, -1400), (1500, 0)), unit="nm"),
            *(edges(tag, *at) for tag, at in ends.items()), flat("below", (0, -1400), (1500, 0)),
            material("air", "all()", relpermittivity="1"),
            material("metal", 'named("below")', relpermittivity="-4.4223-0.21035*j"),
            *(condition(f"port{n}", "Port", f'named("{tag}")', 1, PortType="Numeric", PortName=str(n),
                        PortExcitation="on" if n == 1 else "off") for n, tag in enumerate(ends, 1)),
            steps(*(("BoundaryModeAnalysis", {"PortName": str(n), "modeFreq": "749.48[THz]", **looked_for})
                    for n in (1, 2)), ("Frequency", {"plist": "749.48[THz]"})))


def test_a_port_on_the_mode_that_the_study_looks_for(tmp_path):
    """A wave bound to a metal has an index above those that counting looks through."""
    d = read(tmp_path, *silver(shift="1.1")).description
    exact = np.sqrt((-4.4223 + 0.21035j) / (-3.4223 + 0.21035j)).real
    assert [p["near_index"] for p in d["ports"]] == pytest.approx([exact] * 2, abs=0.03)
    assert d["mesh"]["one_cell"] == "z" and d["boundaries"]["z"] == ["periodic", "periodic"]
    with pytest.raises(NotImplementedError, match=r"does not say which mode the port .* means.*1\.1"):
        read(tmp_path, *silver())
    with pytest.raises(NotImplementedError, match="is the one that it looks for near the index 1.1"):
        read(tmp_path, *silver(shift="1.1", eigwhich="li"))


@pytest.mark.parametrize("thick, kind, index", [(12, "slow_absorber", 1.23), (40, "pml", 1.05)])
def test_a_thin_film_of_metal_leaves_through_a_slow_absorber(tmp_path, thick, kind, index):
    """The same metal at 290 nm, 0.87 and 2.9 skin depths thick, in air."""
    low, high = (0, -400), (800, 400)
    out = read(tmp_path,
               drawing(rectangle("r1", low, high), rectangle("r2", (0, 0), (800, thick)), unit="nm"),
               edges("left", low, (0, 400)), edges("right", (800, -400), high),
               flat("film", (0, 0), (800, thick)),
               material("air", "all()", relpermittivity="1"),
               material("metal", 'named("film")', relpermittivity="-11.225-1.5705*j"),
               *(condition(f"port{n}", "Port", f'named("{tag}")', 1, PortType="Numeric", PortName=str(n),
                           PortExcitation="on" if n == 1 else "off")
                 for n, tag in enumerate(("left", "right"), 1)),
               steps(*(("BoundaryModeAnalysis", {"PortName": str(n), "modeFreq": "1034[THz]",
                                                 "shift": str(index)})
                       for n in (1, 2)), ("Frequency", {"plist": "1034[THz]"})))
    assert out.description["boundaries"]["x"] == [kind, kind]
    told = [text for text in out.report.remarks if "the sides x-, x+ are a \"slow_absorber\"" in text]
    assert len(told) == (kind == "slow_absorber")


def test_a_port_of_a_usual_guide_needs_no_index(tmp_path):
    def guide(**looked_for):
        return read(tmp_path, drawing(rectangle("r1", (0, 0), (40, 22.86)), field="outofplane"),
                    edges("left", (0, 0), (0, 22.86)), edges("right", (40, 0), (40, 22.86)),
                    material("air", "all()", relpermittivity="1"),
                    *(condition(f"port{n}", "Port", f'named("{tag}")', 1, PortType="Numeric", PortName=str(n),
                                PortExcitation="on" if n == 1 else "off")
                      for n, tag in ((1, "left"), (2, "right"))),
                    steps(("BoundaryModeAnalysis", {"modeFreq": "15[GHz]", **looked_for}),
                          ("Frequency", {"plist": "15[GHz]"}))).description["ports"]

    assert not any("near_index" in p for p in (*guide(shift="1"), *guide()))
    first, other = guide(shift="0.5")                        # the second mode, TE20, for the first port alone
    assert first["near_index"] == pytest.approx(np.sqrt(1 - (299.792458 / 15 / 22.86) ** 2), abs=0.02)
    assert "near_index" not in other


def test_a_magnetic_material(tmp_path):
    def given(**settings):
        return read(tmp_path, drawing(rectangle("r1", (0, 0), (40, 20)), field="outofplane"),
                    edges("left", (0, 0), (0, 20)), material("core", "all()", **settings),
                    condition("port1", "Port", 'named("left")', 1, PortType="Rectangular"),
                    study("10[GHz]")).description

    (core,) = given(relpermittivity="9", relpermeability="2-0.1*j")["materials"].values()
    assert core == {"permittivity": 9, "permeability": 2, "magnetic_loss_tangent": 0.05}
    with pytest.raises(NotImplementedError, match="a relative permeability of -2"):
        given(relpermittivity="9", relpermeability="-2")


@pytest.mark.parametrize("flat_one", [False, True])
def test_a_short_current_at_a_point(tmp_path, flat_one):
    if flat_one:
        shapes, field, at = (made(G, "pt1", "Point", p=["4", "7"]),), "outofplane", (4, 7)
        parts = (drawing(rectangle("r1", (0, 0), (40, 20)), *shapes, field=field),
                 [v for v in within("spot", (*at, 0), (*at, 0), 0) if '"zm' not in v])
    else:
        at = (4, 7, 2)
        parts = (start(), block("blk1", (0, 0, 0), (40, 20, 10)),
                 made(G, "pt1", "Point", p=[str(v) for v in at]), within("spot", at, at, 0))
    rest = (material("air", "all()", relpermittivity="1"), study("10[GHz]"))
    d = read(tmp_path, *parts, condition("epd1", "ElectricPointDipole", 'named("spot")', 0,
                                         pI=["0", "0", "1[A*m]"]), *rest).description
    (source,) = d["sources"]
    assert source["type"] == "dipole" and source["polarization"] == "z"
    assert source["center"][:2] == pytest.approx(at[:2])
    with pytest.raises(NotImplementedError, match="not along x, y or z"):
        read(tmp_path, *parts, condition("epd1", "ElectricPointDipole", 'named("spot")', 0,
                                         pI=["0", "1[A*m]", "1[A*m]"]), *rest)


def test_a_magnetic_wall_that_no_side_of_the_box_can_be(tmp_path):
    """The rim of a round cross-section: the side of the box lies beyond it."""
    with pytest.raises(NotImplementedError, match="a magnetic wall that is not on a side of the box"):
        read(tmp_path, drawing(made(G, "c1", "Circle", r="20")),
             material("air", "all()", relpermittivity="1"),
             condition("pmc1", "PerfectMagneticConductor", "all()", 1), steps(("ModeAnalysis", {})))
