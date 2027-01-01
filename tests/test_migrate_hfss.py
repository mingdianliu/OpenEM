# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""HFSS designs as descriptions, from small PyAEDT scripts written here: against descriptions made by hand,
and the eigenmode of a cavity against its formula.

Bodies are cut with Gmsh, so these tests are left out where it is missing."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from openem import migrate, resonance, rf, spec
from openem.migrate import pyaedt
from openem.migrate.__main__ import main
from openem.migrate.hfss import HfssError, _Drawing, _Values
from openem.migrate.hfss_design import Design, Step
from openem.migrate.report import Report
from openem.migrate.script import ScriptError
from openem.migrate.solids import Solids

pytest.importorskip("gmsh")

C0 = 299_792_458.0
SWEEP = ('setup = hfss.create_setup("Setup1")\n'
         'setup.create_frequency_sweep(unit="GHz", start_frequency=8, stop_frequency=12, '
         'num_of_freq_points=41)')


def script(tmp_path, *lines, unit="mm", solution="Modal", sweep=SWEEP):
    path = tmp_path / "design.py"
    path.write_text("\n".join([
        "import os", "from ansys.aedt.core import Hfss",
        "from ansys.aedt.core.generic.constants import Axis, Plane",
        f'hfss = Hfss(solution_type="{solution}", design="small", non_graphical=True)',
        f'hfss.modeler.model_units = "{unit}"', *lines, sweep, "hfss.analyze()", "hfss.save_project()",
        "data = hfss.post.get_solution_data()", "data.plot()", "hfss.release_desktop()"]), encoding="utf-8")
    return path


def read(tmp_path, *lines, **more):
    given = {k: more.pop(k) for k in ("partial", "band", "materials", "study") if k in more}
    return migrate.read(script(tmp_path, *lines, **more), **given)


def refused(tmp_path, *lines, **more) -> str:
    """What the report says is not supported."""
    with pytest.raises(migrate.NotSupported) as e:
        read(tmp_path, *lines, **more)
    return "\n".join(f"{what}: {how}" for what, _, how in e.value.report.missing)


def volume(objects, name) -> float:
    o = next(o for o in objects if o["name"] == name)
    return float(np.prod(o["size"]))


# -- whole designs ------------------------------------------------------------------------------------

STRIP = '''
hfss["w"] = "1.5mm"
hfss["h"] = "0.8 mm"
hfss["long"] = "4*w + 4mm"
board = hfss.modeler.create_box(["-long/2", -6, 0], ["long", 12, "h"], name="board", material="FR4_epoxy")
ground = hfss.modeler.create_rectangle("XY", ["-long/2", -6, 0], ["long", 12], name="ground")
line = hfss.modeler.create_rectangle(Plane.XY, ["-long/2", "-w/2", "h"], ["long", "w"], name="line")
air = hfss.modeler.create_box([-9, -8, -3], [18, 16, 10], name="air")
hfss.assign_perfecte_to_sheets([ground.name, "line"])
hfss.assign_radiation_boundary_to_objects(air)
for n, x in enumerate(["-long/2", "long/2"]):
    feed = hfss.modeler.create_rectangle("YZ", [x, "-w/2", 0], ["w", "h"], name=f"feed{n + 1}")
    hfss.lumped_port(feed, integration_line=[[x, 0, 0], [x, 0, "h"]], impedance=50, name=f"P{n + 1}")
'''


def test_a_microstrip_line(tmp_path):
    out = read(tmp_path, STRIP)
    d = out.description
    assert (d["title"], d["unit"]) == ("small", "mm")
    assert d["frequency"] == {"min": 8, "max": 12, "points": 41, "unit": "GHz"}
    assert d["materials"] == {"fr4_epoxy": {"permittivity": 4.4, "loss_tangent": 0.02}}
    assert [o["name"] for o in d["objects"]] == ["board", "metal 1", "metal 2"]
    board, *plates = d["objects"]
    assert board == {"name": "board", "shape": "box", "center": [0, 0, 0.4], "size": [10, 12, 0.8],
                     "material": "fr4_epoxy"}
    assert sorted((p["center"][2], *p["size"]) for p in plates) == [(0, 10, 12, 0), (0.8, 10, 1.5, 0)]
    assert d["ports"] == [
        {"name": f"P{n}", "center": [x, 0, 0.4], "size": [0, 1.5, 0.8], "voltage_axis": "z", "impedance": 50}
        for n, x in ((1, -5), (2, 5))]
    assert d["drive"] == ["P1", "P2"]                        # the whole matrix, as HFSS gives it
    assert d["domain"] == {"center": [0, 0, 2], "size": [18, 16, 10]}
    assert d["boundaries"] == dict.fromkeys("xyz", ["pml", "pml"])
    assert out.report.missing == [] and "not in the file" in str(out.report)
    spec.build(d)


GUIDE = '''
a, b, t = 22.86, 10.16, 2
def iris(z, gap):
    """Two halves, one the image of the other."""
    half = hfss.modeler.create_box([-a / 2, -b / 2, z - t / 2], [(a - gap) / 2, b, t], name="iris",
                                   material="copper")
    half.mirror([0, 0, 0], [1, 0, 0], duplicate=True)
guide = hfss.modeler.create_box([-a / 2, -b / 2, -30], [a, b, 60], name="guide", material="vacuum")
for z, gap in zip([-10, 10], [12, 14]):
    iris(z, gap)
for n, z in enumerate((-30, 30)):
    face = hfss.modeler.get_faceid_from_position([0, 0, z], assignment="guide")
    hfss.wave_port(face, name="P" + str(n + 1), renormalize=False)
'''


def test_a_waveguide_with_irises(tmp_path):
    d = read(tmp_path, GUIDE).description
    boxes = {(*np.round(o["center"], 9), *np.round(o["size"], 9)) for o in d["objects"]}
    want = {(s * (22.86 + gap) / 4, 0, z, (22.86 - gap) / 2, 10.16, 2) for z, gap in ((-10, 12), (10, 14))
            for s in (-1, 1)}
    assert boxes == {tuple(np.round(w, 9)) for w in want}
    assert {o["material"] for o in d["objects"]} == {"copper"}
    assert d["materials"] == {"copper": {"conductivity": 5.8e7}}
    assert d["boundaries"] == {"x": ["pec", "pec"], "y": ["pec", "pec"], "z": ["pml", "pml"]}
    assert d["ports"] == [
        {"name": n, "type": "wave", "center": [0, 0, z], "size": [22.86, 10.16, 0], "direction": way,
         "impedance": 50} for n, z, way in (("P1", -30, "+"), ("P2", 30, "-"))]
    spec.build(d)
    assert "to the mode of the port" not in str(read(tmp_path, GUIDE).report)
    told = str(read(tmp_path, GUIDE.replace(", renormalize=False", "")).report)
    assert told.count("HFSS refers its S-parameters to 50 ohm, and OpenEM to the mode of the port") == 2


def test_the_lowest_mode_of_a_cavity(tmp_path, monkeypatch):
    """TE101 of a box of 20 x 8 x 24 mm with perfect walls: f = c/2 sqrt(1/a^2 + 1/d^2)."""
    a, b, d = 20.0, 8.0, 24.0
    f0 = C0 / 2e9 * 1e3 * math.hypot(1 / a, 1 / d)           # in GHz
    setup = f'setup = hfss.create_setup("S", MinimumFrequency="{0.9 * f0:.3f}GHz", NumModes=1)'
    out = read(tmp_path, f"hfss.modeler.create_box([0, 0, 0], [{a}, {b}, {d}], name='hollow')",
               solution="Eigenmode", sweep=setup)
    desc = out.description
    assert desc["resonances"] == {} and "drive" not in desc and "objects" in desc
    assert desc["frequency"]["min"] == pytest.approx(0.9 * f0, abs=1e-3)
    assert desc["frequency"]["max"] == pytest.approx(1.35 * f0, abs=2e-3)
    desc["mesh"]["cells_per_wavelength"] = 24
    pytest.importorskip("xarray")
    from openem.nb import backend

    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    data = backend.run(spec.build(desc).sim, task_name="cavity", verbose=False)
    found = resonance.heard(data, (0.9e9 * f0, 1.35e9 * f0))
    assert len(found) == 1 and found.freq[0] / 1e9 == pytest.approx(f0, rel=3e-3)


# -- materials and conditions -------------------------------------------------------------------------

BOX = 'hfss.modeler.create_box([0, 0, 0], [20, 10, 30], name="room")'


def test_materials_of_the_script(tmp_path):
    made = '''
m = hfss.materials.add_material("Foam")
m.permittivity = 1.2
m.dielectric_loss_tangent = "0.003"
m.mass_density = 30
n = hfss.materials.add_material("wet")
n.permittivity = 20
n.conductivity = 2.5
hfss.modeler.create_box([2, 2, 2], [4, 4, 4], name="one", material="Foam")
hfss.modeler.create_box([8, 2, 2], [4, 4, 4], name="two", material="wet")
hfss.modeler.create_box([14, 2, 2], [4, 4, 4], name="three", material="ceramic")
'''
    d = read(tmp_path, BOX, made, materials={"Ceramic": {"permittivity": 9.5}}).description
    assert d["materials"] == {"foam": {"permittivity": 1.2, "loss_tangent": 0.003},
                              "wet": {"permittivity": 20, "conductivity": 2.5},
                              "ceramic": {"permittivity": 9.5}}
    assert {o["name"]: o["material"] for o in d["objects"]} == {"one": "foam", "two": "wet",
                                                                "three": "ceramic"}
    assert "material ceramic: of body three" in refused(tmp_path, BOX, made)


def test_what_lies_on_faces(tmp_path):
    d = read(tmp_path, BOX, '''
hfss.modeler.create_rectangle("XY", [2, 2, 5], [6, 4], name="film")
hfss.modeler.create_rectangle("XY", [2, 2, 15], [6, 4], name="foil")
hfss.assign_impedance_to_sheet("film", resistance=100, name="r")
hfss.assign_finite_conductivity(assignment="foil", material="silver", use_thickness=True, thickness="17um")
hfss.assign_perfecth_to_sheets(hfss.modeler["room"].bottom_face_x)
hfss.assign_radiation_boundary_to_faces([hfss.modeler["room"].top_face_z])
''').description
    assert d["boundaries"] == {"x": ["pmc", "pec"], "y": ["pec", "pec"], "z": ["pec", "pml"]}
    assert d["materials"] == {"r": {"sheet_resistance": 100},
                              "silver": {"conductivity": 6.1e7, "thickness": 0.017}}
    assert {o["center"][2]: o["material"] for o in d["objects"]} == {5: "r", 15: "silver"}
    spec.build({**d, "ports": [], "resonances": {}})


@pytest.mark.parametrize("ohm", (50, 377))
@pytest.mark.parametrize("where", ("end", "middle"))
def test_a_resistance_in_a_waveguide(tmp_path, monkeypatch, where, ohm):
    """A guide that ends in a wall of R ohm per square reflects (R - Z) / (R + Z), with the impedance Z of its
    mode; a film across its middle reflects -Z / (2 R + Z) and lets 2 R / (2 R + Z) through."""
    guide = ['g = hfss.modeler.create_box([0, 0, 0], [22.86, 10.16, 30], name="g")',
             'hfss.wave_port(g.bottom_face_z, name="P", renormalize=False)']
    if where == "end":
        guide += [f"hfss.assign_impedance_to_sheet(g.top_face_z, resistance={ohm})"]
    else:
        guide += ['hfss.modeler.create_rectangle("XY", [0, 0, 15], [22.86, 10.16], name="film")',
                  f'hfss.assign_impedance_to_sheet("film", resistance={ohm})',
                  'hfss.wave_port(g.top_face_z, name="Q", renormalize=False)']
    sweep = SWEEP.replace("start_frequency=8", "start_frequency=9").replace("=41", "=7")
    d = read(tmp_path, *guide, sweep=sweep).description
    d["mesh"]["cells_per_wavelength"], d["drive"] = 40, "P"
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    b = spec.build(d)
    data = rf.solve(b.sim, b.ports, b.freqs, drive=b.drive, task_name="port", verbose=False)
    z = 376.73 / np.sqrt(1 - (C0 / 0.04572 / np.asarray(b.freqs)) ** 2)
    want = (ohm - z) / (ohm + z) if where == "end" else -z / (2 * ohm + z)
    np.testing.assert_allclose(np.abs(data.s_param("P", "P")), np.abs(want), atol=0.01)
    if where == "middle":
        np.testing.assert_allclose(np.abs(data.s_param("Q", "P")), 1 + want, atol=0.01)


def test_lumped_elements(tmp_path):
    plates = '''
hfss.modeler.create_box([2, 2, 4], [12, 6, 1], name="low", material="pec")
hfss.modeler.create_box([2, 2, 7], [12, 6, 1], name="high", material="pec")
hfss.modeler.create_rectangle("X", [2, 4, 5], [2, 2], name="feed")
hfss.modeler.create_rectangle("YZ", [14, 4, 5], [2, 2], name="load")
hfss.lumped_port("feed", integration_line=Axis.Z, name="P")
'''
    d = read(tmp_path, BOX, plates, 'hfss.assign_lumped_rlc_to_sheet("load", start_direction="Z", name="L", '
             'rlc_type="Serial", resistance=75, inductance=2e-9)').description
    assert d["elements"] == [{"name": "L", "center": [14, 5, 6], "size": [0, 2, 2], "voltage_axis": "z",
                              "resistance": 75, "inductance": 2e-9}]
    spec.build(d)
    both = read(tmp_path, BOX, plates, 'hfss.assign_lumped_rlc_to_sheet("load", name="L", resistance=75, '
                'capacitance=1e-12)').description["elements"][0]
    assert both["connection"] == "parallel" and both["capacitance"] == 1e-12
    across = 'hfss.assign_lumped_rlc_to_sheet("load", start_direction=Axis.X, resistance=75)'
    assert "its line runs along x" in refused(tmp_path, BOX, plates, across)


def test_a_line_from_plus_to_minus_is_said(tmp_path):
    out = read(tmp_path, STRIP.replace('[[x, 0, 0], [x, 0, "h"]]', '[[x, 0, "h"], [x, 0, 0]]'))
    assert str(out.report).count("counts along -z") == 2


def test_open_space_and_regions(tmp_path):
    ball = 'hfss.modeler.create_sphere([0, 0, 0], 5, name="ball", material="pec")'
    d = read(tmp_path, ball, 'hfss.create_open_region("10GHz")').description
    assert d["domain"]["size"] == pytest.approx([10 + C0 / 1e10 / 2 * 1e3] * 3)
    assert d["boundaries"]["x"] == ["pml", "pml"] and d["mesh"]["conformal"] is True
    d = read(tmp_path, ball, "hfss.modeler.create_region(50, 'Percentage Offset')").description
    assert d["domain"]["size"] == pytest.approx([20] * 3) and d["boundaries"]["x"] == ["pec", "pec"]
    some = "hfss.modeler.create_air_region(x_pos=1, z_neg=3, is_percentage=False)"
    d = read(tmp_path, ball, some).description
    assert d["domain"] == {"center": pytest.approx([0.5, 0, -1.5]), "size": pytest.approx([11, 10, 13])}


def test_space_that_no_body_fills_is_a_conductor(tmp_path):
    d = read(tmp_path, 'hfss.modeler.create_box([0, 0, 0], [10, 10, 10], name="one")',
             'hfss.modeler.create_box([10, 0, 0], [10, 5, 10], name="two")').description
    assert d["background"] if "background" in d else True
    (block,) = d["objects"]
    assert (block["center"], block["size"], block["material"]) == ([15, 7.5, 5], [10, 5, 10], "pec")


# -- bodies that meet ---------------------------------------------------------------------------------

def test_bodies_that_overlap(tmp_path):
    two = ('hfss.modeler.create_box([2, 2, 2], [6, 4, 4], name="chip", material="FR4_epoxy")',
           'hfss.modeler.create_box([6, 2, 2], [6, 4, 4], name="pin", material="copper")')
    assert "bodies chip and pin: they overlap in part" in refused(tmp_path, BOX, *two)
    d = read(tmp_path, BOX, *two, "hfss.change_material_override()").description
    sizes = {o["name"]: volume(d["objects"], o["name"]) for o in d["objects"]}
    assert sum(v for n, v in sizes.items() if n.startswith("pin")) == pytest.approx(96)
    assert sum(v for n, v in sizes.items() if n.startswith("chip")) == pytest.approx(64)


def test_a_body_in_another_one_counts(tmp_path):
    """Whatever their order in the script."""
    core = 'hfss.modeler.create_box([4, 4, 4], [2, 2, 2], name="core", material="copper")'
    coat = 'hfss.modeler.create_box([2, 2, 2], [6, 6, 6], name="coat", material="FR4_epoxy")'
    d = read(tmp_path, core, coat, BOX).description
    assert [o["name"] for o in d["objects"]] == ["coat", "core"]
    assert d["domain"]["size"] == [20, 10, 30]


# -- the drawing --------------------------------------------------------------------------------------

def drawn(*steps) -> dict:
    """``{body: (volume or area, low corner, high corner)}`` after steps, and what was refused."""
    report, out = Report(), {}
    with Solids() as s:
        rows = [Step(kind, body, args, f"step {n}") for n, (kind, body, args) in enumerate(steps)]
        for name, body in _Drawing(s, _Values(Design(variables={"w": "2mm"})), report).draw(rows).items():
            shape = s.shape(body)
            parts = shape.domains or shape.faces
            low = np.min([p["low"] for p in parts], axis=0)
            high = np.max([p["high"] for p in parts], axis=0)
            out[name] = sum(p["measure"] for p in parts), low.round(6).tolist(), high.round(6).tolist()
    return {**out, "refused": [e[2] for e in report.missing]}


O = (0, 0, 0)


@pytest.mark.parametrize("step, measure, low, high", (
    (("box", {"origin": ("w", 0, 0), "size": ("-w", 3, "1cm")}), 60, [0, 0, 0], [2, 3, 10]),
    (("cylinder", {"origin": O, "axis": "x", "radius": 1, "height": -5}), 5 * math.pi, [-5, -1, -1],
     [0, 1, 1]),
    (("cone", {"origin": O, "axis": "z", "bottom": 2, "top": 1, "height": 3}), 7 * math.pi, [-2, -2, 0],
     [2, 2, 3]),
    (("cone", {"origin": O, "axis": "z", "bottom": 2, "top": 1, "height": -3}), 7 * math.pi, [-2, -2, -3],
     [2, 2, 0]),
    (("sphere", {"origin": (1, 0, 0), "radius": "w"}), 32 / 3 * math.pi, [-1, -2, -2], [3, 2, 2]),
    (("torus", {"origin": O, "axis": "z", "major": 4, "minor": 1}), 8 * math.pi**2, [-5, -5, -1], [5, 5, 1]),
    (("rectangle", {"origin": O, "axis": "y", "size": (2, 3)}), 6, [0, 0, 0], [3, 0, 2]),
    (("rectangle", {"origin": O, "axis": "x", "size": (2, -3)}), 6, [0, 0, -3], [0, 2, 0]),
    (("circle", {"origin": (0, 0, 1), "axis": "z", "radius": 2}), 4 * math.pi, [-2, -2, 1], [2, 2, 1]),
    (("polygon", {"points": (O, (4, 0, 0), (0, 3, 0))}), 6, [0, 0, 0], [4, 3, 0]),
    (("strip", {"points": (O, (0, 0, 0), (10, 0, 0), (10, 10, 0)), "width": 2, "height": 1}), 40,
     [0, -1, -0.5], [11, 10, 0.5]),
    (("strip", {"points": (O, (10, 0, 0)), "width": 2, "height": 1, "across": "y"}), 20, [0, -0.5, -1],
     [10, 0.5, 1]),
    (("strip", {"points": (O, (10, 0, 0)), "width": 2, "height": 1}), 20, [0, -1, -0.5], [10, 1, 0.5])))
def test_what_a_step_draws(step, measure, low, high):
    found = drawn((step[0], "a", step[1]))
    assert found["refused"] == []
    assert found["a"][0] == pytest.approx(measure, rel=1e-6)
    np.testing.assert_allclose(found["a"][1:], [low, high], atol=2e-3)


def test_steps_that_change_bodies():
    box = ("box", "a", {"origin": O, "size": (4, 2, 2)})
    hole = ("cylinder", "b", {"origin": (2, 1, -1), "axis": "z", "radius": 0.5, "height": 4})
    found = drawn(box, hole, ("subtract", "a", {"others": ["b"], "keep": False}))
    assert found["a"][0] == pytest.approx(16 - math.pi / 2) and "b" not in found
    found = drawn(box, hole, ("subtract", "a", {"others": ["b"], "keep": True}))
    assert found["b"][0] == pytest.approx(math.pi)
    found = drawn(box, hole, ("intersect", "a", {"others": ["b"], "keep": False}))
    assert found["a"][0] == pytest.approx(math.pi / 2)
    found = drawn(box, ("copy", "b", {"of": "a"}), ("move", "b", {"by": ("2mm", 0, 0)}),
                  ("unite", "a", {"others": ["b"], "keep": False}))
    assert found["a"] == (pytest.approx(24), [0, 0, 0], [6, 2, 2])
    found = drawn(box, ("turn", "a", {"axis": "z", "angle": "90deg"}))
    assert found["a"][1:] == ([-2, 0, 0], [0, 4, 2])
    found = drawn(box, ("mirror", "a", {"at": (-1, 0, 0), "normal": (1, 0, 0)}))
    assert found["a"][1:] == ([-6, 0, 0], [-2, 2, 2])
    sheet = ("rectangle", "s", {"origin": O, "axis": "z", "size": (3, 2)})
    assert drawn(sheet, ("extrude", "s", {"by": (0, 0, "-w")}))["s"][1:] == ([0, 0, -2], [3, 2, 0])
    thicker = ("thicken", "s", {"by": 1, "both": False})
    assert drawn(sheet, thicker)["s"][1:] == ([0, 0, 0], [3, 2, 1])
    for steps, why in (((sheet, ("thicken", "s", {"by": 1, "both": True})), "on both sides"),
                       ((sheet, ("turn", "s", {"axis": "x", "angle": "30deg"}), thicker), "the upper one"),
                       ((("polygon", "s", {"points": (O, (4, 0, 0), (0, 3, 0))}), thicker), "the upper one")):
        assert why in drawn(*steps)["refused"][0]


@pytest.mark.parametrize("step, why", (
    (("box", {"origin": O, "size": (1, 0, 1)}), "without a thickness"),
    (("box", {"origin": O, "size": (1, "q", 1)}), "unknown name 'q'"),
    (("box", {"origin": O, "size": (1, "1mm + 1ohm", 1)}), "1"),
    (("strip", {"points": (O, (1, 0, 1)), "width": 2, "height": 1}), "its line is straight"),
    (("strip", {"points": (O, (1, 0, 0), (1, 1, 0), (1, 1, 1)), "width": 2, "height": 1}), "in one plane"),
    (("move", {"by": O}), "there is no body 'a'")))
def test_steps_that_cannot_be_drawn(step, why):
    (said,) = drawn((step[0], "a", step[1]))["refused"]
    assert why in said


def test_copies_and_names(tmp_path):
    d = read(tmp_path, BOX, '''
post = hfss.modeler.create_cylinder(Axis.Z, [3, 5, 0], 0.5, 30, name="post", material="copper")
post.duplicate_along_line([4, 0, 0], clones=4)
plate = hfss.modeler.create_box([2, 1, 3], [2, 2, 2], name="plate", material="pec")
plate.name = "cap"
hfss.modeler.subtract("cap", [hfss.modeler.create_box([3, 1, 3], [1, 2, 2])], keep_originals=False)
''').description
    posts = [o for o in d["objects"] if o["shape"] == "cylinder"]
    assert sorted(o["center"][0] for o in posts) == [3, 7, 11, 15]
    assert {o["name"] for o in posts} == {"post", "post_1", "post_2", "post_3"}
    assert volume(d["objects"], "cap") == pytest.approx(4)


def test_a_spiral(tmp_path):
    """Four turns of a square spiral: its sides lie ``width + spacing`` apart after every turn."""
    coil = 'line = hfss.modeler.create_spiral(5, 2, 1, turns=4, faces=4, thickness=1, name="coil")'
    path = script(tmp_path, coil, 'hfss["far"] = line.points[-1][0]',
                  'hfss["start"] = f"{line.points[0][0]}mm"')
    design = pyaedt.read(path, Report())
    (step,), points = design.steps, np.array(design.steps[0].args["points"])
    assert step.kind == "strip" and design.made_of == {"coil": "copper"}
    assert design.variables["start"] == "5mm"
    assert design.variables["far"] == points[-1][0] == pytest.approx(-5 - 3 * 3 - 1.5)
    right = points[1::4, 0]                                  # the upper corners of the right sides
    np.testing.assert_allclose(points[:2], [[5, 0, 0], [5, 5, 0]], atol=1e-12)
    np.testing.assert_allclose(np.diff(right), 3, atol=1e-9)
    found = drawn(("strip", "coil", step.args))
    long = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    assert found["refused"] == [] and found["coil"][0] == pytest.approx(2 * long, rel=1e-9)


# -- what is not taken over ---------------------------------------------------------------------------

@pytest.mark.parametrize("line, why", (
    ("hfss.modeler.create_helix('a')", "modeler.create_helix is not known"),
    ("hfss.assign_symmetry('room')", "assign_symmetry is not known"),
    ("hfss.modeler.insert_3d_component('x.a3dcomp')", "insert_3d_component is not known"),
    ("hfss.modeler.create_box([0, 0, 0], [1, 1, 1], colour='red')", "its argument colour is not known"),
    ("hfss.modeler.create_box([0, 0], [1, 1, 1])", "3 numbers are needed"),
    ("hfss.modeler.create_box([0, 0, os.getpid()], [1, 1, 1])", "its origin is not known"),
    ("hfss.modeler.move('nothing', [1, 0, 0])", "there is no body 'nothing'"),
    ("hfss.assign_perfecte_to_sheets(hfss.modeler['room'].faces[3])", "faces is not known"),
    ("hfss.modeler.model_units = 'um'", "the unit changes"),
    ("hfss.assign_finite_conductivity('room')", "neither a material nor a conductivity"),
    ("if os.path.exists('x'):\n    hfss.modeler.create_box([0, 0, 0], [1, 1, 1])", "it depends on something"),
    ("hfss.wave_port(hfss.modeler['room'].top_face_z, deembed=5)", "deembed"),
    ("hfss.assign_impedance_to_sheet('room', resistance=50, reactance=10)", "not a resistance"),
    ("hfss.modeler.rotate('room', 'X', 30)\nr = hfss.modeler.create_rectangle('Z', [1, 1, 20], [3, 3])\n"
     "r.rotate('X', 30)\nhfss.assign_impedance_to_sheet(r, resistance=50)", "curved or slanted"),
    ("hfss.modeler.create_region([1, 2, 3, 4, 5, 6], is_percentage=False)", "create_air_region")))
def test_calls_that_are_not_supported(tmp_path, line, why):
    assert why in refused(tmp_path, BOX, line)


def test_partial_and_impossible_designs(tmp_path):
    out = read(tmp_path, BOX, "hfss.modeler.create_helix('a')", partial=True)
    assert len(out.report.missing) == 1 and out.description["domain"]["size"] == [20, 10, 30]
    with pytest.raises(HfssError, match="says no frequency"):
        read(tmp_path, BOX, sweep="hfss.create_setup('S')")
    with pytest.raises(HfssError, match="0 solution setups"):
        read(tmp_path, BOX, sweep="")
    with pytest.raises(HfssError, match="no solid body"):
        read(tmp_path, 'hfss.modeler.create_rectangle("Z", [0, 0, 0], [1, 1])')
    with pytest.raises(ScriptError, match="draws nothing"):
        read(tmp_path, "pass")
    path = script(tmp_path, BOX)
    path.write_text(path.read_text().replace("Hfss(", 'Hfss(project="old.aedt", '))
    assert "what that held before the script is not read" in str(migrate.read(path).report)
    path = tmp_path / "other.py"
    path.write_text("print('hello')\n")
    with pytest.raises(ScriptError, match="opens no HFSS design"):
        migrate.read(path)
    with pytest.raises(ValueError, match="for COMSOL models"):
        migrate.read(path, numbers="list.txt")


def test_frequencies(tmp_path):
    def band(sweep, **more):
        f = read(tmp_path, BOX, sweep=sweep, **more).description["frequency"]
        return f["min"], f["max"], f["points"]

    assert band('hfss.create_setup("S", Frequency="5GHz")') == (5, 5, 1)
    assert band('s = hfss.create_setup("S")\ns.props["Frequency"] = "5GHz"\n'
                'hfss.create_linear_step_sweep("S", "MHz", 2000, 4000, 100)') == (2, 4, 21)
    assert band('s = hfss.create_setup("S")\nw = s.add_sweep("a")\nw.props["RangeStart"] = "1GHz"\n'
                'w.props["RangeEnd"] = "3GHz"\nw.props["RangeStep"] = "0.5GHz"\nw.update()\n'
                'hfss.create_linear_count_sweep(s, "GHz", 2, 6, 11)') == (1, 6, 11)
    two = ('a = hfss.create_setup("A", Frequency="5GHz")\nb = hfss.create_setup("B", Frequency="7GHz")')
    assert band(two, study=2) == (7, 7, 1)
    assert band(two, band=(1e9, 2e9, 5)) == (1, 2, 5)


def test_from_the_command_line(tmp_path, capsys):
    path = script(tmp_path, BOX, 'hfss.modeler.create_box([2, 2, 2], [4, 4, 4], name="c", material="glass")')
    assert main([str(path)]) == 1
    assert "--material" in capsys.readouterr().out
    out = tmp_path / "out.json"
    assert main([str(path), "--material", "glass=5.5,0.001", "-o", str(out)]) == 0
    assert json.loads(out.read_text())["materials"] == {"glass": {"permittivity": 5.5, "loss_tangent": 0.001}}


# -- layouts ------------------------------------------------------------------------------------------

LAYOUT = '''
import pyedb
edb = pyedb.Edb(edbpath="board.aedb", version="2027.1")
edb.materials.add_conductor_material(name="foil", conductivity=5e7)
edb.materials.add_dielectric_material(name="core", permittivity=3.5, dielectric_loss_tangent=0.002)
edb.stackup.add_layer_top(name="TOP", layer_type="signal", thickness="20um", material="foil")
edb.stackup.add_layer_below(name="CORE", base_layer_name="TOP", layer_type="dielectric", thickness="0.5mm",
                            material="core")
edb.stackup.add_layer_below(name="GND", base_layer_name="CORE", thickness="35um", material="copper")
edb.modeler.create_polygon([[-4e-3, -1e-3], [4e-3, -1e-3], [4e-3, 1e-3], [-4e-3, 1e-3]], layer_name="TOP",
                           net_name="line")
edb.modeler.create_rectangle("GND", "GND", lower_left_point=["-6mm", "-5mm"],
                             upper_right_point=["6mm", "5mm"])
up = edb.excitation_manager.create_point_terminal(x=-3e-3, y=0, layer="TOP", net="line")
down = edb.excitation_manager.create_point_terminal(x=-3e-3, y=0, layer="GND", net="GND")
up.reference_terminal = down
edb.save()
edb.close()
'''
PUT_IN = '''hfss.modeler.insert_layout_component("board.aedb")
hfss.modeler.create_air_region(5, 5, 5, 5, 5, 5, is_percentage=False)
hfss.assign_radiation_boundary_to_objects("Region")'''


def test_a_layout_in_a_design(tmp_path):
    out = read(tmp_path, LAYOUT, PUT_IN)
    d = out.description
    by = {o["name"]: o for o in d["objects"]}
    assert np.allclose(by["CORE_1"]["size"], [12, 10, 0.5])
    assert np.allclose(by["CORE_1"]["center"], [0, 0, 0.285])
    sheets = {o["material"]: o for o in d["objects"] if o["name"] != "CORE_1"}
    assert np.allclose(sheets["foil"]["center"], [0, 0, 0.535])
    assert np.allclose(sheets["foil"]["size"], [8, 2, 0])
    assert np.allclose(sheets["copper"]["center"], [0, 0, 0.035])
    assert d["materials"]["foil"] == {"conductivity": 5e7, "thickness": 0.02}
    assert d["materials"]["core"] == {"permittivity": 3.5, "loss_tangent": 0.002}
    (port,) = d["ports"]
    assert np.allclose(port["center"], [-3, 0, 0.285]) and np.allclose(port["size"], [0, 0, 0.5])
    assert port["voltage_axis"] == "z"
    assert "the boards end where" in str(out.report) and "as thin as the cells" in str(out.report)


@pytest.mark.parametrize("old, new, why", (
    ('layer="TOP", net="line")', 'layer="CORE", net="line")', "no layer of metal 'CORE'"),
    ("[[-4e-3, -1e-3], [4e-3, -1e-3], [4e-3, 1e-3], [-4e-3, 1e-3]]",
     "[[1e-3, 0], [4e-3, -1e-3], [4e-3, 1e-3]]", "lies on no conductor"),
    ("edb.save()", 'edb.padstacks.create("via")', "layout.padstacks is not known"),
    ('thickness="20um", material="foil")', 'thickness="20um")', "the script does not say"),
    ('name="foil", conductivity=5e7', 'name="foil", conductivity=5e7, roughness=1', "its argument roughness"),
    ("edb.close()", "pyedb.Edb()", "one of several layouts")))
def test_what_a_layout_may_not_hold(tmp_path, old, new, why):
    assert LAYOUT.count(old) == 1
    assert why in refused(tmp_path, LAYOUT.replace(old, new), PUT_IN)
