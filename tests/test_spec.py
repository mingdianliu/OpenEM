# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A simulation described in plain data: checking and defaults (no Tidy3D needed), and the
simulation it is turned into (needs Tidy3D)."""

import copy
import json
import warnings

import numpy as np
import pytest

from openem import mesh, spec as sp
from openem.nb import backend
from openem.scene import waves


def patch():
    """The line-fed patch antenna of Sheen et al. (IEEE Trans. MTT 38, 849, 1990), in mm."""
    return {
        "title": "patch antenna",
        "unit": "mm",
        "frequency": {"min": 2, "max": 12, "unit": "GHz", "points": 201},
        "materials": {"duroid": {"permittivity": 2.2}},
        "objects": [
            {"name": "substrate", "shape": "box", "center": [0, 0, 0.397],
             "size": [30, 40, 0.794], "material": "duroid"},
            {"name": "ground", "shape": "box", "center": [0, 0, 0], "size": [30, 40, 0],
             "material": "pec"},
            {"name": "patch", "shape": "box", "center": [0, 4, 0.794], "size": [12.45, 16, 0],
             "material": "pec"},
            {"name": "line", "shape": "box", "center": [-2.905, -10, 0.794],
             "size": [2.46, 12, 0], "material": "pec"},
        ],
        "ports": [{"name": "feed", "center": [-2.905, -16, 0.397], "size": [2.46, 0, 0.794],
                   "voltage_axis": "z", "impedance": 50}],
        "domain": {"padding": [[6, 6], [6, 6], [0, 10]]},
        "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]},
        "mesh": {"cells_per_wavelength": 20, "min_cells": {"substrate": [0, 0, 3]}},
    }


def test_defaults_are_filled_in():
    out = sp.normalize(patch())
    assert out["drive"] == ["feed"]
    assert out["background"] == "air"
    assert out["boundaries"] == {"x": ["pml", "pml"], "y": ["pml", "pml"], "z": ["pec", "pml"]}
    assert out["mesh"] == {"cells_per_wavelength": 20.0, "min_cells": {"substrate": [0, 0, 3]},
                           "grading": 1.4, "max_cells": 50_000_000, "edge_correction": True,
                           "gap_cells": "auto", "conformal": False}
    assert out["run"] == {"time": "auto", "shutoff": 1e-8}
    assert out["domain"] == {"padding": [[6.0, 6.0], [6.0, 6.0], [0.0, 10.0]]}
    assert out["ports"][0]["impedance"] == 50.0
    # a description that went through once comes out the same the second time
    assert sp.normalize(out) == out
    f = sp.frequencies(out)
    assert f.size == 201 and f[0] == 2e9 and f[-1] == 12e9

    small = {"objects": [{"shape": "sphere", "center": [0, 0, 0], "radius": 0.2,
                          "material": {"permittivity": 4}}],
             "unit": "um", "wavelength": {"min": 0.5, "max": 0.7, "points": 3},
             "sources": [{"type": "plane_wave", "axis": "z", "position": -0.6,
                          "polarization": "x"}]}
    out = sp.normalize(small)
    assert out["domain"] == {"padding": "auto"} and out["sources"][0]["direction"] == "+"
    f = sp.frequencies(out)
    assert np.all(np.diff(f) > 0)
    assert f[0] == pytest.approx(sp.C0 / 0.7e-6) and f[-1] == pytest.approx(sp.C0 / 0.5e-6)


def _broken(change):
    d = patch()
    change(d)
    return d


@pytest.mark.parametrize("change, says", [
    (lambda d: d.pop("objects"), "lacks the entries"),
    (lambda d: d.update(objects=[]), "at least one object"),
    (lambda d: d.update(unit="inch"), "unit must be one of"),
    (lambda d: d.update(colour="red"), "unknown entries"),
    (lambda d: d.pop("frequency"), "give the band once"),
    (lambda d: d.update(wavelength={"min": 1, "max": 2}), "give the band once"),
    (lambda d: d["frequency"].update(max=1), "must not be below"),
    (lambda d: d["frequency"].update(points=0), "whole number"),
    (lambda d: d["objects"][0].update(material="fr4"), "unknown material 'fr4'"),
    (lambda d: d["objects"][0].update(size=[30, 40]), "objects[0].size must be a list of 3"),
    (lambda d: d["objects"][0].update(size=[30, 40, 0]), "only a metal can be a sheet"),
    (lambda d: d["objects"][1].update(size=[30, 0, 0]), "at most one of the three sizes"),
    (lambda d: d["objects"][0].update(shape="cone"), "objects[0].shape must be one of"),
    (lambda d: d["objects"][2].update(name="ground"), "object names must be unique"),
    (lambda d: d["materials"].update(bad={"permittivity": 0.5}), "materials.bad.permittivity"),
    (lambda d: d["materials"].update(bad={"permittivity": 2, "conductivity": 1,
                                          "loss_tangent": 0.01}), "not both"),
    (lambda d: d["ports"][0].update(size=[2.46, 0, 0]), "gap between the two conductors"),
    (lambda d: d["ports"][0].update(voltage_axis=2), "voltage_axis must be one of"),
    (lambda d: d["ports"].append(dict(d["ports"][0])), "port names must be unique"),
    (lambda d: d.update(drive="antenna"), "not among"),
    (lambda d: d.update(ports=[]), "nothing drives the simulation"),
    (lambda d: d.update(sources=[{"type": "dipole", "center": [0, 0, 1],
                                  "polarization": "z"}]), "either through ports or by sources"),
    (lambda d: d.update(domain={"size": [10, 10, 10], "padding": 3}), "domain takes either"),
    (lambda d: d.update(boundaries={"x": "open"}), "boundaries.x[0] must be one of"),
    (lambda d: d.update(boundaries={"x": ["periodic", "pml"]}), "periodic on both sides"),
    (lambda d: d["mesh"].update(min_cells={"board": 3}), "not among the named objects"),
    (lambda d: d["mesh"].update(min_cells=3), "mesh.min_cells goes by objects"),
    (lambda d: d["mesh"].update(max_step=0.1), "mesh.max_step goes by objects"),
    (lambda d: d["mesh"].update(cells_per_wavelength=2), "at least 4"),
    (lambda d: d["mesh"].update(edge_correction="yes"), "edge_correction must be true or false"),
    (lambda d: d["mesh"].update(gap_cells=1), 'gap_cells must be "auto" or a whole number'),
    (lambda d: d.update(run={"time": -1}), "run.time must be greater than 0"),
    (lambda d: d.update(monitors=[{"name": "m", "type": "flux", "center": [0, 0, 5],
                                   "size": [10, 10, 10]}]), "exactly one size of 0"),
    (lambda d: d.update(background="pec"), "background cannot be a metal"),
    (lambda d: d["boundaries"].update(phase={"x": 90}), 'only a "periodic" axis has a phase'),
    (lambda d: d["boundaries"].update(phase={"u": 90}), "boundaries.phase has unknown entries"),
    (lambda d: d["boundaries"].update(phase={"x": "a quarter"}),
     "boundaries.phase.x must be a number"),
    (lambda d: d.update(monitors=[{"name": "m", "type": "diffraction", "axis": "z",
                                   "position": 5}]), "diffraction orders exist where"),
])
def test_what_is_wrong_is_named(change, says):
    with pytest.raises(sp.SpecError) as err:
        sp.normalize(_broken(change))
    assert says in str(err.value)


def cell(**source):
    """One cell of a periodic structure under a plane wave: a slab in air, 12 by 8 mm across."""
    return {
        "unit": "mm", "frequency": {"min": 9.2, "max": 10.8, "unit": "GHz", "points": 9},
        "materials": {"glass": {"permittivity": 4.0}},
        "objects": [{"name": "slab", "shape": "box", "center": [0, 0, 15], "size": [12, 8, 10],
                     "material": "glass"}],
        "sources": [{"type": "plane_wave", "axis": "z", "position": -20, "polarization": "y",
                     **source}],
        "monitors": [{"name": "passed", "type": "flux", "center": [0, 0, 25],
                      "size": [12, 8, 0]},
                     {"name": "orders", "type": "diffraction", "axis": "z", "position": -25,
                      "direction": "-"}],
        "domain": {"center": [0, 0, 0], "size": [12, 8, 60]},
        "boundaries": {"x": "periodic", "y": "periodic", "z": "pml"},
    }


def test_a_plane_wave_at_an_angle_and_a_phase_between_cells_are_checked():
    # a wave head on is written as it always was, whatever "towards" says
    out = sp.normalize(cell(angle=0, towards="x"))
    assert out["sources"][0] == {"type": "plane_wave", "axis": "z", "direction": "+",
                                 "position": -20.0, "polarization": "y"}
    assert out["boundaries"] == {"x": ["periodic"] * 2, "y": ["periodic"] * 2,
                                 "z": ["pml", "pml"]}
    out = sp.normalize(cell(angle=-30, towards="x"))
    assert out["sources"][0]["angle"] == -30.0 and out["sources"][0]["towards"] == "x"
    assert out["monitors"][1] == {"name": "orders", "type": "diffraction", "axis": "z",
                                  "position": -25.0, "direction": "-"}
    assert sp.normalize(out) == out

    def refused(d, says):
        with pytest.raises(sp.SpecError) as err:
            sp.normalize(d)
        assert says in str(err.value)

    refused(cell(angle=30), 'needs "towards"')
    refused(cell(angle=30, towards="z"), "one of the two axes across its own")
    refused(cell(angle=85, towards="x"), "80 degrees from its axis at most")
    d = cell(angle=30, towards="x")
    d["boundaries"]["y"] = "pec"
    refused(d, 'needs "periodic" boundaries on the two axes across it')
    d = cell(angle=30, towards="x")
    d["sources"].append({"type": "dipole", "center": [0, 0, -10], "polarization": "y"})
    refused(d, "has to be the only source")
    d = cell()
    d["boundaries"]["phase"] = {"x": 45}
    refused(d, "the phase between the cells follows from the wave")

    # a phase between the cells goes with ports or a dipole; none, or whole turns, is no phase
    d = cell()
    d["sources"] = [{"type": "dipole", "center": [0, 0, -10], "polarization": "y"}]
    d["monitors"] = d["monitors"][:1]
    d["boundaries"]["phase"] = {"x": 45, "y": 360}
    out = sp.normalize(d)
    assert out["boundaries"]["phase"] == {"x": 45.0}
    assert sp.normalize(out) == out
    d["boundaries"]["phase"] = {"x": 0}
    assert "phase" not in sp.normalize(d)["boundaries"]
    # a dipole radiates no known power to take shares of
    d["monitors"] = cell()["monitors"]
    refused(d, "shares of the power of a plane wave or of a driven port")


def test_normalize_leaves_its_input_alone():
    d = patch()
    before = copy.deepcopy(d)
    sp.normalize(d)
    assert d == before


# ---------------------------------------------------------------------------------------------
# Building: needs Tidy3D
# ---------------------------------------------------------------------------------------------

def test_the_patch_antenna_is_built_on_its_own_grid():
    from openem import em
    from openem.scene import meshing

    b = sp.build(patch())
    sim = b.sim
    assert b.scale == 1e3 and b.drive == ["feed"] and b.freqs.size == 201
    # the domain: the objects, 6 mm of air at the sides, 10 mm above, the ground at the bottom
    np.testing.assert_allclose(sim.bounds[0], (-21e3, -26e3, 0.0), atol=1e-6)
    np.testing.assert_allclose(sim.bounds[1], (21e3, 26e3, 10.794e3), atol=1e-6)
    assert [type(e).__name__ for e in (sim.boundary_spec.z.minus, sim.boundary_spec.z.plus)] == [
        "PECBoundary", "PML"]
    assert [s.name for s in sim.structures] == ["substrate", "ground", "patch", "line"]
    assert isinstance(sim.structures[1].medium, em.PECMedium)
    assert sim.structures[0].medium.permittivity == 2.2
    x, y, z = meshing.domain_lines(sim)
    # the sheets lie on grid lines, three cells span the substrate
    for value in (0.0, 794.0):
        assert np.any(np.abs(z - value) < 1e-9)
    assert np.count_nonzero((z > 1e-6) & (z < 794.0 - 1e-6)) == 2
    # the edges of the strip and of the patch sit a third of a cell from the line inside the
    # metal; "edge_correction": false puts the lines on the edges
    for value, inside in ((-2.905e3 - 1.23e3, +1), (-2.905e3 + 1.23e3, -1), (-6.225e3, +1),
                          (6.225e3, -1)):
        assert not np.any(np.abs(x - value) < 1e-6)
        i = int(np.searchsorted(x, value))
        at = (value - x[i - 1]) / (x[i] - x[i - 1])
        assert (at if inside < 0 else 1 - at) == pytest.approx(1 / 3)
    plain = patch()
    plain["mesh"]["edge_correction"] = False
    x_plain = meshing.domain_lines(sp.build(plain).sim)[0]
    for value in (-2.905e3 - 1.23e3, -2.905e3 + 1.23e3, -6.225e3, 6.225e3):
        assert np.any(np.abs(x_plain - value) < 1e-6)
    # the port: one rf.LumpedPort in um, with lines on its faces and two cells or more across it
    p = b.ports[0]
    assert p.name == "feed" and p.voltage_axis == 2 and p.impedance == 50.0
    np.testing.assert_allclose(p.center, (-2905.0, -16e3, 397.0))
    np.testing.assert_allclose(p.size, (2460.0, 0.0, 794.0))
    assert np.any(np.abs(y + 16e3) < 1e-6)
    assert np.count_nonzero((x > -4135.0 + 1e-6) & (x < -1675.0 - 1e-6)) >= 1
    # air cells: a twentieth of the shortest wavelength
    assert np.diff(z).max() <= em.C_0 / 12e9 / 20 * (1 + 1e-9)
    assert any("run time" in n for n in b.notes)
    assert sim.run_time == pytest.approx(max(200 / 7e9, 30 / 2e9))
    assert not sim.sources and not sim.monitors
    assert b.warnings == []
    # a port that hangs in the air is built, with a warning that says which end
    d = patch()
    d["ports"][0]["center"] = [10, -16, 0.397]
    warn = sp.build(d).warnings
    assert len(warn) == 1 and "upper end, at z = 0.794 mm, does not touch a conductor" in warn[0]
    d["boundaries"]["z"] = "pml"
    d["objects"].pop(1)
    d["domain"] = {"padding": 6}
    assert len(sp.build(d).warnings) == 2


def test_sources_monitors_and_shapes():
    from openem import em

    d = {"unit": "um", "wavelength": {"min": 0.5, "max": 0.7, "points": 5},
         "materials": {"glass": {"permittivity": 2.25}, "lossy": {"permittivity": 4,
                                                                  "loss_tangent": 0.02}},
         "background": "air",
         "objects": [
             {"name": "ball", "shape": "sphere", "center": [0, 0, 0], "radius": 0.2,
              "material": "glass"},
             {"name": "rod", "shape": "cylinder", "center": [0.5, 0, 0], "radius": 0.1,
              "length": 0.6, "axis": "y", "material": "lossy"},
             {"name": "wedge", "shape": "polygon", "vertices": [[-0.6, -0.2], [-0.4, -0.2],
                                                                [-0.5, 0.2]],
              "axis": "z", "range": [-0.1, 0.1], "material": {"permittivity": 3}}],
         "sources": [{"type": "plane_wave", "axis": "z", "direction": "-", "position": 0.6,
                      "polarization": "y"}],
         "monitors": [{"name": "through", "type": "flux", "center": [0, 0, -0.6],
                       "size": [1.6, 1.0, 0]},
                      {"name": "cut", "type": "field", "center": [0, 0, 0], "size": [1.6, 0, 1.6],
                       "frequencies": [0.6]}],
         "domain": {"center": [0, 0, 0], "size": [1.6, 1.0, 1.6]},
         "boundaries": {"x": "periodic", "y": "periodic", "z": "pml"},
         "mesh": {"cells_per_wavelength": 12}}
    b = sp.build(d)
    sim = b.sim
    assert [type(s.geometry).__name__ for s in sim.structures] == ["Sphere", "Cylinder", "PolySlab"]
    assert sim.structures[1].geometry.axis == 1
    f0 = 0.5 * (b.freqs.min() + b.freqs.max())
    eps = sim.structures[1].medium.eps_model(f0)
    assert eps.real == pytest.approx(4.0) and eps.imag / eps.real == pytest.approx(0.02, rel=1e-6)
    # the cell is wider than the wavelengths of the band: orders start to travel inside it
    (order,) = b.warnings
    assert order.startswith("boundaries: diffraction orders start to travel at a wavelength of")
    assert any("loss tangent 0.02 at" in n for n in b.notes)
    # over a wide band the loss is right at the middle only: the builder says what it is elsewhere
    wide = sp.build({**d, "wavelength": {"min": 0.3, "max": 0.9, "points": 5}})
    assert not any("loss tangent" in n for n in wide.notes)
    told = [w for w in wide.warnings if "loss tangent" in w]
    assert len(told) == 1 and "acts as a loss tangent of 0.04 at" in told[0]
    assert "and of 0.013 at" in told[0]
    src = sim.sources[0]
    assert isinstance(src, em.PlaneWave) and src.direction == "-"
    assert src.pol_angle == pytest.approx(np.pi / 2) and src.center[2] == pytest.approx(0.6)
    flux, cut = sim.monitors
    assert isinstance(flux, em.FluxMonitor) and len(flux.freqs) == 5
    assert isinstance(cut, em.FieldMonitor)
    assert cut.freqs[0] == pytest.approx(em.C_0 / 0.6)
    assert not b.ports and b.drive == []
    assert type(sim.boundary_spec.x.plus).__name__ == "Periodic"


def test_the_light_has_time_to_cross_a_wide_domain():
    """A cell of a few wavelengths gets a time by its frequencies, a long one that of the way there and back."""
    d = cell()
    short = sp.build(d).sim.run_time
    assert short == pytest.approx(200 / 10e9)
    d["domain"]["size"][2] = 4000                                          # of air, 133 wavelengths
    d["sources"][0]["position"] = -1990
    long = sp.build(d).sim.run_time
    assert long > 2 * 4.0 / sp.C0 > short
    # with the largest group index that a pulse meets: neither metal nor a film counts, and not a medium at
    # its resonance
    media = {"glass": ({"permittivity": 4}, 2), "magnetic": ({"permittivity": 2, "permeability": 8}, 4),
             "metal": ({"conductivity": 5.8e7}, 1), "film": ({"sheet_resistance": 50}, 1),
             "soaks": ({"permittivity": 9, "loss_tangent": 1}, 1)}
    for name, (made_of, index) in media.items():
        there = {**d, "materials": {name: made_of}, "objects": [
            {"name": "body", "shape": "box", "center": [0, 0, 0], "size": [3, 3, 0 if name == "film" else 9],
             "material": name}]}
        light = 2 * np.linalg.norm(d["domain"]["size"]) * 1e-3 / sp.C0     # in air; the cell of above has 2
        assert sp.build(there).sim.run_time - long == pytest.approx((index - 2) * light, rel=1e-3, abs=1e-15)


def test_the_largest_group_index():
    from openem import em
    f = 3e14
    line = em.Lorentz(eps_inf=2, coeffs=[(1.0, 2 * f, 1e9)])              # n^2 = 2 + 4 / (4 - (f / f0)^2)
    n = np.sqrt(2 + 4 / 3)
    assert sp._slowest([line, em.Medium(permittivity=2)], f) == pytest.approx(n + 4 / 9 / n, rel=1e-3)
    assert sp._slowest([em.Lorentz(eps_inf=2, coeffs=[(1.0, f, 1e12)]), em.PEC, em.Drude(
        eps_inf=1, coeffs=[(5 * f, 1e13)])], f) == 1


def test_a_run_that_was_too_short_says_so(tmp_path, monkeypatch):
    """A wave in a slab of index 6: with a short time by how much the field had not decayed, for a description
    and for a simulation of one's own. A run that ends by itself is the same whatever time it was given."""
    from openem import em, shutoff
    from openem.ui import studio
    d = {"unit": "mm", "frequency": {"min": 8, "max": 12, "points": 3, "unit": "GHz"},
         "objects": [{"name": "slab", "shape": "box", "center": [0, 0, 0], "size": [2, 2, 4],
                      "material": {"permittivity": 36}}],
         "sources": [{"type": "plane_wave", "axis": "z", "direction": "+", "position": -9,
                      "polarization": "x"}],
         "monitors": [{"name": "behind", "type": "flux", "center": [0, 0, 9], "size": [2, 2, 0]}],
         "domain": {"center": [0, 0, 0], "size": [2, 2, 24]},
         "boundaries": {"x": "periodic", "y": "periodic", "z": "pml"}}
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    for time in (1.2e-9, "auto"):
        folder = tmp_path / str(time)
        folder.mkdir()
        studio.run({**d, "run": {"time": time}}, folder)
        said, left = studio.overview(folder)["setup"].get("warnings", []), studio.results(folder)["left"]
        if time == "auto":
            assert left is None and not any("decayed" in w for w in said)
        else:
            assert 1e-4 < left < 1 and any("Raise run.time" in w and f"{left:.2g}" in w for w in said)
    sim = sp.build(d).sim
    with pytest.warns(shutoff.Unfinished, match="Raise run_time") as record:
        cut = backend.run(sim.updated_copy(run_time=1.2e-9), task_name="cut", verbose=False)
    assert len(record) == 1 and cut.left == json.loads((tmp_path / "1.2e-09/setup.json").read_text())["left"]
    once, twice = (backend.run(sim.updated_copy(run_time=t), task_name="whole", verbose=False)
                   for t in (sim.run_time, 1.7 * sim.run_time))
    # the same steps; single precision may round them differently where the arrays lie elsewhere in memory
    assert once.left is None
    np.testing.assert_allclose(once["behind"].flux.values, twice["behind"].flux.values, rtol=1e-5)
    # of a source without an end, and of what is recorded in time, there is nothing to say
    wave, = sim.sources
    steady = wave.updated_copy(source_time=em.ContinuousWave(freq0=10e9, fwidth=2e9))
    watch = em.FluxTimeMonitor(center=(0, 0, 9e3), size=(em.inf, em.inf, 0), name="behind")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        backend.run(sim.updated_copy(run_time=1.2e-9, sources=[steady]), task_name="steady", verbose=False)
        backend.run(sim.updated_copy(run_time=1.2e-9, monitors=[watch]), task_name="watch", verbose=False)


def test_a_plane_wave_at_an_angle_is_built():
    from openem import em
    from openem import oblique

    # head on: nothing of what an angle brings
    b = sp.build(cell())
    assert not b.sim.attrs and isinstance(b.sim.boundary_spec.x.plus, em.Periodic)
    assert b.sim.boundary_spec.z.plus.num_layers == em.PML().num_layers
    assert b.sim.sources[0].angle_theta == 0 and b.sim.sources[0].num_freqs != 1
    head_on_time = b.sim.run_time

    f0 = 10e9
    turns = 12e3 * f0 * np.sin(np.radians(40.0)) / em.C_0     # the phase across 12 mm, in turns
    for source, theta, phi, pol, sign in (
            ({"angle": 40, "towards": "x"}, 40.0, 0.0, np.pi / 2, 1.0),
            ({"angle": -40, "towards": "x"}, -40.0, 0.0, np.pi / 2, -1.0),
            ({"angle": 40, "towards": "x", "direction": "-", "position": 28,
              "polarization": "x"}, -40.0, 0.0, 0.0, 1.0)):
        b = sp.build(cell(**source))
        src = b.sim.sources[0]
        assert np.degrees(src.angle_theta) == pytest.approx(theta) and src.angle_phi == phi
        assert src.pol_angle == pytest.approx(pol) and src.num_freqs == 1
        # the wave travels towards +x for a positive angle, whichever way it goes along z
        assert waves.travel(src)[0] == pytest.approx(sign * np.sin(np.radians(40.0)))
        x, y = b.sim.boundary_spec.x.plus, b.sim.boundary_spec.y.plus
        assert isinstance(x, em.BlochBoundary) and x.bloch_vec == pytest.approx(sign * turns)
        assert isinstance(y, em.Periodic)
    assert b.sim.attrs == {"openem": {oblique.BAND: [9.2e9, 10.8e9]}}
    # the pulse keeps its spectrum away from 6.43 GHz, where the wave runs along the surface;
    # that makes it narrower in frequency than head on, and the run longer by as much
    width = src.source_time.fwidth
    assert width == pytest.approx((f0 - f0 * np.sin(np.radians(40.0))) / oblique.REACH)
    assert width == pytest.approx(oblique.pulse_width(9.2e9, 10.8e9, np.radians(40.0)))
    assert b.sim.run_time == pytest.approx(
        head_on_time + 10 / (2 * np.pi) * (1 / width - 1 / (0.1 * f0)))
    # the absorbers along the wave are thicker for the steepest angle of the band, 44.3 degrees
    steepest = np.degrees(oblique.angle(9.2e9, f0, np.radians(40.0)))
    assert b.sim.boundary_spec.z.minus.num_layers == int(
        np.ceil(sp.PML_PER_COSINE / np.cos(np.radians(steepest))))
    assert any("40 degrees from z at 10 GHz" in n and "44.32 degrees at 9.2 GHz" in n
               and "36.53 degrees at 10.8 GHz" in n for n in b.notes)
    assert any(n.startswith("boundaries: the fields of two neighbouring cells along x differ in "
                            "phase by 92.6") for n in b.notes)
    assert any(n.startswith("absorbers: 14 cells thick along z") for n in b.notes)
    orders = b.sim.monitors[1]
    assert isinstance(orders, em.DiffractionMonitor) and orders.normal_dir == "-"
    assert len(orders.freqs) == 9 and orders.center[2] == pytest.approx(-25e3)

    # towards the second of the two axes across the wave, with the field in the plane of incidence
    b = sp.build(cell(angle=30, towards="y"))
    src = b.sim.sources[0]
    assert src.angle_phi == pytest.approx(np.pi / 2) and src.pol_angle == 0.0
    assert isinstance(b.sim.boundary_spec.x.plus, em.Periodic)
    assert b.sim.boundary_spec.y.plus.bloch_vec == pytest.approx(8e3 * f0 * 0.5 / em.C_0)

    # a band that reaches too close to where the wave runs along the surface
    with pytest.raises(sp.SpecError) as err:
        sp.build(cell(angle=60, towards="x"))
    assert "too wide for a plane wave at 60 degrees" in str(err.value)
    assert "runs along the surface at 8.66025 GHz" in str(err.value)
    assert "covers 9.33013 to 10.6699 GHz at most" in str(err.value)
    # at a small angle the pulse is that of a wave head on, and so is the run time
    d = cell(angle=10, towards="x")
    b = sp.build(d)
    assert b.sim.sources[0].source_time.fwidth == pytest.approx(0.1 * f0)
    assert b.sim.run_time == pytest.approx(head_on_time)
    # the wave has to start in the background
    d = cell(angle=30, towards="x")
    d["sources"][0]["position"] = 14
    told = [w for w in sp.build(d).warnings if w.startswith("plane wave:")]
    assert len(told) == 1 and "passes through slab" in told[0]
    assert not [w for w in sp.build(cell(angle=30, towards="x")).warnings
                if w.startswith("plane wave:")]


def test_a_phase_between_cells_is_built():
    from openem import em

    d = {"unit": "mm", "frequency": {"min": 8, "max": 12, "unit": "GHz", "points": 9},
         "objects": [{"name": "patch", "shape": "box", "center": [0, 0, 2], "size": [10, 8, 0],
                      "material": "pec"}],
         "ports": [{"name": "feed", "center": [-3, 0, 1], "size": [0, 0, 2], "voltage_axis": "z",
                    "impedance": 50}],
         "monitors": [{"name": "up", "type": "diffraction", "axis": "z", "position": 12}],
         "domain": {"center": [0, 0, 8], "size": [16, 16, 16]},
         "boundaries": {"x": "periodic", "y": "periodic", "z": ["pec", "pml"],
                        "phase": {"x": 90, "y": -30}}}
    b = sp.build(d)
    edges = b.sim.boundary_spec
    assert isinstance(edges.x.minus, em.BlochBoundary) and edges.x.plus.bloch_vec == 0.25
    assert edges.y.plus.bloch_vec == pytest.approx(-30 / 360)
    assert isinstance(edges.z.minus, em.PECBoundary) and isinstance(edges.z.plus, em.PML)
    assert edges.z.plus.num_layers == em.PML().num_layers and not b.sim.attrs
    assert sum(n.startswith("boundaries: the fields of two neighbouring cells")
               for n in b.notes) == 2
    up = b.sim.monitors[0]
    assert isinstance(up, em.DiffractionMonitor) and up.normal_dir == "+" and len(up.freqs) == 9
    # without a phase the cell is plainly periodic, as before
    d["boundaries"].pop("phase")
    assert isinstance(sp.build(d).sim.boundary_spec.x.plus, em.Periodic)
    d["monitors"][0]["position"] = 40
    with pytest.raises(sp.SpecError, match="lies outside the domain"):
        sp.build(d)


def test_what_does_not_fit_is_refused():

    d = patch()
    d["ports"][0]["center"] = [-2.905, -40, 0.397]
    d["domain"] = {"center": [0, 0, 5], "size": [42, 52, 12]}
    with pytest.raises(sp.SpecError, match="reaches outside the domain"):
        sp.build(d)
    d = patch()
    d["mesh"]["max_cells"] = 20_000
    with pytest.raises(sp.SpecError, match="mesh:"):
        sp.build(d)


def _line(width=0.4, min_cells=None, wall=True):
    """A microstrip line along y on 0.794 mm of permittivity 2.2, in millimetres."""
    objects = [{"name": "substrate", "shape": "box", "center": [0, 0, 0.397],
                "size": [20, 20, 0.794], "material": {"permittivity": 2.2}},
               {"name": "line", "shape": "box", "center": [0, 0, 0.794],
                "size": [width, 20, 0], "material": "pec"}]
    if not wall:
        objects.append({"name": "ground", "shape": "box", "center": [0, 0, 0],
                        "size": [20, 20, 0], "material": "pec"})
    return {"unit": "mm", "frequency": {"min": 1, "max": 10, "unit": "GHz"},
            "objects": objects,
            "ports": [{"name": "1", "center": [0, -10, 0.397], "size": [width, 0, 0.794],
                       "voltage_axis": "z", "impedance": 50},
                      {"name": "2", "center": [0, 10, 0.397], "size": [width, 0, 0.794],
                       "voltage_axis": "z", "impedance": 50}],
            "drive": "1",
            "domain": {"padding": [[8, 8], [8, 8], [0 if wall else 8, 8]]},
            "boundaries": {"x": "pml", "y": "pml", "z": ["pec" if wall else "pml", "pml"]},
            "mesh": {"min_cells": min_cells or {"substrate": [0, 0, 3]}}}


def test_ports_that_are_driven_together():
    """One run for all of them, with an amplitude, a phase and a delay each."""
    line = {**_line(), "frequency": {"min": 4, "max": 8, "unit": "GHz"}}
    line["drive"] = {"together": ["1", {"port": "2", "amplitude": 0.5, "phase": -90}]}
    out = sp.normalize(line)
    assert out["drive"] == {"together": [{"port": "1", "amplitude": 1.0, "phase": 0.0, "delay": 0.0},
                                         {"port": "2", "amplitude": 0.5, "phase": -90.0, "delay": 0.0}]}
    assert sp.normalize(out) == out
    built = sp.build(line)
    assert built.drive == ["1", "2"] and built.feeds["delays"] == {"1": 0.0, "2": 0.0}
    assert built.feeds["feeds"]["2"] == pytest.approx(-0.5j) and built.feeds["feeds"]["1"] == 1
    assert sp.build(_line()).feeds == {}
    for drive, text in (({"together": ["1"]}, "two ports or more"),
                        ({"together": ["1", "1"]}, "two ports or more"),
                        ({"together": ["1", "3"]}, "not among"),
                        ({"together": ["1", {"port": "2", "amplitude": 0}]}, "greater than 0"),
                        ({"together": ["1", {"port": "2", "delay": -1e-12}]}, "at least 0"),
                        ({"together": ["1", {"port": "2", "power": 2}]}, "unknown entries"),
                        ({"in_turn": ["1", "2"]}, "unknown entries"), ([], "names no port")):
        with pytest.raises(sp.SpecError, match=text):
            sp.normalize({**line, "drive": drive})
    with pytest.raises(sp.SpecError, match="so wide a band"):
        sp.build({**line, "frequency": {"min": 1, "max": 10, "unit": "GHz"}})


def test_the_mesh_advice_names_what_to_set():
    """A narrow strip over its ground: with three cells across the board the cells under it are
    two thirds of its width, and the warning gives the setting that mends it."""
    for wall in (True, False):                     # a conducting wall, or a ground sheet
        coarse = sp.build(_line(wall=wall))
        thick = [w for w in coarse.warnings if "thick along z" in w]
        assert len(thick) == 1 and thick[0].startswith("mesh: 'line' is 0.4 mm wide")
        assert "0.66 of its width" in thick[0]
        assert thick[0].endswith('Set mesh.min_cells to {"substrate": [0, 0, 12]}.')
        # the ports already put cells across the line itself
        assert not [w for w in coarse.warnings if "across its width" in w]
        mended = sp.build(_line(min_cells={"substrate": [0, 0, 12]}, wall=wall))
        assert not [w for w in mended.warnings if w.startswith("mesh:")]
    # a wide strip is fine with three cells across the board
    assert not [w for w in sp.build(_line(width=2.4, min_cells={"substrate": [0, 0, 3],
                                                              "line": [6, 0, 0]})).warnings
                if w.startswith("mesh:")]
    # a narrow strip that no port touches is narrower than the cells around it
    stub = _line(width=2.4, min_cells={"substrate": [0, 0, 12], "line": [6, 0, 0]})
    stub["objects"].append({"name": "stub", "shape": "box", "center": [6, 0, 0.794],
                            "size": [0.4, 10, 0], "material": "pec"})
    few = [w for w in sp.build(stub).warnings if "across its width" in w]
    assert len(few) == 1 and few[0].startswith("mesh: 'stub' has 1 cell across its width")
    assert few[0].endswith('Set mesh.min_cells to {"stub": [4, 0, 0]}.')
    stub["mesh"]["min_cells"]["stub"] = [4, 0, 0]
    assert not [w for w in sp.build(stub).warnings if w.startswith("mesh:")]


def test_the_mesh_advice_leaves_a_probe_alone():
    """A strip that stands far from the wall it faces is a wire, not a line over a ground: the
    rule for the cells under a strip says nothing about it."""

    def guide(back):
        return {"unit": "mm", "frequency": {"min": 7, "max": 13},
                "objects": [{"name": "probe", "shape": "box", "center": [11.43, 3.5, back],
                             "size": [1, 5, 0], "material": "pec"}],
                "ports": [{"name": "feed", "center": [11.43, 0.5, back], "size": [1, 1, 0],
                           "voltage_axis": "y", "impedance": 50}],
                "domain": {"center": [11.43, 5.08, 30], "size": [22.86, 10.16, 60]},
                "boundaries": {"x": "pec", "y": "pec", "z": ["pec", "pml"]}}

    assert not [w for w in sp.build(guide(6.0)).warnings if w.startswith("mesh:")]
    near = [w for w in sp.build(guide(1.5)).warnings if "thick along z" in w]
    assert len(near) == 1 and near[0].startswith("mesh: 'probe' is 1 mm wide")


def _strip_dipole(gap=2.0, **mesh_entries):
    arm = 69.45
    return {"unit": "mm", "frequency": {"min": 0.8, "max": 1.2, "unit": "GHz"},
            "objects": [{"name": name, "shape": "box", "center": [0, 0, s * (arm + gap) / 2],
                         "size": [2, 0, arm], "material": "pec"} for name, s in (("upper", 1), ("lower", -1))],
            "ports": [{"name": "feed", "center": [0, 0, 0], "size": [2, 0, gap], "voltage_axis": "z",
                       "impedance": 50}],
            "domain": {"padding": 80}, "mesh": {"cells_per_wavelength": 30, "min_cells": {
                "upper": [2, 0, 0], "lower": [2, 0, 0]}, **mesh_entries}}


def _grid(built) -> list:
    return [np.asarray(built.sim.grid.boundaries.to_dict[a]) for a in "xyz"]


def _beside(built) -> np.ndarray:
    """The cells on the two sides of the plane y = 0, in mm."""
    y = _grid(built)[1]
    i = int(np.argmin(np.abs(y)))
    return np.diff(y[i - 1:i + 2]) / 1e3


def _as_it_was(monkeypatch, d):
    """The description on the grid without finer cells beside strips that stand alone."""
    with monkeypatch.context() as m:
        m.setattr(sp, "_finer_beside", lambda *_args: ([], []))
        return sp.build(d)


def test_a_strip_in_open_space_gets_cells_of_half_its_width_beside_it(monkeypatch):
    """A strip dipole in cells three times as thick as it is wide: one note for its two arms, which stand in
    one plane, and a grid that leaves nothing to say and the cells along the two other axes alone."""
    d = _strip_dipole()
    old, new = _as_it_was(monkeypatch, d), sp.build(d)
    assert _beside(old).min() > 3 * 2.0 and _beside(new).max() <= 1.0 + 1e-9
    assert not [w for w in new.warnings if "along y" in w] and not new.mesh_asks
    told = [n for n in new.notes if "stands far from any conductor" in n]
    assert len(told) == 1
    assert told[0].startswith("mesh: the cells on both sides of 'upper' are 1 mm thick along y")
    assert np.array_equal(_grid(old)[0], _grid(new)[0]) and len(_grid(new)[1]) > len(_grid(old)[1])
    # the gap is laid out for the cells beside it: each arm ends where its edge acts in them
    z = _grid(new)[2]
    cell = z[np.searchsorted(z, 1.0)]                            # two cells, with a line in the middle
    beside = mesh.edge_reach(cell, 1000.0)
    assert cell - beside == pytest.approx(1000.0) and beside < mesh.INSET_MAX * cell
    # a gap between the arms that needs cells thinner than half the width gets them
    d = _strip_dipole(gap=0.2)
    new = sp.build(d)
    assert _beside(new).max() < 0.283 and not [w for w in new.warnings if "along y" in w]
    assert [n for n in new.notes if "are 0.282 mm thick along y, as the gap in its plane needs" in n]


def test_the_cells_beside_a_strip_never_grow_on_a_finer_mesh():
    """Also where the mesh by itself has cells of about the width there, so that a study of the convergence
    sees only its own refinement."""
    beside = [_beside(sp.build(_strip_dipole(cells_per_wavelength=n))).max() for n in (20, 60, 120, 200, 320)]
    assert max(beside) <= 1.0 + 1e-9 and all(b <= a + 1e-9 for a, b in zip(beside, beside[1:]))


def test_the_cells_beside_a_strip_stay_what_the_description_asks_for(monkeypatch):
    """Cells of its own for one strip of the plane: the grid stays as it was, and the advice speaks."""
    own = {"upper": [2.0, 5.0, 69.5]}
    d = _strip_dipole(max_step=own)
    old, new = _as_it_was(monkeypatch, d), sp.build(d)
    assert all(np.array_equal(a, b) for a, b in zip(_grid(old), _grid(new), strict=True))
    assert not [n for n in new.notes if "stands far from any conductor" in n]
    told = [w for w in new.warnings if "along y" in w]
    assert len(told) == 1 and told[0].startswith("mesh: 'upper' is 2 mm wide, stands far from any conductor")
    assert told[0].endswith('Set mesh.max_step to {"upper": [2.0, 1.0, 69.5]}.')
    after = sp.build(_strip_dipole(max_step=new.mesh_asks["max_step"]))
    assert _beside(after).max() <= 1.0 + 1e-9 and not [w for w in after.warnings if "along y" in w]
    # with a gap that needs thinner ones, the advice names these
    told = [w for w in sp.build(_strip_dipole(gap=0.2, max_step=own)).warnings if "along y" in w]
    assert len(told) == 1 and told[0].endswith('Set mesh.max_step to {"upper": [2.0, 0.282, 69.5]}.')


def test_the_cells_beside_a_strip_stay_within_the_limit_of_the_grid(monkeypatch):
    """Where the finer grid has more cells than the description allows, the run keeps the grid that it had,
    and the advice says why."""
    old = _as_it_was(monkeypatch, _strip_dipole())
    layers = sum(old.sim.boundary_spec.x.minus.num_layers for _ in range(2))
    inside = int(np.prod([n - layers for n in old.sim.grid.num_cells]))      # the limit counts these
    new = sp.build(_strip_dipole(max_cells=inside + 100))
    assert all(np.array_equal(a, b) for a, b in zip(_grid(old), _grid(new), strict=True))
    told = [w for w in new.warnings if "stands far from any conductor" in w]
    assert len(told) == 1 and "Cells of half its width could not be made (the grid would have" in told[0]


def test_only_a_narrow_strip_far_from_any_conductor_gets_finer_cells_beside_it(monkeypatch):
    """Not a wide sheet, nor a strip whose long sides are the ends of the domain, which have no such edges,
    nor a strip over a ground plane."""
    for size, periodic in (((60, 0, 60), False), ((60, 0, 2), True)):
        sheet = {"unit": "mm", "frequency": {"min": 0.8, "max": 1.2, "unit": "GHz"},
                 "objects": [{"name": "sheet", "shape": "box", "center": [0, 0, 0], "size": size,
                              "material": "pec"}],
                 "ports": [{"name": "feed", "center": [0, 20, 0], "size": [0, 30, 30], "voltage_axis": "y",
                            "impedance": 50}],
                 "domain": {"center": [0, 0, 0], "size": [160, 160, 2 if periodic else 160]},
                 "boundaries": {"z": "periodic" if periodic else "pml"}}
        if periodic:
            sheet["ports"][0]["size"] = [0, 30, 2]
        old, new = _as_it_was(monkeypatch, sheet), sp.build(sheet)
        assert all(np.array_equal(a, b) for a, b in zip(_grid(old), _grid(new), strict=True))
        assert not [t for t in new.notes + new.warnings if "far from any conductor" in t]
    d = _strip_dipole()
    d["objects"].append({"name": "ground", "shape": "box", "center": [0, 7, 0], "size": [80, 0, 200],
                         "material": "pec"})                     # 3.5 widths away, 4 is far
    old, new = _as_it_was(monkeypatch, d), sp.build(d)
    assert all(np.array_equal(a, b) for a, b in zip(_grid(old), _grid(new), strict=True))
    assert _beside(new).max() > 1.5 * 2.0
    assert not [t for t in new.notes + new.warnings if "far from any conductor" in t]


def _over(ground: dict, **entries):
    """The strip dipole with a piece of metal 3 mm below it, 1.5 times the width of the strip."""
    d = _strip_dipole(**entries)
    d["objects"].append({"name": "ground", "material": "pec", **ground})
    return d


@pytest.mark.parametrize("ground", (
    {"shape": "box", "center": [0, -3, 0], "size": [80, 0, 200]},
    {"shape": "box", "center": [0, -8, 0], "size": [80, 10, 200]},
    {"shape": "cylinder", "center": [0, -8, 0], "radius": 90, "length": 10, "axis": "y"},
    {"shape": "polygon", "vertices": [[-40, -90], [40, -90], [30, 90], [-30, 90]], "range": [-13, -3],
     "axis": "y"},
), ids=("sheet", "block", "disc", "polygon"))
def test_a_strip_close_to_a_thick_ground_is_a_line_and_not_a_wire(monkeypatch, ground):
    """The face of a metal with a thickness is a ground as good as a sheet: the sentence on the cells between
    the two comes, the one on a strip in open space does not, and no cells are made finer for it."""
    d = _over(ground)
    old, new = _as_it_was(monkeypatch, d), sp.build(d)
    assert all(np.array_equal(a, b) for a, b in zip(_grid(old), _grid(new), strict=True))
    told = [w for w in new.warnings if "the conductor it faces are 3 mm thick along y, 1.5 of its width" in w]
    assert [w.split("'")[1] for w in told] == ["upper", "lower"]
    assert not [t for t in new.notes + new.warnings if "far from any conductor" in t]


@pytest.mark.parametrize("ground", (
    {"shape": "box", "center": [0, -8, 0], "size": [1, 10, 200]},
    {"shape": "box", "center": [0, -14, 0], "size": [80, 10, 200]},
    {"shape": "cylinder", "center": [0, -8, 0], "radius": 5, "length": 200, "axis": "z"},
    {"shape": "polygon", "vertices": [[-40, -90], [40, -90], [40, 90], [-40, 90]], "range": [-13, -3],
     "axis": "y", "holes": [[[-20, -80], [20, -80], [20, 80], [-20, 80]]]},
), ids=("narrower than the strip", "4.5 widths away", "a rod that lies", "a frame around it"))
def test_a_strip_over_another_piece_of_metal_still_stands_alone(ground):
    new = sp.build(_over(ground))
    assert [n for n in new.notes if "stands far from any conductor" in n] and _beside(new).max() <= 1.0 + 1e-9
    assert not [w for w in new.warnings if "the conductor it faces" in w]


@pytest.mark.parametrize("gap, thick, alone", ((1, 0, False), (7, 0, False), (7, 4, False), (9, 0, True)))
def test_a_strip_between_its_grounds_does_not_stand_alone(monkeypatch, gap, thick, alone):
    """The strip of a coplanar line has no conductor above or below it, but one on either side: up to four
    widths away it keeps its grid, and nothing calls it far from any conductor."""
    beside = _strip_dipole()
    beside["objects"] += [{"name": name, "shape": "box", "center": [side * (gap + 21), 0, 0],
                           "size": [40, thick, 200], "material": "pec"}
                          for name, side in (("left", -1), ("right", 1))]
    walls = {**_strip_dipole(), "boundaries": {"x": "pec"},
             "domain": {"center": [0, 0, 0], "size": [2 * gap + 2, 160, 300]}}
    for d in (beside, walls):
        old, new = _as_it_was(monkeypatch, d), sp.build(d)
        told = [t for t in new.notes + new.warnings if "far from any conductor" in t]
        same = all(np.array_equal(a, b) for a, b in zip(_grid(old), _grid(new), strict=True))
        assert (bool(told), same) == (alone, not alone)


def test_the_mesh_advice_wants_a_ground_under_the_whole_strip():
    """A narrow probe beside a wider sheet is no ground plane for it: the shorting wall of an
    inverted-F antenna gets no advice about the cells towards its feed strip."""
    d = {"unit": "mm", "frequency": {"min": 1.5, "max": 3.5},
         "objects": [{"name": "plate", "shape": "box", "center": [14, 0, 6], "size": [28, 14, 0],
                      "material": "pec"},
                     {"name": "short", "shape": "box", "center": [0, 0, 3], "size": [0, 14, 6],
                      "material": "pec"},
                     {"name": "probe", "shape": "box", "center": [5, 0, 3.5], "size": [0, 1, 5],
                      "material": "pec"}],
         "ports": [{"name": "feed", "center": [5, 0, 0.5], "size": [0, 1, 1],
                    "voltage_axis": "z", "impedance": 50}],
         "domain": {"padding": [[40, 40], [40, 40], [0, 40]]},
         "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]}}
    assert not [w for w in sp.build(d).warnings if "'short'" in w]


def test_the_mesh_advice_counts_the_cells_across_a_round_cavity():
    """A cylinder of a dielectric cut into metal: the warning gives the shift of its resonances
    from the number of cells across it, and the setting that brings it to 1 %."""

    def cavity(cells=None, material="pec"):
        d = {"unit": "mm", "frequency": {"min": 2, "max": 6},
             "materials": {"fill": {"permittivity": 2.2}},
             "objects": [{"name": "block", "shape": "box", "center": [0, 0, 7.5],
                          "size": [60, 60, 15], "material": material},
                         {"name": "cavity", "shape": "cylinder", "center": [0, 0, 7.5],
                          "radius": 25, "length": 15, "axis": "z", "material": "fill"},
                         {"name": "probe", "shape": "box", "center": [10, 0, 2], "size": [0, 1, 2],
                          "material": "pec"}],
             "ports": [{"name": "1", "center": [10, 0, 0.5], "size": [0, 1, 1],
                        "voltage_axis": "z", "impedance": 50}],
             "domain": {"center": [0, 0, 7.5], "size": [60, 60, 15]},
             "boundaries": {"x": "pec", "y": "pec", "z": "pec"}}
        if cells:
            d["mesh"] = {"min_cells": {"cavity": cells}}
        return d

    round_ = [w for w in sp.build(cavity()).warnings if "round cavity" in w]
    assert len(round_) == 1 and round_[0].startswith("mesh: 'cavity' is a round cavity in metal")
    assert round_[0].endswith('or mesh.min_cells to {"cavity": [60, 60, 0]} to bring that to 1 %.')
    assert not [w for w in sp.build(cavity([60, 60, 0])).warnings if "round cavity" in w]
    # the same cylinder in a block of a dielectric is no cavity
    assert not [w for w in sp.build(cavity(material="fill")).warnings if "round cavity" in w]


def _opening(min_cells=None, width=2.413, post=True, gap_cells=None):
    """A microstrip line along y over a ground plane that is drawn as four sheets around a
    square opening of 1.8 mm under the line, in millimetres; with ``post`` a conducting post
    hangs from the line into the opening."""
    def metal(name, center, size):
        return {"name": name, "shape": "box", "center": center, "size": size, "material": "pec"}

    mesh = {"min_cells": min_cells or {"board": [0, 0, 4]}}
    if gap_cells:
        mesh["gap_cells"] = gap_cells
    return {"unit": "mm", "frequency": {"min": 1, "max": 20, "unit": "GHz"},
            "objects": [{"name": "board", "shape": "box", "center": [0, 0, 0.397],
                         "size": [20, 30, 0.794], "material": {"permittivity": 2.2}},
                        metal("ground_south", [0, -7.95, 0], [20, 14.1, 0]),
                        metal("ground_north", [0, 7.95, 0], [20, 14.1, 0]),
                        metal("ground_west", [-5.45, 0, 0], [9.1, 1.8, 0]),
                        metal("ground_east", [5.45, 0, 0], [9.1, 1.8, 0]),
                        metal("line", [0, 0, 0.794], [width, 30, 0]),
                        *([metal("post", [0, 0, 0.397], [0.6, 0.6, 0.794])] if post else [])],
            "ports": [{"name": "1", "center": [0, -15, 0.397], "size": [width, 0, 0.794],
                       "voltage_axis": "z", "impedance": 50},
                      {"name": "2", "center": [0, 15, 0.397], "size": [width, 0, 0.794],
                       "voltage_axis": "z", "impedance": 50}],
            "drive": "1", "domain": {"padding": 8},
            "boundaries": {"x": "pml", "y": "pml", "z": "pml"}, "mesh": mesh}


def test_the_mesh_advice_names_what_two_close_edges_need():
    """The edges of the line lie 0.3065 mm outside the edges of the opening under it. With cells
    of half a millimetre the grid can hold neither pair, and the warning gives the cells across
    the line that hold both."""
    close = [w for w in sp.build(_opening()).warnings if "two edges that close" in w]
    assert len(close) == 1
    assert close[0].startswith(
        "mesh: an edge of 'line' and an edge of 'ground_west' are 0.3065 mm apart along x (and "
        "1 more pair of edges along x) and the cells there are 0.5053 mm.")
    assert "Cells of 0.263 mm or smaller hold both." in close[0]
    assert close[0].endswith('hold both. Set mesh.min_cells to {"line": [10, 0, 0]}.')
    mended = sp.build(_opening({"board": [0, 0, 4], "line": [10, 0, 0]}))
    assert not [w for w in mended.warnings if w.startswith("mesh:")]
    # the entry it names keeps what the description asks of the line already
    some = [w for w in sp.build(_opening({"board": [0, 0, 4], "line": [6, 40, 0]})).warnings
            if "two edges that close" in w]
    assert len(some) == 1 and "the cells there are 0.4022 mm" in some[0]
    assert some[0].endswith('Set mesh.min_cells to {"line": [10, 40, 0]}.')
    # without the rule for edges every edge has a grid line on itself by choice: no warning
    plain = _opening()
    plain["mesh"]["edge_correction"] = False
    assert not [w for w in sp.build(plain).warnings if w.startswith("mesh:")]
    # edges a hair apart were meant to be in one place: no cells are asked for
    hair = [w for w in sp.build(_opening(width=1.801)).warnings if w.startswith("mesh:")]
    assert len(hair) == 1 and "Set mesh" not in hair[0]
    assert hair[0].startswith(
        "mesh: an edge of 'line' and an edge of 'ground_west' are 0.0005 mm apart along x (and "
        "1 more pair of edges along x), a small part of the cells there (0.5053 mm).")
    assert "draw them there" in hair[0]


def test_the_mesh_advice_for_close_edges_counts_the_cells_of_a_gap():
    """Without the post the opening is a gap between two sheets of one plane, which gets cells
    of its own: its edges make room for the edges of the line only with more cells across it."""
    close = [w for w in sp.build(_opening(post=False)).warnings if "two edges that close" in w]
    assert len(close) == 1
    assert close[0].endswith(
        "Cells of 0.263 mm or smaller hold both. The gap between 'ground_west' and "
        "'ground_east' has cells of its own and takes 7 of that size. Set mesh.gap_cells to 7. "
        'Set mesh.min_cells to {"line": [10, 0, 0]}.')
    # the cells across the line alone do not mend it, the two settings together do
    half = sp.build(_opening({"board": [0, 0, 4], "line": [10, 0, 0]}, post=False))
    assert [w for w in half.warnings if "Set mesh.gap_cells to 7." in w]
    mended = sp.build(_opening({"board": [0, 0, 4], "line": [10, 0, 0]}, post=False, gap_cells=7))
    assert not [w for w in mended.warnings if w.startswith("mesh:")]


def _pair(gap_cells=None, board=3, across=6, gap=0.4):
    """Two lines side by side, ``gap`` apart, with ``across`` cells over the width of each."""
    d = _line(width=2.0, min_cells={"substrate": [0, 0, board], "line": [across, 0, 0],
                                    "other": [across, 0, 0]})
    d["objects"][1]["center"][0] = -1.0 - gap / 2
    d["objects"].append({"name": "other", "shape": "box", "center": [1.0 + gap / 2, 0, 0.794],
                         "size": [2.0, 20, 0], "material": "pec"})
    for port in d["ports"]:
        port["center"][0] = -1.0 - gap / 2
    if gap_cells is not None:
        d["mesh"]["gap_cells"] = gap_cells
    return d


def test_a_gap_between_two_lines_gets_cells():

    def cells(*args, **kwargs):
        d = _pair(*args, **kwargs)
        half = kwargs.get("gap", 0.4) / 2
        x = np.asarray(sp.build(d).sim.grid.boundaries.to_dict["x"]) / 1e3
        return int(np.count_nonzero(np.abs(x) < half - 1e-9)) + 1

    # left to itself: as few cells as the cells of the lines beside the gap ask for, and none
    # thinner than the cells of the board under it
    assert [cells(None, board, across) for board, across in
            ((3, 6), (12, 6), (6, 12), (12, 24), (4, 16))] == [2, 2, 3, 5, 2]
    # a number that is asked for is made where the cells of the board allow it
    assert [cells(n, 12) for n in (2, 3, 5)] == [2, 3, 5]
    assert cells(5, 3) == 2 and cells(0) == 1       # 0: one cell from edge to edge
    d = _line()
    d["mesh"]["gap_cells"] = "auto"
    assert sp.normalize(d)["mesh"]["gap_cells"] == "auto"


def test_the_mesh_advice_names_what_a_gap_needs():

    def about_gaps(d):
        return [w for w in sp.build(d).warnings if w.startswith("mesh:") and "gap" in w]

    # three cells across the board hold the edges of a 0.4 mm gap, and of nothing narrower
    assert about_gaps(_pair()) == []
    narrow = about_gaps(_pair(gap=0.2))
    assert len(narrow) == 1 and narrow[0].startswith(
        "mesh: the gap between 'line' and 'other' is 0.2 mm wide and the cells beside the plane "
        "of the two are 0.303 mm thick along z.")
    assert narrow[0].endswith('Set mesh.min_cells to {"substrate": [0, 0, 4]}.')
    assert about_gaps(_pair(gap=0.2, board=4)) == []
    # more cells across the gap than the board has room for
    short = about_gaps(_pair(gap_cells=4))
    assert len(short) == 1 and short[0].startswith(
        "mesh: gap_cells asks for 4 cells across the gap between 'line' and 'other' (0.4 mm); "
        "the grid makes 2,")
    assert short[0].endswith('Set mesh.min_cells to {"substrate": [0, 0, 5]}.')
    assert about_gaps(_pair(gap_cells=4, board=5)) == []


def test_a_far_field_monitor_gets_its_surface():

    def dipole(z_low="pml"):
        return {"unit": "mm", "frequency": {"min": 0.8, "max": 1.2, "unit": "GHz"},
                "objects": [{"name": "arm", "shape": "box", "center": [0, 0, 36],
                             "size": [2, 0, 70], "material": "pec"}],
                "ports": [{"name": "feed", "center": [0, 0, 0.5], "size": [2, 0, 1],
                           "voltage_axis": "z", "impedance": 50}],
                "monitors": [{"name": "pattern", "type": "far_field", "frequencies": [0.9, 1.1]}],
                "domain": {"padding": [[60, 60], [60, 60], [0 if z_low == "pec" else 60, 60]]},
                "boundaries": {"x": "pml", "y": "pml", "z": [z_low, "pml"]},
                "mesh": {"cells_per_wavelength": 12}}

    free = sp.build(dipole())
    (record,) = free.far_fields
    assert record["name"] == "pattern" and record["freqs"] == [0.9e9, 1.1e9]
    assert len(record["faces"]) == 6 and record["walls"] == []
    # half way between the objects and the absorber on every side (um)
    np.testing.assert_allclose(record["low"], [-31e3, -30e3, -30e3])
    np.testing.assert_allclose(record["high"], [31e3, 30e3, 101e3])
    names = {m.name for m in free.sim.monitors}
    assert {face[2] for face in record["faces"]} <= names and "pattern" not in names

    ground = sp.build(dipole("pec"))
    (record,) = ground.far_fields
    assert len(record["faces"]) == 5 and record["walls"] == [[2, -1, "pec"]]
    assert record["low"][2] == 0.0 and record["origin"][2] == 0.0
    assert "whole" not in record
    half = dipole("pec")
    half["monitors"][0]["whole"] = True
    assert sp.build(half).far_fields[0]["whole"]

    for change, says in (
            (lambda d: d["boundaries"].update(x="periodic"), "periodic structure"),
            (lambda d: d["boundaries"].update(z=["pec", "pec"]), "conducting walls on both sides"),
            (lambda d: d["domain"].update(padding=[[60, 60], [60, 60], [60, 0]]),
             "no air between the objects and the absorber"),
            (lambda d: d["monitors"][0].update(whole=True), "for a model with")):
        d = dipole()
        change(d)
        with pytest.raises(sp.SpecError, match=says):
            sp.build(d)


def test_a_port_on_an_outer_face_of_the_domain_is_refused():
    """A run would refuse it. The builder says so, while the description can still be changed."""
    d = patch()
    d["objects"][3].update(center=[-2.905, -12, 0.794], size=[2.46, 16, 0])  # to the board edge
    d["ports"][0]["center"] = [-2.905, -20, 0.397]
    assert sp.build(d).ports[0].name == "feed"                  # with air behind the port
    d["domain"]["padding"] = [[6, 6], [0, 6], [0, 10]]
    with pytest.raises(sp.SpecError) as refused:
        sp.build(d)
    assert str(refused.value) == (
        "port 'feed' lies on the outer face of the domain at y = -20 mm. A port needs room on "
        "both sides: leave space between it and that face (domain.padding, or a larger "
        "domain.size)")


def test_a_port_at_the_middle_of_a_thin_conductor_is_read_on_the_plane_it_is_taken_at():
    """Two arms 35 um thick with the port drawn at the middle of their thickness. The grid has a
    line on each face and none between them, so the port is taken on a face, and its monitor has
    to record there: left at the middle, the voltage of the port could not be read after the
    run."""
    from openem import ports as ports_core
    from openem import rf
    from openem.scene import boundaries

    d = {
        "unit": "mm", "frequency": {"min": 1, "max": 6, "unit": "GHz"},
        "objects": [
            {"name": "arm_left", "shape": "polygon", "axis": "z", "range": [-0.0175, 0.0175],
             "vertices": [[-0.5, -0.5], [-0.5, 0.5], [-24.5, 14.36], [-24.5, -14.36]],
             "material": "pec"},
            {"name": "arm_right", "shape": "polygon", "axis": "z", "range": [-0.0175, 0.0175],
             "vertices": [[0.5, -0.5], [24.5, -14.36], [24.5, 14.36], [0.5, 0.5]],
             "material": "pec"},
        ],
        "ports": [{"name": "feed", "center": [0, 0, 0], "size": [1, 1, 0], "voltage_axis": "x",
                   "impedance": 50}],
        "domain": {"padding": "auto"},
        "boundaries": {"x": "pml", "y": "pml", "z": "pml"},
        "mesh": {"cells_per_wavelength": 20},
    }
    built = sp.build(d)
    sim = rf.attach(built.sim, built.ports, drive="feed",
                    source_time=rf.default_source_time(built.freqs))
    grid = boundaries.build_grid(sim)
    lines = np.asarray(grid.axes[2].edges) * 1e6
    assert not np.any(np.abs(lines) < 1e-6)                      # no line at the middle
    cells = ports_core.locate(grid, built.ports[0])
    plane = float(lines[cells.lo[2]])
    assert abs(plane) == pytest.approx(17.5, abs=1e-6)           # a face of the arms
    monitor = next(m for m in sim.monitors if m.name == ports_core.monitor_name("feed"))
    assert monitor.center[2] == pytest.approx(plane, abs=1e-9)
    assert tuple(monitor.center[:2]) == (0.0, 0.0) and tuple(monitor.size) == (1000.0, 1000.0, 0)
    # a port that lies on a grid line keeps its monitor where it was drawn, to the last digit
    b = sp.build(patch())
    sim = rf.attach(b.sim, b.ports, drive="feed", source_time=rf.default_source_time(b.freqs))
    monitor = next(m for m in sim.monitors if m.name == ports_core.monitor_name("feed"))
    assert tuple(monitor.center) == tuple(float(v) for v in b.ports[0].center)


def test_the_walls_of_a_cavity_are_conducting_where_they_are_drawn():
    """A round cavity cut into a block of metal that is taller: its floor, its ceiling and no edge
    between the two are conducting."""
    from openem.scene import media

    built = sp.build({
        "unit": "mm", "frequency": {"min": 2, "max": 6, "unit": "GHz"},
        "objects": [{"name": "block", "shape": "box", "center": [0, 0, 7.5], "size": [60, 60, 19],
                     "material": "pec"},
                    {"name": "cavity", "shape": "cylinder", "center": [0, 0, 7.5], "radius": 25,
                     "length": 15, "axis": "z", "material": "air"}],
        "ports": [{"name": "1", "center": [-10, 0, 0.5], "size": [0, 1, 1], "voltage_axis": "z"}],
        "domain": {"center": [0, 0, 7.5], "size": [60, 60, 19]},
        "boundaries": {"x": "pec", "y": "pec", "z": "pec"}})
    assert not [n for n in built.notes + built.warnings if "metal of block" in n]
    lines = [np.asarray(getattr(built.sim.grid.boundaries, a)) / 1e3 for a in "xyz"]
    i, j = (int(np.argmin(abs(v))) for v in lines[:2])
    ex = media.conducting_edges(media.pec_point_sample_sim(built.sim))[0][i, j]
    np.testing.assert_array_equal(ex, (lines[2][:-1] < 1e-9) | (lines[2][:-1] > 15 - 1e-9))


def test_a_body_drawn_by_its_surface():
    """A pyramid of triangles: its bounds, its inside, and what is wrong with an open surface."""
    corners = [[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0], [0, 0, 4]]
    faces = [[0, 1, 2], [0, 2, 3], [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
    d = {"unit": "mm", "frequency": {"min": 2, "max": 6, "unit": "GHz"},
         "objects": [{"name": "tip", "shape": "mesh", "vertices": corners, "faces": faces,
                      "material": "pec"}],
         "ports": [{"name": "1", "center": [0, 0, 5], "size": [0, 0, 2], "voltage_axis": "z"}],
         "domain": {"padding": 5}}
    built = sp.build(d)
    shape = built.sim.structures[0].geometry
    np.testing.assert_allclose(shape.bounds, [[-2e3, -2e3, 0], [2e3, 2e3, 4e3]])
    at = np.array([[0.9, 0.9, 2.0], [1.1, 0.9, 2.0], [0, 0, 3.9]]).T * 1e3
    np.testing.assert_array_equal(shape.inside(*at), [True, False, True])
    # only the flat floor asks for a grid line, not the slanted sides or the tip
    from openem.scene import meshing

    assert meshing._flat_ends(shape) == ((False, False), (False, False), (True, False))
    d["objects"][0]["faces"] = faces[:-1]
    with pytest.raises(sp.SpecError, match="3 sides of its triangles .* close it"):
        sp.normalize(d)
    d["objects"][0]["faces"] = [*faces[:-1], [3, 0, 5]]
    with pytest.raises(sp.SpecError, match="whole numbers from 0 to 4"):
        sp.normalize(d)


def test_a_metal_film_solved_inside(tmp_path, monkeypatch):
    """What a film of two skin depths takes from a wave that meets it head on: 4 R / eta0 of its power, with
    the resistance of a foil with nothing behind it. A perfect conductor with a surface resistance has the
    one of a thick metal."""
    sigma, t = 1e4, 0.1                                         # S/m, mm
    d = {"unit": "mm", "frequency": {"min": 9, "max": 11, "points": 3, "unit": "GHz"},
         "materials": {"film": {"conductivity": sigma, "solve_inside": True}},
         "objects": [{"name": "film", "shape": "box", "center": [0, 0, 0], "size": [9, 9, t],
                      "material": "film"}],
         "sources": [{"type": "plane_wave", "axis": "z", "direction": "+", "position": -6,
                      "polarization": "x"}],
         "monitors": [{"name": n, "type": "flux", "center": [0, 0, z], "size": [9, 9, 0]}
                      for n, z in (("before", -4), ("behind", 4))],
         "domain": {"center": [0, 0, 0], "size": [3, 3, 16]},
         "boundaries": {"x": "periodic", "y": "periodic", "z": "pml"},
         "mesh": {"min_cells": {"film": [0, 0, 16]}}}
    built = sp.build(d)
    assert type(built.sim.structures[0].medium).__name__ == "Medium"
    assert any("inside is part of the grid" in n and "skin depth is" in n for n in built.notes)
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    data = backend.run(built.sim, task_name="film", verbose=False)
    flux = [float(data[n].flux.values[1]) for n in ("before", "behind")]
    gamma = (1 + 1j) * np.sqrt(np.pi * 10e9 * 4e-7 * np.pi * sigma)
    ohm = (gamma / sigma / np.tanh(gamma * t * 1e-3)).real
    assert flux[0] - flux[1] == pytest.approx(4 * ohm / 376.730313668, rel=0.02)
    d["objects"][0]["size"][2] = 0
    with pytest.raises(sp.SpecError, match="no inside"):
        sp.normalize(d)
    d["materials"]["film"]["conductivity"] = 10.0
    with pytest.raises(sp.SpecError, match="solve_inside asks for the field inside a body of metal"):
        sp.normalize(d)


def test_a_dipole_source_counts_as_a_part():
    """A point dipole beside a plate: the air padding is measured from the two together and
    the far-field surface encloses both. Without that the surface could cut between them."""
    d = {"unit": "mm", "frequency": {"min": 0.8, "max": 1.2, "unit": "GHz"},
         "objects": [{"name": "plate", "shape": "box", "center": [0, 0, 0],
                      "size": [300, 300, 0], "material": "pec"}],
         "sources": [{"type": "dipole", "center": [0, 0, 75], "polarization": "x"}],
         "monitors": [{"name": "pattern", "type": "far_field", "frequencies": [1.0]}],
         "domain": {"padding": 100}, "mesh": {"cells_per_wavelength": 12}}
    built = sp.build(d)
    np.testing.assert_allclose(built.sim.bounds, [[-250e3, -250e3, -100e3], [250e3, 250e3, 175e3]])
    (record,) = built.far_fields
    np.testing.assert_allclose(record["low"], [-200e3, -200e3, -50e3])
    np.testing.assert_allclose(record["high"], [200e3, 200e3, 125e3])


def test_a_lossy_sheet_on_the_upper_wall_is_reported():
    """The edges on the upper conducting wall of an axis belong to the wall, which has no loss:
    a copper sheet drawn there would lose nothing without a word."""

    def line(top, height, plane="copper", wall="pec"):
        return {"unit": "mm", "frequency": {"min": 4, "max": 6, "unit": "GHz"},
                "materials": {"board": {"permittivity": 2.2},
                              "copper": {"conductivity": 5.8e7, "thickness": 0.035}},
                "objects": [{"name": "board", "shape": "box", "center": [0, 0, 0.8],
                             "size": [8, 20, 1.6], "material": "board"},
                            {"name": "strip", "shape": "box", "center": [0, 0, 0.8],
                             "size": [1.3, 20, 0], "material": "copper"},
                            {"name": "floor", "shape": "box", "center": [0, 0, 0],
                             "size": [8, 20, 0], "material": "copper"},
                            {"name": "lid", "shape": "box", "center": [0, 0, top],
                             "size": [8, 20, 0], "material": plane}],
                "ports": [{"name": "1", "center": [0, -6, 0.4], "size": [1.3, 0, 0.8],
                           "voltage_axis": "z", "impedance": 50}],
                "domain": {"center": [0, 0, height / 2], "size": [8, 16, height]},
                "boundaries": {"x": "pec", "y": "pml", "z": ["pec", wall]}}

    def said(built):
        return [w for w in built.warnings if "loses no power" in w]

    on_the_wall = said(sp.build(line(1.6, 1.6)))
    assert len(on_the_wall) == 1 and on_the_wall[0].startswith(
        "lid: this metal sheet lies on the conducting wall of the domain at z = 1.6 mm")
    # the sheet on the lower wall has its edges on the grid, and so has a lid inside the domain
    assert said(sp.build(line(1.6, 2.4))) == []
    # a perfect conductor has nothing to lose, and under an absorber the grid goes on
    assert said(sp.build(line(1.6, 1.6, plane="pec"))) == []
    assert said(sp.build(line(1.6, 1.6, wall="pml"))) == []


def test_a_resistive_film_is_a_sheet_with_a_surface_conductivity():
    """It is placed by the rule of the metal sheets, and another sheet does not move it."""
    film = {"name": "film", "shape": "box", "center": [0, 0, 0.8], "size": [4, 2, 0], "material": "nichrome"}
    d = {"unit": "mm", "frequency": {"min": 2, "max": 4, "points": 3},
         "materials": {"nichrome": {"sheet_resistance": 50}, "board": {"permittivity": 4.4}},
         "objects": [film, {**film, "name": "other", "material": {"sheet_resistance": 100}},
                     {"shape": "box", "center": [0, 0, 0.4], "size": [9, 9, 0.8], "material": "board"}],
         "mesh": {"edge_correction": False}, "resonances": {}}
    assert sp.placing_order(sp.normalize(d)) == [2, 0, 1]
    sheets = [s.medium for s in sp.build(d).sim.structures][1:]
    assert [(m.ss.conductivity, m.tt.conductivity) for m in sheets] == [(0.02, 0.02), (0.01, 0.01)]
    for change, says in (({"size": [4, 2, 0.1]}, "give the object no thickness"),
                         ({"material": {"sheet_resistance": 50, "conductivity": 1}}, "takes no property but"),
                         ({"material": {"sheet_resistance": 0}}, "sheet_resistance")):
        with pytest.raises(sp.SpecError, match=says):
            sp.normalize({**d, "objects": [{**film, **change}]})
    with pytest.raises(sp.SpecError, match="background cannot be a resistive film"):
        sp.normalize({**d, "background": "nichrome"})


def test_a_film_whose_charges_are_slow_to_follow(tmp_path, monkeypatch):
    """A sheet with a resistance and an inductance in series, such as graphene, in a wave that meets it head
    on: what comes back and what goes through for a shunt impedance across a line of 377 ohm."""
    ohm, henry, eta = 130.0, 2e-9, 376.730313668
    d = {"unit": "mm", "frequency": {"min": 8, "max": 12, "points": 3, "unit": "GHz"},
         "materials": {"film": {"sheet_resistance": ohm, "sheet_inductance": henry}},
         "objects": [{"name": "film", "shape": "box", "center": [0, 0, 0], "size": [9, 9, 0],
                      "material": "film"}],
         "sources": [{"type": "plane_wave", "axis": "z", "direction": "+", "position": -6,
                      "polarization": "x"}],
         "monitors": [{"name": n, "type": "flux", "center": [0, 0, z], "size": [9, 9, 0]}
                      for n, z in (("behind", 4), ("back", -8))],
         "domain": {"center": [0, 0, 0], "size": [3, 3, 20]},
         "boundaries": {"x": "periodic", "y": "periodic", "z": "pml"}, "mesh": {"cells_per_wavelength": 40}}
    built = sp.build(d)
    f = np.array([8e9, 10e9, 12e9])
    z = ohm + 2j * np.pi * f * henry
    sheet = built.sim.structures[0].medium
    for m in (sheet.ss, sheet.tt):                           # (eps - 1) t in um, for exp(-i w t)
        found = (np.asarray(m.eps_model(f)) - 1) * 1e-6 * -2j * np.pi * f * 8.8541878128e-12
        np.testing.assert_allclose(found, 1 / z.conj(), rtol=1e-9)
    assert sp.material_label(d["materials"]["film"]) == "film of 130 ohm and 2e-09 henry per square"
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    data = backend.run(built.sim, task_name="film", verbose=False)
    through, back = 2 * z / (2 * z + eta), eta / (2 * z + eta)
    np.testing.assert_allclose(data["behind"].flux.values, np.abs(through) ** 2, rtol=0.005)
    np.testing.assert_allclose(-data["back"].flux.values, np.abs(back) ** 2, rtol=0.005)
    with pytest.raises(sp.SpecError, match="takes no property but"):
        sp.normalize({**d, "materials": {"film": {"sheet_inductance": henry}}})


def test_a_sheet_on_the_surface_of_an_object_stays_metal():
    """A board described from the bottom up: the ground sheet is listed before the substrate
    whose lower face it lies on. Placed as listed, the substrate would replace it."""
    d = patch()
    by_name = {o["name"]: o for o in d["objects"]}
    d["objects"] = [by_name[n] for n in ("ground", "patch", "substrate", "line")]
    out = sp.normalize(d)
    assert [o["name"] for o in out["objects"]] == ["ground", "patch", "substrate", "line"]
    # the two sheets on the faces of the substrate follow it, in the order they are listed in
    assert sp.placing_order(out) == [2, 0, 1, 3]
    # as listed when nothing is lost: sheets after the substrate, or on no face of it
    assert sp.placing_order(sp.normalize(patch())) == [0, 1, 2, 3]
    apart = copy.deepcopy(d)
    apart["objects"][0]["center"] = [0, 0, -1.0]                    # the ground, below the board
    assert sp.placing_order(sp.normalize(apart)) == [0, 2, 1, 3]
    beside = copy.deepcopy(d)
    beside["objects"][1]["center"] = [40, 4, 0.794]                 # the patch, beside the board
    assert sp.placing_order(sp.normalize(beside)) == [1, 2, 0, 3]
    # the end of a cylinder along the normal of the sheet is a face, its side is not
    post = {"name": "post", "shape": "cylinder", "center": [0, 0, 2], "radius": 3, "length": 4,
            "axis": "z", "material": {"permittivity": 9}}
    plate = {"name": "plate", "shape": "box", "center": [0, 0, 4], "size": [4, 4, 0],
             "material": "pec"}
    two = {"unit": "mm", "frequency": {"min": 1, "max": 2}, "objects": [plate, post],
           "sources": [{"type": "plane_wave", "axis": "z", "position": -20, "polarization": "x"}]}
    assert sp.placing_order(sp.normalize(two)) == [1, 0]
    two["objects"][1] = dict(post, axis="x")
    assert sp.placing_order(sp.normalize(two)) == [0, 1]

    b = sp.build(d)
    assert [s.name for s in b.sim.structures] == ["substrate", "ground", "patch", "line"]
    assert sum("stays metal" in note for note in b.notes) == 2
    assert not any("covers it" in w for w in b.warnings)
    assert not any("stays metal" in note for note in sp.build(patch()).notes)

    # a sheet inside a later box is replaced, as the order says, and the builder says so
    inside = patch()
    inside["objects"][0], inside["objects"][2] = inside["objects"][2], inside["objects"][0]
    inside["objects"][0]["center"] = [0, 4, 0.4]                    # the patch, inside the board
    b = sp.build(inside)
    assert [s.name for s in b.sim.structures] == ["patch", "substrate", "ground", "line"]
    (warning,) = [w for w in b.warnings if "covers it" in w]
    assert warning.startswith("patch: substrate, which is listed after it, covers it completely")


def test_an_order_that_starts_to_travel_in_the_band_is_warned_of():
    """With periodic sides and an absorber, the frequencies at which a diffraction order starts
    to travel are named when the pulse excites them well: in the band, or within one standard
    deviation of its spectrum from it."""

    def cell(period, phase=None, band=(8, 12), lid="pml"):
        return {"unit": "mm", "frequency": {"min": band[0], "max": band[1], "unit": "GHz"},
                "objects": [{"name": "patch", "shape": "box", "center": [0, 0, 2],
                             "size": [10, 8, 0], "material": "pec"}],
                "ports": [{"name": "feed", "center": [-3, 0, 1], "size": [0, 0, 2],
                           "voltage_axis": "z", "impedance": 50}],
                "domain": {"center": [0, 0, 8], "size": [period, period, 16]},
                "boundaries": {"x": "periodic", "y": "periodic", "z": ["pec", lid],
                               **({"phase": phase} if phase else {})}}

    def told(description):
        return [w for w in sp.build(description).warnings if "starts to travel" in w
                or "start to travel" in w]

    # 24 mm and 150 degrees: order -1 along x from 7.287 GHz, the first along y from 13.53 GHz
    (one,) = told(cell(24, {"x": 150}))
    assert "7.287 GHz (order -1 along x, 0 along y)" in one and "13.53 GHz" in one
    assert "half a wavelength of air" in one
    # 16 mm and 60 degrees: 3.12 and 15.6 GHz, more than a standard deviation outside 8 to 12
    assert told(cell(16, {"x": 60})) == []
    # no phase: one wavelength across the cell, here at 9.993 GHz
    (plain,) = told(cell(30))
    assert plain.startswith("boundaries: a diffraction order starts to travel at 9.993 GHz")
    # a closed cell has no absorber for the wave to run along
    assert told(cell(30, lid="pec")) == []
    assert sp._order_starts({"x": (0.5, 0.03)}, 2.0, 1e9, 3e9) == [
        (pytest.approx(sp.C0 / 0.12), (-1,)), (pytest.approx(sp.C0 / 0.12), (0,))]


def test_a_port_wider_than_the_wire_it_feeds_is_pointed_out():
    """A square port as wide as a round wire hangs in the air at its corners, a fifth of its width: the
    dipole's resistance comes out 8 ohm too high."""
    def warned(side, **metal):
        built = sp.build({
            "unit": "mm", "frequency": {"min": 0.9, "max": 1.1, "points": 3, "unit": "GHz"},
            "materials": {"wire": metal or {"conductivity": 5.8e7}},
            "objects": [{"name": n, "shape": "cylinder", "center": [0, 0, s * 35.5], "radius": 1.5,
                         "length": 70, "axis": "z", "material": "wire"} for n, s in (("up", 1), ("low", -1))],
            "ports": [{"name": "feed", "center": [0, 0, 0], "size": [side, side, 1], "voltage_axis": "z"}],
            "mesh": {"cells_per_wavelength": 10}})
        return [w for w in built.warnings if w.startswith("port 'feed'")]

    assert warned(2.1) == [] and warned(0) == []
    wide = warned(3)
    assert len(wide) == 2 and "of its width only" in wide[0]


def test_a_metal_at_optical_frequencies(monkeypatch, tmp_path):
    """What a film of silver returns and passes on, against the closed form for a layer."""
    from openem.ui import studio
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path / "work")
    thick, lam, eps = 40.0, 600.0, -16 + 0.5j
    given = {"unit": "nm", "wavelength": {"min": lam, "max": lam, "points": 1},
             "materials": {"silver": {"permittivity": eps.real, "permittivity_imag": eps.imag}},
             "objects": [{"name": "film", "shape": "box", "center": [0, 0, 0], "size": [20, 20, thick],
                          "material": "silver"}],
             "sources": [{"type": "plane_wave", "axis": "z", "direction": "-", "position": 250,
                          "polarization": "x"}],
             "monitors": [{"name": name, "type": "diffraction", "axis": "z", "position": at, "direction": way}
                          for name, at, way in (("up", 350, "+"), ("down", -250, "-"))],
             "domain": {"center": [0, 0, 0], "size": [20, 20, 800]},
             "boundaries": {"x": "periodic", "y": "periodic", "z": "pml"}}
    lines = np.asarray(sp.build(given).sim.grid.boundaries.z) * 1e3
    assert np.diff(lines[np.abs(lines) < 21]).max() < lam / (2 * np.pi * 4) / 5          # sqrt(-16) = 4i
    studio.run(given, tmp_path)
    out = studio.results(tmp_path)
    found = {m["monitor"]: float(np.sum(m["power"])) for m in out["diffraction"]}
    k, n = 2 * np.pi / lam, np.sqrt(eps)
    r, p = (1 - n) / (1 + n), np.exp(1j * k * n * thick)
    back, on = r * (1 - p**2) / (1 - r**2 * p**2), (1 - r**2) * p / (1 - r**2 * p**2)
    assert found["up"] == pytest.approx(abs(back) ** 2, abs=0.002)
    assert found["down"] == pytest.approx(abs(on) ** 2, rel=0.01)      # 0.03 of the power
    for wrong, words in (({"permittivity": -16}, "also needs permittivity_imag"),
                         ({"permittivity": -16, "permittivity_imag": -1}, "at least 0"),
                         ({"permittivity": -16, "permittivity_imag": 1, "conductivity": 5}, "alone"),
                         ({"permittivity": -16, "permittivity_imag": 1, "permeability": 2}, "alone")):
        with pytest.raises(sp.SpecError, match=words):
            sp.normalize({**given, "materials": {"silver": wrong}})


def test_a_description_for_finite_elements():
    """The same simulation, without the grid, the time and the pulses of FDTD."""
    from openem.ui import studio
    d = {"frequency": {"min": 2, "max": 4, "points": 11}, "solver": "fem",
         "objects": [{"name": "board", "shape": "box", "center": [0, 0, 0.5], "size": [20, 20, 1],
                      "material": {"permittivity": 3, "loss_tangent": 0.01}},
                     {"name": "strip", "shape": "box", "center": [0, 0, 1], "size": [20, 2, 0],
                      "material": {"conductivity": 5.8e7}}],
         "ports": [{"name": "a", "center": [-10, 0, 0.5], "size": [0, 2, 1], "voltage_axis": "z"}],
         "boundaries": {"z": ["pec", "pml"]}, "mesh": {"order": 3, "max_step": {"board": [3, 2, 1]}},
         "run": {"sweep": 0}}
    built = sp.build(d)
    assert built.fem == {"order": 3, "density": 1.0, "max_elements": 3_000_000, "sizes": {"board": 1000.0},
                         "edges": 2.0, "finest": 0.0, "sweep": 0.0}
    rough = sp.build({**d, "mesh": {"edges": 0, "finest": 0.1}})
    assert rough.fem["edges"] == 0 and rough.fem["finest"] == pytest.approx(100.0)         # um
    assert any("mesh.edges is 0" in text for text in rough.warnings)
    assert not any("mesh.edges" in text for text in built.warnings)
    assert not built.sim.sources and built.sim.structures[0].medium.conductivity > 0
    assert any("finite elements" in text for text in built.notes)
    assert not any("modelled as" in text or "on the grid" in text for text in built.notes + built.warnings)
    assert any("thickness of the foil" in text for text in built.warnings)
    assert sp.build(built.spec).spec == built.spec                # what is stored can be read again
    shown = studio.preview(d)
    expected = shown["report"].pop("expected")
    if expected is not None:                                      # Gmsh is there
        assert expected["solutions"] == 11 and expected["unknowns"] > 5 * expected["tetrahedra"] > 500
        assert 0 < expected["gpu"]["seconds"] < expected["cpu"]["seconds"]
    assert shown["report"] == {"solver": "fem", "order": 3, "solutions": {"frequencies": 11, "all": True},
                               "frequency": [2e9, 4e9], "runs": 1}
    assert shown["absorber"]["z"][0] == 0 and shown["absorber"]["x"][0] > 10
    assert "solver" not in sp.normalize({**d, "solver": "fdtd", "mesh": {}, "run": {}})


def test_a_description_for_the_other_solver():
    d = {"frequency": {"min": 2, "max": 4},
         "mesh": {"cells_per_wavelength": 30, "max_step": {"ball": [1, 1, 1]}},
         "objects": [{"name": "ball", "shape": "sphere", "center": [0, 0, 0], "radius": 3,
                      "material": "pec"}],
         "ports": [{"name": "a", "center": [0, 0, 4], "size": [0, 1, 2], "voltage_axis": "z"}]}
    made, left = sp.for_solver(d, "fem")
    assert left == {"mesh": d["mesh"]} and made["mesh"] == {}    # the size of a cell is none for an element
    assert sp.normalize(made)["solver"] == "fem" and "solver" not in d
    made |= {"run": {"sweep": 0.01}, "mesh": {"max_step": {"ball": 2}}}
    assert sp.for_solver(made, "fem") == (made, {})              # its own stays where it is
    back, left = sp.for_solver(made, "fdtd")
    assert left == {"run": {"sweep": 0.01}, "mesh": {"max_step": {"ball": 2}}}
    assert back["run"] == back["mesh"] == {} and "solver" not in back
    made["mesh"] = {}
    assert sp.for_solver(sp.normalize(made), "fdtd")[1] == {
        "mesh": {"order": 2, "density": 1.0, "edges": 2.0, "finest": 0.0, "max_elements": 3_000_000},
        "run": {"sweep": 0.01}}
    with pytest.raises(sp.SpecError, match="solver"):
        sp.for_solver(d, "mom")


@pytest.mark.parametrize("change, said", [
    ({"solver": "fdtd"}, "mesh.order is for finite elements"),
    ({"solver": "mom"}, "solver"),
    ({"mesh": {"order": 4}}, "mesh.order"),
    ({"mesh": {"edges": -1}}, "mesh.edges"),
    ({"mesh": {"finest": -0.1}}, "mesh.finest"),
    ({"mesh": {"conformal": True}}, "mesh.conformal"),
    ({"mesh": {"cells_per_wavelength": 30}}, "mesh.cells_per_wavelength"),
    ({"run": {"time": 1e-9}}, "run.time"),
    ({"run": {"shutoff": 1e-3}}, "run.shutoff"),
    ({"background": {"ferrite": {"saturation": 0.3, "field": [0, 0, 0.2]}}}, "ferrites"),
    ({"ports": [{"name": "a", "center": [0, 0, 0.5], "size": [1, 2, 1], "voltage_axis": "z"}]}, "volume"),
    ({"ports": [], "sources": [{"type": "dipole", "center": [0, 0, 0], "polarization": "z"}]}, "dipole"),
    ({"ports": [], "sources": [{"type": "plane_wave", "axis": "z", "polarization": "x", "position": 9}]},
     '"box"')])
def test_what_finite_elements_refuse(change, said):
    d = {"frequency": {"min": 2, "max": 4}, "solver": "fem", "mesh": {"order": 3},
         "objects": [{"shape": "sphere", "center": [0, 0, 0], "radius": 3, "material": "pec"}],
         "ports": [{"name": "a", "center": [0, 0, 4], "size": [0, 1, 2], "voltage_axis": "z"}]}
    with pytest.raises(sp.SpecError, match=said):
        sp.normalize({**d, **change})


def test_a_wave_at_an_angle_for_finite_elements():
    """They take a band that is too wide for a pulse, down to where the wave runs along the cells."""
    d = {"frequency": {"min": 8, "max": 12}, "solver": "fem",
         "objects": [{"shape": "sphere", "center": [0, 0, 0], "radius": 3, "material": "pec"}],
         "sources": [{"type": "plane_wave", "axis": "z", "direction": "-", "position": 5, "polarization": "y",
                      "angle": 50, "towards": "x"}],
         "domain": {"center": [0, 0, 0], "size": [10, 10, 30]},
         "boundaries": {"x": "periodic", "y": "periodic"}}
    built = sp.build(d)
    assert built.sim.boundary_spec.x.minus.bloch_vec == pytest.approx(
        np.sin(np.radians(50)) * 10e9 * 10e-3 / sp.C0)
    assert any("73.2" in note and "degrees" in note for note in built.notes)        # asin(sin 50 * 10 / 8)
    with pytest.raises(sp.SpecError, match="up to 7.66044 GHz"):
        sp.build({**d, "frequency": {"min": 7.6, "max": 12.4}})
    with pytest.raises(sp.SpecError, match="too wide"):
        sp.build({**d, "solver": "fdtd"})


def test_a_band_that_starts_very_low_does_not_list_its_steps():
    """Thirty periods of 1 MHz are 2e10 steps of a mesh for 50 GHz, 145 GiB as a list."""
    low = {**patch(), "frequency": {"min": 0.001, "max": 50, "unit": "GHz", "points": 11}}
    built = sp.build(low)
    assert sp.MOST_STEPS - 2 <= built.sim.num_time_steps <= sp.MOST_STEPS
    assert any("0.001 GHz would need 3e+04 ns to ring down" in n for n in built.notes)
    assert "tmesh" not in vars(built.sim)
    with pytest.raises(sp.SpecError, match="run.time: 3e\\+04 ns are .* steps of this mesh"):
        sp.build({**low, "run": {"time": 3e-5}})
    plain = sp.build(patch())
    assert not any("ring down" in n for n in plain.notes) and plain.sim.run_time == pytest.approx(200 / 7e9)
