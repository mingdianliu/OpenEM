# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Non-finite values are refused at the assembly entry point (nb.backend._refuse_nonfinite_ours).

Background: a parameter-sweep batch once produced NaN mode amplitudes inside a solve job. The NaN
passed through np.angle, np.unwrap and np.interp and only blew up four cells later as
td.Box(size=nan). The solve job's stdout was lost along with a failed notebook conversion, so the
print sentinel at the solver exit could not point at the source. Assembly and scene building were
then shown to be innocent (11 of 11 clean on synthetic finite data), so the refusal moved forward
to the build entry: when the data is bad, name the monitor on the spot and fail closed.

The checks run entirely on CPU and never touch the GPU:
* finite data: build returns a SimulationData as before, bitwise unchanged;
* data with NaN: RuntimeError whose message names fld:xxx;
* OPENEM_NB_ALLOW_NONFINITE=1: downgraded to a warning, assembly continues.
"""

from __future__ import annotations

import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

from openem.nb import backend as nbmod
from openem import scene as scene_mod

FREQ0 = 2.0e14


def _tiny_sim() -> "td.Simulation":
    return td.Simulation(
        size=(1.0, 1.0, 1.0), grid_spec=td.GridSpec.uniform(dl=0.1),
        structures=[],
        sources=[td.PointDipole(
            center=(0, 0, 0), polarization="Ez",
            source_time=td.GaussianPulse(freq0=FREQ0, fwidth=0.2 * FREQ0))],
        monitors=[td.FieldMonitor(center=(0, 0, 0.2), size=(0.6, 0.6, 0),
                                  freqs=[FREQ0], name="field")],
        run_time=1e-13,
        boundary_spec=td.BoundarySpec.all_sides(td.PML(num_layers=6)))


@pytest.fixture(scope="module")
def scene_and_ours():
    sim = _tiny_sim()
    sc = scene_mod.from_simulation(sim)
    spec = {m.name: m for m in sc.field_monitors}["field"]
    rng = np.random.default_rng(7)
    ph = (rng.standard_normal((6, 1, *spec.box))
          + 1j * rng.standard_normal((6, 1, *spec.box))).astype(np.complex128)
    return sim, sc, ph


def test_finite_data_builds(scene_and_ours):
    sim, sc, ph = scene_and_ours
    sd = nbmod.build(sim, sc, {"fld:field": ph})
    arr = np.asarray(sd["field"].Ez.values)
    assert arr.size and np.all(np.isfinite(arr))


def test_nan_data_fails_closed(scene_and_ours):
    sim, sc, ph = scene_and_ours
    bad = ph.copy()
    bad[2, 0, 1, 1, 0] = np.nan + 1j * np.nan
    with pytest.raises(RuntimeError, match=r"fld:field"):
        nbmod.build(sim, sc, {"fld:field": bad})


def test_env_override_downgrades(scene_and_ours, monkeypatch, capsys):
    sim, sc, ph = scene_and_ours
    bad = ph.copy()
    bad[0, 0, 0, 0, 0] = np.inf
    monkeypatch.setenv("OPENEM_NB_ALLOW_NONFINITE", "1")
    sd = nbmod.build(sim, sc, {"fld:field": bad})
    assert sd is not None
    out = capsys.readouterr().out
    assert "fld:field" in out and "WARNING" in out


@pytest.mark.parametrize("edge, metal, said", [("PML", True, True), ("StablePML", True, False),
                                               ("PML", False, False)])
def test_a_metal_in_a_pml_is_named(edge, metal, said, capsys, monkeypatch):
    """When a run grew, the simulation has a metal and a PML, the remedy is printed."""
    import openem.em as em
    from openem.nb import backend
    from openem.scene import unread

    monkeypatch.setattr(unread, "_SAID", set())
    medium = em.Drude(eps_inf=5.0, coeffs=[(2e15, 1e13)]) if metal else em.Medium(permittivity=4)
    sim = em.Simulation(
        size=(1, 1, 1), run_time=1e-13, grid_spec=em.GridSpec.uniform(dl=0.05),
        structures=[em.Structure(geometry=em.Box(size=(em.inf, em.inf, 0.1)), medium=medium)],
        sources=[em.PointDipole(polarization="Ex", source_time=em.GaussianPulse(freq0=2e14, fwidth=2e13))],
        boundary_spec=em.BoundarySpec.all_sides(getattr(em, edge)()))
    backend._advise_on_layers(sim)
    assert ("use StablePML or Absorber" in capsys.readouterr().out) is said


def _traced(step, energy, end=-1):
    """What the solver writes down of a run: its energy over time and when the source stopped."""
    import json

    return {"__meta": np.array(json.dumps({"energy_trace": list(zip(step.tolist(), energy.tolist())),
                                           "source_end": end, "stop": ""}))}


@pytest.mark.parametrize("end", [270000, -1])
def test_the_energy_may_follow_a_source_through_zero(end):
    """A board from 1 MHz on is far below a wavelength: while the pulse lasts its energy is the square of the
    pulse, zeros included. What grows is still refused, from whatever level and also under the pulse."""
    step = np.arange(0, 400000, 200)
    s = (step - 150000) / 30000
    pulse = np.exp(-s ** 2) * np.cos(3 * s - 0.4) ** 2 + 1e-12
    nbmod._refuse_energy_growth(_traced(step, pulse, end))
    for begin, rate in ((280000, 6000.0), (280000, 15000.0), (100000, 15000.0)):
        grows = pulse + np.where(step > begin, 1e-9 * np.exp(np.minimum((step - begin) / rate, 300.0)), 0)
        with pytest.raises(nbmod.DivergenceError, match="exploded"):
            nbmod._refuse_energy_growth(_traced(step, grows, end))


def test_a_source_shorter_than_three_samples():
    """A static field that the source leaves keeps the energy above a thousandth of its peak, and the source
    stopped before the third sample: what then grows is refused by its size."""
    step = np.arange(0, 12000, 400)
    still = np.where(step == 0, 1e-33, np.where(step < 900, 1.0, 2.6e-3))
    nbmod._refuse_energy_growth(_traced(step, still, 294))
    with pytest.raises(nbmod.DivergenceError, match="the source finished injecting at step 294"):
        nbmod._refuse_energy_growth(_traced(step, still + 1e-12 * np.exp(step / 300.0), 294))


def test_a_run_that_really_grows_is_refused():
    """A film of gold of 50 nm that runs into a PML: one of its waves runs backwards, and the layers make it
    grow by many orders after the source. Layers that are stable with it let it ring down."""
    pytest.importorskip("cupy")                                  # 340,000 cells for 10,000 steps
    import openem
    import openem.em as em

    step, c0 = 0.05, 299.792458e12
    gold = em.Drude(eps_inf=5.0, coeffs=[(2.2e15 / (2 * np.pi) * 6, 2e13)])
    pulse = em.GaussianPulse(freq0=c0 / 1.5, fwidth=c0 / 6)

    def film(edge):
        return em.Simulation(
            size=(4, 1, 2.5), run_time=10000 * 0.99 * step / np.sqrt(3) / c0, shutoff=0,
            grid_spec=em.GridSpec.uniform(dl=step), boundary_spec=em.BoundarySpec.all_sides(edge),
            structures=[em.Structure(geometry=em.Box(size=(em.inf, em.inf, step)), medium=gold)],
            sources=[em.PointDipole(center=(-0.7, 0.1, 0.25), polarization="Ey", source_time=pulse)],
            monitors=[em.FieldTimeMonitor(center=(1.1, 0.2, 0.2), size=(0, 0, 0), name="v", interval=10)])

    openem.run(film(em.StablePML()), verbose=False)
    with pytest.raises(nbmod.DivergenceError, match="exploded"):
        openem.run(film(em.PML(num_layers=12)), verbose=False)
