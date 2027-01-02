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

import json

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


def _waves(medium, edge="PML", thick=0.1, size=None, own=True):
    """A box of ``medium`` in a domain with the layers ``edge`` on all sides."""
    import openem.em as em

    lib = em if own else pytest.importorskip("tidy3d")
    source = lib.GaussianPulse(freq0=2e14, fwidth=2e13)
    return lib.Simulation(
        size=(1, 1, 1), run_time=1e-13, grid_spec=lib.GridSpec.uniform(dl=0.05),
        structures=[lib.Structure(geometry=lib.Box(size=size or (lib.inf, lib.inf, thick)),
                                  medium=medium(lib), name="sheet")],
        sources=[lib.PointDipole(polarization="Ex", source_time=source)],
        boundary_spec=lib.BoundarySpec.all_sides(getattr(lib, edge)()))


def _metal(lib):
    return lib.Drude(eps_inf=5.0, coeffs=[(2e15, 1e13)])


def _crystal(lib, *eps):
    return lib.AnisotropicMedium(**{k: lib.Medium(permittivity=e) for k, e in zip(("xx", "yy", "zz"), eps)})


def _turned(lib):
    return lib.FullyAnisotropicMedium(permittivity=((5, 1, 0), (1, 5, 0), (0, 0, 5)))


def _glass(lib):
    return lib.Medium(permittivity=4)


CAN_GROW = {
    "metal": (_metal, {}, '"sheet" (a metal) along x and y'),
    "metal, other layers": (_metal, {"edge": "StablePML"}, '"sheet" (a metal) along x and y'),
    "metal, real loss": (_metal, {"edge": "Absorber"}, None),
    "metal that ends": (_metal, {"size": (0.5, 0.5, 0.1)}, None),
    "metal near the side": (_metal, {"size": (0.94, 0.5, 0.1)}, '"sheet" (a metal) along x:'),
    "glass": (_glass, {}, None),
    "crystal": (lambda lib: _crystal(lib, 6, 4, 5), {}, '"sheet" (an anisotropic medium) along x and y'),
    "nearly even crystal": (lambda lib: _crystal(lib, 4.9, 4.6, 4.9), {}, None),
    "turned crystal": (_turned, {}, '"sheet" (an anisotropic medium) along x and y')}


@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize("name", CAN_GROW)
def test_what_can_grow_in_a_layer_is_named(name, own, capsys, monkeypatch):
    """When a run grew, the note names the structure, its kind and the sides, and says what to do."""
    from openem.nb import backend
    from openem.scene import unread

    monkeypatch.setattr(unread, "_SAID", set())
    medium, how, said = CAN_GROW[name]
    assert backend._advise_on_layers(_waves(medium, own=own, **how)) is (said is not None)
    out = capsys.readouterr().out
    assert ("Absorber() as the boundary" in out) is (said is not None)
    assert said is None or said.rstrip(":") in out


def test_the_page_names_the_film_in_the_layer():
    """The error of a run from a description says the same, and not where nothing of the kind is there."""
    from openem.ui import studio

    told = studio._diverged(_waves(_metal))
    assert '. These structures run into a PML: "sheet" (a metal) along x and y' in told
    assert "slow_absorber" in told
    assert "run into a PML" not in studio._diverged(_waves(_glass))


@pytest.mark.parametrize("medium, said",
                         [(_metal, '"sheet" (a metal)'), (_glass, "just below their cut-off")])
def test_energy_that_rises_again_is_told(medium, said, capsys, monkeypatch):
    """A run that ends with growing fields and no error gets one note: that on metals and crystals where there
    is one in a layer, that on guides otherwise."""
    from openem.nb import backend
    from openem.scene import unread

    monkeypatch.setattr(unread, "_SAID", set())
    trace = [[0, 1.0], [100, 1e-3], [200, 1e-7], [300, 1e-6], [400, 1e-5]]
    backend._advise_on_growth(_waves(medium), {"__meta": np.array(json.dumps({"source_end": 50,
                                                                              "energy_trace": trace}))})
    assert said in capsys.readouterr().out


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


@pytest.mark.parametrize("end", [294, -1])
def test_an_energy_that_is_not_a_number_is_refused(end):
    """A run without any monitor has nothing else to show that its field was lost."""
    step = np.arange(0, 12000, 400)
    lost = np.where(step < 8000, 1.0, np.nan)
    for bad in (lost, np.where(step < 8000, 1.0, np.inf)):
        with pytest.raises(nbmod.DivergenceError, match="at step 8000 it was not finite any more"):
            nbmod._refuse_energy_growth(_traced(step, bad, end))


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


def test_a_crystal_stays_quiet_behind_stable_pml():
    """A slab with the permittivities 12, 3 and 6: behind layers 1.5 times as strong its field grew within
    40,000 steps."""
    pytest.importorskip("cupy")                                  # 540,000 cells
    import openem
    import openem.em as em

    step, c0 = 0.05, 299.792458e12
    crystal = em.AnisotropicMedium(xx=em.Medium(permittivity=12.0), yy=em.Medium(permittivity=3.0),
                                   zz=em.Medium(permittivity=6.0))
    sim = em.Simulation(
        size=(4, 1, 2.5), run_time=40000 * 0.99 * step / np.sqrt(3) / c0, shutoff=0,
        grid_spec=em.GridSpec.uniform(dl=step), boundary_spec=em.BoundarySpec.all_sides(em.StablePML()),
        structures=[em.Structure(geometry=em.Box(size=(em.inf, em.inf, 0.3)), medium=crystal)],
        sources=[em.PointDipole(center=(-0.68, 0.1, 0.05), polarization="Ey",
                                source_time=em.GaussianPulse(freq0=c0 / 1.5, fwidth=c0 / 6))],
        monitors=[em.FieldTimeMonitor(center=(1.08, 0.2, 0.05), size=(0, 0, 0), name="v", interval=10)])
    field = np.abs(openem.run(sim, verbose=False)["v"].Ey.values.ravel())
    assert field[-field.size // 10:].max() < 1e-6 * field.max()
