# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The energy that a FluxTimeMonitor sees pass through a plane with conductors on it.

A square cable is closed at both ends by a resistor, one of them with a source. Nothing else takes up
energy, so what the other resistor takes went through every plane between them, and nothing stays in a box.
"""
import numpy as np
import pytest

import openem
from openem import em, flux, rf, scene, serialize
from openem.nb import backend
from openem.scene import monitors

OHM = 60.0


@pytest.fixture(params=["cpu", "gpu"])
def engine(request, tmp_path, monkeypatch):
    """The solver a test runs on."""
    if request.param == "gpu":
        pytest.importorskip("cupy")
    monkeypatch.setenv("OPENEM_ENGINE", request.param)
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)


def _cable(d, shield, **more):
    """A wire of 1 mm in a shield of 3 mm, 18 mm long: a structure, or the walls of the domain."""
    wire = em.Structure(geometry=em.Box(size=(1000, 1000, 18000 - 2 * d)), medium=em.PEC)
    around = [em.Structure(geometry=em.Box(size=(em.inf, em.inf, em.inf)), medium=em.PEC),
              em.Structure(geometry=em.Box(size=(3000, 3000, em.inf)), medium=em.Medium())]
    wide = 3000 + 4 * d * shield
    plane = (em.inf, em.inf, 0)
    meters = [em.FluxTimeMonitor(name="middle", center=(0, 0, 0), size=plane),
                em.FluxTimeMonitor(name="back", center=(0, 0, -5000), size=plane, normal_dir="-"),
                em.FluxTimeMonitor(name="between the lines", center=(0, 0, 4000 + 0.3 * d), size=plane),
                em.FluxTimeMonitor(name="box", center=(0, 0, 1000), size=(2000, 2000, 4000)),
                em.FluxTimeMonitor(name="to the walls", center=(0, 0, 1000), size=(3000, 3000, 4000)),
                em.FluxMonitor(name="at a frequency", center=(0, 0, 0), size=plane, freqs=[4e9, 8e9])]
    sim = em.Simulation(
        size=(wide, wide, 18000), structures=[*around[:2 * shield], wire], monitors=meters, run_time=6e-9,
        shutoff=1e-9, boundary_spec=em.BoundarySpec.all_sides(em.PECBoundary()),
        grid_spec=em.GridSpec.uniform(dl=d), **more)
    return sim, [rf.LumpedPort(name=name, center=(0, 0, side * (9000 - d / 2)), size=(1000, 1000, d),
                               voltage_axis=2, impedance=OHM) for name, side in (("source", -1), ("load", 1))]


@pytest.mark.parametrize("shield, symmetry", [(True, (0, 0, 0)), (False, (0, 0, 0)), (True, (1, 1, 0))])
def test_what_goes_in_comes_out(engine, shield, symmetry):
    sim, ports = _cable(250.0, shield, symmetry=symmetry)
    data = rf.solve(sim, ports, [4e9, 8e9], drive="source", verbose=False)
    t, volts = data.voltage_time["source"]
    # the resistor works with the mean of the voltages of two steps
    took = np.sum((0.5 * (volts[1][1:] + volts[1][:-1])) ** 2) * (t[1] - t[0]) / OHM
    run = data.sim_data["source"]

    def energy(name):
        power = run[name].flux
        return float(np.sum(power.values) * (power.t.values[1] - power.t.values[0])) / took
    assert energy("middle") == pytest.approx(1.0, abs=2e-4)
    assert energy("middle") == pytest.approx(-energy("back"), rel=1e-5)
    assert energy("middle") == pytest.approx(energy("between the lines"), rel=1e-5)
    assert abs(energy("box")) < 1e-5 and abs(energy("to the walls")) < 1e-5
    load = np.abs(data.v["source"][1]) ** 2 / (2 * OHM)
    assert np.allclose(run["at a frequency"].flux.values, load, rtol=1e-3)


@pytest.mark.parametrize("flat", [0, 1])
@pytest.mark.parametrize("plates", [False, True])
def test_without_a_size_along_one_axis(engine, flat, plates):
    """The energy through a plane per um, from the samples in time and from the spectrum (Parseval):
    between two plates, and of a plane wave without them. In time H is the mean of two half steps, which
    makes it cos(w dt / 2) of what it is at that frequency."""
    f0, wide = 3e14, 1 - flat

    def along(a, b):
        return tuple((b if d == wide else 0 if d == flat else a) for d in range(3))
    sim = em.Simulation(
        size=along(4.0, 1.0), run_time=1.5e-13, grid_spec=em.GridSpec.uniform(dl=0.05), normalize_index=None,
        structures=[em.Structure(geometry=em.Box(
            center=along(0, side), size=tuple(0.2 if d == wide else em.inf for d in range(3))),
            medium=em.PEC) for side in (-0.45, 0.45)] if plates else [],
        sources=[em.UniformCurrentSource(
            center=(0, 0, -1), size=(em.inf, em.inf, 0), polarization="E" + "xyz"[wide],
            source_time=em.GaussianPulse(freq0=f0, fwidth=3e13))],
        monitors=[em.FluxTimeMonitor(name="t", center=(0, 0, 0.5), size=(em.inf, em.inf, 0)),
                  em.FluxMonitor(name="f", center=(0, 0, 0.5), size=(em.inf, em.inf, 0),
                                 freqs=np.linspace(1e14, 5e14, 201))],
        boundary_spec=em.BoundarySpec(
            x=em.Boundary.periodic(), y=em.Boundary.periodic(), z=em.Boundary.pml()))
    data = openem.run(sim, verbose=False)
    power, spectrum = data["t"].flux, data["f"].flux
    in_time = np.sum(power.values) * (power.t.values[1] - power.t.values[0])
    of_spectrum = 8 * np.pi * np.sum(spectrum.values) * (spectrum.f.values[1] - spectrum.f.values[0])
    assert in_time / of_spectrum == pytest.approx(np.cos(np.pi * f0 * sim.dt), abs=3e-4)


def test_which_planes_are_taken_in_place(tmp_path):
    """Those that meet a conductor, end on a wall or lie on one; the scene keeps it in its file."""
    def flat(**more):
        return em.Simulation(
            size=(8, 8, 8), run_time=1e-13, grid_spec=em.GridSpec.uniform(dl=0.5),
            sources=[em.PointDipole(center=(0, 0, -2), polarization="Ex", source_time=em.GaussianPulse(
                freq0=3e14, fwidth=3e13))],
            monitors=[em.FluxTimeMonitor(name="p", center=(0, 0, 1), size=(4, 4, 0))], **more)
    post = em.Structure(geometry=em.Box(size=(1, 1, 8)), medium=em.PEC)
    walls = em.BoundarySpec.all_sides(em.PECBoundary())
    wide = em.FluxTimeMonitor(name="p", center=(0, 0, 1), size=(em.inf, em.inf, 0))
    on_it = em.FluxTimeMonitor(name="p", center=(0, 0, 4), size=(4, 4, 0))
    for sim, want in ((flat(), False), (flat(structures=[post]), True), (flat(boundary_spec=walls), False),
                      (flat(boundary_spec=walls).updated_copy(monitors=[wide]), True)):
        made = scene.from_simulation(sim)
        assert made.flux_time_monitors[0].in_place is want
        kept = serialize.load(serialize.save(made, tmp_path / "scene.npz"))
        assert kept.flux_time_monitors[0].in_place is want
    # the face of a box on a wall
    made = monitors.flux_time_monitor(sim, on_it, made.grid)
    assert made.in_place and flux.flux_time_geometry(kept.grid, made)["planes"] == []
    sim = flat(boundary_spec=em.BoundarySpec.all_sides(em.Periodic()))
    with pytest.raises(ValueError, match="right at the grid edge"):
        monitors.flux_time_monitor(sim, on_it, scene.from_simulation(sim).grid)
