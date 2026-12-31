# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A plane wave that starts in a dispersive medium, and one polarized between the axes of the grid."""

import numpy as np
import pytest

import openem
from openem import em

F0 = 2.0e14
FREQS = np.linspace(0.85, 1.15, 7) * F0
GLASSY = em.Lorentz(eps_inf=2.0, coeffs=[(1.5, 3.2e14, 2e12)])


@pytest.fixture(autouse=True)
def cpu(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")


def _run(waves, medium, places, structures=()):
    return openem.run(em.Simulation(
        size=(0.1, 0.1, 4.0), medium=medium, run_time=6e-13, grid_spec=em.GridSpec.uniform(0.025),
        sources=waves, structures=structures, boundary_spec=em.BoundarySpec.pml(z=True), monitors=[
            em.FluxMonitor(center=(0, 0, z), size=(em.inf, em.inf, 0), freqs=FREQS, name=f"P{i}")
            for i, z in enumerate(places)] + [
            em.FieldMonitor(center=(0, 0, z), size=(0, 0, 0), freqs=FREQS, name=f"E{i}")
            for i, z in enumerate(places)]))


def _wave(z=-1.0, **more):
    return em.PlaneWave(center=(0, 0, z), size=(em.inf, em.inf, 0), **{**dict(
        direction="+", source_time=em.GaussianPulse(freq0=F0, fwidth=2.5e13)), **more})


@pytest.mark.parametrize("direction", ["+", "-"])
def test_it_starts_in_a_dispersive_medium(direction):
    s = 1 if direction == "+" else -1
    data = _run([_wave(-s * 1.0, direction=direction)], GLASSY, (0.0, s * 1.0, -s * 1.5))
    n = np.sqrt(np.asarray([complex(GLASSY.eps_model(f)) for f in FREQS]))
    assert np.ptp(n.real) > 0.05
    power = [s * data[f"P{i}"].flux.values for i in range(3)]
    # the loss of the medium between the source and the monitor
    left = [np.exp(-4 * np.pi * FREQS * n.imag * d / 299792458e6) for d in (1.0, 2.0)]
    assert np.abs(power[0] / left[0] - 1).max() < 0.01 and np.abs(power[1] / left[1] - 1).max() < 0.01
    assert np.abs(power[2]).max() < 1e-4                      # nothing goes the other way
    # and the phase is that of the way it went
    e = data["E1"].Ex.values.ravel()
    want = np.exp(2j * np.pi * FREQS * n.real * 2.0 / 299792458e6)
    assert np.abs(np.angle(e / want)).max() < 0.08


def test_polarized_between_the_axes():
    turn = np.deg2rad(30)
    data = _run([_wave(pol_angle=turn)], em.Medium(permittivity=2.25), (0.0,))
    e = [getattr(data["E0"], c).values.ravel() for c in ("Ex", "Ey", "Ez")]
    assert np.abs(data["P0"].flux.values - 1).max() < 0.01
    assert np.abs(e[1] / e[0] - np.tan(turn)).max() < 1e-4 and np.abs(e[2]).max() < 1e-6 * np.abs(e[0]).max()


def test_two_waves_in_a_dispersive_medium():
    """The second, half as strong and turned the other way, adds to the first."""
    one, other = _wave(), _wave(1.0, direction="-", source_time=em.GaussianPulse(freq0=F0, fwidth=2.5e13,
                                                                              amplitude=0.5))
    both, first, second = (_run(w, GLASSY, (0.0,))["E0"].Ex.values.ravel() for w in ([one, other], [one], [other]))
    difference = np.abs(both - first - second) / np.abs(first)
    assert difference[3] < 0.01 and difference.max() < 0.05
