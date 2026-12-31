# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Currents with complex amplitudes, in runs with real and with complex fields, and the orders of a
grating on either side of it.

A phase shift of a whole turn between the cells of a periodic structure is no shift at all, but the
run it makes holds complex fields: it has to give what the run without a shift gives.
"""

import numpy as np
import pytest

import openem.em as em
from openem import gradient

F0 = 2.0e14
PULSE = em.GaussianPulse(freq0=F0, fwidth=3e13)


@pytest.fixture(autouse=True)
def on_the_cpu(monkeypatch):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")


def _cell(source, turns=0.0):
    """A lossy cell with a block in it, periodic across z."""
    return em.Simulation(
        size=(1.2, 0.8, 1.4), run_time=1.5e-13, shutoff=0, grid_spec=em.GridSpec.uniform(dl=0.1),
        medium=em.Medium(permittivity=1.0, conductivity=2e-3), sources=[source],
        structures=[em.Structure(geometry=em.Box(size=(0.5, 0.4, 0.3)), medium=em.Medium(permittivity=3.0))],
        boundary_spec=em.BoundarySpec(x=em.Boundary.bloch(turns), y=em.Boundary.periodic(),
                                      z=em.Boundary.pml(num_layers=8)),
        monitors=[em.FieldMonitor(size=(1.0, 0.6, 1.2), freqs=[F0], colocate=False, name="all"),
                  em.FluxMonitor(center=(0, 0, 0.5), size=(em.inf, em.inf, 0), freqs=[F0], name="up")])


def _sheet(amplitude):
    x, y = np.linspace(-0.3, 0.3, 4), np.linspace(-0.2, 0.2, 3)
    values = amplitude * np.random.default_rng(2).random((4, 3, 1, 1))
    current = em.ScalarFieldDataArray(values, coords=dict(x=x, y=y, z=[0.0], f=[F0]))
    return em.CustomCurrentSource(center=(0, 0, -0.4), size=(0.6, 0.4, 0), source_time=PULSE,
                                  current_dataset=em.FieldDataset(Ex=current))


def _all(data):
    return np.concatenate([getattr(data["all"], c).values.ravel() * (1.0 if c[0] == "E" else 377.0)
                           for c in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")])


DIPOLE = em.PointDipole(center=(0.2, 0.1, -0.4), polarization="Ex", source_time=PULSE)


@pytest.mark.parametrize("source", [DIPOLE, _sheet(1.0), _sheet(np.exp(0.8j))])
def test_a_shift_of_a_whole_turn_changes_nothing(source):
    real, shifted = (gradient._run(_cell(source, turns)) for turns in (0.0, 1.0))
    size = np.abs(_all(real)).max()
    np.testing.assert_allclose(_all(shifted), _all(real), atol=1e-3 * size)
    assert shifted["up"].flux.item() == pytest.approx(real["up"].flux.item(), rel=1e-3)


@pytest.mark.parametrize("turns", [0.0, 0.3])
def test_the_fields_follow_the_phase_of_the_current(turns):
    """By linearity; a current whose amplitudes are all imaginary has no real part to go by."""
    base = _all(gradient._run(_cell(_sheet(1.0), turns)))
    for turn in (1j, np.exp(0.8j)):
        np.testing.assert_allclose(_all(gradient._run(_cell(_sheet(turn), turns))), turn * base,
                                   atol=1e-4 * np.abs(base).max())


@pytest.mark.parametrize("cells", [(9, 8), (18, 16), (14, 11), (23, 7)])
def test_a_sheet_over_a_whole_period_has_no_gaps(cells):
    """The outermost points of its data coincide with those of the grid, up to rounding."""
    from openem import scene

    dl = 0.05
    size = [n * dl for n in cells]
    x = (np.arange(cells[0]) - 0.5 * (cells[0] - 1)) * dl
    y = (np.arange(cells[1]) - 0.5 * cells[1]) * dl
    current = em.ScalarFieldDataArray(np.ones((*cells, 1, 1)), coords=dict(x=x, y=y, z=[0.0], f=[F0]))
    periodic = em.Boundary.periodic()
    sim = em.Simulation(
        size=(*size, 1.0), run_time=1e-14, grid_spec=em.GridSpec.uniform(dl=dl),
        boundary_spec=em.BoundarySpec(x=periodic, y=periodic, z=em.Boundary.pml()),
        sources=[em.CustomCurrentSource(size=(*size, 0), source_time=PULSE,
                                        current_dataset=em.FieldDataset(Ex=current))])
    sheet, = scene.from_simulation(sim).dipoles
    strength = np.zeros(cells)
    np.add.at(strength, tuple(np.asarray(sheet.indices)[:, :2].T), np.asarray(sheet.coef))
    np.testing.assert_allclose(strength, strength[4, 4])


def test_the_orders_that_a_grating_sends_back():
    """A grating and its mirror image, lit from below and from above: what comes back to the one
    along -z comes back to the other along +z, with the same shares of the two polarizations."""
    def orders(up):
        way = 1.0 if up else -1.0
        source = em.PlaneWave(center=(0, 0, -0.6 * way), size=(em.inf, em.inf, 0), source_time=PULSE,
                              direction="+" if up else "-", angle_theta=0.4 if up else -0.4, angle_phi=0.5,
                              pol_angle=np.pi / 2)
        sides = {a: em.Boundary.bloch_from_source(source, size, k) for k, (a, size) in enumerate(
            (("x", 1.8), ("y", 1.2)))}
        ends = em.Absorber(num_layers=40)
        sim = em.Simulation(
            size=(1.8, 1.2, 2.0), run_time=3e-13, shutoff=1e-7, grid_spec=em.GridSpec.uniform(dl=0.1),
            boundary_spec=em.BoundarySpec(**sides, z=em.Boundary(minus=ends, plus=ends)), sources=[source],
            structures=[em.Structure(geometry=em.Box(center=(0.2, 0.1, 0.1 * way), size=(0.8, 0.5, 0.4)),
                                     medium=em.Medium(permittivity=5.0, conductivity=0.01))],
            monitors=[em.DiffractionMonitor(center=(0, 0, -0.8 * way), size=(em.inf, em.inf, 0), freqs=[F0],
                                            normal_dir="-" if up else "+", name="back")])
        return sides, gradient._run(sim)["back"].amps

    (sides, one), (other_sides, other) = orders(True), orders(False)
    assert sides["x"] == other_sides["x"] and sides["y"] == other_sides["y"]
    one, other = np.abs(one.values), np.abs(other.values)
    assert one.shape == other.shape and np.sort(one.max(axis=(0, 1, 2)))[0] > 0.02
    np.testing.assert_allclose(one, other, atol=2e-3 * one.max())
