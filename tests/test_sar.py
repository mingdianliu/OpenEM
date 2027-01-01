# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The power a lossy body takes, against the decay of a plane wave and the flux, and means over a mass."""

from types import SimpleNamespace

import numpy as np
import pytest

import openem
from openem import em, sar

F0 = 2.0e14


def lines(n=(14, 12, 10), seed=1):
    step = np.random.default_rng(seed)
    return [np.concatenate([[0.0], np.cumsum(step.uniform(700, 1300, k))]) for k in n]     # um: cells of 1 mm


def test_a_constant_and_a_slope_keep_their_mean():
    edges = lines((24, 24, 24))
    x = 0.5 * (edges[0][:-1] + edges[0][1:])[:, None, None] * np.ones((24, 24, 24))
    rho = np.full(x.shape, 1000.0)
    assert np.allclose(sar.averaged(np.full(x.shape, 7.0), edges, rho, 1e-3), 7.0 / 1000)
    # far from the faces a cube of 10 mm around the middle of the cell, and the mean of a slope is its middle
    got = sar.averaged(x, edges, rho, 1e-3)[12, 12, 12]
    assert got == pytest.approx(x[12, 12, 12] / 1000, rel=0.01)


def test_the_cube_holds_the_mass_asked_for():
    edges = lines()
    rho = np.full([len(e) - 1 for e in edges], 1000.0)
    hot = np.zeros(rho.shape)
    hot[7, 6, 5] = 1.0
    size = np.prod([np.diff(e)[i] for e, i in zip(edges, (7, 6, 5))]) * 1e-18
    for mass in (1e-5, 1e-4, 4e-4):
        assert sar.averaged(hot, edges, rho, mass)[7, 6, 5] == pytest.approx(size / mass, rel=1e-6)
    # at a corner the cube grows until the tissue alone weighs it, and air takes nothing
    rho[:7] = 0.0
    hot[:7] = 5.0
    got = sar.averaged(hot, edges, rho, 1e-4)
    assert not got[:7].any() and got[7, 6, 5] == pytest.approx(size / 1e-4, rel=1e-6)
    with pytest.raises(ValueError, match="weighs"):
        sar.averaged(hot, edges, rho, 1.0)


@pytest.mark.parametrize("sides", [1, 2, 3])
def test_a_cube_that_reaches_out_of_the_body(sides):
    """A body that fills x > 0, or a quarter or an eighth of space, and a cell in its edge: the cube with
    half the side t around h / 2 holds h / 2 + t of tissue across every face of the body, and 2 t along it."""
    h, n, rho, mass = 0.5e-3, 64, 1000.0, 1e-3
    edges = [1e6 * h * (np.arange(n + 1) - n // 2) for _ in range(3)]
    x = np.stack(np.meshgrid(*[1e-6 * 0.5 * (e[:-1] + e[1:]) for e in edges], indexing="ij"))
    tissue = np.all(x[:sides] > 0, axis=0)
    power = np.where(tissue, 1e6 * x[0], 3e9)     # a slope in the body, and a lot outside, not to be counted
    t = np.linspace(0, 10e-3, 200001)
    t = np.interp(mass, rho * (h / 2 + t) ** sides * (2 * t) ** (3 - sides), t)
    got = sar.averaged(power, edges, np.where(tissue, rho, 0.0), mass)
    assert got[(n // 2,) * 3] == pytest.approx(1e6 * (h / 2 + t) / 2 / rho, rel=0.005)
    assert not got[~tissue].any()
    # a cube of 10 mm around 7.25 mm reaches neither the surface nor the end of the grid at 16 mm
    deep = (n // 2 + 14,) * 3
    assert got[deep] == pytest.approx(power[deep] / rho, rel=0.005)


@pytest.fixture
def cpu(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")


def test_a_wave_dies_out_in_a_lossy_half_space(cpu):
    """What is taken per volume falls off as the square of the field, and adds up to the flux that goes in."""
    eps, loss = 4.0, 0.9
    medium = em.Medium(permittivity=eps, conductivity=2 * np.pi * F0 * loss * em.EPSILON_0)
    box = dict(center=(0, 0, 1.0), size=(0.2, 0.2, 1.6), freqs=[F0])
    data = openem.run(em.Simulation(
        size=(0.2, 0.2, 6), run_time=1.5e-13, grid_spec=em.GridSpec.uniform(0.02),
        boundary_spec=em.BoundarySpec(x=em.Boundary.periodic(), y=em.Boundary.periodic(),
                                      z=em.Boundary.pml()),
        structures=[em.Structure(geometry=em.Box(center=(0, 0, 5), size=(1, 1, 10)), medium=medium)],
        sources=[em.PlaneWave(center=(0, 0, -1.5), size=(em.inf, em.inf, 0), direction="+",
                              source_time=em.GaussianPulse(freq0=F0, fwidth=3e13))],
        monitors=[em.FieldMonitor(name="e", fields=("Ex", "Ey", "Ez"), colocate=False, **box),
                  em.PermittivityMonitor(name="eps", **box),
                  *(em.FluxMonitor(center=(0, 0, z), size=(em.inf, em.inf, 0), freqs=[F0], name=n)
                    for n, z in (("in", 0.4), ("out", 1.6)))]))
    taken, edges = sar.absorbed(data["e"], data["eps"], data.simulation.grid)
    z = 0.5 * (edges[2][:-1] + edges[2][1:])
    along = taken.mean(axis=(0, 1))
    k = 2 * np.pi * F0 / em.C_0 * np.sqrt(eps + 1j * loss)
    rate = -np.polyfit(z, np.log(along), 1)[0]
    assert rate == pytest.approx(2 * k.imag, rel=0.01)
    between = (z > 0.4) & (z < 1.6)
    total = (along * np.diff(edges[2]))[between].sum() * 0.2 * 0.2 * 1e-18
    flux = data["in"].flux.values.item() - data["out"].flux.values.item()
    assert total == pytest.approx(flux, rel=0.01)
    with pytest.raises(ValueError, match="same points"):
        sar.absorbed(data["e"], SimpleNamespace(eps_xx=data["eps"].eps_xx.isel(z=slice(1, None))),
                     data.simulation.grid)
