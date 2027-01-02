# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The power through a plane is the same added up on the GPU, many frequencies at once, as on the host one after
the other. The stopping rule asks for it every 400 steps, of every plane at all its frequencies."""
import numpy as np
import pytest

from openem import em, flux
from openem.scene import build


def _scene(size, x, symmetry=(0, 0, 0)):
    """Planes across each axis of a grid that is not even, whole and in part."""
    y = em.Boundary.pml(num_layers=6) if size[1] else em.Boundary.periodic()
    sides = em.BoundarySpec(x=x, y=y, z=em.Boundary.pml(num_layers=6))
    lines = em.CustomGridBoundaries(coords=tuple(0.6 * np.sin(np.linspace(-1, 1, 25)) / np.sin(1)))
    grid = em.GridSpec(grid_x=lines, grid_y=em.UniformGrid(dl=0.05), grid_z=em.UniformGrid(dl=0.04))
    planes = [((0, 0, 0.1), (em.inf, em.inf, 0)), ((0.1, 0, 0), (0, 0.5, 0.7)), ((0, 0.1, 0), (0.9, 0, em.inf))]
    return build.from_simulation(em.Simulation(
        size=size, run_time=1e-14, grid_spec=grid, boundary_spec=sides, symmetry=symmetry,
        sources=[em.PointDipole(center=(0, 0, 0), polarization="Ez",
                                source_time=em.GaussianPulse(freq0=3e14, fwidth=6e13))],
        monitors=[em.FluxMonitor(name="xyz"[k], center=c, size=s, freqs=[3e14])
                  for k, (c, s) in enumerate(planes) if size[s.index(0)]]))


SCENES = {
    "open": lambda: _scene((1.2, 1.2, 1.2), em.Boundary.pml(num_layers=6)),
    "periodic": lambda: _scene((1.2, 1.2, 1.2), em.Boundary.periodic()),
    "mirror": lambda: _scene((1.2, 1.2, 1.2), em.Boundary.pml(num_layers=6), (1, 0, 0)),
    "flat": lambda: _scene((1.2, 0, 1.2), em.Boundary.pml(num_layers=6)),
}


@pytest.mark.parametrize("quadrature", ["1", "0"])
@pytest.mark.parametrize("name", SCENES)
def test_the_gpu_gives_the_power_of_the_host(name, quadrature, monkeypatch):
    cp = pytest.importorskip("cupy")
    if not cp.is_available():
        pytest.skip("no GPU")
    monkeypatch.setenv("OPENEM_FLUX_COLOCATED", quadrature)
    monkeypatch.setattr(flux, "AT_ONCE", 3000)              # a few frequencies at once, and a rest
    sc, rng = SCENES[name](), np.random.default_rng(1)
    assert sc.flux_monitors
    for m in sc.flux_monitors:
        shape = (4, 17, *(sc.grid.axes[t].n for t in range(3) if t != m.axis))
        data = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
        want = flux.monitor_flux(data, sc.grid, m, quiet=True)
        one = np.concatenate([flux.monitor_flux(data[:, f:f + 1], sc.grid, m, quiet=True) for f in range(17)])
        got = flux.monitor_flux(cp.asarray(data), sc.grid, m, quiet=True)
        assert isinstance(got, np.ndarray) and want.shape == (17,) and np.array_equal(one, want)
        assert got == pytest.approx(want, rel=1e-6, abs=1e-7 * np.abs(want).max())
