# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A plane wave at an angle whose wave vector along the source plane is the same at every frequency
(``FixedInPlaneKSpec``), over a wide pulse. The fields of the centre frequency alone have the wrong ratio
of E to H elsewhere and send a part of the wave backwards; that is what ``num_freqs=1`` asks for."""

from __future__ import annotations

import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

import openem

F0, THETA = 3.0e14, np.deg2rad(30)
FREQS = F0 * np.array([0.7, 0.8, 1.0, 1.2, 1.3])


def _run(monkeypatch, tmp_path, pol: float, slab: bool, num_freqs: int):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))
    source = td.PlaneWave(center=(0, 0, -1.0), size=(td.inf, td.inf, 0), direction="+", angle_theta=THETA,
                          pol_angle=pol, num_freqs=num_freqs,
                          source_time=td.GaussianPulse(freq0=F0, fwidth=0.2 * F0))
    size = (0.1, 0.1, 3.4)
    boundaries = td.BoundarySpec(x=td.Boundary.bloch_from_source(source=source, domain_size=size[0], axis=0),
                                 y=td.Boundary.periodic(), z=td.Boundary.pml(num_layers=30))
    block = td.Structure(geometry=td.Box(size=(td.inf, td.inf, 0.2)), medium=td.Medium(permittivity=4.0))
    data = openem.run(td.Simulation(
        size=size, sources=[source], structures=[block] if slab else [], boundary_spec=boundaries,
        grid_spec=td.GridSpec.uniform(dl=0.02), run_time=2e-13, shutoff=1e-7,
        monitors=[td.FluxMonitor(center=(0, 0, z), size=(td.inf, td.inf, 0), freqs=list(FREQS), name=name)
                  for name, z in (("back", -1.2), ("through", 1.0))]))
    return data["back"].flux.values, data["through"].flux.values


def _slab(pol: float) -> np.ndarray:
    """Transmission of the slab at every frequency, for the wave vector along it of the centre."""
    k0, kx, eps, d = 2 * np.pi * FREQS / td.C_0, 2 * np.pi * F0 / td.C_0 * np.sin(THETA), 4.0, 0.2
    outside, inside = np.sqrt(k0**2 - kx**2), np.sqrt(eps * k0**2 - kx**2)
    ratio = inside / outside if pol else inside / outside / eps          # s, p
    return 1 / (np.cos(inside * d) ** 2 + 0.25 * (ratio + 1 / ratio) ** 2 * np.sin(inside * d) ** 2)


@pytest.mark.parametrize("pol", [0.0, np.pi / 2], ids=["p", "s"])
def test_the_whole_band_goes_forward_with_unit_power(monkeypatch, tmp_path, pol):
    back, through = _run(monkeypatch, tmp_path, pol, slab=False, num_freqs=3)
    print("back", back, "through", through)
    assert np.abs(back).max() < 1e-5 and np.abs(through - 1).max() < 3e-3
    alone, _ = _run(monkeypatch, tmp_path, pol, slab=False, num_freqs=1)
    print("back with one profile", alone)
    assert np.abs(alone).max() > 5e-3


def test_a_slab_transmits_what_the_formula_says(monkeypatch, tmp_path):
    back, through = _run(monkeypatch, tmp_path, np.pi / 2, slab=True, num_freqs=3)
    print("through", through, "formula", _slab(np.pi / 2), "sum", through - back)
    assert np.abs(through - _slab(np.pi / 2)).max() < 0.01
    assert np.abs(through - back - 1).max() < 1e-3
