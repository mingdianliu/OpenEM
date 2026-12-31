# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A plane wave between two PMLs stays a plane wave: the layers do not weaken a wave that runs along
them, and there is no wall behind them that would cut it off."""

from __future__ import annotations

import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

import openem
from openem.scene.boundaries import build_grid

F0 = 3e14


def _turn(v, normal):
    """(across, across, along) in the order of the axes x, y, z."""
    return tuple(np.roll(np.asarray(v, dtype=object), normal - 2))


def _sim(normal=2, symmetry=(0, 0, 0), pol=0.0, sides=None):
    sides, ends = sides or td.Boundary.pml(num_layers=8), td.Boundary.pml()
    return td.Simulation(
        size=_turn((1.2, 1.2, 4.0), normal), symmetry=_turn(symmetry, normal), run_time=8e-14, shutoff=1e-7,
        grid_spec=td.GridSpec.uniform(dl=0.05),
        boundary_spec=td.BoundarySpec(**dict(zip("xyz", _turn((sides, sides, ends), normal)))),
        sources=[td.PlaneWave(center=_turn((0, 0, -1.7), normal), size=_turn((td.inf, td.inf, 0), normal),
                              direction="+", pol_angle=pol,
                              source_time=td.GaussianPulse(freq0=F0, fwidth=0.1 * F0))],
        monitors=[td.FieldMonitor(center=_turn((0, 0, 1.5), normal), size=_turn((1.1, 1.1, 0), normal),
                                  freqs=[F0], name="end"),
                  td.FluxMonitor(center=_turn((0, 0, 1.5), normal), size=_turn((td.inf, td.inf, 0), normal),
                                 freqs=[F0], name="flux")])


@pytest.mark.parametrize("engine", ["cpu", "gpu"])
@pytest.mark.parametrize("normal, symmetry, pol", [(2, (0, 0, 0), 0.3), (0, (0, 0, 0), 0.3), (1, (0, 0, 0), 0.3),
                                                   (2, (-1, 1, 0), 0.0)], ids=["z", "x", "y", "z_quarter"])
def test_the_wave_arrives_flat(monkeypatch, tmp_path, normal, symmetry, pol, engine):
    if engine == "gpu":
        pytest.importorskip("cupy")
    else:
        monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))
    data = openem.run(_sim(normal, symmetry, pol))
    field, flux = data["end"], float(data["flux"].flux.values[0])
    size = np.sqrt(sum(np.abs(getattr(field, c).values) ** 2 for c in ("Ex", "Ey", "Ez")))
    print("flatness", engine, normal, size.mean(), flux, np.abs(size / size.mean() - 1).max())
    assert np.abs(size / size.mean() - 1).max() < 1e-4
    # one watt over the whole cross-section, the layers included, whatever the polarization
    assert flux == pytest.approx(1.0, rel=0.01)
    assert size.mean() == pytest.approx(np.sqrt(2 * td.ETA_0 / 2.0 ** 2), rel=0.01)


def test_only_the_layers_beside_a_plane_wave_are_joined():
    assert [a.joined for a in build_grid(_sim()).axes] == [True, True, False]
    assert not any(a.joined for a in build_grid(_sim(sides=td.Boundary.absorber(num_layers=8))).axes)
    dipole = td.PointDipole(polarization="Ex", source_time=td.GaussianPulse(freq0=F0, fwidth=0.1 * F0))
    assert not any(a.joined for a in build_grid(_sim().updated_copy(sources=[dipole])).axes)
