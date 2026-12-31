# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""``sim_data.monitor_data`` of a simulation with symmetry planes holds the fields over time beyond the
planes only, as Tidy3D's does; ``sim_data[...]`` mirrors them back to the whole monitor."""

from __future__ import annotations

import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

import openem


def _run(monkeypatch, tmp_path, symmetry, center=(0, 0, 0)):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))
    f0 = 2e14
    return openem.run(td.Simulation(
        size=(1.6, 1.6, 1.6), symmetry=symmetry, run_time=2e-14, grid_spec=td.GridSpec.uniform(dl=0.1),
        boundary_spec=td.BoundarySpec.all_sides(td.PML()),
        sources=[td.PointDipole(polarization="Ey", source_time=td.GaussianPulse(freq0=f0, fwidth=0.3 * f0))],
        monitors=[td.FieldTimeMonitor(center=center, size=(1.0, 0.8, 0), interval=5, name="time")]))


def test_the_mirrored_fields_are_those_of_the_whole_run(monkeypatch, tmp_path):
    half = _run(monkeypatch, tmp_path, (1, -1, 1))
    whole = _run(monkeypatch, tmp_path, (0, 0, 0))
    stored, again = half.monitor_data["time"], half["time"]
    assert float(stored.Ey.x.min()) >= 0 and float(stored.Ey.y.min()) >= 0
    assert whole.monitor_data["time"].Ey.shape == whole["time"].Ey.shape == again.Ey.shape
    # a dipole on a symmetry plane coincides with its image: twice the current for each of the three planes
    for name in ("Ex", "Ey", "Hz"):
        want = 8 * getattr(whole["time"], name).values
        assert np.abs(getattr(again, name).values - want).max() < 1e-5 * np.abs(want).max(), name


def test_a_monitor_on_the_lower_side_stays_whole(monkeypatch, tmp_path):
    data = _run(monkeypatch, tmp_path, (1, -1, 1), center=(-0.3, 0, 0))
    assert data.monitor_data["time"].Ey.shape == data["time"].Ey.shape
    assert float(data["time"].Ey.x.min()) < -0.6
