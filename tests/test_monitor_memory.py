# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Many large field monitors share the memory for their snapshots, and the results do not depend on how
much of it each of them has."""

from __future__ import annotations

import numpy as np
import pytest

td = pytest.importorskip("tidy3d")
cp = pytest.importorskip("cupy")

from openem import monitors_setup, scene as scene_mod, solver


def test_the_snapshots_of_all_monitors_take_half_the_free_memory_at_most():
    free = cp.cuda.Device().mem_info[0] + cp.get_default_memory_pool().free_bytes()
    assert monitors_setup._ring_share(10_000) * 10_000 <= 0.51e-6 * free
    assert monitors_setup._ring_share(1) <= 2048


def _scene():
    f0 = 3e14
    plane = dict(size=(2, 2, 0), freqs=[0.9 * f0, f0])
    sim = td.Simulation(
        size=(2.4, 2.4, 1.2), run_time=5e-14, grid_spec=td.GridSpec.uniform(dl=0.02),
        boundary_spec=td.BoundarySpec.all_sides(td.PML()),
        sources=[td.PointDipole(polarization="Ex", source_time=td.GaussianPulse(freq0=f0, fwidth=f0 / 5))],
        monitors=[td.FieldMonitor(center=(0, 0, z), name=f"z{i}", **plane) for i, z in enumerate((0.2, 0.3))])
    return scene_mod.from_simulation(sim)


def test_the_fields_are_the_same_with_less_memory(monkeypatch):
    sc = _scene()
    monkeypatch.setenv("OPENEM_DFT_BATCH_MIN", "1")
    wide = solver.run(sc, num_steps=400, use_shutoff=False, verbose=False)
    monkeypatch.setattr(monitors_setup, "_ring_share", lambda monitors: 1.0)
    narrow = solver.run(sc, num_steps=400, use_shutoff=False, verbose=False)
    for name in ("z0", "z1"):
        largest = np.abs(wide.field_phasors[name]).max()
        assert largest > 0
        # the sum over the steps is taken in pieces of another length: the same up to the rounding
        np.testing.assert_allclose(wide.field_phasors[name], narrow.field_phasors[name],
                                   rtol=0, atol=3e-5 * largest)


def test_a_run_that_does_not_fit_says_how_much_it_needs(monkeypatch):
    monkeypatch.setattr(solver, "_alloc_fields", lambda sc: cp.empty(10 ** 13, cp.uint8))
    with pytest.raises(MemoryError, match=r"cells and its monitors need more than 1\d{4}\.\d GB"):
        solver.run(_scene())
