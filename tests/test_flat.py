# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Simulations without a size along one axis: a box of a total and a scattered field goes through the one
cell there, whatever its size along that axis."""

import numpy as np
import pytest

from openem import em
from openem.scene import from_simulation

F0 = em.C_0                                                        # 1 um


def _empty(deep, normal=0):
    """A wave along ``normal`` with its electric field along z in a box of 2 um x 2 um in empty space."""
    return em.Simulation(
        size=(4, 4, 0), run_time=4e-14, shutoff=0, grid_spec=em.GridSpec.uniform(dl=0.05),
        boundary_spec=em.BoundarySpec(x=em.Boundary.pml(), y=em.Boundary.pml(), z=em.Boundary.periodic()),
        sources=[em.TFSF(size=(2, 2, deep), injection_axis=normal, direction="+", pol_angle=np.pi / 2,
                         source_time=em.GaussianPulse(freq0=F0, fwidth=0.2 * F0))],
        monitors=[em.FieldMonitor(name="e", size=(em.inf, em.inf, 0), fields=["Ez"], freqs=[F0],
                                  colocate=False)])


@pytest.mark.parametrize("normal", [0, 1])
def test_a_wave_stays_in_an_empty_box(normal, monkeypatch, tmp_path):
    """1 W goes through each um^2 of the face, so the field is sqrt(2 eta) in the box and none outside."""
    from openem.nb import backend

    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    e = backend.run(_empty(1, normal), task_name="empty", verbose=False)["e"].Ez.isel(z=0, f=0)
    far = np.maximum(abs(e.x), abs(e.y))
    top = np.sqrt(2 * em.ETA_0)
    assert float(abs(e).where(far > 1.1).max()) < 2e-3 * top
    inside = abs(e).where(far < 0.9)
    assert float(abs(inside - top).max()) < 0.01 * top


def test_the_size_along_the_flat_axis_does_not_matter():
    boxes = [from_simulation(_empty(deep)).tfsf_sources[0] for deep in (0.01, 1, em.inf)]
    for box in boxes:
        assert box.box_lo == boxes[0].box_lo and box.box_hi == boxes[0].box_hi
