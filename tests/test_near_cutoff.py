# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Wave ports near the cut-off of a guide. A straight guide sends nothing back and passes all the power."""
import numpy as np
import pytest

from openem import em, rf, spec
from openem.cpml import C_0

WIDE, TALL = 15.0, 7.5                                        # mm
CUTOFF = C_0 / (2e-3 * WIDE)


@pytest.fixture(autouse=True)
def _on_the_processor(monkeypatch):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")


def guide(freqs, ns: float, objects=(), length=40.0, shutoff=0.0, cells=14):
    """``(simulation, ports)``: a rectangular guide along z with a wave port at both ends of ``length`` mm,
    in equal cells along z."""
    built = spec.build({
        "unit": "mm",
        "frequency": {"min": freqs[0] / 1e9, "max": freqs[-1] / 1e9, "unit": "GHz", "points": 3},
        "objects": [{"name": "air", "shape": "box", "center": [0, 0, 0], "size": [WIDE, TALL, 4],
                     "material": "air"}, *objects],
        "ports": [{"name": name, "type": "wave", "center": [0, 0, z], "size": [WIDE, TALL, 0],
                   "direction": way}
                  for name, z, way in (("in", -length / 2, "+"), ("out", length / 2, "-"))],
        "domain": {"center": [0, 0, 0], "size": [WIDE, TALL, length + 24]},
        "boundaries": {"x": "pec", "y": "pec", "z": "pml"}, "run": {"time": ns * 1e-9, "shutoff": shutoff},
        "mesh": {"cells_per_wavelength": cells}})
    dl = np.max(np.diff(np.asarray(built.sim.grid.boundaries.z)))
    return built.sim.updated_copy(grid_spec=built.sim.grid_spec.updated_copy(
        grid_z=em.UniformGrid(dl=float(dl)))), built.ports


def test_a_straight_guide_sends_nothing_back():
    """The modes of a port are those of the grid in space and in time. With the cut-off of the continuous
    time the reflection read here is 0.028 at 1.02 times the cut-off and 0.005 at 1.05."""
    freqs = CUTOFF * np.array([1.02, 1.05, 1.1, 1.2, 1.4])
    sim, ports = guide(freqs, 40.0)
    data = rf.solve(sim, ports, freqs, verbose=False)
    back, passed = np.abs(data.s[:, 0, 0]), np.abs(data.s[:, 1, 0]) ** 2
    print("BACK", back, "PASSED - 1", passed - 1)
    assert np.max(back) < 2e-4 and np.max(np.abs(passed - 1)) < 1e-4


def test_the_phase_is_that_of_the_grid():
    """The square of ``2 sin(pi f dt) / (c dt)`` is the sum of those of the wavenumbers, each of them
    ``2 sin(k d / 2) / d`` on cells of the size d: along z, and for the half wave across the guide."""
    freqs = CUTOFF * np.array([1.05, 1.2, 1.4])
    sim, ports = guide(freqs, 40.0)
    data = rf.solve(sim, ports, freqs, verbose=False)
    dx, dz = (1e-6 * np.diff(np.asarray(getattr(sim.grid.boundaries, a))) for a in "xz")
    assert np.ptp(dx) < 1e-9 * dx[0] and np.ptp(dz) < 1e-9 * dz[0]
    across = 2 / dx[0] * np.sin(np.pi * dx[0] / (2e-3 * WIDE))
    along = np.sqrt((2 * np.sin(np.pi * freqs * sim.dt) / (C_0 * sim.dt)) ** 2 - across ** 2)
    k = 2 / dz[0] * np.arcsin(along * dz[0] / 2)
    off = np.angle(data.s[:, 1, 0] * np.exp(1j * k * 40e-3))
    print("PHASE", off)
    assert np.max(np.abs(off)) < 2e-3
