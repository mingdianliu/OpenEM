# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Field monitors that reach the end of a periodic axis give what one over the whole period gives."""
import numpy as np
import pytest

import openem
from openem import em

F0, SIDE, CELLS = 2e14, 1.2, 12
TINY = 1e-5                            # a monitor on the very end is refused as lying outside


@pytest.fixture(autouse=True)
def on_the_processor(monkeypatch, tmp_path):
    from openem.nb import backend
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)


@pytest.fixture(scope="module", params=["periodic", "bloch"])
def data(request, tmp_path_factory):
    """A dipole off the middle of a cell, seen by monitors at the ends of the period and by one over
    all of it."""
    from openem.nb import backend
    patch = pytest.MonkeyPatch()
    patch.setenv("OPENEM_ENGINE", "cpu")
    patch.setattr(backend, "WORK_DIR", tmp_path_factory.mktemp("runs"))
    x = em.Boundary.periodic() if request.param == "periodic" else em.Boundary.bloch(bloch_vec=0.2)
    half = SIDE / CELLS / 2
    ends = {"low": -SIDE / 2 + TINY, "near": -SIDE / 2 + 0.4 * half, "high": SIDE / 2 - TINY, "close": SIDE / 2 - 0.4 * half}
    common = dict(freqs=[F0], colocate=True)
    monitors = [em.FieldMonitor(center=(0, 0, 0), size=(em.inf, em.inf, 0), name="whole", **common)]
    monitors += [em.FieldMonitor(center=(at, 0.1, 0), size=(0, 0.4, 0), name=name, **common)
                 for name, at in ends.items()]
    monitors += [em.FieldMonitor(center=(SIDE / 2 - 0.15 - TINY, 0, 0), size=(0.3, 0, 0), name="part", **common)]
    monitors += [em.FieldTimeMonitor(center=(at, 0.1, 0), size=(0, 0, 0), name=f"t_{name}", interval=7)
                 for name, at in (("low", TINY - SIDE / 2), ("high", SIDE / 2 - TINY))]
    sim = em.Simulation(
        size=(SIDE, SIDE, 1.5), run_time=1.5e-13, medium=em.Medium(permittivity=1.5),
        grid_spec=em.GridSpec.uniform(dl=SIDE / CELLS),
        boundary_spec=em.BoundarySpec(x=x, y=em.Boundary.periodic(), z=em.Boundary.pml()),
        sources=[em.PointDipole(center=(0.23, -0.14, 0.1), polarization="Ex",
                                source_time=em.GaussianPulse(freq0=F0, fwidth=F0 / 5))],
        monitors=monitors)
    out = openem.run(sim, verbose=False)
    patch.undo()
    return out


@pytest.mark.parametrize("name", ["low", "near", "high", "close", "part"])
def test_the_same_as_over_the_whole_period(data, name):
    for component in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        got, whole = getattr(data[name], component), getattr(data["whole"], component)
        want = whole.interp(x=got.x.values, y=got.y.values)
        size = float(np.abs(whole).max())
        # between two lines the one over the period is interpolated twice, by way of the lines
        limit = 0.02 if name in ("near", "close") else 1e-5
        assert np.abs(got.values - want.values).max() < limit * size, component


def test_in_time(data):
    """One end is the other one a period on."""
    if data.simulation.boundary_spec.x != em.Boundary.periodic():
        pytest.skip("with a phase the two ends differ by it")
    for component in ("Ex", "Hy", "Hz"):
        low, high = (getattr(data[f"t_{n}"], component).values for n in ("low", "high"))
        assert np.allclose(low, high, atol=2e-3 * np.abs(low).max())
