# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The cells with two poles, which the GPU steps on a path of its own: sorting the entries by their
number of poles must leave every entry with its own poles, whatever number of poles lies before
the bucket, and the fields must be those of the general path."""

import numpy as np
import pytest

from openem import em

cp = pytest.importorskip("cupy")

from openem import scene as scene_mod  # noqa: E402
from openem.device import Kernels  # noqa: E402
from openem.dispersion_setup import _pole_bucket_setup  # noqa: E402
from openem.solver import run  # noqa: E402

F0 = 2e14
STEPS = 1500


def _poles_of(disp) -> dict:
    """The coefficient indices of every entry, by its component and cell."""
    comp, cell, ofs, cidx = (cp.asnumpy(disp[k]) for k in ("comp", "cell", "ofs", "cidx"))
    return {(int(c), int(i)): cidx[a:b].tolist() for c, i, a, b in zip(comp, cell, ofs[:-1], ofs[1:])}


@pytest.mark.parametrize("ones", [0, 3, 4])
@pytest.mark.parametrize("more", [0, 2])
@pytest.mark.parametrize("where", ["host", "gpu"])
def test_every_entry_keeps_its_own_poles(ones, more, where, monkeypatch):
    monkeypatch.setenv("OPENEM_DISP_P2_GPU_MIN", "0" if where == "gpu" else "1000000")
    counts = np.random.default_rng(3).permutation([1] * ones + [2] * 5 + [3] * more)
    ofs = np.insert(np.cumsum(counts), 0, 0)
    disp = {"comp": np.arange(counts.size) % 3, "cell": 10 + np.arange(counts.size), "ofs": ofs,
            "cidx": 100 + np.arange(ofs[-1])}
    disp = {k: cp.asarray(v.astype(np.int32)) for k, v in disp.items()}
    before = _poles_of(disp)
    out = _pole_bucket_setup(disp, None)
    assert _poles_of(disp) == before
    assert out["slot0"] % 2 == 0 and (out["n_pre"], out["n2"], out["n_post"]) == (ones, 5, more)


def _two_slabs(width: float):
    """Two dispersive blocks, one on the other: the cells at the common surface hold both."""
    low = em.Lorentz(eps_inf=1.0, coeffs=[(1.1, 9 * F0, 0.02 * F0)])
    high = em.Lorentz(eps_inf=2.3, coeffs=[(1.3, 5 * F0, 0.05 * F0)])
    return em.Simulation(
        size=(1.2, 1.2, 1.2), run_time=1e-12, grid_spec=em.GridSpec.uniform(dl=0.05),
        boundary_spec=em.BoundarySpec.all_sides(em.PML(num_layers=6)),
        structures=[em.Structure(geometry=em.Box(center=(0, 0, -0.15), size=(0.8, 0.8, 0.3)), medium=low),
                    em.Structure(geometry=em.Box(center=(0.02, 0.01, 0.15), size=(width, 0.5, 0.3)), medium=high)],
        sources=[em.PointDipole(center=(0.11, 0.06, -0.1), polarization="Ex",
                                source_time=em.GaussianPulse(freq0=F0, fwidth=F0 / 3))],
        monitors=[em.FieldMonitor(size=(0, 0, 0), freqs=[F0], name="f")])


def test_the_fields_are_those_of_the_general_path(monkeypatch):
    seen = set()
    for width in (0.4, 0.45, 0.5, 0.55):
        sc = scene_mod.from_simulation(_two_slabs(width))
        counts = np.diff(sc.dispersion.pole_ofs)
        assert (counts == 2).any()
        seen.add(int(counts[counts < 2].sum()) % 2)
        fields = []
        for path in ("1", "0"):
            monkeypatch.setenv("OPENEM_DISP_P2", path)
            fields.append(run(sc, num_steps=STEPS, use_shutoff=False, kernels=Kernels(), verbose=False,
                              return_fields=True).fields)
        for name in ("Ex", "Ey", "Ez"):
            fast, plain = (np.asarray(f[name]) for f in fields)
            assert np.linalg.norm(plain) > 0 and np.array_equal(fast, plain), (width, name)
    assert seen == {0, 1}                              # an even and an odd number before the bucket
