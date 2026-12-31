# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""``tidy3d.plugins.mode.web.run`` and ``run_batch`` solve locally: a notebook that imports them
instead of ``web.run`` must not reach the network, and gets what ``ModeSolver`` gives there."""
import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

from openem.nb import backend


def test_the_mode_solver_plugin_solves_locally(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "CACHE_DIR", tmp_path)
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")          # no GPU is needed to solve for modes
    backend.shim_notebooks()
    from tidy3d.plugins.mode import ModeSolver
    from tidy3d.plugins.mode.web import run, run_batch
    core = td.Structure(geometry=td.Box(size=(td.inf, 0.5, 0.22)), medium=td.Medium(permittivity=12.0))
    sim = td.Simulation(size=(1, 2, 1.5), grid_spec=td.GridSpec.uniform(dl=0.05), structures=[core],
                        medium=td.Medium(permittivity=2.1), run_time=1e-13,
                        boundary_spec=td.BoundarySpec.all_sides(td.PML()))
    solver = ModeSolver(simulation=sim, plane=td.Box(size=(0, 2, 1.5)), freqs=[td.C_0 / 1.55],
                        mode_spec=td.ModeSpec(num_modes=1))
    one = run(solver, reduce_simulation=True, verbose=False)
    many = run_batch([solver, solver], verbose=False)
    assert 1.45 < float(one.n_eff.values[0, 0]) < 3.46
    np.testing.assert_array_equal(one.n_eff.values, many[1].n_eff.values)
