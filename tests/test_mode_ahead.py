# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The modes of the mode monitors solved by processes of their own during a run
(:mod:`openem.scene.mode_ahead`)."""

import os
import shutil

import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

from openem.scene import mode_ahead, modes, subpixel  # noqa: E402

F0 = 1.934e14
CORES = mode_ahead.cores


@pytest.fixture(autouse=True)
def _native(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    monkeypatch.setenv("OPENEM_ENGINE", "gpu")
    monkeypatch.setenv("OPENEM_MODE_CACHE_DIR", str(tmp_path / "modes"))
    monkeypatch.delenv("OPENEM_MODE_CACHE", raising=False)
    monkeypatch.delenv("OPENEM_MODE_PROCS", raising=False)
    monkeypatch.setattr(mode_ahead, "cores", lambda: 4)
    monkeypatch.setattr(mode_ahead, "LEAST_SECONDS", 0.0)
    prev = td.config.simulation.use_local_subpixel
    subpixel.set_local_subpixel(True)
    yield
    td.config.simulation.use_local_subpixel = prev


def _guide(planes=1, freqs=3):
    """A strip waveguide with a mode source and ``planes`` mode monitors."""
    plane = dict(size=(0, 1.2, 1.0))
    return td.Simulation(
        size=(1.2, 1.4, 1.2), grid_spec=td.GridSpec.uniform(dl=0.05), run_time=2e-14,
        structures=[td.Structure(geometry=td.Box(center=(0, 0, 0), size=(td.inf, 0.5, 0.22)),
                                 medium=td.Medium(permittivity=12.1))],
        sources=[td.ModeSource(center=(-0.3, 0, 0), **plane, direction="+", mode_index=0,
                               mode_spec=td.ModeSpec(num_modes=1),
                               source_time=td.GaussianPulse(freq0=F0, fwidth=0.1 * F0))],
        monitors=[td.ModeMonitor(center=(0.05 * i, 0, 0), **plane, name=f"m{i}",
                                 freqs=np.linspace(0.95, 1.05, freqs) * F0,
                                 mode_spec=td.ModeSpec(num_modes=2)) for i in range(planes)],
        boundary_spec=td.BoundarySpec.all_sides(td.PML(num_layers=6)))


def _same(a, b):
    for name in ("n_complex", "Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        x, y = getattr(a, name), getattr(b, name)
        assert np.array_equal(x.values, y.values), name
        assert all(np.array_equal(x.coords[k], y.coords[k]) for k in x.coords)


def _recorded(monkeypatch):
    """The processes that are started, without starting any."""
    calls = []

    class Proc:
        def __init__(self, command, **kw):
            calls.append((command, kw["env"]))

        def poll(self):
            return 1

        wait = poll

    monkeypatch.setattr(mode_ahead.subprocess, "Popen", Proc)
    return calls


def test_a_process_solves_what_the_run_would_have_solved(capsys):
    sim = _guide(planes=3)
    plain = [modes.solved(modes.mode_solver(sim, mon)) for mon in sim.monitors]
    with mode_ahead.solving(sim):
        assert len(set(mode_ahead._AT_WORK.values())) == 2           # two processes, three monitors
        ahead = [modes.mode_solver_data(sim, mon) for mon in sim.monitors]
        assert "miss" not in capsys.readouterr().out
    assert not mode_ahead._AT_WORK
    for a, b in zip(plain, ahead):
        _same(a, b)


def test_a_run_gives_the_same_data(monkeypatch, tmp_path):
    """The whole way through a run, here with the numpy solver."""
    from openem.nb import backend

    sim = _guide(planes=2).updated_copy(run_time=4e-15)
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    out = []
    for most in ("0", "2"):
        monkeypatch.setenv("OPENEM_MODE_PROCS", most)
        monkeypatch.setenv("OPENEM_MODE_CACHE_DIR", str(tmp_path / f"modes{most}"))
        out.append(backend.run(sim, task_name="ahead", verbose=False))
    for name in ("m0", "m1"):
        a, b = (data[name].amps.values for data in out)
        assert np.abs(a).max() > 0
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-13 * np.abs(a).max())


def test_when_processes_are_started(monkeypatch):
    calls = _recorded(monkeypatch)

    def started(sim):
        calls.clear()
        with mode_ahead.solving(sim):
            pass
        return len(calls)

    sim = _guide(planes=5)
    assert started(sim) == 2                                         # two of the four cores stay free
    assert calls[0][1]["OPENBLAS_NUM_THREADS"] == "1"
    assert started(_guide(planes=1)) == 1
    assert started(sim.updated_copy(monitors=[])) == 0
    with monkeypatch.context() as m:
        m.setenv("OPENEM_MODE_PROCS", "4")
        assert started(sim) == 4
        m.setenv("OPENEM_MODE_PROCS", "0")
        assert started(sim) == 0
    with monkeypatch.context() as m:
        m.setattr(mode_ahead, "cores", lambda: 64)
        assert started(_guide(planes=9)) == 8
        m.setattr(mode_ahead, "cores", lambda: 2)
        assert started(sim) == 0
    for name, value in (("OPENEM_MODE_CACHE", "0"), ("OPENEM_ENGINE", "cpu"),
                        ("OPENEM_SUBPIXEL", "extras")):
        with monkeypatch.context() as m:
            m.setenv(name, value)
            assert started(sim) == 0, name
    with monkeypatch.context() as m:
        m.setattr(mode_ahead, "LEAST_SECONDS", 60.0)
        assert started(sim) == 0
    # a basis that the cache holds already is not solved again
    for mon in sim.monitors[1:]:
        modes.mode_solver_data(sim, mon)
    assert started(sim) == 1


@pytest.mark.parametrize("how", ["it fails", "it cannot be started"])
def test_without_help_the_run_solves_the_modes_itself(monkeypatch, capsys, how):
    sim = _guide(freqs=1)
    program = shutil.which("false") if how == "it fails" else "/no/such/program"
    monkeypatch.setattr(mode_ahead.sys, "executable", program)
    with mode_ahead.solving(sim):
        data = modes.mode_solver_data(sim, sim.monitors[0])
    assert "miss" in capsys.readouterr().out
    _same(data, modes.solved(modes.mode_solver(sim, sim.monitors[0])))


def test_the_processes_end_with_the_run(monkeypatch, tmp_path):
    script = tmp_path / "slow"
    script.write_text("#!/bin/sh\nexec sleep 60\n")
    script.chmod(0o755)
    monkeypatch.setattr(mode_ahead.sys, "executable", str(script))
    with pytest.raises(RuntimeError, match="diverged"):
        with mode_ahead.solving(_guide()):
            procs = set(mode_ahead._AT_WORK.values())
            assert len(procs) == 1 and all(proc.poll() is None for proc in procs)
            raise RuntimeError("diverged")
    assert all(proc.poll() is not None for proc in procs) and not mode_ahead._AT_WORK


def test_the_quota_of_a_container_counts(monkeypatch, tmp_path):
    monkeypatch.setattr(mode_ahead, "CGROUP", tmp_path)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(12)), raising=False)
    assert CORES() == 12
    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert CORES() == 12
    (tmp_path / "cpu.max").write_text("250000 100000\n")
    assert CORES() == 2
    (tmp_path / "cpu.max").unlink()
    (tmp_path / "cpu").mkdir()
    (tmp_path / "cpu" / "cpu.cfs_period_us").write_text("100000\n")
    for quota, n in (("-1", 12), ("800000", 8), ("50000", 1)):
        (tmp_path / "cpu" / "cpu.cfs_quota_us").write_text(quota + "\n")
        assert CORES() == n
