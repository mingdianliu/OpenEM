# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The modes of the mode monitors, solved by processes of their own while the fields are computed.

A mode monitor with a hundred frequencies takes some ten seconds on one core, one frequency after
the other, and a run leaves all the other cores idle. So :func:`solving` starts the solves together
with the run, each monitor in a process of its own. The results reach
:func:`openem.scene.modes.mode_solver_data` through the disk cache of the mode bases, where it looks
first in any case. A process that fails costs nothing but its time: a basis that it has not stored
is solved in the usual way.
"""
from __future__ import annotations

import contextlib
import math
import os
import pathlib
import pickle
import subprocess
import sys
import tempfile
import time

from openem import knobs

#: Seconds that one frequency of a mode solve takes on one core: a constant part, and a part per
#: cell of the plane (fitted to the mode monitors of 45 official examples, most within 30 %).
PER_FREQ, PER_CELL = 0.08, 2e-5
#: Nothing is started for less work than this: a process takes a few seconds to import tidy3d.
LEAST_SECONDS = 2.0

#: Where Linux keeps the limits of a container.
CGROUP = pathlib.Path("/sys/fs/cgroup")

#: Cache file of a mode basis -> the process that is solving it.
_AT_WORK: dict[pathlib.Path, subprocess.Popen] = {}


def cores() -> int:
    """How many cores this process may keep busy: those it is allowed to run on, or the quota of
    its container if that is smaller (a container usually shows every core of the machine)."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:                                 # only Linux tells
        n = os.cpu_count() or 1
    for names in (("cpu.max",), ("cpu/cpu.cfs_quota_us", "cpu/cpu.cfs_period_us")):
        try:
            quota, period = " ".join((CGROUP / name).read_text() for name in names).split()
            if int(quota) > 0:
                n = min(n, max(1, int(quota) // int(period)))
        except (OSError, ValueError):                      # no such file, or "max" for no quota
            continue
    return n


def _most() -> int:
    """How many processes may be started: ``OPENEM_MODE_PROCS``, or two fewer than there are
    cores, but at most eight: each needs several hundred MB. The numpy solver keeps the cores busy
    itself, so none are started for it."""
    given = knobs.env("MODE_PROCS")
    if given:
        return int(given)
    return min(8, max(0, cores() - 2)) if knobs.env("ENGINE") == "gpu" else 0


def _start(sim, started: list) -> None:
    """Start the processes for the mode monitors of ``sim`` and append them to ``started``."""
    from openem.scene import modes
    from openem.scene.kinds import is_own
    from openem.scene.subpixel import averaging

    if is_own(sim):                              # its modes are solved after the run
        return
    # tidy3d-extras keeps its own state in this process, which another one would not have
    most = _most()
    if most < 1 or knobs.env("MODE_CACHE") == "0" or averaging() != "native":
        return
    jobs, seconds = {}, {}
    for mon in sim.monitors:
        if modes.is_mode_monitor(mon):
            solver = modes.mode_solver(sim, mon)
            file = modes.cache_file(modes.mode_cache_key(solver))
            if not file.exists():
                jobs[file] = solver
                seconds[file] = len(solver.freqs) * (
                    PER_FREQ + PER_CELL * math.prod(sim.discretize_monitor(mon).num_cells))
    if sum(seconds.values()) < LEAST_SECONDS:
        return
    order = sorted(jobs, key=seconds.get, reverse=True)
    here = str(pathlib.Path(__file__).resolve().parents[2])
    env = {**os.environ, "OPENEM_SUBPIXEL": "native", "CUDA_VISIBLE_DEVICES": "",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "PYTHONPATH": os.pathsep.join([here, *filter(None, [os.environ.get("PYTHONPATH")])])}
    for i in range(min(most, len(order))):
        share = order[i::most]
        with tempfile.TemporaryFile() as job:
            pickle.dump([(file, jobs[file]) for file in share], job)
            job.seek(0)
            proc = subprocess.Popen([sys.executable, "-m", "openem.scene.mode_ahead"], env=env,
                                    stdin=job, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        started.append(proc)
        _AT_WORK.update(dict.fromkeys(share, proc))


@contextlib.contextmanager
def solving(sim):
    """Within the scope, processes of their own solve the modes that the mode monitors of ``sim``
    will need and that the cache does not hold yet."""
    started: list[subprocess.Popen] = []
    try:
        _start(sim, started)
    except Exception as exc:
        print(f"[openem] the modes of the monitors are solved after the run "
              f"({type(exc).__name__}: {str(exc)[:80]})")
    try:
        yield
    finally:
        for proc in started:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        for file in [file for file, proc in _AT_WORK.items() if proc in started]:
            del _AT_WORK[file]


def wait(file: pathlib.Path) -> None:
    """If a process is solving this mode basis, wait until it has stored it or has ended."""
    proc = _AT_WORK.get(file)
    while proc is not None and not file.exists() and proc.poll() is None:
        time.sleep(0.02)


def main() -> int:
    """Solve the bases that come in on the standard input, and store each in its file."""
    from openem.scene import modes
    from openem.scene.cache import atomic_write

    for file, solver in pickle.load(sys.stdin.buffer):
        data = modes.solved(solver)
        atomic_write(file, lambda tmp: data.to_file(str(tmp)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
