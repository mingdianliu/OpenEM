# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Work in a process of its own, with a limit on its time and on its memory.

The CAD kernel that reads a project and makes a mesh works in the main thread only, keeps its state for the
whole process and may take long or end with an error of its own on a model it cannot handle. A server has to
outlive that."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

__all__ = ["MEMORY", "Stopped", "call"]

MEMORY = 4 << 30           # bytes that the process may hold, on Linux; less where the computer has little
# Every thread of a numerical library takes memory of its own, and on a computer with many cores that alone can use
# up what the process may hold, which then stands still and gives no error. It needs no more than one.
ONE_THREAD = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}


class Stopped(RuntimeError):
    """The process gave no answer. The message goes on after what it was to do: "took longer than 5 s ..."."""


def call(function: str, seconds: float, **arguments) -> dict:
    """What ``function``, written as ``"module:name"``, gives for ``arguments``. Both are made of what JSON has,
    and the answer is a dictionary."""
    package = str(Path(__file__).resolve().parents[2])
    path = os.pathsep.join(dict.fromkeys(p for p in (package, *sys.path) if p))     # it finds what we find
    with tempfile.TemporaryDirectory(prefix="openem-apart-") as folder:
        answer = Path(folder) / "answer.json"
        try:
            done = subprocess.run([sys.executable, "-m", "openem.ui.apart", function, str(answer)],
                                  input=json.dumps(arguments), capture_output=True, text=True, timeout=seconds,
                                  encoding="utf-8", env={**os.environ, **ONE_THREAD, "PYTHONPATH": path})
        except subprocess.TimeoutExpired:
            raise Stopped(f"took longer than {seconds:g} s and was stopped") from None
        if not answer.is_file():
            last = (done.stderr.strip().splitlines() or [f"exit code {done.returncode}"])[-1][:300]
            if done.returncode < 0:                       # a library in C++ ends like this, without a word
                last += f", perhaps for want of memory: it may use {_allowed() / (1 << 30):.1f} GiB"
            raise Stopped(f"ended without a result: {last}")
        out = json.loads(answer.read_text(encoding="utf-8"))
    if "stopped" in out:
        raise Stopped(out["stopped"])
    return out


def _available(top: Path = Path("/sys/fs/cgroup"), mine: Path = Path("/proc/self/cgroup")) -> int:
    """The memory of the computer in bytes, or of the control group of this process where that is less: that of
    a container, or of a service with a limit."""
    size = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    try:
        group = top / mine.read_text().split("0::", 1)[1].split("\n")[0].strip("/")
    except (OSError, IndexError):
        return size
    for folder in (group, *group.parents):
        try:
            size = min(size, int((folder / "memory.max").read_text()))
        except (OSError, ValueError):                       # no such file, or "max"
            pass
        if folder == top:
            break
    return size


def _allowed() -> int:
    """The bytes that the process may hold: half of what there is, or :data:`MEMORY` where that is less."""
    return min(MEMORY, _available() // 2) if hasattr(os, "sysconf") else MEMORY


def _limit_memory(size: int) -> None:
    """Let this process hold no more than ``size`` bytes of its own. A few lines can ask for more than the
    computer has, and the system may then end the server instead. macOS and Windows do not count."""
    if sys.platform.startswith("linux"):
        import resource
        resource.setrlimit(resource.RLIMIT_DATA, (size, resource.getrlimit(resource.RLIMIT_DATA)[1]))


def _main(function: str, answer: str) -> None:
    size = _allowed()
    _limit_memory(size)
    module, name = function.split(":")
    try:
        out = getattr(importlib.import_module(module), name)(**json.load(sys.stdin))
    except MemoryError:
        out = {"stopped": f"asked for more than it may use, {size / (1 << 30):.1f} GiB of memory"}
    except RecursionError:
        out = {"stopped": "met something that is nested too deeply"}
    Path(answer).write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    _main(*sys.argv[1:])
