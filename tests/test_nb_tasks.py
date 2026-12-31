# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""``web.upload`` to ``web.load`` with OpenEM as the solver (:mod:`openem.nb.tasks`): the
simulation is kept here and solved once, a file is written where one is asked for, and an id that
was not given out in this session is refused. In a process of its own, because installing
replaces functions of Tidy3D."""

from __future__ import annotations

import subprocess
import sys

import pytest

pytest.importorskip("tidy3d")

SCRIPT = '''
import sys
import tidy3d.web as web
from openem.nb import backend, tasks
tasks.install()

calls = []
class Data:
    def to_file(self, path):
        open(path, "w").write("data")
def solve(sim, task_name, path=None, verbose=True):
    calls.append((sim, task_name))
    data = Data()
    if path:
        data.to_file(path)
    return data
backend.openem_run = solve

one, two = web.upload("first", task_name="a"), web.upload("second", task_name="b", verbose=False)
assert one != two and web.estimate_cost(one) > 0 and not calls
web.start(one); web.monitor(one, verbose=False)
assert web.get_info(one).status == "draft" and web.get_info(one).taskName == "a"
data = web.load(one, path=sys.argv[1] + "/a.hdf5", verbose=False)
assert web.load(one) is data and calls == [("first", "a")]
assert open(sys.argv[1] + "/a.hdf5").read() == "data" and web.get_info(one).status == "success"
web.download(two, path=sys.argv[1] + "/b.hdf5")
assert open(sys.argv[1] + "/b.hdf5").read() == "data" and calls[1:] == [("second", "b")]
web.delete(two)
for task in (two, "fdve-0"):
    for function in (web.load, web.start, web.get_info):
        try:
            function(task)
        except ValueError as exc:
            assert "not uploaded in this session" in str(exc)
        else:
            raise SystemExit(f"{function.__name__}({task}) was not refused")
print("ALL GOOD")
'''


def test_the_steps_of_a_task_stay_on_this_machine(tmp_path):
    out = subprocess.run([sys.executable, "-c", SCRIPT, str(tmp_path)], capture_output=True, text=True,
                         timeout=300)
    assert "ALL GOOD" in out.stdout, out.stdout + out.stderr
