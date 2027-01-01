# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Scripts are followed and never run: what is worked out, what stays unknown, and what ends the reading."""

from __future__ import annotations

import time
import tracemalloc

import pytest

from openem.migrate.script import Call, Script, ScriptError, Thing, Unknown


def follow(text: str) -> tuple:
    """The names after the script, and what was refused."""
    refused = []
    script = Script(text, lambda line, why: refused.append((line, why)))
    script.follow()
    return script.globals, refused


def test_plain_python_is_worked_out():
    names, refused = follow('''
import math
from math import radians as rad
sizes = {"l": [0.7, 0.8], "a": 0.4, "unit": "in"}
out = []
for key in sizes:
    if type(sizes[key]) in [int, float]:
        out.append(f"{key}={sizes[key]:.2f}{sizes['unit']}")
    elif type(sizes[key]) == list:
        for n, v in enumerate(sizes[key]):
            out.append("{}{}={}".format(key, n + 1, v))
def steps(x, by=2):
    """Calls itself."""
    if x > 3:
        return x * by
    return steps(x + 1, by)
found = steps(0), steps(0, by=3)
heights = [round(math.sin(rad(i)), 3) for i in range(0, 90, 30) if i]
n = 0
while True:
    n += 1
    if n % 2:
        continue
    if n > 5:
        break
a, (b, c) = 1, (2, "x" * 3)
where = "up" if n == 6 and not a > b else "down"
backwards = ["%d" % i for i in reversed(range(1, 4))]
last = backwards[-1] + where[:1]
''')
    assert refused == []
    assert names["out"] == ["l1=0.7", "l2=0.8", "a=0.40in"]
    assert names["found"] == (8, 12) and names["heights"] == [0.5, 0.866]
    assert (names["n"], names["c"], names["where"], names["last"]) == (6, "xxx", "up", "1u")


@pytest.mark.parametrize("text", (
    '(1).__class__', '"".__class__.__mro__', '"{0.__class__}".format(3)', '"{0[0]}".format([1])',
    "'a' * 10**9", "9**999", "2**64**2", 'f"{1:>99999}"', '"%99999d" % 1', '"{:>99999}".format(1)',
    "[0] * 10**8", "range(10**9)", "open('x').read()", "__import__('os').getcwd()", "eval('1')",
    "getattr(1, 'real')", "lambda: 1", "globals()", "1 / 0", "[1][3]", "{}['k']", "undefined + 1", "'a' + 1"))
def test_everything_else_stays_unknown(text):
    names, _ = follow(f"x = {text}\ny = [x, 2]")
    assert isinstance(names["x"], Unknown) and names["x"].why
    assert isinstance(names["y"][0], Unknown)


def test_plain_classes_are_followed():
    names, refused = follow('''
class Strip:
    """A strip."""
    edge = 2
    def __init__(self, width, at=0.0):
        self.width, self.at = width, at
    @property
    def ends(self):
        return [self.at, self.at + self.width]
    def moved(self, by):
        return Strip(self.width, self.at + by)
a = Strip(3)
a.at = 1
b = a.moved(by=a.edge)
found = a.ends, b.ends
b.ends = 3
class Other(Strip):
    pass
c = Other(1)
d = a.length
''')
    assert names["found"] == ([1, 4], [3, 6])
    assert [why for _, why in refused] == ["Strip.ends can only be read",
                                           "the class Other is not one that is followed"]
    assert isinstance(names["c"], Unknown) and "Strip.length" in names["d"].why


def test_nothing_of_a_script_is_run(tmp_path):
    there = tmp_path / "made"
    names, _ = follow(f'''
import os, subprocess
from pathlib import Path
os.mkdir({str(there)!r})
Path({str(there)!r}).mkdir()
subprocess.run(["mkdir", {str(there)!r}])
with open({str(there)!r}, "w") as f:
    f.write("x")
done = 1
''')
    assert names["done"] == 1 and not there.exists()


@pytest.mark.parametrize("text", (
    "while True: pass", "def f(): return f()\nf()", "def f(:", "return 1",
    "x = " + "(" * 300 + "1" + ")" * 300, "for i in range(1000):\n for j in range(1000): pass"))
def test_a_script_that_cannot_be_followed(text):
    with pytest.raises(ScriptError):
        follow(text)


NEST = "a = [0]\nb = [0]\nt = (0,)\nfor i in range(60):\n a = [a, a]\n b = [b, b]\n t = (t, t)\n"


@pytest.mark.parametrize("text", (
    *(NEST + line for line in (
        "x = str(a)", "x = f'{a}'", "x = '%s' % a", "x = a == b", "x = a in [b]", "x = {t: 1}", "x = {t}",
        "x = {}[t]", "x = {}.get(t)", "x = [a].index(b)", "x = [a, b]\nx.sort()", "x = sorted([a, b])",
        "x = '{}'.format(a)", "x = max(a, b)")),
    "x = []\nfor i in range(1000):\n x.append([0] * 100000)",
    "x = []\nfor i in range(1000):\n x.append('a' * 100000)",
    "a = ('x' * 100000).replace('x', 'y' * 100000)", "a = ('x' * 100000).join(['y' * 100000] * 100000)",
    "a = [0] * 1000\nfor i in range(40):\n a.extend(a)", "a = 'x' * 100000\nb = a + a",
    "a = 'x' * 100000\nb = (''.join(['{0}'] * 30000)).format(a)",
    "a = 'x' * 100000\nb = f'" + "{a}" * 3000 + "'", "a = [[0] * 100000] * 100000\nb = sum(a, [])"))
def test_a_script_cannot_ask_for_all_of_the_computer(text):
    """A few lines that would fill the memory, or never end, are given up early."""
    tracemalloc.start()
    start = time.perf_counter()
    try:
        names, _ = follow(text)
    except ScriptError:
        pass
    else:
        assert any(isinstance(v, Unknown) for v in names.values()) or len(names["a"]) <= 100_000
    most = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert time.perf_counter() - start < 20 and most < 600 * 2**20


class _Program(Thing):
    """A program with one call, which notes what it gets."""

    def __init__(self):
        self.got = []

    def get(self, script, name):
        return Call(lambda s, a, k: self.got.append((a, k))) if name == "draw" else super().get(script, name)


def test_what_depends_on_something_unknown_is_said():
    refused, program = [], _Program()
    script = Script('''
import os
size = program.measure()
program.draw(1, at=2)
if os.path.exists("x"):
    program.draw(3)
    other = 1
else:
    print("nothing")
for k in size:
    program.draw(k)
print(size)
program.draw(other)
''', lambda line, why: refused.append(line.split(":")[0]))
    script.globals["program"] = program
    script.follow()
    assert program.got[0] == ([1], {"at": 2})
    assert refused == ["line 3", "line 6", "line 11"]
    # the last call gets an unknown, and has to say so itself
    assert isinstance(program.got[1][0][0], Unknown) and len(program.got) == 2
