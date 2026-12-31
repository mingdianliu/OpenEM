# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The evaluation arm in which the model writes a script: what a script may hold, how it is
built in a process of its own, and an episode with a scripted model and a stand-in solver."""

import importlib.util
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from evaluation import script, summarize
from evaluation.episode import Recorder

ROOT = str(pathlib.Path(script.__file__).resolve().parents[1])

#: In this arm the model writes its script for Tidy3D.
needs_tidy3d = pytest.mark.skipif(importlib.util.find_spec("tidy3d") is None,
                                  reason="the scripts of this arm are written for Tidy3D")

#: A microstrip line between a conducting wall and one or two ports. ``{ports}`` is the list of
#: (name, y) of its ports and ``{far}`` the frequencies of the far field.
LINE = '''
import numpy as np
import tidy3d as td
from openem import mesh, rf
from openem.scene import meshing


def build():
    freqs = np.linspace(1e9, 5e9, 41)
    h, w, n = 1000.0, 2000.0, 20000.0
    structures = [
        td.Structure(geometry=td.Box(center=(0, 0, h / 2), size=(n, n, h)),
                     medium=td.Medium(permittivity=2.2), name="substrate"),
        td.Structure(geometry=td.Box(center=(0, 0, h), size=(w, n, 0)), medium=td.PEC,
                     name="line"),
    ]
    ports = [rf.LumpedPort(name=name, center=(0, y, h / 2), size=(w, 0, h), voltage_axis=2)
             for name, y in {ports}]
    sim = td.Simulation(
        center=(0, 0, 5500.0), size=(40000.0, 40000.0, 11000.0), structures=structures,
        boundary_spec=td.BoundarySpec(x=td.Boundary.pml(), y=td.Boundary.pml(),
                                      z=td.Boundary(minus=td.PECBoundary(), plus=td.PML())),
        run_time=2e-9, grid_spec=td.GridSpec.uniform(dl=4000.0),
        subpixel=td.SubpixelSpec(pec=td.Staircasing()))
    regions = [mesh.Region(np.array(p.center) - np.array(p.size) / 2,
                           np.array(p.center) + np.array(p.size) / 2, cells=(2, 0, 1),
                           name="port " + p.name) for p in ports]
    sim = meshing.auto_grid(sim, cells_per_wavelength=10, freq_max=freqs.max(),
                            min_cells={{"substrate": [0, 0, 2]}}, extra_regions=regions)
    return {{"simulation": sim, "ports": ports, "drive": ["1"], "frequencies": freqs,
            "far_field": {far}}}
'''
TWO = LINE.format(ports='(("1", -n / 2), ("2", n / 2))', far="[3e9]")
ONE = LINE.format(ports='(("1", -n / 2),)', far="[]")
TASK = {"id": "line", "family": "interconnect", "goal": "Simulate this line.",
        "facts": "It has one port.",
        "checks": [{"name": "resonance", "tolerance": {"rel": 0.01}, "value": 3.0,
                    "measure": {"measure": "dip_ghz"}}]}


def test_what_a_script_may_not_hold():
    assert script.check(TWO) == [] and script.check(ONE) == []
    refused = script.check(
        "import os\nimport tidy3d as td\nfrom tidy3d import web\nfrom openem import rf, spec\n"
        "def build():\n    sim.to_file('x.json')\n    td.web.run(sim)\n    open('f')\n"
        "    x.__class__\n    sim.plot(z=0)\n    rf.solve(sim, [], [])\n"
        "    if __name__ == '__main__':\n        pass\n")
    assert refused == [
        "line 1: import os is not allowed", "line 3: importing web is not allowed",
        "line 4: from openem import rf, spec is not allowed",
        "line 4: importing spec is not allowed", "line 6: .to_file is not allowed",
        "line 7: .run is not allowed", "line 7: .web is not allowed",
        "line 8: open is not allowed", "line 9: .__class__ is not allowed",
        "line 10: .plot is not allowed", "line 11: .solve is not allowed"]
    assert script.check("def build(:\n") == ["line 1: SyntaxError: invalid syntax"]
    # a script that is refused is not executed: no process is started for it
    seen = script.apart("import subprocess\ndef build():\n    return {}\n")
    assert seen == {"ok": False, "error": "The script was not executed. line 1: import "
                                          "subprocess is not allowed"}


def test_the_process_of_a_script_has_no_network_and_writes_into_no_file(tmp_path):
    pytest.importorskip("resource")
    code = ("import socket, sys\nfrom evaluation import script\nscript._confine()\n"
            "try:\n    with open(sys.argv[1], 'w') as fh:\n        fh.write('x')\n"
            "    print('written')\nexcept OSError:\n    print('no file')\n"
            "try:\n    socket.create_connection(('127.0.0.1', 9), timeout=1)\n"
            "    print('connected')\nexcept OSError as exc:\n    print(exc)\n")
    run = subprocess.run([sys.executable, "-c", code, str(tmp_path / "out.txt")],
                         capture_output=True, text=True, env={**os.environ, "PYTHONPATH": ROOT})
    assert run.stdout.splitlines() == ["no file", "a script has no network"], run.stderr
    assert (tmp_path / "out.txt").read_text() == ""


@needs_tidy3d
def test_a_script_is_built_in_a_process_of_its_own():
    pytest.importorskip("tidy3d")
    seen = script.apart(TWO)
    assert seen["ok"], seen
    assert seen["cells"] == int(np.prod(seen["grid"])) and seen["time_steps"] > 100
    parts = seen["parts"]
    assert [p["name"] for p in parts["ports"]] == ["1", "2"] and parts["drive"] == ["1"]
    assert parts["far_field"] == [3e9] and len(parts["frequencies"]) == 41
    b = script.built(parts)
    assert [p.name for p in b.ports] == ["1", "2"] and not b.sim.sources
    # the far-field box stands on the conducting wall: five faces, and the wall as a mirror
    assert len(b.far_fields) == 1 and len(b.sim.monitors) == 5
    assert [w[0] for w in b.far_fields[0]["walls"]] == [2]


SOURCE = '''
import numpy as np
import tidy3d as td
from openem import rf
from openem.scene import meshing


def build():
    freqs = np.linspace(0.8e9, 1.2e9, 5)
    plate = td.Structure(geometry=td.Box(center=(0, 0, 0), size=(300e3, 300e3, 0)),
                         medium=td.PEC, name="plate")
    dipole = td.PointDipole(center=(0, 0, 75e3), polarization="Ex",
                            source_time=rf.default_source_time(freqs))
    sim = td.Simulation(
        center=(0, 0, 37.5e3), size=(450e3, 450e3, 225e3), structures=[plate], sources=[dipole],
        boundary_spec=td.BoundarySpec(x=td.Boundary.pml(), y=td.Boundary.pml(),
                                      z=td.Boundary.pml()),
        run_time=2e-8, grid_spec=td.GridSpec.uniform(dl=45e3),
        subpixel=td.SubpixelSpec(pec=td.Staircasing()))
    sim = meshing.auto_grid(sim, cells_per_wavelength=10, freq_max=freqs.max())
    return {"simulation": sim, "far_field": FAR}
'''


@needs_tidy3d
def test_a_script_may_ask_for_the_far_field_of_a_source():
    """A simulation that a source drives has no ports and no band of S-parameters; its far
    field is taken all the same, on a box around the structures and the source."""
    pytest.importorskip("tidy3d")
    seen = script.apart(SOURCE.replace("FAR", "[1e9]"))
    assert seen["ok"], seen
    parts = seen["parts"]
    assert parts["ports"] == [] and parts["frequencies"] == [] and parts["far_field"] == [1e9]
    b = script.built(parts)
    assert len(b.far_fields) == 1 and len(b.sim.monitors) == 6 and len(b.sim.sources) == 1
    seen = script.apart(SOURCE.replace("FAR", "list(np.linspace(0.8e9, 1.2e9, 9))"))
    assert seen == {"ok": False,
                    "error": '"far_field" takes up to 8 frequencies, positive numbers in Hz.'}
    seen = script.apart(TWO.replace("[3e9]", "[30e9]"))
    assert seen == {"ok": False, "error": 'With ports, "far_field" takes frequencies inside '
                                          'the band of "frequencies".'}


@needs_tidy3d
def test_what_goes_wrong_in_a_script_comes_back_in_words():
    pytest.importorskip("tidy3d")
    seen = script.apart(ONE.replace("h / 2), size=(w, 0, h)", "height / 2), size=(w, 0, h)"))
    assert not seen["ok"] and seen["error"].startswith("NameError: name 'height' is not defined")
    assert "of the script: ports = [rf.LumpedPort(" in seen["error"]
    seen = script.apart(ONE.replace('(("1", -n / 2),)', '(("1", -2 * n),)'))
    assert not seen["ok"] and seen["error"].startswith(
        "port '1' reaches outside the box of the simulation, [-20000.0, -20000.0, 0.0] to")
    seen = script.apart("x = 1\n")
    assert seen == {"ok": False, "error": "The script defines no function build()."}
    seen = script.apart(ONE.replace('"drive": ["1"]', '"drive": ["2"]'))
    assert seen == {"ok": False, "error": "\"drive\" names ['2'], and the ports are ['1']."}
    seen = script.apart("while True:\n    pass\n", timeout=15)
    assert seen == {"ok": False, "error": "Building the simulation took more than 15 s and "
                                          "was stopped."}


def _resonance(parts, folder):
    """What a run leaves behind for the first port: a matched resonance at 3 GHz."""
    from openem import rf

    folder.mkdir(parents=True, exist_ok=True)
    port = rf.LumpedPort.from_dict(parts["ports"][0])
    f = np.asarray(parts["frequencies"])
    s = 1.0 - 0.97 / (1.0 + 1j * 25.0 * (f / 3e9 - 3e9 / f))
    data = rf.PortData(ports=[port], freqs=f, s=s.reshape(-1, 1, 1))
    data.v[port.name] = (0.5 * (1 + s)).reshape(1, -1)
    data.i[port.name] = (0.5 * (1 - s) / port.impedance).reshape(1, -1)
    time = np.arange(400) * 5e-12
    volts = np.exp(-time / 2e-10) * np.sin(2e10 * time)
    data.voltage_time[port.name] = (time, volts.reshape(1, -1))
    data.tail[port.name], data.truncation[port.name], data.decayed[port.name] = 2e-5, 4e-3, True
    data.save(folder / "ports.npz")
    (folder / "monitors.json").write_text("[]")
    return {"cells": 1234, "time_steps": 400, "seconds": 0.01}


def _model(*replies):
    answers = iter(replies)
    seen = []

    def model(messages, tools):
        assert tools == []
        seen.append(messages[-1]["content"])
        return {"role": "assistant", "content": next(answers)}

    model.seen = seen
    return model


def _block(code):
    return "Here it is.\n```python\n" + code + "```\n"


@needs_tidy3d
def test_an_episode_with_scripts(tmp_path):
    pytest.importorskip("tidy3d")
    runs = []

    def runner(parts, folder):
        runs.append(folder.name)
        if len(runs) == 1:
            raise RuntimeError("the solver gave up")
        return _resonance(parts, folder)

    model = _model("I would use a patch.", _block("import os\n" + ONE),
                   _block(ONE.replace("h / 2), size", "height / 2), size")), _block(ONE),
                   _block(ONE))
    recorder = Recorder(model)
    record = script.episode(TASK, recorder, {}, tmp_path, runner, repairs=4)
    assert "error" not in record, record.get("error")
    setup = record["setup"]
    assert setup["stages"] == ["answer", "check", "build", "run", "run"]
    assert setup["valid"] and not setup["first_attempt_valid"] and setup["model_calls"] == 5
    assert runs == ["attempt-3", "attempt-4"]
    assert record["run"]["state"] == "done" and record["run"]["at_once"] is False
    assert record["success"] and record["checks"][0]["ok"]
    assert abs(record["checks"][0]["value"] - 3.0) < 0.01
    # what the model was told after each attempt that failed
    assert model.seen[0] == "Simulate this line. It has one port."
    assert model.seen[1] == script.NO_CODE
    assert "line 1: import os is not allowed" in model.seen[2]
    assert "NameError: name 'height' is not defined" in model.seen[3]
    assert model.seen[4].startswith("The simulation was built, but its run failed:\n\n"
                                    "RuntimeError: the solver gave up")

    # no more corrections than allowed: the episode ends without a run
    record2 = script.episode(TASK, Recorder(_model(*["no script"] * 2)), {}, tmp_path / "b",
                             runner, repairs=1)
    assert record2["setup"]["stages"] == ["answer", "answer"] and "success" not in record2
    assert record2["setup"]["valid"] is False
    # a run that no machine takes says nothing about the model: the episode is left out
    def nobody(parts, folder):
        raise TimeoutError("no GPU worker answered")

    record3 = script.episode(TASK, Recorder(_model(_block(ONE))), {}, tmp_path / "c", nobody)
    assert record3["error"]["outside"] is True

    for r in (record, record2):
        r.update(label="scripted", repeat=0, ablations=["interface"])
    head, rows = summarize.overall([record, record2])
    assert rows[0][:2] == ["scripted -interface", "detailed"]
    assert rows[0][head.index("task solved")] == "1/2"
    assert rows[0][head.index("valid at once")] == "0/2"
    head, rows = summarize.scripts([record, record2])
    assert dict(zip(head, rows[0])) == {
        "arm": "scripted -interface", "episodes": 2, "first script built": "0/2",
        "first script ran": "0/2", "a run finished": "1/2", "task solved": "1/2",
        "attempts that failed": 6, "no script": 3, "not allowed": 1, "did not build": 1,
        "run failed": 1}
    assert summarize.failures([record2])[1][0][-1] == "no valid setup"
