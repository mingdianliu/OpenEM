# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The evaluation's episode script, with a scripted model and a stand-in for the solver."""

import json

import pytest

from evaluation import run as runner
from evaluation import summarize
from evaluation import tasks as tk
from evaluation.episode import Recorder, episode
from openem.ui.api import Studio
from test_ui_chat import patch, write_results

TASK = {
    "id": "patch", "family": "antenna", "goal": "Simulate this patch.", "facts": "It is line-fed.",
    "checks": [{"name": "resonance", "tolerance": {"rel": 0.01}, "value": 7.5,
                "measure": {"measure": "dip_ghz"}}],
    "questions": [{"text": "Where is the reflection lowest?", "unit": "GHz",
                   "tolerance": {"rel": 0.005}, "measure": {"measure": "dip_ghz"}}],
    "tune": {"text": "Move the dip to 7.6 GHz.", "measure": {"measure": "dip_ghz"},
             "target": 7.6, "tolerance": {"rel": 0.001}},
}


def _say(text):
    return {"role": "assistant", "content": text}


def _call(name, **args):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def scripted(quantity="s_db"):
    """A model that sets the patch up, changes it once when asked to tune, answers the question
    from the overview and draws the charts it is asked for, with ``quantity`` on their axis."""

    def model(messages, tools):
        names = {t["function"]["name"] for t in tools}
        last = messages[-1]
        if last["role"] == "tool":
            result = json.loads(last["content"])
            if "driven" in result:
                low = result["driven"]["feed"]["lowest_reflection"]["frequency_hz"]
                return _say(f"It is lowest there.\nANSWER: {low / 1e9}")
            return _say("Done.")
        text = last["content"]
        if "set_simulation" in names:
            if "adjust again" in text:
                return _say("I cannot move it further.")
            description = patch()
            if "Move the dip" in text:
                description["frequency"]["points"] = 401
            return _call("set_simulation", description=description)
        if "ANSWER" in text:
            return _call("get_overview")
        curves = [{"quantity": quantity, "port": "feed"}]
        if "compares" in text:
            curves.append({"quantity": quantity, "port": "feed", "run": "run-001"})
        return _call("show_plot", curves=curves)

    return model


def test_an_episode_from_the_request_to_the_charts(tmp_path):
    pytest.importorskip("tidy3d")
    records = []
    for name, quantity in (("right", "s_db"), ("wrong", "vswr")):
        recorder = Recorder(scripted(quantity))
        studio = Studio(tmp_path / name, model=recorder, runner=write_results)
        records.append(episode(TASK, "detailed", studio, recorder, {}))
    good, bad = records
    assert "error" not in good, good.get("error")
    assert good["setup"]["valid"] and good["setup"]["first_attempt_valid"] and good["success"]
    assert [q["ok"] for q in good["questions"]] == [True]
    # one change, one more run, and the stand-in solver keeps its dip: the target is not reached
    assert good["tune"]["runs"] == 1 and good["tune"]["reached"] is False
    # the charts: the reflection of the last run, then of the last and the first run together
    assert [c["ok"] for c in good["charts"]] == [True, True]
    assert good["charts"][0]["drawn"] == [["s_db", "feed", "feed", "run-002"]]
    assert good["charts"][1]["wanted"] == [["s_db", "feed", "feed", "run-001"],
                                           ["s_db", "feed", "feed", "run-002"]]
    assert good["charts"][1]["model_calls"] == 2
    # a chart of another quantity than the one asked for does not count
    assert [c["ok"] for c in bad["charts"]] == [False, False]
    assert bad["charts"][0]["drawn"] == [["vswr", "feed", "feed", "run-002"]]

    for r in records:
        r.update(label="scripted", repeat=0, ablations=[])
    head, rows = summarize.overall(records)
    assert rows[0][head.index("charts right")] == "2/4"
    assert rows[0][head.index("task solved")] == "2/2"


def test_stored_episodes_are_graded_again_with_the_checks_as_they_are_now(tmp_path):
    task = tk.BY_ID["dipole"]
    c = task["checks"][0]
    reference = 1.0
    inside = reference * (1 + 0.5 * c["tolerance"]["rel"])
    outside = reference * (1 + 2.0 * c["tolerance"]["rel"])

    def row(value, success, repeat, checks=None):
        checks = checks or [{"name": k["name"], "value": value if k is c else 0.0,
                             "reference": reference if k is c else 0.0, "ok": True}
                            for k in task["checks"]]
        return {"label": "model", "task": "dipole", "style": "detailed", "repeat": repeat,
                "success": success, "checks": checks}

    rows = [row(inside, False, 0),                       # failed under a tighter tolerance
            row(outside, True, 1),                       # passed under a wider one
            row(inside, True, 2),                        # stays as it is
            row(inside, False, 3, [{"name": "another", "value": 1.0, "reference": 1.0,
                                    "ok": False}]),      # its checks were others
            {"label": "model", "task": "dipole", "style": "detailed", "repeat": 4,
             "success": None}]                           # never ran
    log = tmp_path / "episodes.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    changed = runner.regrade(log)
    assert changed == [("model", "dipole", "detailed", 0, True),
                       ("model", "dipole", "detailed", 1, False)]
    back = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["success"] for r in back] == [True, False, True, False, None]
    assert [r.get("graded_before") for r in back] == [False, True, None, None, None]
    assert back[1]["checks"][0]["ok"] is False and back[0]["checks"][0]["ok"] is True
    assert runner.regrade(log) == []                     # a second time changes nothing
    again = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r.get("graded_before") for r in again] == [False, True, None, None, None]
