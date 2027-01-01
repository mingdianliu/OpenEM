# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The chat page's back end: projects on disk, the language-model loop with its tools, and the
requests of the page, driven by a scripted model and a solver that only writes files."""

import http.server
import json
import os
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

import fake_llm

from openem import antennas, rf
from openem import spec as sp
from openem.ui import assistant, studio
from openem.ui.api import Studio
from openem.ui.store import Store, StoreError

patch = antennas.line_fed_patch


# ---------------------------------------------------------------------------------------------
# Projects on disk
# ---------------------------------------------------------------------------------------------

def test_projects_live_in_folders(tmp_path):
    store = Store(tmp_path / "data")
    a = store.create("first")
    time.sleep(0.01)
    b = store.create("")
    assert b["title"] == "Untitled" and [m["id"] for m in store.projects()] == [b["id"], a["id"]]
    store.write(a["id"], "description.json", {"x": 1})
    assert store.read(a["id"], "description.json") == {"x": 1}
    assert store.read(a["id"], "missing.json", default=7) == 7
    store.append(a["id"], "chat.jsonl", [{"role": "user", "content": "hi"}, {"role": "assistant"}])
    assert [m["role"] for m in store.lines(a["id"], "chat.jsonl")] == ["user", "assistant"]
    time.sleep(0.01)
    assert store.touch(a["id"], title="renamed")["title"] == "renamed"
    assert store.projects()[0]["id"] == a["id"]            # the one changed last comes first
    run = store.new_run(a["id"])
    assert run == "run-001" and store.new_run(a["id"]) == "run-002"
    assert [r["run"] for r in store.runs(a["id"])] == ["run-002", "run-001"]
    assert store.runs(a["id"])[0]["state"] == "queued"
    store.write(a["id"], "status.json", {"state": "done"}, run=run)
    assert store.read(a["id"], "status.json", run=run) == {"state": "done"}
    # no name reaches outside the root
    for bad in ("../x", "a/b", "", "A", ".trash", 3):
        with pytest.raises(StoreError):
            store.folder(bad)
    for bad in ("../description.json", "a/b.json", "", ".hidden"):
        with pytest.raises(StoreError):
            store.file(a["id"], bad)
    with pytest.raises(StoreError):
        store.folder(a["id"], "run-999")
    # deleting moves the folder aside
    store.delete(a["id"])
    assert [m["id"] for m in store.projects()] == [b["id"]]
    assert len(list((tmp_path / "data" / ".trash").iterdir())) == 1


# ---------------------------------------------------------------------------------------------
# The loop between the model and the tools
# ---------------------------------------------------------------------------------------------

def _scripted(*answers):
    """A model that gives the listed answers in turn and records what it was sent."""
    todo, seen = list(answers), []

    def model(messages, tools):
        seen.append([dict(m) for m in messages])
        return todo.pop(0)

    model.seen = seen
    return model


def _call(name, args, ident="c1"):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": ident, "type": "function", "function": {"name": name, "arguments": args}}]}


def test_tools_are_run_and_errors_go_back_to_the_model():
    calls = []

    def add(a, b=1):
        calls.append((a, b))
        return {"sum": a + b}

    model = _scripted(_call("add", '{"a": 2, "b": 3}'), _call("add", '{"c": 1}', "c2"),
                      _call("nope", "{}", "c3"), _call("add", "[1]", "c4"),
                      _call("add", "{not json", "c5"), {"role": "assistant", "content": "5"})
    start = [{"role": "user", "content": "2 + 3?"}]
    added = assistant.turn(start, [], {"add": add}, model)
    assert calls == [(2, 3)]
    assert [m["role"] for m in added] == ["assistant", "tool"] * 5 + ["assistant"]
    results = [json.loads(m["content"]) for m in added if m["role"] == "tool"]
    assert results[0] == {"sum": 5}
    assert "TypeError" in results[1]["error"] and results[1]["ok"] is False
    assert "there is no tool 'nope'" in results[2]["error"]
    assert "must be a JSON object" in results[3]["error"]
    assert "JSONDecodeError" in results[4]["error"]
    assert added[1]["tool_call_id"] == "c1" and added[1]["name"] == "add"
    # the model saw the conversation grow, never losing the start
    assert [len(m) for m in model.seen] == [1, 3, 5, 7, 9, 11]
    assert model.seen[-1][0] == start[0]
    # a model that never stops calling tools is stopped
    loop = _scripted(*[_call("add", '{"a": 1}', f"c{i}") for i in range(3)])
    added = assistant.turn(start, [], {"add": add}, loop, rounds=3)
    assert added[-1]["role"] == "assistant" and "stopped" in added[-1]["content"]
    assert len(added) == 7


def test_answers_in_the_forms_that_servers_give():
    """Servers differ in how they write an answer: arguments as an object, no id on a call,
    text in parts, fields of their own. All of it ends up in the one form that is sent back."""
    seen = []
    odd = {"role": "assistant", "content": [{"type": "text", "text": "Let me "},
                                            {"type": "text", "text": "check."}],
           "reasoning_content": "private", "refusal": None,
           "tool_calls": [{"function": {"name": "note", "arguments": {"a": 1}}},
                          {"id": "x9", "type": "function", "function": {"name": "note"}},
                          "not a call"]}
    model = _scripted(odd, {"role": "assistant", "content": None})
    added = assistant.turn([{"role": "user", "content": "go"}], [],
                           {"note": lambda a=0: seen.append(a) or {"ok": True}}, model)
    first = added[0]
    assert set(first) == {"role", "content", "tool_calls"} and first["content"] == "Let me check."
    one, two = first["tool_calls"]
    assert one["type"] == "function" and one["id"].startswith("call_") and len(one["id"]) > 8
    assert json.loads(one["function"]["arguments"]) == {"a": 1}
    assert two["id"] == "x9" and two["function"]["arguments"] == "{}"
    assert seen == [1, 0]
    assert [m["tool_call_id"] for m in added[1:3]] == [one["id"], "x9"]
    # what the model is sent next is the same normal form
    assert model.seen[1][1] == first
    # an answer with nothing in it is put into words for the user
    assert added[-1]["role"] == "assistant" and "empty answer" in added[-1]["content"]

    # a description that arrives as text is read as the object it spells
    stored = []
    _, handlers = assistant.setup_tools(lambda: None, lambda d: stored.append(d) or {
        "report": {}, "notes": [], "warnings": []})
    assert handlers["set_simulation"]('{"title": "t"}')["ok"] is True
    assert stored == [{"title": "t"}]
    answer = handlers["set_simulation"]("a patch antenna")
    assert answer["ok"] is False and "JSON object" in answer["error"] and len(stored) == 1


def test_old_tool_data_is_left_out_of_what_is_sent():
    long = json.dumps({"description": "x" * 5000})
    history = []
    for i in range(30):
        history += [{"role": "user", "content": f"q{i}"},
                    _call("set_simulation", long, f"c{i}"),
                    {"role": "tool", "tool_call_id": f"c{i}", "name": "set_simulation",
                     "content": long},
                    {"role": "assistant", "content": f"a{i}"}]
    sent = assistant.prepare("SYSTEM", history)
    assert sent[0] == {"role": "system", "content": "SYSTEM"}
    assert sent[1]["role"] == "user" and len(sent) <= 1 + assistant.KEEP_MESSAGES
    assert sent[-1]["content"] == "a29"
    assert all("name" not in m for m in sent if m["role"] == "tool")
    old = [m for m in sent[1:-assistant.KEEP_LONG] if m["role"] == "tool"]
    assert old and all(len(m["content"]) < 100 for m in old)
    assert all(c["function"]["arguments"] == "{}" for m in sent[1:-assistant.KEEP_LONG]
               for c in m.get("tool_calls") or [])
    recent = [m for m in sent[-assistant.KEEP_LONG:] if m["role"] == "tool"]
    assert recent and all(m["content"] == long for m in recent)
    # every tool result still follows the call it answers
    for i, m in enumerate(sent):
        if m["role"] == "tool":
            assert sent[i - 1]["tool_calls"][0]["id"] == m["tool_call_id"]
    assert history[1]["tool_calls"][0]["function"]["arguments"] == long      # input untouched
    shown = assistant.display(history[:4] + [
        _call("set_simulation", "{}", "e"),
        {"role": "tool", "tool_call_id": "e", "content": '{"ok": false, "error": "no objects"}'}])
    assert shown == [{"role": "user", "text": "q0"},
                     {"role": "tool", "name": "set_simulation", "ok": True, "text": ""},
                     {"role": "assistant", "text": "a0"},
                     {"role": "tool", "name": "set_simulation", "ok": False, "text": "no objects"}]


@pytest.fixture
def chat_server():
    fake_llm.Handler.seen, fake_llm.Handler.key = [], None
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), fake_llm.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()
    httpd.server_close()


def test_the_model_is_reached_as_the_environment_says(chat_server, monkeypatch):
    for name in ("OPENEM_LLM_MODEL", "OPENEM_LLM_BASE_URL", "OPENEM_LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert assistant.settings() is None
    with pytest.raises(assistant.ModelError, match="OPENEM_LLM_MODEL"):
        assistant.complete([{"role": "user", "content": "hi"}], [])
    monkeypatch.setenv("OPENEM_LLM_MODEL", "script")
    assert assistant.settings()["base_url"] == assistant.DEFAULT_BASE_URL
    monkeypatch.setenv("OPENEM_LLM_BASE_URL", chat_server + "/")
    monkeypatch.setenv("OPENEM_LLM_API_KEY", "abc")
    fake_llm.Handler.key = "abc"
    tools, _ = assistant.setup_tools(lambda: None, lambda d: {})
    out = assistant.complete([{"role": "user", "content": "a patch antenna at 2.45 GHz"}], tools)
    assert out["tool_calls"][0]["function"]["name"] == "design_patch_antenna"
    sent = fake_llm.Handler.seen[-1]
    assert sent["path"] == "/v1/chat/completions" and sent["auth"] == "Bearer abc"
    assert sent["body"]["model"] == "script" and sent["body"]["tool_choice"] == "auto"
    assert [t["function"]["name"] for t in sent["body"]["tools"]] == [
        "set_simulation", "get_simulation", "design_patch_antenna"]
    # without tools the request carries none
    assistant.complete([{"role": "user", "content": "hello"}], [])
    assert "tools" not in fake_llm.Handler.seen[-1]["body"]
    # a refused key and an unreachable address come back as errors in words, without the key
    monkeypatch.setenv("OPENEM_LLM_API_KEY", "wrong-key-value")
    with pytest.raises(assistant.ModelError) as err:
        assistant.complete([{"role": "user", "content": "hi"}], [])
    assert "401" in str(err.value) and "wrong-key-value" not in str(err.value)
    monkeypatch.setenv("OPENEM_LLM_BASE_URL", "http://127.0.0.1:9/v1")
    with pytest.raises(assistant.ModelError, match="cannot be reached"):
        assistant.complete([{"role": "user", "content": "hi"}], [], timeout=5)


def test_the_instructions_carry_the_format_and_the_current_description():
    text = assistant.setup_system(None)
    assert sp.GUIDE in text and "none yet" in text
    text = assistant.setup_system({"title": "abc", "objects": []})
    assert '{"title":"abc","objects":[]}' in text
    # every entry the checker accepts at the top level is explained in the guide
    for entry in ("title", "unit", "frequency", "wavelength", "background", "materials",
                  "objects", "ports", "drive", "sources", "monitors", "domain", "boundaries",
                  "mesh", "run"):
        assert f"\n{entry} " in "\n" + sp.GUIDE, entry


# ---------------------------------------------------------------------------------------------
# Results of a run, read back (no solver: the files are written here)
# ---------------------------------------------------------------------------------------------

def _resonator(f, f0, q, depth):
    x = 2j * q * (f - f0) / f0
    return (depth + x) / (1 + x)


def write_results(description, folder, progress=lambda phase: None):
    """What a run leaves behind, for a one-port description: a matched resonance at 7.5 GHz,
    or in the middle of the band when 7.5 GHz lies outside it."""
    progress("solving")
    norm = sp.normalize(description)
    (folder / "description.json").write_text(json.dumps(norm))
    p = norm["ports"][0]
    port = rf.LumpedPort(p["name"], tuple(p["center"]), tuple(p["size"]),
                         "xyz".index(p["voltage_axis"]), p["impedance"])
    f = sp.frequencies(norm)
    f0 = 7.5e9 if f[0] < 7.5e9 < f[-1] else 0.5 * (f[0] + f[-1])
    s = _resonator(f, f0, 25.0, 0.03)
    data = rf.PortData(ports=[port], freqs=f, s=s.reshape(-1, 1, 1))
    v = 0.5 * (1 + s)                                   # per volt of source voltage
    data.v[p["name"]] = v.reshape(1, -1)
    data.i[p["name"]] = ((1 - v) / p["impedance"]).reshape(1, -1)
    t = np.arange(4000) * 5e-13
    data.voltage_time[p["name"]] = (t, (np.exp(-t / 2e-10) * np.sin(2e10 * t)).reshape(1, -1))
    data.tail[p["name"]] = 2e-5
    data.truncation[p["name"]] = 4e-3
    data.decayed[p["name"]] = True
    data.save(folder / "ports.npz")
    data.to_touchstone(folder / "result.s1p")
    (folder / "monitors.json").write_text("[]")
    return {"cells": 1234, "time_steps": 4000, "seconds": 0.01}


def test_a_guide_has_scattering_but_no_impedance(tmp_path):
    """Two wave ports and a lumped one: the results of a guide are relative to its mode, so it has no
    input impedance and no voltage."""
    f = np.linspace(8e9, 12e9, 41)
    guide = [rf.WavePort(name, (0, 0, z), (22860, 10160, 0), way) for name, z, way in
             (("in", -15e3, "+"), ("out", 15e3, "-"))]
    data = rf.PortData(ports=[*guide, rf.LumpedPort("probe", (0, 0, 0), (0, 1e3, 0), 1, 50.0)], freqs=f,
                       s=np.full((41, 3, 3), 0.5 + 0j))
    for name in ("in", "probe"):
        data.tail[name], data.truncation[name], data.decayed[name] = 1e-5, 2e-4, True
    data.sure["probe"] = 9e9                      # the page says below which frequency S is not good
    data.v["probe"], data.i["probe"] = np.ones((3, 41), complex), np.full((3, 41), 0.01 + 0j)
    data.voltage_time["probe"] = (np.arange(10) * 1e-12, np.zeros((3, 10)))
    data.save(tmp_path / "ports.npz")
    (tmp_path / "description.json").write_text(json.dumps({**sp.normalize(patch()), "sources": []}))
    res = studio.results(tmp_path)
    assert [p["wave"] for p in res["ports"]] == [True, True, False] and res["driven"] == ["in", "probe"]
    assert {(c["out"], c["in"]) for c in res["s"]} == {(o, i) for o in ("in", "out", "probe")
                                                      for i in ("in", "probe")}
    assert list(res["z_in"]) == ["probe"] and "t" in res["voltage"]["probe"]
    assert res["voltage"]["probe"]["sure"] == 9e9 and res["voltage"]["probe"]["lower"][0] == 8e9
    assert res["voltage"]["in"] == {"tail": 1e-5, "truncation": 2e-4, "decayed": True, "sure": None,
                                    "lower": None}
    assert studio.curve(tmp_path, "vswr", "in", points=3)["vswr"] == [3.0, 3.0, 3.0]
    with pytest.raises(ValueError, match="in.*wave port"):
        studio.curve(tmp_path, "impedance", "in")


def test_results_are_read_back(tmp_path):
    write_results(patch(), tmp_path)
    res = studio.results(tmp_path)
    assert res["driven"] == ["feed"] and res["ports"] == [
        {"name": "feed", "impedance": 50.0, "wave": False}]
    assert len(res["freq"]) == 381 and res["files"] == ["ports.npz", "result.s1p"]
    curve = res["s"][0]
    assert (curve["out"], curve["in"]) == ("feed", "feed") and min(curve["db"]) < -25
    dip = res["resonances"]["feed"][0]
    assert dip["frequency"] == pytest.approx(7.5e9, rel=1e-3) and dip["bandwidth"] > 0
    assert len(res["voltage"]["feed"]["t"]) <= studio.TIME_MAX
    assert len(res["voltage"]["feed"]["v"]) == 1 and res["voltage"]["feed"]["decayed"] is True
    assert res["voltage"]["feed"]["truncation"] == 4e-3
    k = int(np.argmin(curve["db"]))
    # at the dip the input impedance is close to the port impedance: (1 + s) / (1 - s) * 50
    assert res["z_in"]["feed"]["re"][k] == pytest.approx(50 * 1.03 / 0.97, rel=0.02)

    over = studio.overview(tmp_path)
    low = over["driven"]["feed"]["lowest_reflection"]
    assert low["frequency_hz"] == pytest.approx(7.5e9, rel=2e-3) and low["s_db"] < -25
    assert "warning" not in over["driven"]["feed"]
    assert over["driven"]["feed"]["run_ended_by"] == "field decay to the shutoff level"
    assert over["driven"]["feed"]["s_error_from_ending_early"] == 4e-3
    assert over["ports"] == [{"name": "feed", "impedance_ohm": 50.0, "type": "lumped", "driven": True}]

    c = studio.curve(tmp_path, "s_db", "feed", f_min=7e9, f_max=8e9, points=11)
    assert c["frequency_hz"][0] == 7e9 and len(c["s_db"]) == 11 and min(c["s_db"]) < -20
    z = studio.curve(tmp_path, "impedance", "feed", f_min=7.5e9, f_max=7.5e9)
    assert z["frequency_hz"] == [7.5e9] and z["resistance_ohm"][0] == pytest.approx(53.1, rel=0.01)
    assert abs(z["reactance_ohm"][0]) < 1.0
    assert studio.curve(tmp_path, "vswr", "feed", points=500)["vswr"].__len__() == studio.CURVE_MAX
    for bad in ({"quantity": "gain", "port": "feed"}, {"quantity": "s_db", "port": "other"},
                {"quantity": "s_db", "port": "feed", "other_port": "x"},
                {"quantity": "s_db", "port": "feed", "f_min": 30e9}):
        with pytest.raises(ValueError):
            studio.curve(tmp_path, **bad)

    # a whole curve for a chart: the frequencies of the sweep, cut to the range asked for
    whole = studio.series(tmp_path, "s_db", "feed")
    assert len(whole["frequency_hz"]) == len(whole["values"]) == len(sp.frequencies(patch()))
    assert min(whole["values"]) < -25
    part = studio.series(tmp_path, "reactance", "feed", f_min=7e9, f_max=8e9)
    assert part["frequency_hz"][0] == 7e9 and part["frequency_hz"][-1] == 8e9
    assert len(part["values"]) == len(part["frequency_hz"]) < len(whole["values"])
    for bad in ({"quantity": "impedance", "port": "feed"}, {"quantity": "s_db", "port": "other"}):
        with pytest.raises(ValueError):
            studio.series(tmp_path, **bad)


def test_the_summary_names_the_lowest_reflection_between_the_samples(tmp_path):
    """With 151 points the sample nearest to the dip at 7.5 GHz lies 40 MHz below it. The
    summary gives the minimum between the samples, so two runs whose dips are less than one
    step of the sweep apart still differ in it."""
    coarse = patch()
    coarse["frequency"]["points"] = 151
    write_results(coarse, tmp_path)
    f = np.asarray(studio.results(tmp_path)["freq"])
    nearest = f[int(np.argmin(np.abs(f - 7.5e9)))]
    assert nearest == pytest.approx(7.46e9, rel=1e-6)
    res = studio.results(tmp_path)
    low = studio.overview(tmp_path)["driven"]["feed"]["lowest_reflection"]
    assert abs(low["frequency_hz"] - 7.5e9) < 0.3 * abs(nearest - 7.5e9)
    assert low["frequency_hz"] == pytest.approx(res["resonances"]["feed"][0]["frequency"])
    assert low["s_db"] <= min(res["s"][0]["db"]) + 1e-9
    # at the dip the input impedance is close to that of the port
    assert low["input_impedance_ohm"][0] == pytest.approx(50 * 1.03 / 0.97, rel=0.05)


def test_a_point_of_a_curve_is_located(tmp_path):
    """The dip of the stand-in resonance at 7.5 GHz (quality factor 25, reflection 0.03 at the
    dip): |s| passes -10 dB 49.8 MHz to either side of it."""
    write_results(patch(), tmp_path)
    low = studio.feature(tmp_path, "s_db", "feed")
    assert low["frequency_hz"] == pytest.approx(7.5e9, rel=2e-4) and low["value"] < -29
    assert low["at_an_end_of_the_range"] is False
    cross = studio.feature(tmp_path, "s_db", "feed", kind="crossing", level=-10.0)
    assert [c["direction"] for c in cross["crossings"]] == ["falling", "rising"]
    lower, upper = (c["frequency_hz"] for c in cross["crossings"])
    assert lower == pytest.approx(7.5e9 - 49.8e6, abs=2e6)
    assert upper == pytest.approx(7.5e9 + 49.8e6, abs=2e6)
    # the reactance passes zero at the resonance, and the resistance is highest beside it
    zero = studio.feature(tmp_path, "reactance", "feed", kind="crossing", level=0.0,
                          f_min=7.3e9, f_max=7.7e9)
    assert len(zero["crossings"]) == 1
    assert zero["crossings"][0]["frequency_hz"] == pytest.approx(7.5e9, rel=1e-4)
    # a range that ends on the slope: the lowest value lies at its end, and the answer says so
    slope = studio.feature(tmp_path, "s_db", "feed", f_min=7.6e9, f_max=8e9)
    assert slope["at_an_end_of_the_range"] is True
    assert slope["frequency_hz"] == pytest.approx(7.6e9, rel=2e-3)
    high = studio.feature(tmp_path, "vswr", "feed", kind="maximum", f_min=7.4e9, f_max=7.6e9)
    assert high["at_an_end_of_the_range"] is True and high["value"] > 2
    for bad in ({"quantity": "gain"}, {"kind": "middle"}, {"kind": "crossing"},
                {"f_min": 7.5e9, "f_max": 7.5e9}, {"other_port": "x"}):
        with pytest.raises(ValueError):
            studio.feature(tmp_path, **{"quantity": "s_db", "port": "feed", **bad})
    with pytest.raises(ValueError, match="not driven"):
        studio.feature(tmp_path, "s_db", "other")

    tools, handlers = assistant.result_tools(tmp_path)
    assert [t["function"]["name"] for t in tools] == [
        "get_overview", "get_curve", "get_pattern", "find_in_curve", "get_flux", "get_orders"]
    found = handlers["find_in_curve"]("s_db", "feed", "crossing", level=-10, f_max_hz=7.5e9)
    assert [c["direction"] for c in found["crossings"]] == ["falling"]


def write_two_port(folder, notch=5.006e9):
    """What a run of a through line with a stub leaves behind: of the wave entering port "1",
    ``x / (1 + x)`` passes to port "2" and ``1 / (1 + x)`` comes back, x = 2j Q (f - f0) / f0
    with Q = 4: a notch at ``notch`` (between two frequencies of the sweep), and half of the
    power passes 12.5 % to either side of it."""
    f = np.linspace(1e9, 10e9, 451)
    x = 2j * 4.0 * (f - notch) / notch
    ports = [rf.LumpedPort(name, (0, y, 0.4), (2.4, 0, 0.8), 2, 50.0)
             for name, y in (("1", -15), ("2", 15))]
    s = np.full((f.size, 2, 2), np.nan, dtype=complex)
    s[:, 0, 0], s[:, 1, 0] = 1 / (1 + x), x / (1 + x)
    data = rf.PortData(ports=ports, freqs=f, s=s)
    v = np.stack([0.5 * (1 + s[:, 0, 0]), 0.5 * s[:, 1, 0]])
    data.v["1"], data.i["1"] = v, np.stack([(1 - v[0]) / 50.0, -v[1] / 50.0])
    t = np.arange(400) * 5e-12
    data.voltage_time["1"] = (t, np.stack([np.exp(-t / 2e-10), 0 * t]))
    data.tail["1"], data.truncation["1"], data.decayed["1"] = 2e-5, 1e-4, True
    data.save(folder / "ports.npz")
    (folder / "monitors.json").write_text("[]")


def test_what_passes_to_the_other_ports_is_summed_up(tmp_path):
    write_two_port(tmp_path)
    through = studio.overview(tmp_path)["driven"]["1"]["transmission_to"]["2"]
    assert list(through) == ["highest", "lowest", "notches"]
    (notch,) = through["notches"]
    # the notch lies between two samples 20 MHz apart; the power is a parabola around it
    assert notch["frequency_hz"] == pytest.approx(5.006e9, rel=2e-5) and notch["s_db"] < -30
    assert through["lowest"] == notch
    assert through["highest"]["frequency_hz"] == 1e10         # the far end of the sweep
    assert through["highest"]["s_db"] == pytest.approx(-0.07, abs=0.01)
    found = studio.feature(tmp_path, "s_db", "1", other_port="2")
    assert found["frequency_hz"] == notch["frequency_hz"] and found["value"] == notch["s_db"]
    # a curve without a deep minimum has no notches; a one-port run has no such entry at all
    flat = studio._transmission(np.linspace(1e9, 2e9, 11), np.full(11, 0.5) + 0.01 * np.arange(11))
    assert "notches" not in flat and flat["lowest"]["frequency_hz"] == 1e9
    one = tmp_path / "one"
    one.mkdir()
    write_results(patch(), one)
    assert "transmission_to" not in studio.overview(one)["driven"]["feed"]
    # where half of the power passes: 12.5 % to either side of the notch
    half = studio.feature(tmp_path, "s_db", "1", other_port="2", kind="crossing",
                          level=10 * np.log10(0.5))
    assert [c["direction"] for c in half["crossings"]] == ["falling", "rising"]
    assert half["crossings"][0]["frequency_hz"] == pytest.approx(0.875 * 5.006e9, rel=1e-3)
    assert half["crossings"][1]["frequency_hz"] == pytest.approx(1.125 * 5.006e9, rel=1e-3)


def write_monitors(folder):
    """A flux monitor and a far-field monitor as a run stores them: the flux rises linearly
    over 2 to 8 GHz; the pattern is that of a short dipole along z (directivity 1.5 sin^2)."""
    from openem import farfield

    theta = np.radians(np.arange(0.0, 180.1, 3.0))
    phi = np.radians(np.arange(0.0, 360.1, 3.0))
    pat = farfield.Pattern(theta, phi, np.sin(theta)[:, None] * np.ones((1, phi.size)),
                           np.zeros((theta.size, phi.size)))
    rows = [farfield.summary(pat, f, available=2.0, accepted=1.0) for f in (2.4e9, 2.5e9)]
    f = np.linspace(2e9, 8e9, 61)
    np.savez(folder / "monitors.npz", **{
        "000_f": f[::-1], "000_v": (f[::-1] - 2e9) / 6e9,
        "001_theta": np.degrees(theta), "001_phi": np.degrees(phi),
        "001_d": np.stack([pat.directivity, pat.directivity]).astype(np.float32)})
    (folder / "monitors.json").write_text(json.dumps([
        {"key": "000", "run": "feed", "monitor": "through", "type": "flux"},
        {"key": "001", "run": "feed", "monitor": "pattern", "type": "far_field",
         "summary": rows, "ground": []}]))


def test_power_and_patterns_are_read_back(tmp_path):
    write_results(patch(), tmp_path)
    write_monitors(tmp_path)
    got = studio.flux(tmp_path, f_min=2e9, f_max=5e9, points=4)
    assert got["monitor"] == "through" and got["frequency_hz"] == [2e9, 3e9, 4e9, 5e9]
    np.testing.assert_allclose(got["flux_w"], [0, 1 / 6, 1 / 3, 1 / 2], atol=1e-12)
    assert len(studio.flux(tmp_path, "through", points=500)["flux_w"]) == 41
    with pytest.raises(ValueError, match="the flux monitors are"):
        studio.flux(tmp_path, "reflected")

    cut = studio.pattern(tmp_path, plane="xz", frequency_hz=2.52e9, step_deg=30)
    assert cut["frequency_hz"] == 2.5e9 and cut["monitor"] == "pattern" and cut["run"] == "feed"
    assert cut["angle_deg"][:4] == [-180.0, -150.0, -120.0, -90.0]
    # a short dipole: 1.76 dBi towards the horizon, a null along its axis, half of the
    # available power accepted here
    assert cut["directivity_dbi"][3] == pytest.approx(1.76, abs=0.02)
    assert cut["directivity_dbi"][6] < -50
    summary = cut["summary"]
    assert summary["directivity_dbi"] == pytest.approx(1.76, abs=0.01)
    assert summary["peak_theta_deg"] == pytest.approx(90.0)
    assert summary["beamwidth_deg"]["xz"] == pytest.approx(90.0, abs=0.5)
    assert summary["gain_dbi"] - summary["realized_gain_dbi"] == pytest.approx(3.01, abs=0.01)
    ring = studio.pattern(tmp_path, plane="xy")["directivity_dbi"]
    assert max(ring) - min(ring) < 0.01
    with pytest.raises(ValueError, match="plane"):
        studio.pattern(tmp_path, plane="zz")
    with pytest.raises(ValueError, match="no far-field monitor"):
        studio.pattern(tmp_path, monitor="other")

    res = studio.results(tmp_path)
    assert [x["monitor"] for x in res["flux"]] == ["through"]
    far = res["far_fields"][0]
    assert sorted(far["cuts"]) == ["xy", "xz", "yz"] and len(far["cuts"]["xz"]["dbi"]) == 2
    assert len(far["cuts"]["xz"]["angle_deg"]) == len(far["cuts"]["xz"]["dbi"][0]) == 121
    # all directions for the picture in three dimensions, 6 degrees apart with both ends: the
    # dipole again, 1.76 dBi all around the horizon and nothing along its axis
    ball = far["sphere"]
    assert ball["theta_deg"][:2] == [0.0, 6.0] and ball["theta_deg"][-1] == 180.0
    assert ball["phi_deg"][:2] == [0.0, 6.0] and ball["phi_deg"][-1] == 360.0
    assert np.shape(ball["dbi"]) == (2, 31, 61)
    assert ball["dbi"][0][15] == pytest.approx([1.76] * 61, abs=0.02) and max(ball["dbi"][0][0]) < -50
    over = studio.overview(tmp_path)["monitors"]
    assert over[0] == {"monitor": "through", "type": "flux", "run": "feed"}
    assert over[1]["summary"][0]["radiation_efficiency"] == pytest.approx(
        summary["radiation_efficiency"])
    handlers = assistant.result_tools(tmp_path)[1]
    assert handlers["get_pattern"]("yz", 2.4e9)["frequency_hz"] == 2.4e9
    assert handlers["get_flux"](points=3)["frequency_hz"] == [2e9, 5e9, 8e9]

    # a run without monitors says what to add
    bare = tmp_path / "bare"
    bare.mkdir()
    write_results(patch(), bare)
    with pytest.raises(ValueError, match="add a flux monitor"):
        studio.flux(bare)
    with pytest.raises(ValueError, match="add a far_field monitor"):
        studio.pattern(bare)


# ---------------------------------------------------------------------------------------------
# The requests of the page
# ---------------------------------------------------------------------------------------------

def test_a_field_map_comes_with_the_structure(tmp_path):
    """The field on a plane goes to the page with what it needs to draw the objects over it:
    the unit of length, the objects with their boxes, the axis across the plane and where the
    plane is."""
    d = patch()
    d["monitors"] = [{"name": "above", "type": "field", "center": [0, 0, 2.4],
                      "size": [30, 40, 0]}]
    write_results(d, tmp_path)
    np.savez(tmp_path / "monitors.npz", **{
        "000_f": np.array([7.4e9, 7.5e9]), "000_c0": np.linspace(-15, 15, 5),
        "000_c1": np.linspace(-20, 20, 4), "000_abs": np.ones((5, 4, 2), dtype=np.float32)})
    (tmp_path / "monitors.json").write_text(json.dumps([
        {"key": "000", "run": "feed", "monitor": "above", "type": "field", "axes": "xy"}]))
    res = studio.results(tmp_path)
    (field,) = res["fields"]
    assert (field["axes"], field["normal"], field["position"]) == ("xy", "z", 2.4)
    assert np.shape(field["abs"]) == (2, 5, 4) and field["freq"] == [7.4e9, 7.5e9]
    assert res["unit"] == "mm"
    shown = {o["name"]: o for o in res["objects"]}
    assert list(shown) == ["substrate", "patch", "line"]
    assert shown["patch"]["metal"] and not shown["substrate"]["metal"]
    assert shown["patch"]["lo"] == [-6.225, -4.0, 0.794] and shown["patch"]["hi"] == [6.225, 12.0, 0.794]


def _tank(f0: float, q_loaded: float, grows: float = 0.0):
    """A stand-in for the solver that returns monitor data assembled the way the real one
    assembles them. The port voltage is that of a lossy tank resonant at ``f0``, cut off long
    before run_time, as a run that stops at its shutoff level is; with ``grows`` it gains that
    many times ``e`` over the record on top, as the field of a run that diverges does."""
    from openem import em, scene
    from openem import ports as pc
    from openem.nb import backend

    def solver(sim, task_name="", verbose=False):
        sc = scene.from_simulation(sim)
        port = pc.parse_attrs(sim.attrs)[0][0]
        name = pc.monitor_name(port.name)
        spec = {m.name: m for m in sc.field_time_monitors}[name]
        mon = next(m for m in sim.monitors if m.name == name)
        src = next(x for x in sim.sources if x.name == pc.source_name(port.name))
        n = spec.num_slots // 3
        vs = np.real(np.asarray(src.source_time.amp_time((np.arange(n - 1) + 0.5) * sc.dt)))
        # a tank with a loss resistor equal to the port resistor: matched at resonance
        r = port.impedance
        z_char = 0.5 * r / q_loaded
        ind, cap = z_char / (2 * np.pi * f0), 1.0 / (z_char * 2 * np.pi * f0)
        volts, cur = np.zeros(n), 0.0
        for k in range(n - 1):
            cur += sc.dt / ind * volts[k]
            volts[k + 1] = (((cap / sc.dt - 1.0 / r) * volts[k] + vs[k] / r - cur)
                            / (cap / sc.dt + 1.0 / r))
        volts = volts * np.exp(grows * np.arange(n) / n)
        per_volt = 1.0 / pc.locate(sc.grid, port).voltage_weights().sum()
        raw = np.zeros((1, n) + tuple(spec.box))                       # V/m, as the solver gives
        raw[0] = (volts * per_volt)[:, None, None, None]
        data = backend._fieldtime_data(sim, sc, mon, {f"tim:{name}": raw})
        return em.SimulationData(simulation=sim, data=[data])

    return solver


def test_a_run_writes_everything_with_a_stand_in_for_the_solver(tmp_path, monkeypatch):
    """studio.run with the solver replaced by a stand-in (:func:`_tank`). Everything after the
    solver is the real thing: the S-parameters from the record, the files, and what the page and
    the language model are told."""
    from openem.nb import backend
    f0, q_loaded = 7.5e9, 20.0
    solver = _tank(f0, q_loaded)

    from openem.nb import solve_worker

    def stepping(sim, task_name="", verbose=False):
        solve_worker.on_progress(400, 1000)            # what the numpy solver does while it runs
        return solver(sim, task_name, verbose)

    monkeypatch.setattr(backend, "run", stepping)
    phases = []
    info = studio.run(patch(), tmp_path, progress=lambda *what: phases.append(what))
    assert phases == [("meshing",), ("solving, port feed driven",),
                      ("solving, port feed driven", 400, 1000), ("saving",)]
    assert solve_worker.on_progress is None

    def stop_at_a_step(phase, step=None, steps=None):
        if step:
            raise studio.RunStopped("stopped on request")

    (tmp_path / "stopped").mkdir()
    with pytest.raises(studio.RunStopped):
        studio.run(patch(), tmp_path / "stopped", progress=stop_at_a_step)
    assert solve_worker.on_progress is None
    assert info["cells"] > 1e5 and info["time_steps"] > 1e4 and info["seconds"] >= 0
    for name in ("description.json", "setup.json", "ports.npz", "result.s1p", "monitors.json"):
        assert (tmp_path / name).exists(), name
    assert any("run time" in n for n in studio.overview(tmp_path)["setup"]["notes"])
    res = studio.results(tmp_path)
    dip = res["resonances"]["feed"][0]
    assert dip["frequency"] == pytest.approx(f0, rel=1e-2) and dip["level_db"] < -15
    volt = res["voltage"]["feed"]
    assert volt["decayed"] is True and volt["truncation"] < 1e-3 and volt["tail"] < 1e-3
    feed = studio.overview(tmp_path)["driven"]["feed"]
    assert feed["run_ended_by"] == "field decay to the shutoff level" and "warning" not in feed
    assert feed["lowest_reflection"]["frequency_hz"] == pytest.approx(f0, rel=1e-2)
    # at the dip the tank is its loss resistor alone
    assert feed["lowest_reflection"]["input_impedance_ohm"][0] == pytest.approx(50.0, rel=0.1)


def test_a_run_whose_field_grows_is_an_error(tmp_path, monkeypatch):
    """A run ends with an error and without results when the solver finds that it diverged, and
    when a port voltage ends larger than it was while the source was on. With periodic sides
    the error says where that comes from."""
    from openem.nb import backend

    def diverging(sim, task_name="", verbose=False):
        assert os.environ.get("OPENEM_NB_DIVERGED_RAISE") == "1"
        raise backend.DivergenceError("the total energy exploded after the source stopped")

    monkeypatch.delenv("OPENEM_NB_DIVERGED_RAISE", raising=False)
    monkeypatch.setattr(backend, "run", diverging)
    with pytest.raises(RuntimeError, match="the run diverged") as caught:
        studio.run(patch(), tmp_path)
    assert "periodic" not in str(caught.value)
    assert "OPENEM_NB_DIVERGED_RAISE" not in os.environ and not (tmp_path / "ports.npz").exists()

    cell = {"unit": "mm", "frequency": {"min": 8, "max": 12, "unit": "GHz"},
            "objects": [{"name": "patch", "shape": "box", "center": [0, 0, 2],
                         "size": [10, 8, 0], "material": "pec"}],
            "ports": [{"name": "feed", "center": [-3, 0, 1], "size": [0, 0, 2],
                       "voltage_axis": "z", "impedance": 50}],
            "domain": {"center": [0, 0, 8], "size": [16, 16, 16]},
            "boundaries": {"x": "periodic", "y": "periodic", "z": ["pec", "pml"],
                           "phase": {"x": 60}}}
    with pytest.raises(RuntimeError, match="the run diverged.*a diffraction order starts"):
        studio.run(cell, tmp_path)

    # a gain of e to the 16 over the record, against the e to the 10 that the tank loses in
    # it: the voltage ends far above what the source put there
    monkeypatch.setattr(backend, "run", _tank(7.5e9, 20.0, grows=16.0))
    with pytest.raises(RuntimeError, match="the run diverged"):
        studio.run(patch(), tmp_path)
    assert not (tmp_path / "ports.npz").exists()
    # and a record that only rings down is judged by its own end
    t = np.linspace(0.0, 10.0, 1001)
    ringing = np.exp(-t) * np.cos(40 * t)
    assert not studio._grew(t, ringing, pulse=1.0)
    assert studio._grew(t, ringing + 1e-3 * np.exp(t), pulse=1.0)
    assert not studio._grew(t[:150], (ringing + 1e-3 * np.exp(t))[:150], pulse=1.0)


def test_two_solves_of_one_process_take_turns(tmp_path, monkeypatch):
    """A solve keeps the folder it works in in a module of the solver. Solves that ran side by
    side, as the reference runs of the evaluation did with their four threads, wrote into one
    another's folders."""
    import types

    from openem.nb import backend

    seen = []

    def solve(sim, task_name="", verbose=False):
        seen.append(("in", backend.WORK_DIR))
        time.sleep(0.05)
        seen.append(("out", backend.WORK_DIR))

    monkeypatch.setattr(backend, "run", solve)
    monkeypatch.setattr(studio, "_monitor_data", lambda *what: None)
    sim = types.SimpleNamespace(grid=types.SimpleNamespace(num_cells=(2, 3, 4)), num_time_steps=5)
    built = types.SimpleNamespace(sim=sim, ports=[], spec={"monitors": []})
    threads = [threading.Thread(target=studio.run_built, args=(built, tmp_path / name))
               for name in "abc"]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert [what for what, _ in seen] == ["in", "out"] * 3
    assert all(seen[k][1] == seen[k + 1][1] for k in (0, 2, 4))
    assert {folder for _, folder in seen} == {tmp_path / name / "work" for name in "abc"}


def _wait(app, project, run, state="done", seconds=30):
    end = time.time() + seconds
    while time.time() < end:
        code, out = app.handle("GET", f"/api/projects/{project}/runs/{run}")
        if out["status"].get("state") in ("done", "error"):
            assert out["status"]["state"] == state, out["status"]
            return out
        time.sleep(0.02)
    raise AssertionError("the run did not finish")


def test_requests_that_need_no_solver_and_no_mesh(tmp_path, capsys):
    app = Studio(tmp_path, model=fake_llm.reply, runner=write_results)
    assert app.handle("GET", "/api/elsewhere") == (404, {"error": "not found"})
    code, out = app.handle("GET", "/api/studio")
    assert code == 200 and out["data"] == str(tmp_path.resolve())
    code, out = app.handle("POST", "/api/projects", {"title": "antenna"})
    pid = out["project"]["id"]
    assert code == 200 and app.handle("GET", "/api/projects")[1]["projects"][0]["id"] == pid
    code, out = app.handle("GET", f"/api/projects/{pid}")
    assert out["description"] is None and out["preview"] is None and out["runs"] == []
    # a chat turn in which the model only talks
    code, out = app.handle("POST", f"/api/projects/{pid}/chat", {"message": "hello"})
    assert code == 200 and [m["role"] for m in out["chat"]] == ["user", "assistant"]
    assert app.handle("POST", f"/api/projects/{pid}/chat", {"message": " "})[0] == 400
    assert app.handle("POST", f"/api/projects/{pid}/chat", {"message": "x" * 9000})[0] == 400
    assert app.handle("GET", f"/api/projects/{pid}/chat")[0] == 400
    assert app.handle("POST", f"/api/projects/{pid}/runs")[0] == 400       # nothing to run yet
    assert app.handle("GET", "/api/projects/nope")[0] == 404
    assert app.handle("GET", "/api/projects/..%2F..")[0] == 404
    assert app.handle("POST", f"/api/projects/{pid}/description", {"description": [1]})[0] == 400
    assert app.handle("POST", f"/api/projects/{pid}/patch", {"frequency_ghz": "x"})[0] == 400
    # a model that cannot be reached is reported, and nothing is added to the conversation
    def down(messages, tools):
        raise assistant.ModelError("the language model cannot be reached")

    app.model = down
    code, out = app.handle("POST", f"/api/projects/{pid}/chat", {"message": "again"})
    assert code == 502 and "cannot be reached" in out["error"] and out["model"] is True
    # and the log of the server keeps the reason, without the words of the message
    logged = capsys.readouterr().err
    assert f"chat of {pid}: a message of 5 characters was not answered" in logged
    assert "the language model cannot be reached" in logged and "again" not in logged
    assert len(app.handle("GET", f"/api/projects/{pid}")[1]["chat"]) == 2
    assert app.handle("POST", f"/api/projects/{pid}/delete")[1] == {"ok": True}
    assert app.handle("GET", "/api/projects")[1]["projects"] == []


def _until(look, seconds=10.0):
    """What ``look()`` gives once it gives something."""
    end = time.time() + seconds
    while time.time() < end:
        out = look()
        if out:
            return out
        time.sleep(0.02)
    raise AssertionError("nothing happened in time")


def test_an_answer_that_takes_long_is_fetched_by_asking_again(tmp_path):
    go = threading.Event()

    def slow(messages, tools):
        """Reads the description at once, then takes its time over the answer."""
        if messages[-1]["role"] == "user":
            return _call("get_simulation", "{}")
        go.wait(10)
        asked = [m["content"] for m in messages if m["role"] == "user"][-1]
        if "fail" in asked:
            raise assistant.ModelError("the model is down")
        if "break" in asked:
            raise ZeroDivisionError("a mistake in the program")
        return {"role": "assistant", "content": "Nothing is set up yet."}

    app = Studio(tmp_path, model=slow, runner=write_results, chat_wait=0.05)
    pid = app.handle("POST", "/api/projects", {"title": "slow"})[1]["project"]["id"]
    chat, state = f"/api/projects/{pid}/chat", f"/api/projects/{pid}"
    assert app.handle("GET", state)[1]["pending"] is None

    def idle():
        out = app.handle("GET", state)[1]
        return out if out["pending"] is None else None

    # the request returns before the answer is there and says that it is still coming
    code, out = app.handle("POST", chat, {"message": "what is set up?"})
    assert code == 200 and out["chat"] == [] and out["chat_error"] is None
    assert out["pending"]["text"] == "what is set up?"
    # the tools that have run show while the model is still at work
    seen = _until(lambda: [o for o in [app.handle("GET", state)[1]] if o["pending"]["steps"]])[0]
    assert seen["pending"]["steps"] == [{"name": "get_simulation", "ok": True}]
    assert seen["pending"]["seconds"] >= 0 and seen["chat"] == []
    # one message at a time
    code, out = app.handle("POST", chat, {"message": "hello?"})
    assert code == 400 and "still being answered" in out["error"]
    go.set()
    done = _until(idle)
    assert [m["role"] for m in done["chat"]] == ["user", "tool", "assistant"]
    assert done["chat"][0]["text"] == "what is set up?" and done["chat_error"] is None

    # an answer that fails after the request has returned is reported until the next message
    # (whether the language model is the reason is said too: the page words it differently)
    broken = "ZeroDivisionError: a mistake in the program"
    for text, why, model in (("please fail", "the model is down", True),
                             ("please break", broken, False)):
        go.clear()
        code, out = app.handle("POST", chat, {"message": text})
        assert code == 200 and out["pending"]["text"] == text
        go.set()
        done = _until(idle)
        assert done["chat_error"] == {"text": text, "error": why, "model": model}
        assert len(done["chat"]) == 3
    app.model = fake_llm.reply
    code, out = app.handle("POST", chat, {"message": "hello"})
    assert code == 200 and out["pending"] is None and out["chat_error"] is None
    assert [m["role"] for m in out["chat"]] == ["user", "tool", "assistant", "user", "assistant"]

    # a project that is deleted takes its unanswered message with it
    go.clear()
    app.model = slow
    assert app.handle("POST", chat, {"message": "and now?"})[1]["pending"]["text"] == "and now?"
    assert app.handle("POST", f"/api/projects/{pid}/delete")[1] == {"ok": True}
    go.set()
    assert app.handle("GET", state)[0] == 404


def test_from_a_sentence_to_results(tmp_path):
    app = Studio(tmp_path, model=fake_llm.reply, runner=write_results)
    pid = app.handle("POST", "/api/projects", {})[1]["project"]["id"]

    # the setup chat designs the antenna through its tool; the page gets the mesh
    code, out = app.handle("POST", f"/api/projects/{pid}/chat",
                           {"message": "A patch antenna at 2.45 GHz on FR-4, please."})
    assert code == 200, out
    assert [m["role"] for m in out["chat"]] == ["user", "tool", "assistant"]
    assert out["chat"][1] == {"role": "tool", "name": "design_patch_antenna", "ok": True, "text": ""}
    assert "cells" in out["chat"][2]["text"] and "mm wide" in out["chat"][2]["text"]
    pv = out["preview"]
    assert out["error"] is None and out["project"]["title"] == "Patch antenna at 2.45 GHz"
    assert [o["name"] for o in pv["objects"]] == ["substrate", "ground", "patch"]
    assert [o["metal"] for o in pv["objects"]] == [False, True, True]
    assert pv["objects"][0]["material"] == "board" and pv["unit"] == "mm"
    for a in "xyz":
        lines = pv["lines"][a]
        assert lines == sorted(lines) and len(lines) == pv["report"]["cells"]["xyz".index(a)] + 1
        assert pv["absorber"][a][0] > 0 and pv["absorber"][a][1] > 0
    lo, hi = pv["objects"][0]["lo"], pv["objects"][0]["hi"]
    assert pv["lines"]["x"][0] < lo[0] and pv["lines"]["x"][-1] > hi[0]
    assert pv["report"]["time_steps"] > 100 and pv["report"]["runs"] == 1
    assert pv["warnings"] == [] and any("run time" in n for n in pv["notes"])

    # a description written by hand replaces it; a broken one is refused and changes nothing
    code, out = app.handle("POST", f"/api/projects/{pid}/description", {"description": patch()})
    assert code == 200 and out["project"]["title"].startswith("Line-fed patch antenna")
    assert len(out["preview"]["objects"]) == 3
    broken = patch()
    broken["objects"][0]["material"] = "fr4"
    code, out = app.handle("POST", f"/api/projects/{pid}/description", {"description": broken})
    assert code == 400 and "unknown material 'fr4'" in out["error"]
    assert app.handle("GET", f"/api/projects/{pid}")[1]["description"] == patch()
    # the same through the chat: the model is told what is wrong
    code, out = app.handle("POST", f"/api/projects/{pid}/chat", {"message": json.dumps(broken)})
    assert out["chat"][-2]["ok"] is False and "unknown material" in out["chat"][-2]["text"]
    assert "That did not work" in out["chat"][-1]["text"]
    # the design form of the page, and the ready-made example
    code, out = app.handle("POST", f"/api/projects/{pid}/patch",
                           {"frequency_ghz": 5.8, "permittivity": 2.2, "thickness_mm": 0.787})
    assert code == 200 and 15 < out["design"]["length"] < 18
    assert app.handle("POST", f"/api/projects/{pid}/example", {"name": "unknown"})[0] == 400
    code, out = app.handle("POST", f"/api/projects/{pid}/example", {"name": "line_fed_patch"})
    assert code == 200 and out["description"] == patch() and out["preview"]["warnings"] == []
    # the same model for finite elements and back: what only the cells of FDTD have waits beside it
    cells = sorted(f"mesh.{key}" for key in set(patch()["mesh"]) & set(sp.OF_CELLS["mesh"]))
    code, out = app.handle("POST", f"/api/projects/{pid}/solver", {"solver": "fem"})
    assert code == 200 and out["preview"]["report"]["solver"] == "fem"
    assert sorted(out["left_out"]) == cells and not set(out["description"]["mesh"]) & set(sp.OF_CELLS["mesh"])
    # its page cuts the model at the patch, a sheet that no line of an even grid would meet
    sheet = next(o for o in out["preview"]["objects"] if o["lo"][2] == o["hi"][2])
    assert sheet["lo"][2] in out["preview"]["lines"]["z"]
    code, out = app.handle("POST", f"/api/projects/{pid}/solver", {"solver": "fdtd"})
    assert out["description"] == patch() and out["left_out"] == []
    assert app.handle("POST", f"/api/projects/{pid}/solver", {"solver": "mom"})[0] == 400

    # run, wait, read the results, ask about them
    code, out = app.handle("POST", f"/api/projects/{pid}/runs")
    run = out["run"]
    assert code == 200 and run == "run-001"
    done = _wait(app, pid, run)
    assert done["status"]["cells"] == 1234 and "phase" not in done["status"]
    assert done["results"]["driven"] == ["feed"]
    assert app.handle("GET", f"/api/projects/{pid}")[1]["runs"][0]["state"] == "done"
    code, out = app.handle("POST", f"/api/projects/{pid}/runs/{run}/chat",
                           {"message": "Where does it resonate?"})
    assert code == 200 and [m["role"] for m in out["chat"]] == ["user", "tool", "assistant"]
    assert "7.50" in out["chat"][-1]["text"] and "GHz" in out["chat"][-1]["text"]
    assert out["pending"] is None and out["chat_error"] is None
    # the same chat with a model that takes long: the run is read again until the answer is there
    go = threading.Event()

    def slow(messages, tools):
        go.wait(10)
        return fake_llm.reply(messages, tools)

    app.model, app.chat_wait = slow, 0.05
    code, out = app.handle("POST", f"/api/projects/{pid}/runs/{run}/chat", {"message": "And?"})
    assert code == 200 and out["pending"]["text"] == "And?" and len(out["chat"]) == 3
    assert app.handle("GET", f"/api/projects/{pid}/runs/{run}")[1]["pending"]["text"] == "And?"
    assert app.handle("GET", f"/api/projects/{pid}")[1]["pending"] is None      # the other chat
    go.set()
    again = _until(lambda: [o for o in [app.handle("GET", f"/api/projects/{pid}/runs/{run}")[1]]
                            if o["pending"] is None])[0]
    assert [m["role"] for m in again["chat"]][3:] == ["user", "tool", "assistant"]
    assert again["chat_error"] is None
    app.model, app.chat_wait = fake_llm.reply, 20.0
    assert app.file(pid, run, "result.s1p").read_text().startswith("! OpenEM")
    for name in ("status.json", "description.json", "../../project.json", "nothing.npz"):
        with pytest.raises(StoreError):
            app.file(pid, run, name)

    # a run that fails says why, and the worker goes on
    def broken_runner(description, folder, progress):
        raise ModuleNotFoundError("No module named 'cupy'", name="cupy")

    app.runner = broken_runner
    run2 = app.handle("POST", f"/api/projects/{pid}/runs")[1]["run"]
    failed = _wait(app, pid, run2, state="error")
    assert "cupy is not installed" in failed["status"]["error"] and "results" not in failed
    assert app.handle("POST", f"/api/projects/{pid}/runs/{run2}/chat",
                      {"message": "and now?"})[0] == 400
    app.runner = write_results
    run3 = app.handle("POST", f"/api/projects/{pid}/runs")[1]["run"]
    _wait(app, pid, run3)
    # the chat of a later run is also given the finished run before it, to compare with
    told = []

    def listening(messages, tools):
        told.append(messages[0]["content"])
        return fake_llm.reply(messages, tools)

    app.model = listening
    for name in (run3, run):
        assert app.handle("POST", f"/api/projects/{pid}/runs/{name}/chat",
                          {"message": "Where does it resonate?"})[0] == 200
    assert "The finished run before this one, run-001," in told[0]
    assert "The finished run before this one" not in told[-1]

    # a chart asked for in the results chat reaches the page with its curves, here of two runs
    asked = [{"title": "Before and after", "curves": [
        {"quantity": "s_db", "port": "feed"}, {"quantity": "s_db", "port": "feed", "run": run}]}]

    def drawing(messages, tools):
        assert "show_plot" in [t["function"]["name"] for t in tools]
        if messages[-1]["role"] == "tool":
            return {"role": "assistant", "content": "Here it is."}
        return _call("show_plot", json.dumps(asked[-1]))

    app.model = drawing
    chat3 = f"/api/projects/{pid}/runs/{run3}/chat"
    line = app.handle("POST", chat3, {"message": "Plot S11 of both runs."})[1]["chat"][-2]
    assert line["name"] == "show_plot" and line["ok"] is True
    assert line["plot"]["title"] == "Before and after"
    assert [c["run"] for c in line["plot"]["curves"]] == [run3, run]
    assert all(len(c["frequency_hz"]) == len(c["values"]) > 100 for c in line["plot"]["curves"])
    # the conversation is stored without the numbers; reading the run fills them in again
    assert "values" not in app.store.lines(pid, "chat.jsonl", run=run3)[-2]["content"]
    shown = app.handle("GET", f"/api/projects/{pid}/runs/{run3}")[1]["chat"][-2]
    assert shown["plot"]["curves"][1]["values"] == line["plot"]["curves"][1]["values"]
    # a chart that cannot be drawn goes back to the model in words, and the page shows no chart
    for wrong, why in (({"curves": [{"quantity": "s_db", "port": "nope"}]}, "was not driven"),
                       ({"curves": [{"quantity": "s_db", "port": "feed", "run": run2}]},
                        "no finished run"),
                       ({"curves": [{"quantity": "vswr", "port": "feed"}] * 5}, "one to 4")):
        asked.append(wrong)
        line = app.handle("POST", chat3, {"message": "Another one."})[1]["chat"][-2]
        assert line["ok"] is False and why in line["text"] and "plot" not in line
    app.model = fake_llm.reply

    # a server that starts again finds the runs; an unfinished one is marked as lost
    app.store.write(pid, "status.json", {"state": "running", "phase": "solving"}, run=run2)
    again = Studio(tmp_path, model=fake_llm.reply, runner=write_results)
    states = {r["run"]: r for r in again.handle("GET", f"/api/projects/{pid}")[1]["runs"]}
    assert states[run]["state"] == "done" and states[run2]["state"] == "error"
    assert "stopped before this run finished" in states[run2]["error"]


def test_the_setup_chat_reads_the_results_of_a_run(tmp_path):
    """For tuning and mesh checks the assistant of the set-up chat reads what the last run gave,
    with the description that run had."""
    seen = []

    def model(messages, tools):
        assert "get_run_results" in [t["function"]["name"] for t in tools]
        if messages[-1]["role"] == "tool":
            seen.append(json.loads(messages[-1]["content"]))
            return {"role": "assistant", "content": "I have read the run."}
        return _call("get_run_results", "{}")

    app = Studio(tmp_path, model=model, runner=write_results)
    pid = app.handle("POST", "/api/projects", {})[1]["project"]["id"]
    assert app.handle("POST", f"/api/projects/{pid}/description", {"description": patch()})[0] == 200
    code, out = app.handle("POST", f"/api/projects/{pid}/chat", {"message": "How did it go?"})
    assert code == 200 and out["chat"][1]["name"] == "get_run_results" and out["chat"][1]["ok"]
    assert seen[-1] == {"finished_runs": [], "note": "no run of this project has finished yet"}

    first = app.handle("POST", f"/api/projects/{pid}/runs")[1]["run"]
    _wait(app, pid, first)
    changed = patch()
    changed["frequency"]["points"] = 101
    assert app.handle("POST", f"/api/projects/{pid}/description", {"description": changed})[0] == 200
    second = app.handle("POST", f"/api/projects/{pid}/runs")[1]["run"]
    _wait(app, pid, second)
    app.handle("POST", f"/api/projects/{pid}/chat", {"message": "And now?"})
    got = seen[-1]
    assert got["finished_runs"] == [second, first] and got["run"] == second
    assert got["description"]["frequency"]["points"] == 101 and got["cells"] == 1234
    low = got["results"]["driven"]["feed"]["lowest_reflection"]
    assert low["frequency_hz"] == pytest.approx(7.5e9, rel=1e-2)     # the nearest of 101 points
    # an earlier run by name, and a name that does not exist
    assert app._run_summary(pid, first)["description"]["frequency"]["points"] == 381
    with pytest.raises(ValueError, match="no finished run"):
        app._run_summary(pid, "run-009")

    # one point of a curve of a run, located from the setup chat
    def locating(messages, tools):
        assert "find_in_curve" in [t["function"]["name"] for t in tools]
        if messages[-1]["role"] == "tool":
            seen.append(json.loads(messages[-1]["content"]))
            return {"role": "assistant", "content": "Found."}
        return _call("find_in_curve", json.dumps({"quantity": "s_db", "port": "feed",
                                                  "kind": "minimum", "run": first}))

    app.model = locating
    code, out = app.handle("POST", f"/api/projects/{pid}/chat", {"message": "Where is the dip?"})
    assert out["chat"][-2]["name"] == "find_in_curve" and out["chat"][-2]["ok"] is True
    assert seen[-1]["frequency_hz"] == pytest.approx(7.5e9, rel=2e-4)
    assert seen[-1]["at_an_end_of_the_range"] is False
    # without a function for results the chat has neither tool
    names = [t["function"]["name"] for t in assistant.setup_tools(None, None)[0]]
    assert "get_run_results" not in names and "find_in_curve" not in names


def test_over_http(tmp_path):
    from openem.ui import server

    site = tmp_path / "site"
    (site / "data").mkdir(parents=True)
    (site / "data" / "templates.json").write_text("{}")
    (site / "chat.html").write_text("<!doctype html><title>chat</title>")
    httpd = server.make_server(0, site, tmp_path / "projects", model=fake_llm.reply,
                               runner=write_results)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    def get(path, **headers):
        req = urllib.request.Request(base + path, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read(), dict(r.headers)

    def post(path, obj, **headers):
        headers = {"Content-Type": "application/json", **headers}
        req = urllib.request.Request(base + path, data=json.dumps(obj).encode(), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    try:
        text = server.banner(httpd)
        assert f"http://127.0.0.1:{port}/chat.html" in text and str(tmp_path / "projects") in text
        assert json.loads(get("/api/health")[1])["studio"] is True
        code, body, headers = get("/chat.html")
        assert b"<title>chat</title>" in body
        assert headers["Cache-Control"] == "no-cache"       # an updated page shows at once
        code, out = post("/api/projects", {"title": "over http"})
        pid = out["project"]["id"]
        code, out = post(f"/api/projects/{pid}/chat", {"message": "a patch antenna at 2.45 GHz"})
        assert code == 200 and out["preview"]["report"]["total_cells"] > 1000
        # a page of another site cannot post here, and neither can a form
        assert post(f"/api/projects/{pid}/chat", {"message": "x"}, Origin="http://evil.example")[0] == 403
        assert post(f"/api/projects/{pid}/chat", {"message": "x"},
                    **{"Content-Type": "text/plain"})[0] == 403
        with pytest.raises(urllib.error.HTTPError) as err:
            get("/api/projects", Host="evil.example")
        assert err.value.code == 403
        code, out = post(f"/api/projects/{pid}/runs", {})
        run = out["run"]
        for _ in range(500):
            state = json.loads(get(f"/api/projects/{pid}/runs/{run}")[1])
            if state["status"]["state"] != "queued" and state["status"]["state"] != "running":
                break
            time.sleep(0.02)
        assert state["status"]["state"] == "done" and state["results"]["driven"] == ["feed"]
        code, body, headers = get(f"/api/projects/{pid}/runs/{run}/files/result.s1p")
        assert body.startswith(b"! OpenEM") and "attachment" in headers["Content-Disposition"]
        with pytest.raises(urllib.error.HTTPError) as err:
            get(f"/api/projects/{pid}/runs/{run}/files/status.json")
        assert err.value.code == 404
        code, out = post(f"/api/projects/{pid}/runs/{run}/chat", {"message": "resonance?"})
        assert code == 200 and "GHz" in out["chat"][-1]["text"]
    finally:
        httpd.shutdown()
        httpd.server_close()


# ---------------------------------------------------------------------------------------------
# The page itself: every text it asks for exists in both languages
# ---------------------------------------------------------------------------------------------

def test_the_page_has_its_texts_in_both_languages():
    import pathlib
    import re

    site = pathlib.Path(__file__).resolve().parents[1] / "site"
    html = (site / "chat.html").read_text()
    script = (site / "assets" / "chat.js").read_text()
    used = set(re.findall(r'data-i18n(?:-html)?="([^"]+)"', html))
    for pairs in re.findall(r'data-i18n-attr="([^"]+)"', html):
        used |= {pair.split(":")[1] for pair in pairs.split(";")}
    used |= {k for k in re.findall(r'"(c\.[A-Za-z0-9_.]+)"', script) if not k.endswith(".")}
    used |= {"nav.chat", "page.title.chat"} | {f"c.state.{s}" for s in ("queued", "running", "done", "error")}
    assert len(used) > 80
    for lang in ("en", "zh-CN"):
        texts = json.loads((site / "i18n" / f"{lang}.json").read_text())
        assert sorted(used - set(texts)) == [], lang
    # every element the script looks up by id is in the page
    ids = set(re.findall(r'\$\("([a-z0-9-]+)"\)', script))
    assert len(ids) > 40 and sorted(i for i in ids if f'id="{i}"' not in html) == []
