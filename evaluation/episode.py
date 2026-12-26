# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""One episode: a scripted user works through a task with the assistant of the chat interface.

The user follows a fixed script, so that a run can be repeated and two models meet the same
user:

1. Setup. "detailed": the goal and all facts in the first message. "rough": the goal alone;
   the facts follow in the second message, whether the assistant asked for them or set
   something up on assumptions of its own (a user who reads the summary would correct it).
   While there is no valid description the user answers "set it up with what you have", at
   most twice. "blind" is the rough style without the facts ever being given.
2. Run. The user presses Run on whatever description stands.
3. Checks. Programs measure the run and compare it with the reference (see ``tasks.py``).
4. Questions. The user asks the results chat; each answer ends in a number, which is compared
   with the same measure taken from the files of that run.
5. Tuning (some tasks). The user names a target; the assistant changes the design from the
   results of the last run; the user runs again; at most ``TUNE_RUNS`` further runs.
6. Mesh check (some tasks). The user asks whether the mesh is fine enough; the assistant
   refines it; the user runs again and asks by how much the result moved.
7. Charts (tasks with ports). The user asks the results chat of the last run for a chart of
   named curves and, when the episode has more than one run, for one that compares two runs;
   the curves the assistant has the page draw are compared with the curves asked for.
"""

from __future__ import annotations

import json
import re
import time
import traceback

from evaluation import measure as ms

FACTS = "Here is what I know about it. "
GO_ON = ("Please set it up now with what you have, and choose sensible values for anything "
         "that I did not give.")
ANSWER = ("\n\nFinish your reply with one line of the form `ANSWER: <number>`: the value "
          "{unit}as a plain number, without a unit.")
TUNE_RUNS = 4
RUN_TIMEOUT = 3600.0
_NUMBER = re.compile(r"ANSWER:\s*\**\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")


class Recorder:
    """The model with a log: one entry per call with the phase, the time and the tokens."""

    def __init__(self, model) -> None:
        self.model = model
        self.phase = ""
        self.calls: list = []

    def __call__(self, messages, tools):
        t0 = time.time()
        entry = {"phase": self.phase, "characters_in": sum(len(json.dumps(m)) for m in messages)}
        try:
            reply = self.model(messages, tools)
        except Exception as exc:
            entry.update(seconds=round(time.time() - t0, 2), error=f"{type(exc).__name__}: {exc}")
            self.calls.append(entry)
            raise
        entry.update(seconds=round(time.time() - t0, 2), usage=reply.get("usage"),
                     tools=[(c.get("function") or {}).get("name") for c in
                            reply.get("tool_calls") or []],
                     characters_out=len(json.dumps(reply.get("content") or "")) + sum(
                         len(json.dumps(c)) for c in reply.get("tool_calls") or []))
        self.calls.append(entry)
        return reply

    def summary(self, phase: str | None = None) -> dict:
        calls = [c for c in self.calls if phase is None or c["phase"].startswith(phase)]
        out = {"model_calls": len(calls), "seconds": round(sum(c["seconds"] for c in calls), 1)}
        for key in ("input_tokens", "output_tokens", "cached_input_tokens",
                    "cache_read_input_tokens", "cache_creation_input_tokens", "prompt_tokens",
                    "completion_tokens", "cost_usd"):
            values = [c["usage"][key] for c in calls
                      if isinstance(c.get("usage"), dict) and isinstance(c["usage"].get(key), (int, float))]
            if values:
                out[key] = round(sum(values), 6)
        return out


class Session:
    """A project of a :class:`openem.ui.api.Studio`, driven the way the page drives it."""

    def __init__(self, studio, title: str) -> None:
        self.studio = studio
        self.project = self._ask("POST", "/api/projects", {"title": title})["project"]
        if isinstance(self.project, dict):
            self.project = self.project["id"]

    def _ask(self, method, path, body=None):
        code, out = self.studio.handle(method, path, body)
        if code != 200:
            raise RuntimeError(f"{method} {path}: {code} {out.get('error')}")
        return out

    def say(self, text: str) -> dict:
        """One message to the setup chat; returns the state of the project after the answer."""
        out = self._ask("POST", f"/api/projects/{self.project}/chat", {"message": text})
        if out.get("chat_error"):
            raise RuntimeError(out["chat_error"]["error"])
        return out

    def state(self) -> dict:
        return self._ask("GET", f"/api/projects/{self.project}")

    def run(self, timeout: float = RUN_TIMEOUT) -> tuple[str, dict]:
        """Press Run and wait; returns the run and its final status."""
        run = self._ask("POST", f"/api/projects/{self.project}/runs")["run"]
        t0 = time.time()
        while True:
            status = self._ask("GET", f"/api/projects/{self.project}/runs/{run}")["status"]
            if status.get("state") in ("done", "error"):
                return run, status
            if time.time() - t0 > timeout:
                raise RuntimeError(f"the run did not finish within {timeout:g} s")
            time.sleep(1.0)

    def ask(self, run: str, text: str) -> str:
        """One message to the results chat of a run; returns the answer in words."""
        out = self._ask("POST", f"/api/projects/{self.project}/runs/{run}/chat",
                        {"message": text})
        if out.get("chat_error"):
            raise RuntimeError(out["chat_error"]["error"])
        said = [m["text"] for m in out["chat"] if m["role"] == "assistant"]
        return said[-1] if said else ""

    def tool_calls(self, run: str) -> list:
        """The tool calls of the last answer of the results chat of a run, in order:
        ``(name, arguments, whether it went through)``."""
        lines = self.studio.store.lines(self.project, "chat.jsonl", run=run)
        last = max(i for i, m in enumerate(lines) if m.get("role") == "user")
        calls, out = {}, []
        for m in lines[last:]:
            for c in m.get("tool_calls") or []:
                fn = c.get("function") or {}
                try:
                    calls[c.get("id")] = (fn.get("name"), json.loads(fn.get("arguments") or "{}"))
                except ValueError:
                    calls[c.get("id")] = (fn.get("name"), None)
            if m.get("role") == "tool":
                name, args = calls.get(m.get("tool_call_id"), (m.get("name"), None))
                try:
                    ok = json.loads(m.get("content") or "{}").get("ok") is not False
                except (ValueError, AttributeError):
                    ok = True
                out.append((name, args, ok))
        return out

    def folder(self, run: str):
        return self.studio.store.folder(self.project, run)

    def conversation(self) -> list:
        return self.studio.store.lines(self.project, "chat.jsonl")


def number(text: str) -> float | None:
    """The number of the last ``ANSWER:`` line of a reply."""
    found = _NUMBER.findall(text or "")
    return float(found[-1]) if found else None


def _tool_use(conversation: list) -> dict:
    """How the assistant used set_simulation in a setup conversation."""
    names, results = {}, []
    for m in conversation:
        for c in m.get("tool_calls") or []:
            names[c.get("id")] = (c.get("function") or {}).get("name")
        if m.get("role") == "tool":
            name = m.get("name") or names.get(m.get("tool_call_id"))
            try:
                ok = json.loads(m.get("content") or "{}").get("ok") is not False
            except (ValueError, AttributeError):
                ok = True
            results.append((name, ok))
    sets = [ok for name, ok in results if name in ("set_simulation", "design_patch_antenna")]
    return {"set_calls": len(sets), "set_failures": sets.count(False),
            "first_attempt_valid": bool(sets and sets[0]),
            "tools_used": sorted({name for name, _ in results if name})}


def _checks(run: ms.Run, task: dict, reference: dict) -> list:
    out = []
    for c in task["checks"]:
        value = ms.measure(run, c["measure"])
        ref = c.get("value", reference.get(c["name"]))
        out.append({"name": c["name"], "value": value, "reference": ref,
                    "ok": ms.close(value, ref, c["tolerance"])})
    return out


def _chart(session: Session, run: str, wanted: list, text: str, recorder: Recorder,
           phase: str) -> dict:
    """Ask the results chat of ``run`` for a chart and compare what it draws with ``wanted``:
    curves as ``[quantity, driven port, port the wave leaves through, run]``."""
    recorder.phase = phase
    reply = session.ask(run, text)
    drawn = None
    for name, args, ok in session.tool_calls(run):
        if name == "show_plot" and ok and isinstance(args, dict):       # the last chart counts
            drawn = sorted([c.get("quantity"), c.get("port"), c.get("other_port") or c.get("port"),
                            c.get("run") or run]
                           for c in args.get("curves") or [] if isinstance(c, dict))
    return {"text": text, "wanted": sorted(wanted), "drawn": drawn, "ok": drawn == sorted(wanted),
            "said": reply[-300:], **recorder.summary(phase)}


def episode(task: dict, style: str, studio, recorder: Recorder, reference: dict,
            phases=("setup", "run", "questions", "tune", "converge", "chart")) -> dict:
    """Run one episode and return its record. ``reference`` holds the values of the reference
    run of the task, by check name."""
    record = {"task": task["id"], "family": task["family"], "style": style, "started": time.time()}
    session = Session(studio, f"{task['id']} ({style})")
    try:
        # 1. setup
        recorder.phase = "setup"
        facts_given = style == "detailed"
        text = f"{task['goal']} {task['facts']}" if facts_given else task["goal"]
        turns, asked_first, state = 0, None, None
        while turns < 5:
            state = session.say(text)
            turns += 1
            valid = state["description"] is not None and state["error"] is None
            if turns == 1:
                asked_first = not valid
            if not facts_given and style == "rough":
                facts_given = True
                text = FACTS + task["facts"]
                continue
            if valid:
                break
            text = GO_ON
        valid = state["description"] is not None and state["error"] is None
        record["setup"] = {"valid": valid, "user_turns": turns, "asked_first": asked_first,
                           **_tool_use(session.conversation()), **recorder.summary("setup")}
        record["description"] = state["description"]
        if valid:
            record["setup"]["cells"] = state["preview"]["report"]["total_cells_with_absorber"]
            record["setup"]["warnings"] = state["preview"]["warnings"]
        if not valid or "run" not in phases:
            return record

        # 2. run, 3. checks
        recorder.phase = "run"
        run, status = session.run()
        record["run"] = {k: status.get(k) for k in ("state", "cells", "time_steps", "seconds",
                                                    "error")}
        if status.get("state") != "done":
            return record
        first = ms.Run(session.folder(run))
        finished = [run]
        record["checks"] = _checks(first, task, reference)
        record["success"] = all(c["ok"] for c in record["checks"])

        # 4. questions about this run
        if "questions" in phases:
            record["questions"] = []
            for n, q in enumerate(task.get("questions", [])):
                recorder.phase = f"question {n}"
                unit = f"in {q['unit']} " if q["unit"] else ""
                reply = session.ask(run, q["text"] + ANSWER.format(unit=unit))
                truth, value = ms.measure(first, q["measure"]), number(reply)
                record["questions"].append({
                    "text": q["text"], "answer": value, "truth": truth,
                    "ok": truth is not None and ms.close(value, truth, q["tolerance"]),
                    "said": reply[-400:], **recorder.summary(f"question {n}")})

        # 5. tuning towards a target
        if "tune" in phases and task.get("tune") and record["success"]:
            tune = task["tune"]
            values = [ms.measure(first, tune["measure"])]
            steps = {"values": values, "target": tune["target"], "changed": []}
            record["tune"] = steps
            before = json.dumps(session.state()["description"], sort_keys=True)
            for n in range(TUNE_RUNS):
                if ms.close(values[-1], tune["target"], tune["tolerance"]):
                    break
                recorder.phase = f"tune {n}"
                text = (tune["text"] + " The run has finished: read its results first."
                        if n == 0 else
                        "The new run has finished and it is not at the target yet. Read its "
                        "results and adjust again.")
                state = session.say(text)
                now = json.dumps(state["description"], sort_keys=True)
                steps["changed"].append(now != before)
                if now == before or state["error"] is not None:
                    break
                before = now
                run_n, status = session.run()
                if status.get("state") != "done":
                    steps["error"] = status.get("error")
                    break
                finished.append(run_n)
                values.append(ms.measure(ms.Run(session.folder(run_n)), tune["measure"]))
            steps["reached"] = ms.close(values[-1], tune["target"], tune["tolerance"])
            steps["runs"] = len(values) - 1
            steps.update(recorder.summary("tune"))

        # 6. the mesh check
        if "converge" in phases and task.get("converge") and record["success"]:
            conv = task["converge"]
            recorder.phase = "converge refine"
            cells = record["setup"]["cells"]
            state = session.say("Is the mesh fine enough for these results? Refine it so that "
                                "I can run again and compare.")
            finer = state["preview"]["report"]["total_cells_with_absorber"] if state["preview"] else None
            check = {"cells": [cells, finer], "refined": bool(finer and finer >= 1.3 * cells)}
            record["converge"] = check
            if check["refined"]:
                run2, status = session.run()
                if status.get("state") == "done":
                    finished.append(run2)
                    v1 = ms.measure(first, conv["measure"])
                    v2 = ms.measure(ms.Run(session.folder(run2)), conv["measure"])
                    truth = None if v1 is None or v2 is None else 100.0 * (v2 - v1) / v1
                    recorder.phase = "converge compare"
                    what = conv.get("what", "the frequency of the lowest reflection")
                    state = session.say(
                        "The run on the finer mesh has finished. Compare the two runs: by how "
                        f"many percent did {what} change from the first run to the finer one?"
                        + ANSWER.format(unit="in percent, with its sign, "))
                    said = [m["text"] for m in state["chat"] if m["role"] == "assistant"]
                    value = number(said[-1] if said else "")
                    check.update(values=[v1, v2], truth=truth, answer=value,
                                 ok=truth is not None and value is not None
                                 and abs(value - truth) <= 0.1)
            check.update(recorder.summary("converge"))

        # 7. charts in the results chat of the last run
        here = finished[-1]
        last = ms.Run(session.folder(here))
        port = last.port()
        if "chart" in phases and port is not None:
            others = [n for n in last.ports.names if n != port]
            if others:
                text = (f"Plot in one chart, in dB over the whole band, the reflection at port "
                        f"{port} and the transmission from port {port} to port {others[0]}.")
                wanted = [["s_db", port, port, here], ["s_db", port, others[0], here]]
            else:
                text = f"Plot the reflection at port {port} in dB over the whole band."
                wanted = [["s_db", port, port, here]]
            record["charts"] = [_chart(session, here, wanted, text, recorder, "chart 0")]
            if len(finished) > 1 and port in first.ports.v:
                text = (f"Now one chart that compares the reflection at port {port} in dB of "
                        f"this run with that of {finished[0]}.")
                wanted = [["s_db", port, port, here], ["s_db", port, port, finished[0]]]
                record["charts"].append(_chart(session, here, wanted, text, recorder, "chart 1"))
    except Exception as exc:  # an episode that breaks is a result too
        what = f"{type(exc).__name__}: {exc}"
        # the model or the machine that solves could not be reached: no fault of the assistant
        outside = any(mark in what for mark in ("language model", "the command", "Codex tool",
                                                "TimeoutError", "did not finish within"))
        record["error"] = {"phase": recorder.phase, "what": what, "outside": outside,
                           "trace": traceback.format_exc(limit=4)}
    finally:
        record["seconds"] = round(time.time() - record.pop("started"), 1)
        record["totals"] = recorder.summary()
        record["calls"] = recorder.calls
    return record
