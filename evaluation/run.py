# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Run episodes of the evaluation.

    python -m evaluation.run --out results --label my-model
    python -m evaluation.run --out results --label my-model --tasks dipole,lowpass \\
        --styles detailed,rough --repeats 3 --workers 4
    python -m evaluation.run --out results --reference          # the reference runs only
    python -m evaluation.run --out results --regrade            # grade the stored episodes again

The language model is the one the chat interface is configured for (OPENEM_LLM_MODEL and the
other variables of ``openem.ui.assistant``); ``--label`` is the name the records carry. Every
finished episode is appended to ``<out>/episodes.jsonl`` at once, and an episode that is
already there is not run again, so an interrupted evaluation continues where it stopped.

``--runner module:function`` replaces the function that solves a description (by default
``openem.ui.studio.run`` on this machine), for example by one that hands the work to another
machine. ``--ablate`` takes away one of the aids of the assistant (see ``ABLATIONS``).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib
import json
import pathlib
import re
import shutil
import threading
import time

from evaluation import measure as ms
from evaluation import tasks as tk
from evaluation.episode import Recorder, episode

#: What ``--ablate`` can take away.
ABLATIONS = {
    "no_feedback": "set_simulation answers only that it was received: no error message, no "
                   "mesh report, no warning",
    "no_mesh_advice": "the warnings about the mesh are left out of the answer of set_simulation",
    "no_design_tool": "the patch-antenna design tool is not offered",
    "no_results_tool": "the setup chat cannot read finished runs",
}
STYLES = ("detailed", "rough", "blind")
_DESIGN_BULLET = re.compile(r"- For a rectangular microstrip patch antenna, call "
                            r"design_patch_antenna\..*?asks for changes\.\n", re.S)


def ablate(names) -> None:
    """Take aids away from the setup chat, for every episode of this process."""
    from openem.ui import assistant

    names = set(names)
    unknown = names - set(ABLATIONS)
    if unknown:
        raise SystemExit(f"unknown ablation {sorted(unknown)}; there are {sorted(ABLATIONS)}")
    if not names:
        return
    setup_tools, setup_system = assistant.setup_tools, assistant.setup_system

    def tools_without(get, put, results=None, feature=None):
        if "no_results_tool" in names:
            results = feature = None
        tools, handlers = setup_tools(get, put, results, feature)
        original = handlers["set_simulation"]

        def set_simulation(description):
            out = original(description)
            if "no_feedback" in names:
                return {"ok": True}
            if "no_mesh_advice" in names and out.get("warnings"):
                out["warnings"] = [w for w in out["warnings"] if not w.startswith("mesh:")]
            return out

        handlers["set_simulation"] = set_simulation
        if "no_design_tool" in names:
            handlers.pop("design_patch_antenna")
            tools = [t for t in tools if t["function"]["name"] != "design_patch_antenna"]
        return tools, handlers

    def system_without(description):
        text = setup_system(description)
        if "no_design_tool" in names:
            text = _DESIGN_BULLET.sub("", text)
        if "no_mesh_advice" in names:
            text = "\n".join(line for line in text.split("\n")
                             if 'starts with "mesh:"' not in line
                             and "call set_simulation again, unless the user asked for a coarse" not in line)
        return text

    assistant.setup_tools, assistant.setup_system = tools_without, system_without


def _runner(spec: str | None):
    if not spec:
        return None
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)


def measured(task: dict, description: dict, folder: pathlib.Path, runner=None) -> dict:
    """Solve ``description`` in ``folder`` and measure there what the checks of ``task`` measure."""
    from openem.ui import studio

    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    info = (runner or studio.run)(description, folder, lambda *a, **k: None)
    run = ms.Run(folder)
    values = {c["name"]: ms.measure(run, c["measure"]) for c in task["checks"]}
    extra = {key: ms.measure(run, task[key]["measure"]) for key in ("tune", "converge")
             if task.get(key)}
    return {"values": values, "extra": extra, **info}


def reference(out: pathlib.Path, runner, wanted=None, workers: int = 4) -> dict:
    """Solve the reference description of every task and store the values of its checks in
    ``<out>/reference.json`` (tasks already there are kept)."""
    path = out / "reference.json"
    known = json.loads(path.read_text()) if path.exists() else {}
    todo = [t for t in tk.TASKS if (wanted is None or t["id"] in wanted) and t["id"] not in known]

    def one(task):
        return task["id"], measured(task, task["reference"](), out / "reference" / task["id"],
                                    runner)

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for name, entry in pool.map(one, todo):
            known[name] = entry
            path.write_text(json.dumps(known, indent=1))
            print(f"REFERENCE|{name}|{json.dumps(entry)}", flush=True)
    return known


def regrade(log: pathlib.Path) -> list:
    """Grade the episodes of ``log`` again with the checks as the tasks have them now, from the
    values that the records hold, and write the file back. An episode whose verdict changes
    keeps the one it got when it ran as ``graded_before``.

    An episode whose checks were others when it ran is left alone. What only a solved episode
    goes through (the tuning, the mesh check) is not made up for: an episode of such a task
    that turns to solved has to be run again.

    Returns:
        ``(label, task, style, repeat, verdict)`` of the episodes whose verdict changed.
    """
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    changed = []
    for r in rows:
        task, checks = tk.BY_ID.get(r["task"]), r.get("checks")
        if task is None or not checks:
            continue
        now = {c["name"]: c["tolerance"] for c in task["checks"]}
        if sorted(now) != sorted(c["name"] for c in checks):
            continue
        for c in checks:
            c["ok"] = ms.close(c["value"], c["reference"], now[c["name"]])
        verdict = all(c["ok"] for c in checks)
        if verdict != r["success"]:
            r.setdefault("graded_before", r["success"])
            r["success"] = verdict
            changed.append((r.get("label"), r["task"], r["style"], r.get("repeat"), verdict))
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return changed


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="folder for the records and the working files")
    ap.add_argument("--label", help="name of the model in the records")
    ap.add_argument("--tasks", help="comma-separated task ids; by default all")
    ap.add_argument("--styles", default="detailed", help=f"of {', '.join(STYLES)}")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--phases", default="setup,run,questions,tune,converge,chart")
    ap.add_argument("--ablate", default="", help=f"of {', '.join(ABLATIONS)}")
    ap.add_argument("--workers", type=int, default=2, help="episodes at the same time")
    ap.add_argument("--runner", help="module:function that solves a description")
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds for one model answer")
    ap.add_argument("--reference", action="store_true", help="only make the reference runs")
    ap.add_argument("--regrade", action="store_true",
                    help="only grade the stored episodes again, with the checks as they are now")
    args = ap.parse_args(argv)

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.regrade:
        for label, task, style, repeat, verdict in regrade(out / "episodes.jsonl"):
            print(f"{label} {task} {style} {repeat}: {'solved' if verdict else 'not solved'} now")
        return
    wanted = args.tasks.split(",") if args.tasks else None
    unknown = set(wanted or []) - set(tk.BY_ID)
    if unknown:
        raise SystemExit(f"unknown task {sorted(unknown)}; there are {sorted(tk.BY_ID)}")
    runner = _runner(args.runner)
    ref = reference(out, runner, wanted)
    if args.reference:
        return
    if not args.label:
        raise SystemExit("--label is required")

    from openem.ui import assistant
    from openem.ui.api import Studio

    ablations = sorted(a for a in args.ablate.split(",") if a)
    ablate(ablations)
    styles = args.styles.split(",")
    phases = tuple(args.phases.split(","))
    log = out / "episodes.jsonl"
    done = set()
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            if (r.get("error") or {}).get("outside"):
                continue                   # the model or the solver was unreachable: run it again
            done.add((r["label"], r["task"], r["style"], r["repeat"], tuple(r["ablations"])))
    jobs = [(t, style, rep) for rep in range(args.repeats) for t in tk.TASKS for style in styles
            if (wanted is None or t["id"] in wanted)
            and (args.label, t["id"], style, rep, tuple(ablations)) not in done]
    lock = threading.Lock()
    tag = args.label + ("+" + "+".join(ablations) if ablations else "")

    def one(job):
        task, style, rep = job
        root = out / "work" / tag / f"{task['id']}-{style}-{rep}-{int(time.time())}"
        recorder = Recorder(lambda m, t: assistant.complete(m, t, timeout=args.timeout))
        studio = Studio(root, model=recorder, runner=runner, chat_wait=10 * args.timeout)
        record = episode(task, style, studio, recorder, ref[task["id"]]["values"], phases)
        record.update(label=args.label, repeat=rep, ablations=ablations, work=str(root.name))
        with lock:
            with log.open("a") as fh:
                fh.write(json.dumps(record) + "\n")
        brief = {k: record.get(k) for k in ("task", "style", "repeat", "success", "seconds")}
        brief["setup"] = (record.get("setup") or {}).get("valid")
        brief["questions"] = [q["ok"] for q in record.get("questions", [])]
        brief["charts"] = [c["ok"] for c in record.get("charts", [])]
        brief["error"] = (record.get("error") or {}).get("what")
        print(f"EPISODE|{tag}|{json.dumps(brief)}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, jobs))


if __name__ == "__main__":
    main()
