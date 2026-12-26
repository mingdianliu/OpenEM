# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Tables from the episodes of an evaluation.

    python -m evaluation.summarize results/episodes.jsonl
    python -m evaluation.summarize results/episodes.jsonl --json results/summary.json

One column of numbers per arm: a label (the language model) with the aids that were taken away
from it. Counts are written as ``right/all``; an episode that broke because the model or the
solving machine could not be reached is left out and counted separately.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import statistics


def load(paths) -> list:
    rows = []
    for path in paths:
        for line in pathlib.Path(path).read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def arm(row: dict) -> str:
    cut = row.get("ablations") or []
    return row.get("label", "?") + ("".join(f" -{name}" for name in sorted(cut)))


def _outside(row: dict) -> bool:
    return bool((row.get("error") or {}).get("outside"))


def _count(flags) -> str:
    flags = list(flags)
    return f"{sum(bool(f) for f in flags)}/{len(flags)}" if flags else "-"


def _median(values, digits: int = 1) -> str:
    values = [v for v in values if v is not None]
    return f"{statistics.median(values):.{digits}f}" if values else "-"


def _table(head, rows) -> str:
    rows = [[str(c) for c in r] for r in rows]
    width = [max(len(str(h)), *(len(r[i]) for r in rows)) if rows else len(str(h))
             for i, h in enumerate(head)]
    line = lambda cells: "| " + " | ".join(str(c).ljust(w) for c, w in zip(cells, width)) + " |"  # noqa: E731
    return "\n".join([line(head), "|" + "|".join("-" * (w + 2) for w in width) + "|"]
                     + [line(r) for r in rows])


def overall(rows: list) -> tuple[list, list]:
    """One line per arm and style of request."""
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(arm(r), r["style"])].append(r)
    head = ["arm", "request", "episodes", "task solved", "valid setup", "valid at once",
            "asked first", "questions right", "target reached", "tuning runs",
            "mesh check right", "charts right", "model calls", "model time (s)"]
    out = []
    for (name, style), rs in sorted(groups.items()):
        setups = [r["setup"] for r in rs if "setup" in r]
        questions = [q["ok"] for r in rs for q in r.get("questions", [])]
        tunes = [r["tune"] for r in rs if "tune" in r]
        checks = [r["converge"] for r in rs if r.get("converge", {}).get("refined")]
        charts = [c["ok"] for r in rs for c in r.get("charts", [])]
        out.append([name, style, len(rs), _count(r.get("success") for r in rs),
                    _count(s["valid"] for s in setups),
                    _count(s["first_attempt_valid"] for s in setups),
                    _count(s["asked_first"] for s in setups), _count(questions),
                    _count(t["reached"] for t in tunes),
                    _median([t["runs"] for t in tunes]),
                    _count(c.get("ok") for c in checks), _count(charts),
                    _median([r["totals"]["model_calls"] for r in rs], 0),
                    _median([r["totals"]["seconds"] for r in rs], 0)])
    return head, out


def by_task(rows: list) -> tuple[list, list]:
    """Tasks solved, one column per arm and style."""
    columns = sorted({(arm(r), r["style"]) for r in rows})
    tasks = list(dict.fromkeys(r["task"] for r in rows))
    out = []
    for task in tasks:
        line = [task]
        for name, style in columns:
            rs = [r for r in rows if r["task"] == task and (arm(r), r["style"]) == (name, style)]
            line.append(_count(r.get("success") for r in rs))
        out.append(line)
    return ["task"] + [f"{name}, {style}" for name, style in columns], out


def deviations(rows: list) -> tuple[list, list]:
    """How far the checked quantities of the first run lie from the reference run."""
    groups = collections.defaultdict(list)
    for r in rows:
        for c in r.get("checks", []):
            if c.get("value") is not None and c.get("reference") is not None:
                groups[(r["task"], c["name"], arm(r))].append(c)
    out = []
    for (task, name, who), cs in sorted(groups.items()):
        ref = cs[0]["reference"]
        diffs = [c["value"] - ref for c in cs]
        relative = abs(ref) > 1e-12 and not name.endswith(("_db", "match", "coupling", "through",
                                                           "reflection", "passband", "coupled"))
        show = (lambda d: f"{100 * d / ref:+.2f} %") if relative else (lambda d: f"{d:+.3f}")
        out.append([task, name, who, f"{ref:.4g}", len(cs), show(statistics.median(diffs)),
                    show(max(diffs, key=abs)), _count(c["ok"] for c in cs)])
    return ["task", "quantity", "arm", "reference", "runs", "median difference",
            "largest difference", "within tolerance"], out


def failures(rows: list) -> tuple[list, list]:
    out = []
    for r in rows:
        if r.get("success"):
            continue
        if r.get("error"):
            why = f"{r['error']['phase']}: {r['error']['what']}"[:110]
        elif not r.get("setup", {}).get("valid", False):
            why = "no valid setup"
        elif (r.get("run") or {}).get("state") == "error":
            why = f"the run failed: {r['run'].get('error')}"[:110]
        else:
            why = "; ".join(f"{c['name']} {c['value']:.4g} (reference {c['reference']:.4g})"
                            for c in r.get("checks", []) if not c["ok"] and c["value"] is not None)
            why = why or "a checked quantity could not be measured"
        out.append([arm(r), r["task"], r["style"], r.get("repeat", 0), why])
    return ["arm", "task", "request", "repeat", "what went wrong"], out


def scripts(rows: list) -> tuple[list, list]:
    """The episodes in which the model wrote a script (:mod:`evaluation.script`): how far the
    first script got, and at which stage the attempts that failed did so."""
    groups = collections.defaultdict(list)
    for r in rows:
        if "stages" in r.get("setup", {}):
            groups[arm(r)].append(r)
    out = []
    for name, rs in sorted(groups.items()):
        failed = [stage for r in rs
                  for stage, error in zip(r["setup"]["stages"], r["setup"]["errors"]) if error]
        out.append([name, len(rs), _count(r["setup"]["first_attempt_valid"] for r in rs),
                    _count((r.get("run") or {}).get("at_once") for r in rs),
                    _count((r.get("run") or {}).get("state") == "done" for r in rs),
                    _count(r.get("success") for r in rs), len(failed)]
                   + [failed.count(stage) for stage in ("answer", "check", "build", "run")])
    return ["arm", "episodes", "first script built", "first script ran", "a run finished",
            "task solved", "attempts that failed", "no script", "not allowed", "did not build",
            "run failed"], out


def usage(rows: list) -> tuple[list, list]:
    groups = collections.defaultdict(list)
    for r in rows:
        groups[arm(r)].append(r["totals"])
    keys = ["model_calls", "seconds", "input_tokens", "cache_read_input_tokens",
            "cache_creation_input_tokens", "output_tokens", "cost_usd"]
    out = []
    for name, totals in sorted(groups.items()):
        line = [name, len(totals)]
        for key in keys:
            values = [t.get(key) for t in totals if t.get(key) is not None]
            line.append(f"{sum(values):,.2f}" if key == "cost_usd" and values
                        else f"{sum(values):,.0f}" if values else "-")
        out.append(line)
    return ["arm", "episodes"] + [k.replace("_", " ") for k in keys], out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", help="episodes.jsonl files")
    ap.add_argument("--json", help="also write the tables to this file")
    args = ap.parse_args(argv)
    rows = load(args.files)
    left_out = [r for r in rows if _outside(r)]
    rows = [r for r in rows if not _outside(r)]
    tables = {"overall": overall(rows), "tasks solved": by_task(rows),
              "difference from the reference run": deviations(rows),
              "episodes that failed": failures(rows), "usage (sums)": usage(rows)}
    if scripts(rows)[1]:
        tables["scripts in place of the interface"] = scripts(rows)
    print(f"{len(rows)} episodes" + (f"; {len(left_out)} left out because the model or the "
                                     "solver could not be reached" if left_out else ""))
    for title, (head, body) in tables.items():
        print(f"\n## {title}\n")
        print(_table(head, body) if body else "none")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(
            {title: [dict(zip(head, line)) for line in body]
             for title, (head, body) in tables.items()}, indent=1))


if __name__ == "__main__":
    main()
