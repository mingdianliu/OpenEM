# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""How far the reference description of a task is off on the grid a user gets without asking.

    python -m evaluation.grids --out results
    python -m evaluation.grids --out results --tasks via,yagi --runner module:function

Every task is solved on the default grid (its reference description without ``mesh``) and,
where the builder warns about that grid, on the grid it advises (the default grid with the
cells its warnings ask for). The values of the checks go to ``<out>/grids.json``, and the table
that is printed gives, for every check that compares with the reference run or a closed form,
the part of its tolerance that the coarser grid uses up.

The tolerances of the tasks from ``pifa`` on are set from that file: the reference description
uses at most half of each on the grid that the builder leaves it with
(``tests/test_evaluation_tasks.py`` holds them to it). Leaving the mesh to OpenEM is not a
mistake of the assistant, so it must not fail a task.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import pathlib
import re

from evaluation import tasks as tk
from evaluation.run import _runner, measured

_ADVICE = re.compile(r"Set mesh\.min_cells to (\{.*?\})")
_GAP = re.compile(r"Set mesh\.gap_cells to (\d+)")


def advised(description: dict) -> dict | None:
    """``description`` on the grid the builder advises: the default grid with the cells that its
    mesh warnings ask for, asked again until it warns no more. None when the default grid draws
    no such warning."""
    from openem import spec

    d = copy.deepcopy(description)
    d["mesh"] = {}
    cells = d["mesh"].setdefault("min_cells", {})
    for _ in range(6):
        before = copy.deepcopy(d["mesh"])
        for warning in spec.build(d).warnings:
            for text in _ADVICE.findall(warning):
                for name, asked in json.loads(text).items():
                    cells[name] = [max(a, b) for a, b in zip(cells.get(name, [0, 0, 0]), asked)]
            for count in _GAP.findall(warning):
                d["mesh"]["gap_cells"] = max(int(count), d["mesh"].get("gap_cells", 0))
        if d["mesh"] == before:
            break
    return d if cells or "gap_cells" in d["mesh"] else None


def used(task: dict, reference: dict, entry: dict) -> dict:
    """The part of the tolerance of each check of ``task`` that the coarser grid uses up: the
    distance of its value on that grid (the advised one if there is one, else the default one)
    from the reference, over the tolerance. Checks against a bound are left out.

    Args:
        reference: the values of the checks in the reference run.
        entry: the entry of the task in ``grids.json``.
    """
    values = (entry.get("advised") or entry["default"])["values"]
    out = {}
    for c in task["checks"]:
        tolerance, value = c["tolerance"], values.get(c["name"])
        ref = c.get("value", reference.get(c["name"]))
        if value is None or ref is None or not {"rel", "abs"} & set(tolerance):
            continue
        parts = [abs(value - ref) / (tolerance[k] * (abs(ref) if k == "rel" else 1.0))
                 for k in ("rel", "abs") if k in tolerance]
        out[c["name"]] = max(parts)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True,
                    help="folder with reference.json; grids.json goes there")
    ap.add_argument("--tasks", help="comma-separated task ids; by default all")
    ap.add_argument("--runner", help="module:function that solves a description")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    out = pathlib.Path(args.out)
    runner = _runner(args.runner)
    reference = json.loads((out / "reference.json").read_text())
    path = out / "grids.json"
    known = json.loads(path.read_text()) if path.exists() else {}
    wanted = args.tasks.split(",") if args.tasks else [t["id"] for t in tk.TASKS]

    def one(name):
        task = tk.BY_ID[name]
        plain = task["reference"]()
        plain["mesh"] = {}
        entry = {"default": measured(task, plain, out / "grids" / name / "default", runner)}
        finer = advised(plain)
        if finer is not None:
            entry["advised"] = {**finer["mesh"],
                                **measured(task, finer, out / "grids" / name / "advised", runner)}
        return name, entry

    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for name, entry in pool.map(one, wanted):
            known[name] = entry
            path.write_text(json.dumps(known, indent=1))
    for name in wanted:
        grid = "advised" if known[name].get("advised") else "default"
        parts = used(tk.BY_ID[name], reference[name]["values"], known[name])
        print(f"{name} ({grid} grid): " + ", ".join(f"{k} {v:.2f}" for k, v in parts.items()))


if __name__ == "__main__":
    main()
