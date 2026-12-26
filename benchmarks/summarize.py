# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Tables from the result files of the throughput benchmark.

    python benchmarks/summarize.py FOLDER [--json FILE]

``FOLDER`` holds the files the runners wrote: ``<solver>.jsonl`` for a solver as it comes,
``<solver>_<name>.jsonl`` for a run with something changed (``openem_no_lut.jsonl`` for a switch,
``meep_p8.jsonl`` for a number of processes), and ``stream.json`` from ``stream.py`` (or several
``stream_<name>.json``, one per card). Printed are

- the throughput of every solver for each case and size, in million cell updates per second,
  and how many times faster the first solver is than each of the others;
- the share of the memory-bandwidth limit that each solver on the GPU reaches;
- for runs with something changed, the throughput, and how it compares with the unchanged run
  when the folder has one.

The memory-bandwidth limit: the plain update of the six field components reads six arrays and
writes three in the magnetic half step and again in the electric one, four bytes each in single
precision, which is :data:`BYTES_PER_CELL_STEP` bytes for one cell and step. A solver that goes
through the whole grid once for each half step cannot update more cells per second than the card
moves bytes divided by that. One that takes several steps on a block of cells while the block
stays in the cache (temporal blocking) is not held by it.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import cases as problems  # noqa: E402

BYTES_PER_CELL_STEP = 2 * (6 + 3) * 4


def load(folder) -> dict:
    """``{(solver, name): {(case, n): record}}``; ``name`` is ``""`` for the unchanged solver."""
    runs = {}
    for path in sorted(pathlib.Path(folder).glob("*.jsonl")):
        solver, _, name = path.stem.partition("_")
        if name == "default":
            name = ""
        for line in path.read_text().splitlines():
            if not line.startswith("{"):
                continue
            rec = json.loads(line)
            if "mcells_per_s" in rec:
                runs.setdefault((solver, name), {})[(rec["case"], rec["n"])] = rec
    return runs


def _table(title, head, rows) -> None:
    rows = [head] + rows
    widths = [max(len(str(r[k])) for r in rows) for k in range(len(head))]
    print(f"\n{title}")
    for r in rows:
        print("  " + "  ".join(str(c).rjust(w) for c, w in zip(r, widths)))


def summarize(folder) -> dict:
    runs = load(folder)
    plain = {solver: recs for (solver, name), recs in runs.items() if not name}
    solvers = sorted(plain, key=lambda s: s != "openem")       # OpenEM first, then by name
    found = {case for recs in plain.values() for case, _ in recs}
    cases = [c for c in problems.CASES if c in found] + sorted(found - set(problems.CASES))
    out = {"throughput": {}, "limit": None, "switches": {}}

    for case in cases:
        sizes = sorted({n for recs in plain.values() for c, n in recs if c == case})
        head = ["n"] + solvers + [f"{solvers[0]} / {s}" for s in solvers[1:]]
        rows = []
        for n in sizes:
            speed = [plain[s].get((case, n), {}).get("mcells_per_s") for s in solvers]
            ratio = [f"{speed[0] / v:.2f}" if speed[0] and v else "" for v in speed[1:]]
            rows.append([n] + [f"{v:,.0f}" if v else "" for v in speed] + ratio)
            out["throughput"].setdefault(case, {})[n] = dict(zip(solvers, speed))
        _table(f"{case}: million cell updates per second (median of the repeats)", head, rows)

    rates = [json.loads(path.read_text())["best_gb_per_s"]
             for path in sorted(pathlib.Path(folder).glob("stream*.json"))]
    if rates:
        rate = max(rates)                                  # of the cards that were measured
        limit = rate * 1e9 / BYTES_PER_CELL_STEP / 1e6
        out["limit"] = {"gb_per_s": rate, "mcells_per_s": limit, "cards_gb_per_s": rates}
        rows = []
        for s in solvers:
            if not any("gpu" in r for r in plain[s].values()):
                continue                                   # the limit is that of the card
            for case in cases:
                best = max((r["mcells_per_s"] for (c, _), r in plain[s].items() if c == case),
                           default=None)
                if best:
                    rows.append([s, case, f"{best:,.0f}", f"{100 * best / limit:.0f} %"])
        cards = (f" ({len(rates)} cards, {min(rates):,.0f} to {rate:,.0f} GB/s)"
                 if len(rates) > 1 else "")
        _table(f"Memory-bandwidth limit: {rate:,.0f} GB/s / {BYTES_PER_CELL_STEP} B = "
               f"{limit:,.0f} million cell updates per second{cards}",
               ["solver", "case", "best", "of the limit"], rows)

    known = list(problems.CASES)

    def order(case):
        return known.index(case) if case in known else len(known)

    for (solver, name), recs in runs.items():
        if not name:
            continue
        rows = []
        for (case, n), rec in sorted(recs.items(), key=lambda kv: (kv[0][1], order(kv[0][0]))):
            base = plain.get(solver, {}).get((case, n), {}).get("mcells_per_s")
            change = f"{round(100 * (rec['mcells_per_s'] / base - 1), 1) + 0.0:+.1f} %" if base else ""
            rows.append([n, case, f"{rec['mcells_per_s']:,.0f}", f"{base:,.0f}" if base else "",
                         change])
            out["switches"].setdefault(name, {})[f"{case}@{n}"] = {
                "mcells_per_s": rec["mcells_per_s"], "unchanged": base}
        _table(f"{solver} with {name}", ["n", "case", "changed", "unchanged", "difference"], rows)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    out = summarize(a.folder)
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
