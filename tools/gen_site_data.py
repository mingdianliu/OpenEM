#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Build the data files of the website (site/data/) from what the repository already publishes.

    python tools/gen_site_data.py

Sources: docs/comparisons/data/*.json (the per-notebook comparison), docs/performance.md (the timing
table), openem/ui/templates.json (the scene templates shared with ``openem serve``) and, when
present, site/scaling/scaling.json (the scaling study). Nothing here is hand-maintained: the
output is regenerated on every site build and is not committed.
"""
import json
import pathlib
import re
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "site" / "data"
EXAMPLES = "https://www.flexcompute.com/tidy3d/examples/notebooks/"


def comparisons():
    rows = []
    detail_dir = OUT / "comparisons"
    detail_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted((ROOT / "docs" / "comparisons" / "data").glob("*.json")):
        d = json.loads(f.read_text())
        s = d["summary"]
        rows.append({
            "notebook": d["notebook"], "category": d["category"], "verdict": d["verdict"],
            "reference_source": d["reference_source"], "url": EXAMPLES + d["notebook"] + "/",
            # Same counts as the README: every paired number, every figure present on both sides.
            "numbers": len(d["numbers"]), "max_rel_diff": s["max_rel_diff"],
            "over_5pct": s["n_over_5pct"], "figures": len(d["figures"]),
            "max_pixel_diff": s["max_pixel_diff"],
        })
        shutil.copyfile(f, detail_dir / f.name)
    return rows


def performance():
    text = (ROOT / "docs" / "performance.md").read_text()
    rows, category = [], None
    for line in text.splitlines():
        m = re.match(r"## (Tutorial|Example Library|Inverse Design)", line)
        if m:
            category = m.group(1)
            continue
        m = re.match(r"\| \[([^\]]+)\]\(([^)]+)\) \| ([\d.e+]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$", line)
        if m and category:
            rows.append({"sim": m[1], "url": m[2], "category": category, "work": float(m[3]),
                         "ref_total_s": float(m[4]), "ours_total_s": float(m[5]),
                         "stepping_ratio": float(m[6])})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    comp = comparisons()
    perf = performance()
    (OUT / "comparisons.json").write_text(json.dumps(comp, separators=(",", ":")))
    (OUT / "performance.json").write_text(json.dumps(perf, separators=(",", ":")))
    shutil.copyfile(ROOT / "openem" / "ui" / "templates.json", OUT / "templates.json")
    scaling = ROOT / "site" / "scaling" / "scaling.json"
    if scaling.exists():
        shutil.copyfile(scaling, OUT / "scaling.json")
    print(f"site/data: {len(comp)} notebooks, {len(perf)} timed simulations"
          + (", scaling study" if scaling.exists() else ""))


if __name__ == "__main__":
    main()
