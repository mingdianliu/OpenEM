# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Throughput of gprMax on the problems of :mod:`cases`.

    python benchmarks/run_gprmax.py --out gprmax.jsonl [--cases pml,dielectric] [--sizes 100,200]
                                    [--repeats 5] [--seconds 4] [--gpu 0]

gprMax (https://www.gprmax.com) is an open-source FDTD solver written for ground-penetrating
radar, with an engine for NVIDIA cards that it reaches through PyCUDA. It computes in single
precision. Run this script with the Python that has gprMax.

Each case is written in gprMax's own input format (its domain, its PML, its sphere, its Lorentz
material, its dipole) and run with ``python -m gprMax case.in -gpu``. The seconds are the ones
gprMax reports for its time loop ("Solving time"), which it measures on the card. Every repeat is
a run of the program of its own, so the building of the model and the compilation of the kernels
are not timed.

Two things differ from the other runners, because of how gprMax works:

- gprMax has no monitors in the frequency domain, so the case ``monitors`` is not run.
- Its Lorentz pole is eps_inf + d_eps w_p^2 / (w_p^2 + 2j w delta - w^2). The input takes the
  pole frequency w_p / (2 pi) and the damping delta as it stands in the formula: in the terms
  of ``cases.py``, f_p and 2 pi gamma.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import cases  # noqa: E402

RUNNABLE = tuple(name for name, c in cases.CASES.items() if not c["monitors"])
WARMUP_STEPS = 20                         # the first run of a case compiles its kernels
PILOT_STEPS = 200


def text(case: str, n: int, steps: int) -> str:
    """The gprMax input of one case on ``n**3`` cells, absorber included, for ``steps`` steps."""
    c = cases.CASES[case]
    d, side, mid = cases.CELL, n * cases.CELL, (n // 2) * cases.CELL
    lines = [
        f"#title: {case} {n}",
        f"#domain: {side:.9e} {side:.9e} {side:.9e}",
        f"#dx_dy_dz: {d:.9e} {d:.9e} {d:.9e}",
        f"#time_window: {int(steps)}",                        # a whole number is a number of steps
        f"#pml_cells: {cases.PML if c['pml'] else 0}",        # without a PML the walls conduct
        f"#waveform: gaussian 1 {cases.F0:.9e} pulse",
        f"#hertzian_dipole: z {mid:.9e} {mid:.9e} {mid:.9e} pulse",
    ]
    if c["sphere"]:
        lines += [f"#material: {cases.SPHERE_EPS} 0 1 0 dielectric",
                  f"#sphere: {mid:.9e} {mid:.9e} {mid:.9e} {cases.SPHERE_RADIUS * side:.9e} dielectric"]
    if c["lorentz"]:
        lo = mid - 0.5 * cases.BLOCK_SIDE * side
        hi = mid + 0.5 * cases.BLOCK_SIDE * side
        lines += [f"#material: {cases.LORENTZ_EPS_INF} 0 1 0 lorentz",
                  f"#add_dispersion_lorentz: 1 {cases.LORENTZ_DELTA_EPS} "
                  f"{cases.LORENTZ_F:.9e} {2 * math.pi * cases.LORENTZ_GAMMA:.9e} lorentz",
                  f"#box: {lo:.9e} {lo:.9e} {lo:.9e} {hi:.9e} {hi:.9e} {hi:.9e} lorentz"]
    return "\n".join(lines) + "\n"


def run_once(folder: pathlib.Path, case: str, n: int, steps: int, gpu: int,
             limit: float = 7200.0) -> dict:
    """One run of the program: seconds of its time loop, or ``{"error": ...}``."""
    (folder / "case.in").write_text(text(case, n, steps))
    start = time.perf_counter()
    try:
        done = subprocess.run([sys.executable, "-m", "gprMax", "case.in", "-gpu", str(gpu)],
                              cwd=folder, capture_output=True, text=True, timeout=limit,
                              stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return {"error": f"no result within {limit:g} s"}
    whole = time.perf_counter() - start
    for out in folder.glob("*.out"):       # the output file is not needed
        out.unlink()
    log = done.stdout + done.stderr
    took = re.search(r"Solving time \[HH:MM:SS\]: (\d+):(\d+):(\d+(?:\.\d+)?)", log)
    if done.returncode != 0 or not took:
        return {"error": "\n".join(log.splitlines()[-12:])[-900:]}
    seconds = 3600 * int(took.group(1)) + 60 * int(took.group(2)) + float(took.group(3))
    memory = re.search(r"Memory \(RAM\) used: ~(\S+) host \+ ~(\S+) GPU", log)
    return {"seconds": seconds, "setup_s": whole - seconds,
            "gpu_memory": memory.group(2) if memory else None}


def _version() -> str:
    done = subprocess.run([sys.executable, "-c",
                           "import gprMax._version as v; print(v.__version__)"],
                          capture_output=True, text=True)
    return done.stdout.strip() or "unknown"


def _gpu() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.splitlines()[0].strip()
    except (OSError, IndexError):
        return ""


def measure(case: str, n: int, a, work: pathlib.Path, version: str) -> dict:
    folder = work / f"{case}_{n}"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    failed = {"solver": "gprmax", "case": case, "n": n}
    one = run_once(folder, case, n, WARMUP_STEPS, a.gpu)
    if "error" in one:
        return {**failed, **one}
    pilot = run_once(folder, case, n, PILOT_STEPS, a.gpu)
    if "error" in pilot:
        return {**failed, **pilot}
    steps = max(PILOT_STEPS, int(round(a.seconds * PILOT_STEPS / pilot["seconds"])))
    runs = []
    for _ in range(a.repeats):
        one = run_once(folder, case, n, steps, a.gpu)
        if "error" in one:
            return {**failed, **one}
        runs.append(one)
    if not a.keep:
        shutil.rmtree(folder, ignore_errors=True)
    return cases.record(
        "gprmax", version, case, n, steps, [r["seconds"] for r in runs], grid=[n, n, n],
        precision="fp32", gpu=_gpu(), gpu_memory=runs[0]["gpu_memory"],
        setup_s=round(sorted(r["setup_s"] for r in runs)[len(runs) // 2], 2))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default=",".join(RUNNABLE))
    ap.add_argument("--sizes", default=",".join(str(n) for n in cases.SIZES))
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--gpu", type=int, default=0, help="number of the card")
    ap.add_argument("--work", help="folder for the runs (default: next to --out)")
    ap.add_argument("--keep", action="store_true", help="keep the input files")
    a = ap.parse_args(argv)

    out = pathlib.Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    work = pathlib.Path(a.work).resolve() if a.work else out.with_name(out.stem + "_work")
    version = _version()
    for case in a.cases.split(","):
        if case not in RUNNABLE:
            print(f"gprMax cannot run the case {case}", flush=True)
            continue
        for n in a.sizes.split(","):
            line = measure(case, int(n), a, work, version)
            with out.open("a") as fh:
                fh.write(json.dumps(line) + "\n")
            print("BENCH|" + json.dumps(line), flush=True)
            if "error" in line:
                break
    return 0


if __name__ == "__main__":
    sys.exit(main())
