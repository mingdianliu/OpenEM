# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Throughput of openEMS on the problems of :mod:`cases`.

    python benchmarks/run_openems.py --out openems-gpu.jsonl --engine gpu [--threads 8]
                                     [--cases pml,monitors] [--sizes 100,200]
                                     [--repeats 5] [--seconds 4] [--openems PATH]

openEMS (https://www.openems.de) is an open-source FDTD solver that is widely used for antennas
and microwave circuits. Its engines are chosen with ``--engine``: ``multithreaded`` (the engine
it has had for years, on processor threads), ``cpu`` (a newer engine for processors) and ``gpu``.
All of them compute in single precision.

Each case is built from openEMS's own objects (its excitation, its PML, its sphere, its Lorentz
material and its frequency-domain field dumps), written to its XML format and run with its
``openEMS`` program, the way its own benchmark does (``benchmark/bench.py`` in its sources): the
program steps until this script creates the file ``ABORT`` in its folder, ``--seconds`` after the
time stepping began, and then reports the time steps it took and the seconds they took. An engine
that tries variants of itself first is timed from the end of those trials. Every repeat is a run
of the program of its own.

Three things differ from the other runners, because of how openEMS works:

- The dipole is driven by a continuous sine, not by a pulse: openEMS ends a run when the field
  energy has decayed, which a pulse in an absorbing box does within the timed stretch.
- openEMS counts one cell per mesh node, so the mesh has ``n`` lines along each axis: ``n**3``
  field nodes, the count its own speed report uses.
- Its frequency-domain dumps take a sample once per Nyquist interval of the excitation, which
  is its own choice, not at every time step.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import cases  # noqa: E402

ENGINES = ("multithreaded", "cpu", "gpu")
STEPS_WITHOUT_END = 10 ** 9               # the run is stopped long before


def build(case: str, n: int):
    """The openEMS simulation of one case on ``n**3`` field nodes, absorber included."""
    import numpy as np
    from CSXCAD import ContinuousStructure
    from CSXCAD.CSProperties import CSPropLorentzMaterial
    from openEMS import openEMS

    c = cases.CASES[case]
    fdtd = openEMS(NrTS=STEPS_WITHOUT_END, EndCriteria=1e-30)
    fdtd.SetSinusExcite(cases.F0)
    fdtd.SetBoundaryCond([f"PML_{cases.PML}" if c["pml"] else "PEC"] * 6)
    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(cases.CELL)          # lengths below are in cells
    lines = np.arange(n) - n // 2          # whole numbers, so that the dipole sits on the mesh
    for axis in "xyz":
        grid.AddLine(axis, lines)

    if c["sphere"]:
        csx.AddMaterial("sphere", epsilon=cases.SPHERE_EPS).AddSphere(
            [0, 0, 0], cases.SPHERE_RADIUS * n)
    if c["lorentz"]:
        # openEMS writes the pole as eps - eps f_pl^2 / (f^2 - f_p^2 - j f / (2 pi tau)); in the
        # terms of cases.py, eps f_pl^2 = d_eps f_p^2 and 1 / (2 pi tau) = 2 gamma
        pole = CSPropLorentzMaterial(csx.GetParameterSet(), order=1)
        pole.SetName("lorentz")
        pole.SetMaterialProperty(epsilon=cases.LORENTZ_EPS_INF)
        pole.SetDispersiveMaterialProperty(
            0, eps_plasma=cases.LORENTZ_F * math.sqrt(cases.LORENTZ_DELTA_EPS / cases.LORENTZ_EPS_INF),
            eps_pole_freq=cases.LORENTZ_F, eps_relax=1.0 / (4 * math.pi * cases.LORENTZ_GAMMA))
        csx.AddProperty(pole)
        half = 0.5 * cases.BLOCK_SIDE * n
        pole.AddBox([-half] * 3, [half] * 3, priority=10)
    # a short soft source along z in the centre
    csx.AddExcitation("dipole", exc_type=0, exc_val=[0, 0, 1]).AddBox([0, 0, -1], [0, 0, 1])
    if c["monitors"]:
        lo, hi = float(lines[0]), float(lines[-1])
        for axis in range(3):
            start, stop = [lo] * 3, [hi] * 3
            start[axis] = stop[axis] = 0.0
            for kind, name in ((10, "E"), (11, "H")):       # frequency-domain E and H dumps
                csx.AddDump(f"{name}f_{'xyz'[axis]}", dump_type=kind, dump_mode=0, file_type=1,
                            frequency=cases.monitor_frequencies()).AddBox(start, stop)
    return fdtd


def _stepping(text: str):
    """State of a run from its log: ``None`` before the time stepping, ``"trials"`` while the
    engine tries its variants, else ``"timed"``."""
    if not re.search(r"^Running FDTD engine", text, re.M):
        return None
    if re.search(r"^Engine: trials started", text, re.M) and not re.search(
            r"^Engine: trials done", text, re.M):
        return "trials"
    return "timed"


def run_once(binary: str, xml: pathlib.Path, engine: str, threads: int, seconds: float,
             limit: float = 3600.0) -> dict:
    """One run of the program: steps and seconds of the timed stretch, or ``{"error": ...}``."""
    folder = xml.parent
    log, abort = folder / "run.log", folder / "ABORT"
    abort.unlink(missing_ok=True)          # a left-over one would stop the run at once
    start = time.perf_counter()
    with log.open("w") as out:
        process = subprocess.Popen(
            [binary, xml.name, f"--engine={engine}", f"--numThreads={threads}", "-v"],
            cwd=folder, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    setup = window = None                  # seconds of the setup; when the timed stretch began
    was = None
    try:
        while process.poll() is None and time.perf_counter() - start < limit:
            now = time.perf_counter()
            state = _stepping(log.read_text(errors="replace"))
            if state and setup is None:
                setup = now - start
            if state == "timed" and was != "timed":
                window = now               # at the start, and again when the trials have ended
            was = state
            if state == "timed" and now - window >= seconds:
                break
            time.sleep(0.02)
        abort.touch()
        process.wait(timeout=limit)
    except BaseException:
        process.kill()
        raise
    finally:
        abort.unlink(missing_ok=True)
    text = log.read_text(errors="replace")
    whole = re.search(r"^Time for (\d+) iterations with (\S+) cells : (\S+) sec", text, re.M)
    after = re.search(r"^Speed after the trials: \S+ MCells/s \((\d+) timesteps in (\S+) sec\)",
                      text, re.M)
    if process.returncode != 0 or not whole or setup is None:
        return {"error": "\n".join(text.splitlines()[-12:])[-600:]}
    if 'Found file "ABORT"' not in text:
        return {"error": f"the run ended on its own after {whole.group(1)} time steps"}
    steps, took = (int(after.group(1)), float(after.group(2))) if after else (
        int(whole.group(1)), float(whole.group(3)))
    backend = re.search(r"^Create FDTD engine \(GPU, backend: (.*)\)$", text, re.M)
    chose = re.search(r"^(?:Multithreaded engine|Engine_GPU): tried .*; running (.*)$", text, re.M)
    return {"steps": steps, "seconds": took, "cells": float(whole.group(2)), "setup_s": setup,
            "backend": backend.group(1) if backend else None,
            "variant": chose.group(1) if chose else None}


def _version(binary: str) -> str:
    text = subprocess.run([binary, "--help"], capture_output=True, text=True).stdout
    found = re.search(r"version (\S+)", text)
    return found.group(1) if found else "unknown"


def _processor() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return ""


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
    xml = folder / "case.xml"
    build(case, n).Write2XML(str(xml))
    runs = []
    for _ in range(a.repeats):
        one = run_once(a.openems, xml, a.engine, a.threads, a.seconds)
        for dump in folder.glob("*.h5"):   # the dumps of a large case are large
            dump.unlink()
        if "error" in one:
            return {"solver": "openems", "engine": a.engine, "case": case, "n": n, **one}
        runs.append(one)
    if not a.keep:
        shutil.rmtree(folder, ignore_errors=True)
    # the repeats stop after different numbers of steps: their seconds for the steps of the first
    steps = runs[0]["steps"]
    seconds = [r["seconds"] * steps / r["steps"] for r in runs]
    extra = {"gpu": _gpu()} if a.engine == "gpu" else {}
    return cases.record(
        "openems", version, case, n, steps, seconds, grid=[n, n, n], precision="fp32",
        engine=a.engine, threads=a.threads, backend=runs[0]["backend"],
        variant=runs[0]["variant"], cells_reported=runs[0]["cells"],
        setup_s=round(sorted(r["setup_s"] for r in runs)[len(runs) // 2], 2),
        cpu=_processor(), **extra)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", default="gpu", choices=ENGINES)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--openems", default=shutil.which("openEMS") or "openEMS",
                    help="the openEMS program")
    ap.add_argument("--cases", default=",".join(cases.CASES))
    ap.add_argument("--sizes", default=",".join(str(n) for n in cases.SIZES))
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--work", help="folder for the runs (default: next to --out)")
    ap.add_argument("--keep", action="store_true", help="keep the XML files and the logs")
    a = ap.parse_args(argv)

    out = pathlib.Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    work = pathlib.Path(a.work).resolve() if a.work else out.with_name(out.stem + "_work")
    if os.sep in a.openems:                # the program runs from the folder of each case
        a.openems = str(pathlib.Path(a.openems).resolve())
    version = _version(a.openems)
    for case in a.cases.split(","):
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
