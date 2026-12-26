# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Throughput of Meep on the problems of :mod:`cases`.

    python benchmarks/run_meep.py --out meep.jsonl --processes 32 [--cases pml,monitors]
                                  [--sizes 100,200] [--repeats 5] [--seconds 4]

Meep (https://github.com/NanoComp/meep) is an open-source FDTD solver for processors, run here
with MPI in double precision, which is how it is distributed. Each case is built from Meep's own
objects: its point source, its PML, its sphere, its Lorentzian susceptibility and its Fourier-
transformed field regions, on a uniform grid. Subpixel smoothing is switched off, so that the
time loop does the plain update, and the Fourier transforms accumulate at every time step, as in
the other runners (``--dft-decimation 0`` lets Meep choose its own stride).

Only the time loop is timed: the fields are initialised first, a short loop tells how many steps
fill ``--seconds``, and the timed loops follow on the same fields. Every case and size runs in
MPI processes of its own (``mpirun -np <processes>`` of this script with ``--one``).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import platform
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import cases  # noqa: E402

UNIT = 1e-6                                # Meep's unit of length here: one micrometre


def build(case: str, n: int, dft_decimation: int):
    """The Meep simulation of one case with ``n**3`` cells, absorber included."""
    import meep as mp

    c = cases.CASES[case]
    cell = cases.CELL / UNIT
    side = n * cell
    to_meep = UNIT / cases.C0              # a frequency in Hz, in units of c / UNIT
    geometry = []
    if c["sphere"]:
        geometry.append(mp.Sphere(radius=cases.SPHERE_RADIUS * side,
                                  material=mp.Medium(epsilon=cases.SPHERE_EPS)))
    if c["lorentz"]:
        # Meep writes the pole as sigma f_p^2 / (f_p^2 - f^2 - i f gamma): its gamma is twice
        # the damping of cases.py
        pole = mp.LorentzianSusceptibility(frequency=cases.LORENTZ_F * to_meep,
                                           gamma=2 * cases.LORENTZ_GAMMA * to_meep,
                                           sigma=cases.LORENTZ_DELTA_EPS)
        block = cases.BLOCK_SIDE * side
        geometry.append(mp.Block(size=mp.Vector3(block, block, block), material=mp.Medium(
            epsilon=cases.LORENTZ_EPS_INF, E_susceptibilities=[pole])))
    pulse = mp.GaussianSource(frequency=cases.F0 * to_meep, fwidth=cases.FWIDTH * to_meep)
    sim = mp.Simulation(
        cell_size=mp.Vector3(side, side, side), resolution=1.0 / cell, geometry=geometry,
        sources=[mp.Source(pulse, component=mp.Ez, center=mp.Vector3())],
        boundary_layers=[mp.PML(cases.PML * cell)] if c["pml"] else [],   # metal walls otherwise
        eps_averaging=False)
    if c["monitors"]:
        freqs = [f * to_meep for f in cases.monitor_frequencies()]
        for axis in range(3):
            plane = [side, side, side]
            plane[axis] = 0
            sim.add_dft_fields([mp.Ex, mp.Ey, mp.Ez, mp.Hx, mp.Hy, mp.Hz], freqs,
                               center=mp.Vector3(), size=mp.Vector3(*plane),
                               decimation_factor=dft_decimation)
    return sim


def _cpu() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def loop(sim, steps: int) -> tuple[float, int]:
    """Seconds and steps of ``steps`` more time steps."""
    before = sim.timestep()
    start = time.perf_counter()
    sim.run(until=(steps - 0.5) * sim.fields.dt)
    return time.perf_counter() - start, sim.timestep() - before


def measure(case: str, n: int, repeats: int, seconds: float, dft_decimation: int) -> dict:
    import meep as mp

    sim = build(case, n, dft_decimation)
    start = time.perf_counter()
    sim.init_sim()
    setup = time.perf_counter() - start
    loop(sim, 4)                                         # first touch of every array
    took, done = loop(sim, 20)
    took = mp.max_to_all(took)            # every process has to take the same number of steps
    steps = max(20, int(round(seconds * done / took)))
    timed = [loop(sim, steps) for _ in range(repeats)]
    assert all(d == timed[0][1] for _, d in timed)
    return cases.record("meep", mp.__version__, case, n, timed[0][1], [t for t, _ in timed],
                        grid=[n, n, n], precision="fp64", processes=mp.count_processors(),
                        setup_s=round(setup, 2), dft_decimation=dft_decimation,
                        cpu=_cpu())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out")
    ap.add_argument("--processes", type=int, default=1)
    ap.add_argument("--cases", default=",".join(cases.CASES))
    ap.add_argument("--sizes", default=",".join(str(n) for n in cases.SIZES))
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--dft-decimation", type=int, default=1)
    ap.add_argument("--one", nargs=2, metavar=("CASE", "N"), help="run this one under MPI")
    a = ap.parse_args(argv)

    if a.one:                                            # inside mpirun: one case, one size
        import meep as mp

        mp.verbosity(0)
        line = measure(a.one[0], int(a.one[1]), a.repeats, a.seconds, a.dft_decimation)
        if mp.am_master():
            print("BENCH|" + json.dumps(line), flush=True)
        return 0

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    common = ["--repeats", str(a.repeats), "--seconds", str(a.seconds),
              "--dft-decimation", str(a.dft_decimation)]
    for case in a.cases.split(","):
        for n in a.sizes.split(","):
            done = subprocess.run(["mpirun", "-np", str(a.processes), sys.executable, __file__,
                                   "--one", case, n] + common, capture_output=True, text=True,
                                  stdin=subprocess.DEVNULL)
            found = [t for t in done.stdout.splitlines() if t.startswith("BENCH|")]
            line = json.loads(found[-1][6:]) if found else {
                "solver": "meep", "case": case, "n": int(n),
                "error": (done.stderr or done.stdout)[-400:]}
            with out.open("a") as fh:
                fh.write(json.dumps(line) + "\n")
            print("BENCH|" + json.dumps(line), flush=True)
            if "error" in line:
                break
    return 0


if __name__ == "__main__":
    sys.exit(main())
