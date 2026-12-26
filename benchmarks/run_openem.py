# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Throughput of OpenEM on the problems of :mod:`cases`.

    python benchmarks/run_openem.py --out openem.jsonl [--cases pml,monitors] [--sizes 100,200]
                                    [--repeats 5] [--seconds 4]

Each case and size is built as a Tidy3D ``Simulation``, turned into a scene and solved on the GPU
several times with a fixed number of steps and no early stop. The first solve of a size is a
short one that is not timed (it compiles the kernels and tells how many steps fill ``--seconds``).
One JSON line per case and size is appended to ``--out``.

Environment switches of the solver (``OPENEM_*``) are passed through, so the same script measures
what one optimization is worth: run it once more with that switch off.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
os.environ.setdefault("OPENEM_SUBPIXEL", "native")      # no licensed add-on in the benchmark

import cases  # noqa: E402


def simulation(case: str, n: int):
    """The Tidy3D simulation of one case with ``n**3`` cells, absorber included."""
    import numpy as np
    import tidy3d as td

    c = cases.CASES[case]
    dl = cases.CELL * 1e6                                # micrometres
    npml = cases.PML if c["pml"] else 0
    size = ((n - 2 * npml) * dl,) * 3                    # Tidy3D puts the absorber outside
    pulse = td.GaussianPulse(freq0=cases.F0, fwidth=cases.FWIDTH)
    structures = []
    if c["sphere"]:
        structures.append(td.Structure(
            geometry=td.Sphere(center=(0, 0, 0), radius=cases.SPHERE_RADIUS * n * dl),
            medium=td.Medium(permittivity=cases.SPHERE_EPS)))
    if c["lorentz"]:
        structures.append(td.Structure(
            geometry=td.Box(center=(0, 0, 0), size=(cases.BLOCK_SIDE * n * dl,) * 3),
            medium=td.Lorentz(eps_inf=cases.LORENTZ_EPS_INF, coeffs=[
                (cases.LORENTZ_DELTA_EPS, cases.LORENTZ_F, cases.LORENTZ_GAMMA)])))
    monitors = []
    if c["monitors"]:
        freqs = list(np.asarray(cases.monitor_frequencies()))
        for axis, name in enumerate("xyz"):
            plane = [td.inf] * 3
            plane[axis] = 0
            monitors.append(td.FieldMonitor(center=(0, 0, 0), size=plane, freqs=freqs,
                                            name=f"plane_{name}"))
    edge = td.PML(num_layers=npml) if npml else td.PECBoundary()
    return td.Simulation(
        size=size, grid_spec=td.GridSpec.uniform(dl=dl), structures=structures,
        sources=[td.PointDipole(center=(0, 0, 0), source_time=pulse, polarization="Ez")],
        monitors=monitors, boundary_spec=td.BoundarySpec.all_sides(edge),
        run_time=1e-11, shutoff=0)


def measure(case: str, n: int, repeats: int, seconds: float, kernels) -> dict:
    """Solve one case at one size ``repeats`` times and return its result line."""
    import cupy as cp
    import numpy as np
    import tidy3d as td

    from openem import scene, solver

    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    t0 = time.time()
    sc = scene.from_simulation(simulation(case, n))
    build = time.time() - t0

    def solve(steps: int):
        t = time.time()
        res = solver.run(sc, num_steps=steps, use_shutoff=False, kernels=kernels, verbose=False)
        return res.wall_seconds, time.time() - t - res.wall_seconds

    solve(20)                                            # compiles; not timed
    pilot = 200
    loop, _ = solve(pilot)
    steps = int(min(200_000, max(pilot, round(pilot * seconds / max(loop, 1e-6)))))
    loops, setups = [], []
    for _ in range(repeats):
        loop, setup = solve(steps)
        loops.append(loop)
        setups.append(setup)
    switches = {k: v for k, v in sorted(os.environ.items())
                if k.startswith("OPENEM_") and k not in ("OPENEM_WORK_DIR",)}
    return cases.record(
        "openem", cases.package_version("openem"), case, n, steps, loops,
        grid=[int(v) for v in sc.shape], precision="fp32", dt=float(sc.dt),
        scene_build_s=round(build, 2), setup_and_readout_s=round(float(np.median(setups)), 3),
        device_pool_mb=round(pool.total_bytes() / 2 ** 20), switches=switches,
        tidy3d=td.__version__)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default=",".join(cases.CASES))
    ap.add_argument("--sizes", default=",".join(str(n) for n in cases.SIZES))
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=4.0)
    a = ap.parse_args(argv)

    import cupy as cp

    from openem.device import Kernels

    dev = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(dev.id)
    gpu = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
    kernels = Kernels()
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for case in a.cases.split(","):
        for n in (int(v) for v in a.sizes.split(",")):
            try:
                line = measure(case, n, a.repeats, a.seconds, kernels)
            except Exception as exc:  # a size that does not fit ends the sweep of this case
                line = {"solver": "openem", "case": case, "n": n,
                        "error": f"{type(exc).__name__}: {exc}"[:400]}
            line.update(gpu=gpu, gpu_memory_gb=round(dev.mem_info[1] / 2 ** 30, 1))
            with out.open("a") as fh:
                fh.write(json.dumps(line) + "\n")
            print("BENCH|" + json.dumps(line), flush=True)
            if "error" in line:
                break
    return 0


if __name__ == "__main__":
    sys.exit(main())
