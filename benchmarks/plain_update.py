# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Throughput of the plainest field update: what the card gives a kernel that does nothing else.

    python benchmarks/plain_update.py --out plain.jsonl [--sizes 200,400] [--material-numbers]
                                      [--repeats 5] [--seconds 4]

Two kernels of a dozen lines update the six field components of an ``n**3`` box with perfectly
conducting walls, one thread per cell, the threads in memory order: no absorber, no source, no
tables, one coefficient for the whole grid. They read six arrays and write three in each half
step, the 72 bytes for one cell and step of ``summarize.py``, so their throughput is what the
memory bandwidth of ``stream.py`` turns into when the bytes are those of a field update. A
solver's distance from it is the price of everything else the solver's kernels do.

With ``--material-numbers`` every field component of every cell also reads a four-byte material
number and takes its coefficient from a table, which is how gprMax stores its materials: 96
bytes for one cell and step.

The records have the form of the other runners (case ``vacuum``), so ``summarize.py`` lists
them next to the solvers.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import cases  # noqa: E402

THREADS = 128                 # per block
WARMUP_STEPS = 20
PILOT_STEPS = 200

SOURCE = r"""
#define CELL \
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x; \
    const long long nyz = (long long)n * n, cells = nyz * n; \
    if (id >= cells) return; \
    const int i = id / nyz, r = id % nyz, j = r / n, k = r % n;

extern "C" __global__ void update_h(
    float* __restrict__ Hx, float* __restrict__ Hy, float* __restrict__ Hz,
    const float* __restrict__ Ex, const float* __restrict__ Ey, const float* __restrict__ Ez,
    const unsigned int* __restrict__ number, const float* __restrict__ coefficient,
    const int n, const int numbered)
{
    CELL
    if (i == n - 1 || j == n - 1 || k == n - 1) return;
    float cx = coefficient[0], cy = cx, cz = cx;
    if (numbered) {
        cx = coefficient[number[3 * cells + id]];
        cy = coefficient[number[4 * cells + id]];
        cz = coefficient[number[5 * cells + id]];
    }
    Hx[id] -= cx * ((Ez[id + n] - Ez[id]) - (Ey[id + 1] - Ey[id]));
    Hy[id] -= cy * ((Ex[id + 1] - Ex[id]) - (Ez[id + nyz] - Ez[id]));
    Hz[id] -= cz * ((Ey[id + nyz] - Ey[id]) - (Ex[id + n] - Ex[id]));
}

extern "C" __global__ void update_e(
    float* __restrict__ Ex, float* __restrict__ Ey, float* __restrict__ Ez,
    const float* __restrict__ Hx, const float* __restrict__ Hy, const float* __restrict__ Hz,
    const unsigned int* __restrict__ number, const float* __restrict__ coefficient,
    const int n, const int numbered)
{
    CELL
    if (i == 0 || j == 0 || k == 0) return;
    float cx = coefficient[0], cy = cx, cz = cx;
    if (numbered) {
        cx = coefficient[number[id]];
        cy = coefficient[number[cells + id]];
        cz = coefficient[number[2 * cells + id]];
    }
    Ex[id] += cx * ((Hz[id] - Hz[id - n]) - (Hy[id] - Hy[id - 1]));
    Ey[id] += cy * ((Hx[id] - Hx[id - 1]) - (Hz[id] - Hz[id - nyz]));
    Ez[id] += cz * ((Hy[id] - Hy[id - nyz]) - (Hx[id] - Hx[id - n]));
}
"""


def measure(n: int, numbered: bool, repeats: int, seconds: float, kernels) -> dict:
    """Time the update of an ``n**3`` box ``repeats`` times and return its result line."""
    import cupy as cp

    update_h, update_e = kernels
    cells = n ** 3
    e = [cp.zeros(cells, dtype=cp.float32) for _ in range(3)]
    h = [cp.zeros(cells, dtype=cp.float32) for _ in range(3)]
    e[2][cells // 2 + n // 2] = 1.0                        # something to propagate
    number = cp.zeros(6 * cells if numbered else 1, dtype=cp.uint32)
    coefficient = cp.full(2, 0.5, dtype=cp.float32)        # 0.5 * 0.5 < 1/3: stable
    grid, block = ((cells + THREADS - 1) // THREADS,), (THREADS,)
    tail = (number, coefficient, cp.int32(n), cp.int32(numbered))

    def loop(steps: int) -> float:
        cp.cuda.Device().synchronize()
        start = time.perf_counter()
        for _ in range(steps):
            update_h(grid, block, (*h, *e, *tail))
            update_e(grid, block, (*e, *h, *tail))
        cp.cuda.Device().synchronize()
        return time.perf_counter() - start

    loop(WARMUP_STEPS)                                     # not timed
    steps = int(max(PILOT_STEPS, round(PILOT_STEPS * seconds / max(loop(PILOT_STEPS), 1e-6))))
    timed = [loop(steps) for _ in range(repeats)]
    return cases.record("plain", "source", "vacuum", n, steps, timed, grid=[n, n, n],
                        precision="fp32", material_numbers=numbered,
                        bytes_per_cell_step=96 if numbered else 72)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", default=",".join(str(n) for n in cases.SIZES))
    ap.add_argument("--material-numbers", action="store_true")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=4.0)
    a = ap.parse_args(argv)

    import cupy as cp

    dev = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(dev.id)
    gpu = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
    module = cp.RawModule(code=SOURCE)
    kernels = module.get_function("update_h"), module.get_function("update_e")
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for n in (int(v) for v in a.sizes.split(",")):
        line = measure(n, a.material_numbers, a.repeats, a.seconds, kernels)
        cp.get_default_memory_pool().free_all_blocks()
        line.update(gpu=gpu, gpu_memory_gb=round(dev.mem_info[1] / 2 ** 30, 1))
        with out.open("a") as fh:
            fh.write(json.dumps(line) + "\n")
        print("BENCH|" + json.dumps(line), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
