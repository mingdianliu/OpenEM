# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Memory bandwidth of the GPU, measured the way the STREAM benchmark does it.

    python benchmarks/stream.py [--out stream.json] [--mib 2048] [--repeats 10]

An explicit time-domain update only reads the fields, does a few multiplications and writes the
fields back, so its speed limit is how fast the card moves bytes between memory and the cores.
This script measures that rate with the four kernels of STREAM and with a pure read and a pure
write, on float32 arrays far larger than any cache:

    copy   a = b              2 arrays      scale  a = s * b          2 arrays
    add    a = b + c          3 arrays      triad  a = b + s * c      3 arrays
    read   sum of b           1 array       write  a = s              1 array

The rate of a kernel is (arrays touched) x (bytes of one array) / (best time). Every thread
handles several elements, a whole number of threads apart, so that the threads of a warp touch
neighbouring elements: with one element per thread the kernels are held back by the number of
threads the card can start, not by the bytes it can move (on an H800, 0.85 TB/s for each array
instead of 3.2 TB/s). A few launch shapes are tried and the best time of each kernel is kept.

Dividing the largest rate by the bytes a solver moves per cell and step gives the highest
throughput that solver could reach on this card (see ``summarize.py``).
"""

from __future__ import annotations

import argparse
import json
import sys

SOURCE = r"""
#define EACH(i) long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x; \
                for (long long i = t; i < n; i += threads)
extern "C" __global__ void copy(const float* b, const float* c, float* a, float s,
                                long long n, long long threads) { EACH(i) a[i] = b[i]; }
extern "C" __global__ void scale(const float* b, const float* c, float* a, float s,
                                 long long n, long long threads) { EACH(i) a[i] = s * b[i]; }
extern "C" __global__ void add(const float* b, const float* c, float* a, float s,
                               long long n, long long threads) { EACH(i) a[i] = b[i] + c[i]; }
extern "C" __global__ void triad(const float* b, const float* c, float* a, float s,
                                 long long n, long long threads) { EACH(i) a[i] = b[i] + s * c[i]; }
extern "C" __global__ void read(const float* b, const float* c, float* a, float s,
                                long long n, long long threads) {
    float sum = 0.f;
    EACH(i) sum += b[i];
    if (sum == s) a[0] = sum;            // keeps the loop from being dropped; never true here
}
extern "C" __global__ void write(const float* b, const float* c, float* a, float s,
                                 long long n, long long threads) { EACH(i) a[i] = s; }
"""

ARRAYS = {"copy": 2, "scale": 2, "add": 3, "triad": 3, "read": 1, "write": 1}
SHAPES = [(per_thread, block) for per_thread in (4, 8, 16) for block in (128, 256)]


def measure(mib: int = 2048, repeats: int = 10) -> dict:
    import cupy as cp
    import numpy as np

    n = mib * 2 ** 20 // 4
    a = cp.zeros(n, dtype=cp.float32)
    b = cp.full(n, 1.5, dtype=cp.float32)
    c = cp.full(n, 2.5, dtype=cp.float32)
    module = cp.RawModule(code=SOURCE)
    out = {}
    for name, arrays in ARRAYS.items():
        kernel = module.get_function(name)
        best = float("inf")
        for per_thread, block in SHAPES:
            grid = -(-n // (per_thread * block))
            args = (b, c, a, np.float32(3.0), np.int64(n), np.int64(grid * block))
            kernel((grid,), (block,), args)              # compiles, and warms the launch up
            cp.cuda.runtime.deviceSynchronize()
            for _ in range(repeats):
                start, end = cp.cuda.Event(), cp.cuda.Event()
                start.record()
                kernel((grid,), (block,), args)
                end.record()
                end.synchronize()
                best = min(best, cp.cuda.get_elapsed_time(start, end) * 1e-3)
        out[name] = round(arrays * n * 4 / best / 1e9, 1)     # GB/s
    dev = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(dev.id)
    name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
    return {"gpu": name, "array_mib": mib, "gb_per_s": out, "best_gb_per_s": max(out.values())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out")
    ap.add_argument("--mib", type=int, default=2048)
    ap.add_argument("--repeats", type=int, default=10)
    a = ap.parse_args(argv)
    result = measure(a.mib, a.repeats)
    print("STREAM|" + json.dumps(result), flush=True)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(result, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
