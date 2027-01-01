# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The matrix of the elements on a GPU, with the kernels of ``kernels/fem.cu``."""

from __future__ import annotations

from functools import lru_cache

import cupy as cp
import numpy as np

from openem.device import Kernels
from openem.fem import assembly

#: Threads of one block: in fem_curved those that share an element
THREADS = 64


@lru_cache(maxsize=1)
def kernels() -> Kernels:
    # without -use_fast_math: the curls of a gradient must cancel to the last digits
    return Kernels(("-std=c++17",), "fem.cu")


class Cells(assembly.Cells):
    """:class:`openem.fem.assembly.Cells` whose matrix is worked out and kept on the GPU."""

    def __init__(self, *args):
        super().__init__(*args)
        points = self.kind.order + 1
        w, shapes, slopes, values, curls = assembly.sampled(3, self.kind, points)
        both = np.concatenate([curls, values], axis=2).transpose(1, 0, 2)
        self.rule = [cp.asarray(np.ascontiguousarray(a)) for a in (w, shapes, slopes, both)]
        self.points = len(w)
        self.pairs = cp.asarray(assembly.pairs(self.kind).astype(np.int32))
        self.table = cp.asarray(assembly.table(self.kind, True))
        self.on_gpu = [cp.asarray(a) for a in (self.nodes, self.cells.astype(np.int32),
                                               self.rows.astype(np.int32), self.bodies.astype(np.int32))]
        self.parts = [(name, cp.asarray(which.astype(np.int32))) for name, which in self.sets if len(which)]

    def summed(self, c, t):
        c, t = cp.asarray(c), cp.asarray(t)
        return cp.asnumpy(c.real @ t + 1j * (c.imag @ t))

    def values(self, k, v, e, layers=None):
        """As :meth:`openem.fem.assembly.Cells.values`, a cupy array."""
        a, b = assembly.ENTRIES.T
        v, e = (cp.asarray(np.ascontiguousarray(t[:, a, b], dtype=np.complex128)) for t in (v, e))
        out = cp.zeros(len(self.pattern.columns) + 1, dtype=np.complex128)
        start, columns, functions = self.pattern.start, self.pattern.columns, np.int32(self.rows.shape[1])
        for name, which in self.parts:
            first = (np.int32(len(which)), which, *self.on_gpu, v, e, np.float64(k * k), functions)
            if name == "flat":
                kernels()["fem_flat"](((len(which) + THREADS - 1) // THREADS,), (THREADS,),
                                      (*first, self.table, start, columns, out))
                continue
            box, depth, strength = np.zeros((2, 3)), 1.0, 0.0
            if name == "matched":
                box, depth, strength = np.array([layers.low, layers.high]), layers.depth, layers.strength
            low, high = cp.asarray(box, dtype=np.float64)
            kernels()["fem_curved"]((len(which),), (THREADS,), (
                *first, np.int32(self.points), *self.rule, self.pairs, low, high, np.float64(depth),
                np.complex128(strength), start, columns, out))
        return out
