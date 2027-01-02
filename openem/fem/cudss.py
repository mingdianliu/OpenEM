# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The direct solver cuDSS of NVIDIA for sparse matrices, called through its C interface.

cuDSS is not a part of OpenEM: ``pip install nvidia-cudss-cu12`` (or ``-cu13``) brings it
(https://developer.nvidia.com/cudss). :class:`CuDSS` factors the matrix in single precision, which takes
half of the memory and, on GPUs with little double precision, a small part of the time, and solves for the
residual in double precision until the solution is as good as one in double precision
(E. Carson and N. J. Higham, SIAM J. Sci. Comput. 40, A817 (2018)). Where that does not converge the
matrix is factored again in double precision.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import glob
import os
import site
import sys
from contextlib import contextmanager
from functools import lru_cache

import cupy as cp
import numpy as np

from openem.fem.linear import AIM, RESIDUAL, corrected, with_more

# cudss_data_types.h and library_types.h of version 1
ANALYSIS, FACTORIZATION, REFACTORIZATION, SOLVE = 3, 4, 8, 1008
FLOAT_COMPLEX, DOUBLE_COMPLEX, INT = 4, 5, 10
GENERAL, SYMMETRIC, FULL, UPPER, FROM_ZERO, BY_COLUMNS = 0, 1, 0, 2, 0, 0
HOST_THREADS = 14
#: CPU threads for the analysis, at most
THREADS = 8
FAILURES = ("", "it was not initialized", "the memory of the GPU does not suffice", "an argument is wrong",
            "this is not supported", "the execution failed", "an internal error", "the refinement failed")
#: What helps where the memory of the GPU does not suffice
LESS = ('Use fewer elements (a smaller "edges" or a "finest" takes them from the sharp edges of metals, '
        "where most of them are), a lower order, or a GPU with more memory")


def _version_1(lib: ctypes.CDLL, place: str) -> ctypes.CDLL:
    version = ctypes.c_int()
    lib.cudssGetProperty(0, ctypes.byref(version))
    if version.value != 1:
        raise ImportError(f"openem.fem needs version 1 of cuDSS, and {place} is version {version.value}: "
                          "install it with  pip install -U nvidia-cudss-cu12")
    return lib


@lru_cache(maxsize=1)
def library() -> ctypes.CDLL:
    """The library: the one that ``OPENEM_CUDSS`` names, or else the one among the packages of Python or
    where the system looks."""
    named = os.environ.get("OPENEM_CUDSS")
    if named:
        return _version_1(ctypes.CDLL(named), named)         # an OSError says what is wrong with it
    places = []
    for folder in {*site.getsitepackages(), site.getusersitepackages(), *sys.path}:
        here = os.path.join(glob.escape(folder or "."), "nvidia", "cu*", "lib", "libcudss.so*")
        places += sorted(glob.glob(here))
    places += [ctypes.util.find_library("cudss"), "libcudss.so.1", "libcudss.so"]
    for place in filter(None, places):
        try:
            lib = ctypes.CDLL(place)
        except OSError:
            continue
        return _version_1(lib, place)
    raise ImportError("the finite elements need cuDSS on a GPU, which was not found: install it with  "
                      "pip install nvidia-cudss-cu12  (or -cu13, as CUDA is), or give the full name of "
                      "libcudss.so in the variable OPENEM_CUDSS")


@lru_cache(maxsize=1)
def _threads() -> bytes | None:
    """The part of cuDSS that lets its analysis, which runs on the CPU, use several threads: it comes with the
    library and lies beside it. None without it, or without the OpenMP of GCC that it needs."""
    beside = os.path.join(os.path.dirname(library()._name), "libcudss_mtlayer_gomp.so")
    for place in (beside, beside + ".1"):
        try:
            ctypes.CDLL(place)
        except OSError:
            continue
        return place.encode()
    return None


def _call(name: str, *args) -> None:
    status = getattr(library(), name)(*args)
    if status:
        reason = FAILURES[status] if status < len(FAILURES) else "an unknown error"
        raise RuntimeError(f"cuDSS: {reason} ({name}, status {status})" + (
            f". {LESS}" if status == 2 else ""))


@contextmanager
def _says_what_helps():
    """Where CuPy finds no memory on the GPU, say so as for cuDSS."""
    try:
        yield
    except cp.cuda.memory.OutOfMemoryError as error:
        raise RuntimeError(f"the memory of the GPU does not suffice ({error}). {LESS}") from error


class _Factors:
    """One matrix with its factors in one precision."""

    def __init__(self, pattern, single: bool):
        self.pattern = pattern
        self.kind, self.type = (FLOAT_COMPLEX, np.complex64) if single else (DOUBLE_COMPLEX, np.complex128)
        # both halves where they differ
        self.source, columns, start = pattern.whole() if pattern.mirrored else (
            slice(None), pattern.columns, pattern.start)
        self.values = cp.zeros(len(columns), dtype=self.type)
        self.handle, self.config, self.data, self.matrix = (ctypes.c_void_p() for _ in range(4))
        ref, long = ctypes.byref, ctypes.c_int64
        _call("cudssCreate", ref(self.handle))
        _call("cudssConfigCreate", ref(self.config))
        _call("cudssDataCreate", self.handle, ref(self.data))
        if _threads():
            count = ctypes.c_int(min(THREADS, os.cpu_count() or 1))
            _call("cudssSetThreadingLayer", self.handle, _threads())
            _call("cudssConfigSet", self.config, HOST_THREADS, ref(count), ctypes.c_size_t(4))
        _call("cudssMatrixCreateCsr", ref(self.matrix), long(pattern.size), long(pattern.size),
              long(len(columns)), self._at(start), None, self._at(columns), self._at(self.values),
              INT, INT, self.kind, *((GENERAL, FULL) if pattern.mirrored else (SYMMETRIC, UPPER)), FROM_ZERO)
        self.done = False

    @staticmethod
    def _at(array) -> ctypes.c_void_p:
        return ctypes.c_void_p(array.data.ptr)

    def _run(self, phase: int, solution=None, sides=None) -> None:
        _call("cudssExecute", self.handle, phase, self.config, self.data, self.matrix, solution, sides)

    def factor(self, values) -> None:
        self.values[...] = values[self.source]
        cp.cuda.get_current_stream().synchronize()
        cp.get_default_memory_pool().free_all_blocks()       # cuDSS takes its memory from the GPU itself
        if not self.done:
            self._run(ANALYSIS)
        self._run(REFACTORIZATION if self.done else FACTORIZATION)
        self.done = True

    def solve(self, sides):
        """For ``(unknowns, sides)``."""
        b = cp.asfortranarray(sides.astype(self.type))
        x = cp.zeros_like(b)
        dense = []
        for a in (x, b):
            matrix = ctypes.c_void_p()
            _call("cudssMatrixCreateDn", ctypes.byref(matrix), *(ctypes.c_int64(n) for n in (
                a.shape[0], a.shape[1], a.shape[0])), self._at(a), self.kind, BY_COLUMNS)
            dense.append(matrix)
        cp.cuda.get_current_stream().synchronize()
        try:
            self._run(SOLVE, *dense)
            cp.cuda.get_current_stream().synchronize()
        finally:
            for matrix in dense:
                _call("cudssMatrixDestroy", matrix)
        return x

    def free(self) -> None:
        if self.handle:
            _call("cudssMatrixDestroy", self.matrix)
            _call("cudssDataDestroy", self.handle, self.data)
            _call("cudssConfigDestroy", self.config)
            _call("cudssDestroy", self.handle)
            self.handle = None

    def __del__(self):
        if sys is not None and not sys.is_finalizing():
            self.free()


class CuDSS:
    """Factor once, solve for many right-hand sides.

    Attributes:
        residual, solves: How good the last solution is, and how many solves it took
            (:func:`openem.fem.linear.corrected`).
        single: Whether the factors are in single precision. It turns False by itself, for good, where the
            solution does not reach :data:`openem.fem.linear.RESIDUAL`: with some elements thousands of times
            smaller than others.
    """

    def __init__(self, pattern, single: bool = True):
        self.pattern, self.single, self.factors = pattern, single, None
        self.residual, self.solves = 0.0, 0

    @_says_what_helps()
    def factor(self, values) -> None:
        # rows and columns scaled to entries of about 1, which single precision needs most
        self.scale, self.values = self.pattern.scaled(values)
        self.times = self.pattern.product(self.values)
        if self.factors is None:
            self.factors = _Factors(self.pattern, self.single)
        self.factors.factor(self.values)

    @_says_what_helps()
    def solve(self, sides, more: tuple | None = None, aim: float = AIM) -> np.ndarray:
        scale, how = self.scale[:, None], (self.factors.solve, self.times)
        if more is not None:
            how = with_more(*how, cp.asarray(more[0]) * scale, more[1], cp)
        x, self.residual, self.solves = corrected(*how, cp.asarray(sides) * scale, cp, aim)
        if self.single and not self.residual < RESIDUAL:
            self.factors.free()
            self.single, self.factors = False, _Factors(self.pattern, False)
            self.factors.factor(self.values)
            return self.solve(sides, more, aim)
        return (x * scale).get()
