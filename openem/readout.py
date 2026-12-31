# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Per-step monitor sampling, batched flushing and final readout.

Table construction lives in monitors_setup.py.
"""

from __future__ import annotations

from typing import NamedTuple

import cupy as cp
import numpy as np

from openem import plane_time
from openem.model import COMPONENTS
from openem.results import Phasors


class ComplexField:
    """One component of a complex field kept as two arrays: what is cut out of it is complex."""

    def __init__(self, re, im):
        self.re, self.im = re, im

    def __getitem__(self, at):
        return self.re[at] + 1j * self.im[at]


def _flush_args(m, dftab, stepdev, rem, tail):
    """Common arguments for the tail flush kernels.

    ``tail`` carries the size terms specific to each kind: ``(cells, nf)`` for a box monitor,
    ``(n1, n2, nf)`` for a plane monitor.
    """
    return (m["re"], m["im"], m["snap"], dftab["tab32"],
            m["win_e_dev32"], m["win_h_dev32"], stepdev,
            m["T"], np.int32(rem), m["f0"], dftab["n"],
            dftab["tmod"], *tail)


class FlushKernels(NamedTuple):
    """Handles for the six DFT flush kernels.

    Batch boundaries (every T steps) and the tail batch (the one after the run ends) go through the
    same dispatch, so the whole set travels together. ``box_sm2`` is None when the shared-memory
    tiled variant is switched off, in which case the general shared-memory version is used.
    """

    box: object
    box_sm2: object
    box_pf: object
    box_pf_sub: object
    plane: object
    plane_pf: object


def _flush_box(m, kf: FlushKernels, argsf) -> None:
    """Launch dispatch for flushing one box monitor.

    The variants are the P49 shared-memory tile, the general shared-memory version, the P33
    four-component ``_sub`` version, and the per-point one. A batch boundary and the tail batch
    differ only in the remainder inside ``argsf``; the dispatch itself is the same.
    """
    if m["sm"]:
        if kf.box_sm2 is not None:
            kf.box_sm2(m["launch_sm2"][0], m["launch_sm2"][1],
                       argsf, shared_mem=m["smem2"])
        else:
            kf.box(m["launch_flush"][0], m["launch_flush"][1], argsf)
    elif int(m["ncomp"]) < 6:
        # A four-component surface monitor takes the _sub version; its snap layout is
        # (T, ncomp, cells)
        kf.box_pf_sub(m["launch_pf"][0], m["launch_pf"][1],
                      (*argsf, m["cmap_dev"], m["ncomp"]))
    else:
        kf.box_pf(m["launch_pf"][0], m["launch_pf"][1], argsf)


def _flush_plane(m, kf: FlushKernels, argsf) -> None:
    """Launch dispatch for flushing one plane monitor, shared-memory or per-point.

    Same convention as :func:`_flush_box`.
    """
    if m["sm"]:
        kf.plane(m["launch_fl"][0], m["launch_fl"][1], argsf)
    else:
        kf.plane_pf(m["launch_pf"][0], m["launch_pf"][1], argsf)


def _flush_tail(step, fmons, mons, dftab, stepdev, kf: FlushKernels) -> None:
    """Flush the tail batch: the steps still unaccounted for when a pinned step count is not a
    multiple of T.

    Early termination only lands on multiples of interval, and T divides interval, so an early stop
    falls exactly on a batch boundary with remainder 0 and nothing is launched here. By this point
    ``stepdev`` holds the number of steps actually run (incremented at the end of each step), and
    the kernel uses ``*stp-1`` as the end of the batch.
    """
    for m in fmons:
        _T = int(m["T"])
        if not _T or step % _T == 0:
            continue
        _flush_box(m, kf, _flush_args(m, dftab, stepdev, step % _T,
                                      (m["cells"], m["nf"])))
    for m in mons:
        _T = int(m["T"])
        if not _T or step % _T == 0:
            continue
        _flush_plane(m, kf, _flush_args(m, dftab, stepdev, step % _T,
                                        (m["n1"], m["n2"], m["nf"])))


def _phas6(m):
    """Expand (ncomp, nf, ...) to (6, nf, ...), zero-filling the normal components that P33 skipped.

    Those components are never read anyway. Each component is written **directly** into the real or
    imaginary view of the destination array through a pinned staging buffer. The earlier approach
    assembled the whole complex array on the host and copied it in one go, which moved an extra
    57 GB on the largest scene, measured at 70.6 s.
    """
    cm = m.get("cmap", (0, 1, 2, 3, 4, 5))
    re_d, im_d = m["re"], m["im"]
    out = np.zeros((6,) + re_d.shape[1:], dtype=np.complex128)
    buf = None
    for _s, _c in enumerate(cm):
        for _part, _src in ((out[_c].real, re_d[_s]),
                            (out[_c].imag, im_d[_s])):
            if buf is None or buf.shape != _src.shape:
                _mem = cp.cuda.alloc_pinned_memory(_src.nbytes)
                buf = np.frombuffer(_mem, np.float64,
                                    _src.size).reshape(_src.shape)
            _src.get(out=buf)
            _part[...] = buf
    return out


def _readout(mons, fmons, tmons, ftmons, steps_run, e, h, nz,
             return_fields):
    """Move every monitor buffer back to the host once time stepping has finished.

    Returns ``(phasors, field phasors, time samples, time slot counts, time flux, full fields)``.

    ``filled`` for ``tmons`` is recomputed from the formula: the second shot last happens at
    ``m_ref = steps_run - 1``, and only slots inside [beg, end) and aligned to interval are
    counted. This matches the older host version's step-by-step advance exactly.
    """
    for tm in tmons:
        m_last = min(steps_run - 1, tm["end"] - 1)
        off = m_last - tm["beg"]
        tm["filled"] = 0 if off < 0 else min(tm["slots"], off // tm["iv"] + 1)

    out = {}
    for m in mons:
        out[m["name"]] = Phasors(
            name=m["name"],
            data=cp.asnumpy(m["re"]) + 1j * cp.asnumpy(m["im"]),
            freqs=cp.asnumpy(m["freqs"]),
        )
    fphas = {m["name"]: _phas6(m) for m in fmons}
    tsamp = {tm["name"]: cp.asnumpy(tm["buf"][:, : tm["filled"]])
             for tm in tmons}
    tfill = {tm["name"]: tm["filled"] for tm in tmons}
    ftime = plane_time.readout(ftmons)
    fields = {}
    if return_fields:
        for name, arr in zip(COMPONENTS, (*e, *h)):
            fields[name] = cp.asnumpy(arr[..., :nz])
    return out, fphas, tsamp, tfill, ftime, fields
