# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Colocation from native Yee positions onto monitor coordinates. **Imports neither tidy3d nor cupy.**

Kernels store values only at their native Yee positions; colocation happens here. It is a linear
operation and commutes with the DFT, so the order does not matter, and keeping it in Python makes
changing the convention cheap.

Where the convention comes from: `tidy3d/components/data/dataset.py:319` is
``field_data.interp(...)``, xarray's **linear** interpolation. The target coordinates are
``colocation_boundaries`` from ``monitor_data.py:634``, i.e. the primal cell boundaries. A
zero-size dimension is not colocated but snapped to the monitor center.

Array convention: **the three spatial axes are the last three dimensions**; whatever precedes them
may be frequency or time.
"""

from __future__ import annotations

import numpy as np

from openem.cpml import C_0
from openem.grid import YEE_ON_EDGE, Grid

#: Whether each component sits at the cell center along a given axis, as opposed to on the cell
#: boundary. This is :data:`openem.grid.YEE_ON_EDGE` inverted; that table is the single source.
AT_CENTER: dict[str, tuple[bool, bool, bool]] = {
    k: tuple(not v for v in vs) for k, vs in YEE_ON_EDGE.items()   # type: ignore[misc]
}


def sample_coords(
    grid: Grid, origin: tuple[int, int, int], box: tuple[int, int, int], comp: str
) -> list[np.ndarray]:
    """Sample coordinates of this component along all three axes within the storage box, in metres."""
    out = []
    for ax in range(3):
        a = grid.axes[ax]
        base = a.centers if AT_CENTER[comp][ax] else a.edges
        out.append(base[origin[ax]: origin[ax] + box[ax]])
    return out


def _lerp_axis(vals: np.ndarray, src: np.ndarray, dst: np.ndarray, axis: int) -> np.ndarray:
    """Linearly interpolate along ``axis`` from the ``src`` coordinates to ``dst``.

    When src holds a single point, the value is broadcast as a constant.

    Going more than **one sample spacing** beyond ``src`` raises; within that margin the nearest
    endpoint is used.

    The split exists because one kind of overshoot is unavoidable: a ``colocate=True`` monitor asks
    for primal boundaries, and a component that sits at a **cell center** along that axis (Ex along
    x) has its outermost center half a cell inside the outermost boundary. There is no sample to
    interpolate across that half cell, so the nearest value is all there is. "The storage box was
    opened too small" is a different problem entirely: one scene was short by two full cells, got
    silently clamped, and reported a relative difference of 3.2 that looked like an error in
    epsilon.
    """
    if src.size == 1:
        return vals if dst.size == 1 else np.repeat(vals, dst.size, axis=axis)
    span = max(abs(float(src[1] - src[0])), abs(float(src[-1] - src[-2])))
    if dst[0] < src[0] - span or dst[-1] > src[-1] + span:
        raise ValueError(
            f"target coordinates [{dst[0]!r}, {dst[-1]!r}] lie outside the sampled range "
            f"[{src[0]!r}, {src[-1]!r}] by more than one sample spacing ({span!r}): the "
            "storage box is too small, and no extrapolation is done"
        )
    j = np.clip(np.searchsorted(src, dst) - 1, 0, src.size - 2)
    w = (dst - src[j]) / (src[j + 1] - src[j])
    shape = [1] * vals.ndim
    shape[axis] = dst.size
    w = w.reshape(shape)
    return np.take(vals, j, axis=axis) * (1.0 - w) + np.take(vals, j + 1, axis=axis) * w


def interp_to(
    vals: np.ndarray, coords: list[np.ndarray], dst: list[np.ndarray],
    edges: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Linearly interpolate the last three dimensions from ``coords`` to ``dst``.

    Both are lists of three coordinate arrays. With the ``edges`` of the grid, a component that is
    known at the centres of the cells gets to a plane between two edges by way of these edges, as
    in the data of Tidy3D: its colocated fields are those on the edges. (Checked on the tangential
    H of the layered case of its TFSF tutorial: 0.1259 there, 0.1258 this way, 0.1361 straight from
    the centres.)
    """
    first = vals.ndim - 3
    out = vals
    for ax in range(3):
        src, to = coords[ax], dst[ax]
        if edges is not None and to.size == 1 and src.size > 2:
            e = np.asarray(edges[ax], dtype=np.float64)
            i = int(np.clip(np.searchsorted(e, to[0], side="right") - 1, 0, e.size - 2))
            pair = e[i:i + 2]
            if np.abs(src[:, None] - pair).min() > 1e-6 * (pair[1] - pair[0]):
                pair = np.clip(pair, src[0], src[-1])
                out, src = _lerp_axis(out, src, pair, first + ax), pair
        out = _lerp_axis(out, src, to, first + ax)
    return out


def with_neighbours(sc, vals: np.ndarray, coords: list[np.ndarray], origin, targets, freqs=None):
    """``(vals, coords)`` with the samples beyond the ends of the domain where ``targets`` need them.

    At the two ends of a periodic axis the point half a cell away lies in the next period. It is
    the sample at the other end, with the phase that the field gains over a period: that of the
    Bloch vector, or, for a plane wave of a fixed angle (:mod:`openem.tilted`), one that goes with
    the frequency (``freqs``, along the first dimension of ``vals``). Only for a box that covers
    the whole period, as nothing else stores the other end. At a wall the wall says what the sample is
    (:func:`_beyond_walls`).
    """
    first = vals.ndim - 3
    out = list(coords)
    for ax, (axis, x, to) in enumerate(zip(sc.grid.axes, coords, targets)):
        if not axis.is_periodic and axis.n > 1:
            vals, out[ax] = _beyond_walls(axis, vals, x, origin[ax], to, first + ax)
            continue
        if origin[ax] != 0 or x.size != axis.n or x.size == 1:
            continue
        period = float(axis.edges[-1] - axis.edges[0])
        turn = np.exp(2j * np.pi * sc.bloch_k[ax]) if sc.bloch_k[ax] else 1.0
        if getattr(sc, "tilt", None) is not None and sc.tilt.shift[ax]:
            late = sc.tilt.shift[ax] * period / C_0
            turn = np.exp(2j * np.pi * np.asarray(freqs) * late).reshape(-1, *[1] * (vals.ndim - 1))
        tiny = 1e-9 * period
        if np.min(to) < x[0] - tiny:
            before = np.take(vals, [-1], axis=first + ax) * np.conj(turn)
            vals = np.concatenate([before, vals], axis=first + ax)
            out[ax] = np.concatenate([[x[-1] - period], out[ax]])
        if np.max(to) > x[-1] + tiny:
            after = np.take(vals, [out[ax].size - x.size], axis=first + ax) * turn
            vals = np.concatenate([vals, after], axis=first + ax)
            out[ax] = np.concatenate([out[ax], [x[0] + period]])
    return vals, out


def _beyond_walls(axis, vals: np.ndarray, x: np.ndarray, start: int, to, along: int):
    """``(vals, x)`` with the samples that the walls at the ends of ``axis`` stand for. In front of a
    magnetic wall at the low end a component known at the centres of the cells is the negative of its
    image behind it. On a conducting wall at the high end, which has no sample of its own, one known on
    the grid lines is zero."""
    tiny = 1e-9 * float(axis.edges[-1] - axis.edges[0])
    centred = x[0] > axis.edges[start] + tiny
    if centred and start == 0 and axis.boundary_lo == "PMCBoundary" and np.min(to) < x[0] - tiny:
        vals = np.concatenate([-np.take(vals, [0], axis=along), vals], axis=along)
        x = np.concatenate([[2 * axis.edges[0] - x[0]], x])
    elif (not centred and start + x.size == axis.n and axis.boundary_hi == "PECBoundary"
          and np.max(to) > x[-1] + tiny):
        vals = np.concatenate([vals, np.zeros_like(np.take(vals, [0], axis=along))], axis=along)
        x = np.concatenate([x, axis.edges[-1:]])
    return vals, x


def snap_floor(edges, center: float, tol: float) -> float:
    """tidy3d's snapping rule for a zero-thickness axis.

    Take the nearest primal boundary that is **not greater than the center** (``ind_min`` in
    ``discretize_inds`` is the last boundary that is ``<=``), falling back to the nearest one when
    the center is below every boundary. An earlier version used "nearest", which picked a different
    layer than tidy3d whenever the offset exceeded half a cell.

    ``tol`` is the tolerance added to the center when testing ``<=``. It is **passed by the caller
    and deliberately not unified**: scene/projection uses 1e-12 (um) while nb.backend and
    td_readout use 1e-15 (m). All three used to carry their own copy, and forcing one shared
    tolerance would switch to a different layer in edge cases.

    ``edges`` is ascending. Verified case by case against all three older spellings.
    """
    e = np.asarray(edges, dtype=np.float64)
    t0 = float(center) + tol
    below = e[e <= t0]
    return float(below[-1]) if below.size else float(e[int(np.argmin(np.abs(e - t0)))])


def at_point(
    vals: np.ndarray,
    coords: list[np.ndarray],
    target: tuple[float, float, float],
    mode: str = "interp",
) -> np.ndarray:
    """Take a single spatial point, collapsing the last three dimensions.

    Only tests/test_timemonitor.py uses this at present.

    Args:
        mode: ``"interp"`` trilinearly interpolates to the exact point; ``"snap"`` takes the
            nearest Yee point. **Measurement settled on interp**: on a resonance-finding case the
            interpolated ratios all sat on 1 with 6 of 7 points within 5e-3, while snapping
            scattered between 0.935 and 1.150. ``snap`` is kept for reproducing that comparison.
    """
    if mode not in ("interp", "snap"):
        raise ValueError(f"mode must be interp or snap, got {mode!r}")
    first = vals.ndim - 3
    out = vals
    for ax in range(3):
        c, x = coords[ax], float(target[ax])
        a = first + ax
        if mode == "snap" or c.size == 1:
            out = np.take(out, [int(np.argmin(np.abs(c - x)))], axis=a)
        else:
            out = _lerp_axis(out, c, np.array([x]), a)
    return out.reshape(out.shape[:first])
