# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A graded rectilinear mesh generator.

One axis at a time, the generator turns a description of what the grid has to resolve into the
positions of the grid lines:

- **fixed lines**: positions a grid line must sit on, such as the faces of a box or the plane of a
  metal sheet. A field component then sits exactly on the interface, and a thin sheet does not fall
  between two lines.
- **intervals with a largest step**: inside ``[lo, hi]`` no cell may be longer than ``step``. One
  interval per structure carries the wavelength in its medium divided by the cells per wavelength;
  a thin layer or a narrow strip adds one that asks for a minimum number of cells across it.
- **a grading target**: neighbouring cells should differ in length by no more than the factor
  ``grading`` (1.4 by default), because an abrupt change of step reflects waves numerically.
- **edges of thin conductors**: the field is singular at the edge of a conducting sheet, and a
  sheet that ends on a grid line behaves as if it reached about a third of a cell further. Where
  a :class:`Region` marks a face as such an edge, the grid line sits a third of the local cell
  inside the conductor and the next one two thirds outside (the one-third rule of time-domain
  meshing), so the sheet acts with its true size. See :func:`_edge_lines` for when an edge keeps
  a line on itself instead.

The result is the list of line positions. :func:`grid_lines` does the three axes at once from a
list of :class:`Region` boxes. Nothing here knows about Tidy3D; ``scene/meshing.py`` collects the
regions from a simulation and hands the lines back as an explicit grid.

Algorithm, per axis:

1. The fixed lines and the ends of the intervals split the axis into segments; lines closer than
   the smallest allowed cell are merged first.
2. Each segment gets the smallest step among the intervals that cover it.
3. A fine segment limits its neighbours: starting next to a cell of size ``d``, a segment of
   length ``L`` cannot reach cells larger than ``d + L (g - 1) / g`` without breaking the grading.
   Two sweeps over the segments propagate this limit.
4. The segments are filled from the finest to the coarsest. Each one starts and ends with cells
   no larger than ``g`` times the neighbouring cell that already exists, grows geometrically
   towards a plateau, and uses the fewest cells that fit; the plateau is then lowered until the
   cells add up to the segment exactly.

The grading is a target, not a guarantee: two fixed lines a little further apart than one cell
leave no room for a compliant cell. :func:`quality` reports what was achieved.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["AxisSpec", "GAP_CELLS_MAX", "MeshError", "Region", "axis_lines", "crowded_edges",
           "edge_reach", "gap_cell", "gap_cells", "gap_normal_limit", "grid_lines", "normal_cell",
           "quality", "report"]

#: A gap between two conducting sheets of one plane (two coupled lines, a slot) that takes more
#: cells than this is wide: its edges do not need a common rule. ``scene/meshing.py`` applies it.
GAP_CELLS_MAX = 6
#: The power in the law of :func:`edge_reach`.
EDGE_POWER = 2.25
#: Largest part of an edge cell that may lie inside the sheet, see :func:`gap_cell`.
INSET_MAX = 0.45


def edge_reach(across: float, normal: float) -> float:
    """How far a thin conducting sheet that ends on a grid line acts beyond that line.

    Args:
        across: Length of the cell that follows the last line of the sheet, across the edge.
        normal: Thickness of the cells on either side of the plane of the sheet; where the two
            sides differ, :func:`normal_cell` of them.

    The reach is ``0.25 (across^p + normal^p)^(1/p)`` with ``p = 9/4``: a third of the cell when
    the cell is square, which is the one-third rule, and a quarter of the longer side when the
    cell is far from square. The law is a fit to the static limit of the scheme (the node
    potentials of the grid, with the nodes of the sheet held fixed) and holds within 7 % for
    side ratios from 1/5 to 16, cells above the sheet from half to three times as thick as
    those below, and substrate permittivities from 1 to 10; ``validation/edge_reach.py`` repeats
    the fit. The one-third rule therefore places an edge correctly only where the cells at the
    edge are about square: where the cells normal to the sheet are the thicker ones the sheet
    acts wider than drawn.
    """
    return 0.25 * (across ** EDGE_POWER + normal ** EDGE_POWER) ** (1.0 / EDGE_POWER)


def normal_cell(below: float, above: float, eps_below: float = 1.0, eps_above: float = 1.0) -> float:
    """The cell thickness that :func:`edge_reach` takes for a sheet with cells ``below`` and
    ``above`` it in media of relative permittivity ``eps_below`` and ``eps_above``: the mean of
    the two with the power of the law, weighted with the permittivities (the field of a strip on
    a dense substrate lives in the substrate, so its cells count for more)."""
    mean = ((eps_below * below ** EDGE_POWER + eps_above * above ** EDGE_POWER)
            / (eps_below + eps_above))
    return float(mean ** (1.0 / EDGE_POWER))


def gap_cells(gap: float, normal: float, across: float) -> int:
    """Number of equal cells for a gap between two sheets of one plane, or 0 for a gap that is
    wide against the cells at its edges.

    Args:
        gap: Width of the gap.
        normal: Thickness of the cells normal to the sheets, see :func:`normal_cell`.
        across: Length of the cells that the sheets have at the two edges without a rule for
            the gap.

    The gap takes as few cells as keep them no longer than ``across``, but never cells shorter
    than ``normal``: the one-third rule and :func:`edge_reach` place an edge correctly only in
    a cell that is about square or flat, not in one that is thin against the cells normal to the
    sheet. At least 2, the two cells that hold the edges. A gap that takes more than
    :data:`GAP_CELLS_MAX` cells of length ``across`` has room for the one-third rule at either
    edge and needs no rule of its own.
    """
    wanted = int(np.ceil(gap / across + 2.0 / 3.0 - 1e-9))
    if wanted > GAP_CELLS_MAX:
        return 0
    square = int(np.floor(gap / normal + 2.0 / 3.0 + 1e-9))
    return max(2, min(wanted, square))


def gap_normal_limit(gap: float, count: int) -> float:
    """Thickest cells normal to the sheets with which a gap still takes ``count`` cells that
    hold its edges where :func:`edge_reach` puts them, see :func:`gap_cell`."""
    cell = gap / (count - 2.0 * INSET_MAX)
    return float(cell * ((4.0 * INSET_MAX) ** EDGE_POWER - 1.0) ** (1.0 / EDGE_POWER))


def gap_cell(gap: float, count: int, normal: float) -> tuple[int, float, float]:
    """Equal cells across a gap between two sheets of one plane, with the two outer ones holding
    the edges where :func:`edge_reach` puts them.

    The cells run from ``inset`` inside one sheet to ``inset`` inside the other, where ``inset``
    is the reach of an edge in a cell of this length: ``count * cell - 2 * inset = gap``. A
    sheet holds the field points that lie inside it, so the line inside a sheet has to stay
    nearer to the edge than the middle of its cell: ``inset`` is at most :data:`INSET_MAX` of
    the cell. That limits how many cells a gap takes while the cells normal to the sheets are
    thick, and ``count`` is lowered to what fits. With two cells left and the limit still in the
    way (the cells normal to the sheets are thicker than about 1.4 gaps) the edges are placed as
    far inside as the limit allows; the sheets then act wider than drawn and the gap narrower.

    Returns:
        ``(count, cell, inset)``.
    """
    count = max(2, int(count))
    while True:
        lo, hi = gap / count, (gap + normal) / (count - 0.7)     # the root lies between these
        for _ in range(60):
            cell = 0.5 * (lo + hi)
            if count * cell - 2.0 * edge_reach(cell, normal) < gap:
                lo = cell
            else:
                hi = cell
        inset = edge_reach(cell, normal)
        if inset <= INSET_MAX * cell:
            return count, float(cell), float(inset)
        if count == 2:
            cell = gap / (count - 2.0 * INSET_MAX)
            return count, float(cell), float(INSET_MAX * cell)
        count -= 1


class MeshError(ValueError):
    """The description cannot be meshed (empty axis, non-positive step, too many cells)."""


@dataclass
class AxisSpec:
    """What the grid lines of one axis have to satisfy.

    Attributes:
        lo, hi: The two ends of the axis. Both always carry a grid line.
        max_step: Largest cell anywhere on the axis.
        intervals: ``(lo, hi, step)`` triples; cells inside ``[lo, hi]`` are at most ``step`` long.
        fixed: Positions that must carry a grid line.
        whole: ``(lo, hi)`` pairs of fixed positions with one cell between them, whatever the
            cells beside it are: the cells that hold the edge of a conducting sheet. A line
            inside such a cell would move the edge.
        grading: Target for the largest ratio between neighbouring cells, at least 1.
        min_step: Lines closer than this are merged into one, and no interval can ask for cells
            shorter than this. Protects the time step from accidental slivers.
        max_cells: Refuse to produce more cells than this.
    """

    lo: float
    hi: float
    max_step: float
    intervals: list = None
    fixed: list = None
    grading: float = 1.4
    min_step: float = 0.0
    max_cells: int = 20000
    whole: list = None

    def __post_init__(self) -> None:
        self.intervals = [(float(a), float(b), float(s)) for a, b, s in (self.intervals or [])]
        self.fixed = [float(p) for p in (self.fixed or [])]
        self.whole = [(float(a), float(b)) for a, b in (self.whole or [])]
        if not self.hi > self.lo:
            raise MeshError(f"empty axis: lo = {self.lo}, hi = {self.hi}")
        if not self.max_step > 0:
            raise MeshError(f"max_step must be positive, got {self.max_step}")
        if self.grading < 1.0:
            raise MeshError(f"grading must be at least 1, got {self.grading}")
        for a, b, step in self.intervals:
            if not step > 0:
                raise MeshError(f"interval [{a}, {b}] asks for a non-positive step {step}")


def _breakpoints(spec: AxisSpec) -> np.ndarray:
    """Segment ends: the two ends of the axis, the fixed lines and the ends of the intervals,
    with points closer than ``min_step`` merged.

    A fixed line wins over the end of an interval, and the ends of the axis win over everything.
    """
    span = spec.hi - spec.lo
    tol = max(spec.min_step, 1e-9 * span)
    cand = [(p, 0) for p in spec.fixed]
    for a, b, _ in spec.intervals:
        cand += [(a, 1), (b, 1)]
    cand = sorted((p, rank) for p, rank in cand if spec.lo + tol <= p <= spec.hi - tol)
    kept: list = []                       # (position, rank)
    for p, rank in cand:
        if kept and p - kept[-1][0] < tol:
            if rank < kept[-1][1]:
                kept[-1] = (p, rank)      # a fixed line replaces a nearby interval end
            continue
        kept.append((p, rank))
    return np.asarray([spec.lo] + [p for p, _ in kept] + [spec.hi], dtype=np.float64)


def _segment_steps(spec: AxisSpec, pts: np.ndarray) -> np.ndarray:
    """Largest cell allowed inside each segment: the smallest step among the intervals that cover
    its midpoint."""
    mid = 0.5 * (pts[1:] + pts[:-1])
    step = np.full(mid.size, float(spec.max_step))
    for a, b, s in spec.intervals:
        step[(mid > a) & (mid < b)] = np.minimum(step[(mid > a) & (mid < b)], s)
    if spec.min_step > 0:
        step = np.maximum(step, spec.min_step)
    return step


def _reach(d: float, length: float, g: float) -> float:
    """Largest cell a segment of ``length`` can hold when it starts next to a cell of size ``d``
    and grows by the factor ``g`` per cell."""
    if length <= g * d:
        return length
    return d + length * (g - 1.0) / g


def _fill(length: float, first_max: float, last_max: float, d_max: float, g: float) -> np.ndarray:
    """Cell lengths that fill ``length`` exactly with the fewest cells such that the first is at
    most ``first_max``, the last at most ``last_max``, none exceeds ``d_max`` and neighbours grow
    by at most ``g``: geometric ramps from both ends up to a plateau."""
    d_max = min(d_max, length)
    n = max(1, int(np.ceil(length / d_max - 1e-9)))
    while True:
        i = np.minimum(np.arange(n, dtype=np.float64), 400.0)
        j = np.minimum(np.arange(n - 1, -1, -1, dtype=np.float64), 400.0)
        with np.errstate(over="ignore", invalid="ignore"):
            cap = np.minimum(d_max, np.minimum(first_max * g ** i, last_max * g ** j))
        total = float(cap.sum())
        if total >= length * (1.0 - 1e-12):
            break
        n += max(1, int((length - total) / d_max))
    # lower the plateau until the cells add up to the length (the ramps stay as they are)
    lo, hi = 0.0, float(cap.max())
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(np.minimum(mid, cap).sum()) < length:
            lo = mid
        else:
            hi = mid
    cells = np.minimum(hi, cap)
    return cells * (length / float(cells.sum()))


def axis_lines(spec: AxisSpec) -> np.ndarray:
    """Positions of the grid lines of one axis, increasing, from ``spec.lo`` to ``spec.hi``.

    Raises:
        MeshError: the description needs more than ``spec.max_cells`` cells.
    """
    pts = _breakpoints(spec)
    nseg = pts.size - 1
    seg_len = np.diff(pts)
    g = float(spec.grading)
    eff = np.minimum(_segment_steps(spec, pts), seg_len)
    tol = max(spec.min_step, 1e-9 * (spec.hi - spec.lo))
    whole = np.zeros(nseg, dtype=bool)
    for a, b in spec.whole:
        i = int(np.argmin(np.abs(pts[:-1] - a)))
        whole[i] = abs(pts[i] - a) <= tol and abs(pts[i + 1] - b) <= tol
    eff[whole] = seg_len[whole]
    if g > 1.0 + 1e-9:
        for i in range(1, nseg):
            if not whole[i]:
                eff[i] = min(eff[i], _reach(eff[i - 1], seg_len[i], g))
        for i in range(nseg - 2, -1, -1):
            if not whole[i]:
                eff[i] = min(eff[i], _reach(eff[i + 1], seg_len[i], g))
    else:
        g = 1.0
    estimate = float(np.sum(seg_len / eff))
    if estimate > spec.max_cells:
        raise MeshError(
            f"the axis from {spec.lo:g} to {spec.hi:g} needs about {estimate:.0f} cells, more "
            f"than the limit of {spec.max_cells}; the smallest feature is too small for the size "
            "of the domain")
    cells: list = [None] * nseg
    for i in np.argsort(eff, kind="stable"):
        first_max = g * cells[i - 1][-1] if i > 0 and cells[i - 1] is not None else np.inf
        last_max = g * cells[i + 1][0] if i < nseg - 1 and cells[i + 1] is not None else np.inf
        if g == 1.0:
            # no grading: every segment is uniform at its own step
            first_max = last_max = np.inf
        if whole[i]:
            cells[i] = np.array([float(seg_len[i])])
            continue
        cells[i] = _fill(float(seg_len[i]), float(first_max), float(last_max), float(eff[i]), g)
    sizes = np.concatenate(cells)
    if sizes.size > spec.max_cells:
        raise MeshError(
            f"the axis from {spec.lo:g} to {spec.hi:g} needs {sizes.size} cells, more than the "
            f"limit of {spec.max_cells}")
    lines = np.concatenate([[pts[0]], pts[0] + np.cumsum(sizes)])
    # put the segment ends back exactly (the running sum drifts by rounding)
    pos = 0
    for i in range(nseg):
        pos += cells[i].size
        lines[pos] = pts[i + 1]
    return lines


def quality(lines: np.ndarray) -> dict:
    """Numbers that describe a set of grid lines: cell count, smallest and largest cell, and the
    largest ratio between neighbouring cells."""
    d = np.diff(np.asarray(lines, dtype=np.float64))
    if d.size == 0 or np.any(d <= 0):
        raise MeshError("grid lines must be strictly increasing")
    ratio = float(np.max(np.maximum(d[1:] / d[:-1], d[:-1] / d[1:]))) if d.size > 1 else 1.0
    return {"cells": int(d.size), "min_step": float(d.min()), "max_step": float(d.max()),
            "max_ratio": ratio}


def _triple(value, cast=float) -> tuple:
    """One value for all three axes, or one per axis."""
    if np.ndim(value) == 0:
        return (cast(value),) * 3
    if len(value) != 3:
        raise MeshError(f"expected one value or three, got {value!r}")
    return tuple(cast(v) for v in value)


def _faces(value) -> tuple:
    """A flag for each of the six faces as three ``(low, high)`` pairs, from one flag for all of
    them, one per axis, or one pair per axis."""
    if not isinstance(value, (list, tuple, np.ndarray)):
        return ((bool(value),) * 2,) * 3
    if len(value) != 3:
        raise MeshError(f"expected one flag, three, or three (low, high) pairs, got {value!r}")
    out = []
    for v in value:
        if not isinstance(v, (list, tuple, np.ndarray)):
            out.append((bool(v),) * 2)
        elif len(v) == 2:
            out.append((bool(v[0]), bool(v[1])))
        else:
            raise MeshError(f"expected a flag or a (low, high) pair, got {v!r}")
    return tuple(out)


@dataclass
class Region:
    """A box-shaped part of space that the grid has to resolve.

    Attributes:
        lo, hi: The two corners. An infinite value reaches to the end of the domain; equal values
            along an axis make a sheet, which only asks for a grid line in its plane.
        step: Largest cell inside, one number or one per axis. None asks for nothing, which suits
            a metal body: no field lives inside it.
        cells: Least number of cells across the region along each axis, one number or one per
            axis; 0 asks for nothing. A thin substrate or a narrow strip uses this.
        snap: Whether grid lines sit on the faces of the region: one flag, one per axis, or a
            ``(low face, high face)`` pair per axis.
        conductor: A conducting body or sheet. The lines on its faces are never given up to make
            room for the edge of another conductor (see ``edge``).
        edge: Which faces are free edges of a thin conductor, where the one-third rule applies
            instead of a line on the face; given like ``snap``. Ignored along an axis without
            extent.
        edge_cell: For the open strip between two conducting sheets: ``(axis, cell, inset)``.
            The two faces of the region along ``axis`` are the edges of the sheets, and each is
            held by a cell ``cell`` long that begins ``inset`` inside its sheet, in place of
            what the one-third rule would make of the cells around.
        yields: Its free edges give way to those of other regions. Where two are too close for the
            one-third rule, only this one goes without it.
        hides: What this region does to the ones before it in the list, along every axis on which
            it has a finite ``step`` and as far as it reaches there: ``""`` nothing, the smaller
            step counts; ``"covered"`` its step takes the place of that of the regions it covers
            along the two other axes, and their lines are given up unless they are conductors;
            ``"all"`` the same with every region.
        name: Shown in error messages.
    """

    lo: tuple
    hi: tuple
    step: object = None
    cells: object = 0
    snap: object = True
    conductor: bool = False
    edge: object = False
    edge_cell: tuple | None = None
    yields: bool = False
    hides: str = ""
    name: str = ""

    def __post_init__(self) -> None:
        self.lo, self.hi = _triple(self.lo), _triple(self.hi)
        if any(b < a for a, b in zip(self.lo, self.hi)):
            raise MeshError(f"region {self.name!r}: a corner of hi lies below lo")
        self.step = None if self.step is None else _triple(self.step)
        self.cells = _triple(self.cells, int)
        self.snap = _faces(self.snap)
        self.edge = _faces(self.edge)
        if self.step is not None and not all(v > 0 for v in self.step):
            raise MeshError(f"region {self.name!r} asks for a non-positive step")


def _step_at(pos: float, intervals: list, max_step: float, tol: float) -> float:
    """Largest cell allowed at ``pos``: the smallest step among the intervals that contain it,
    their ends and what lies within ``tol`` of these included. A face at the end of an interval may
    differ from it in the last digit."""
    return min([max_step] + [s for a, b, s in intervals if a - tol <= pos <= b + tol])


def _edge_lines(edges: list, intervals: list, lines: list, lo: float, hi: float, max_step: float,
                min_step: float, held: list = (),
                crowded: list | None = None, yields: set = frozenset()) -> tuple[list, list, list]:
    """Apply the one-third rule to the free edges of thin conductors on one axis.

    For an edge at ``e`` with the conductor on one side and a local step ``d`` (the largest cell
    allowed at ``e``), the rule replaces the grid line on the edge by one at ``d / 3`` inside the
    conductor and one at ``2 d / 3`` outside; the cell between the two holds the edge at a third
    of its length.

    An edge keeps a grid line on itself, as a conductor face does, when the rule has no room. Its
    cell needs half a local step of clearance, so that the rule never squeezes a sliver of a cell
    between two lines. The edge keeps its line when

    - its cell would reach outside the axis or end closer than that to an end of the axis;
    - a line that cannot be given up lies inside its cell or closer than that to it (the plane of
      another sheet, the face of another conductor, a port): the edge is then not a free knife
      edge, or the geometry there is finer than the cell and is resolved as drawn;
    - its cell overlaps the cell of another edge, or comes closer than that to it, without being
      the same cell or sharing a line with it (a slot or a strip narrower than the cells around).

    Args:
        edges: ``(position, side)`` with side +1 when the conductor lies above the position.
        intervals: ``(lo, hi, step)`` triples of the axis.
        lines: ``(position, firm)`` pairs; a firm line cannot be given up.
        held: ``(position, cell, inset)`` for the edges whose cell is given (the edges of a gap,
            see :attr:`Region.edge_cell`): the cell is ``cell`` long and begins ``inset`` inside
            the conductor.
        crowded: A list that receives one entry for every edge that keeps its line because of
            another edge (the third case above, or the line that such an edge has kept):
            ``(position, side, step, given)`` of the edge followed by the same four of the other
            one: the step is the length of the cell the edge was to get, and ``given`` says
            whether that cell came with ``held``.
        yields: Those of the ``edges`` that give way to the others: of two that are too close only this
            one keeps its line, and nothing is said of it (:attr:`Region.yields`).

    Returns:
        ``(fixed, intervals, cells)``: the positions that carry a grid line, the intervals with
        the ends that fell inside an edge cell (or its clearance) moved to its nearer end, and
        the edge cells that were made, as ``(lo, hi)`` pairs.
    """
    tol = max(min_step, 1e-9 * (hi - lo))
    cand, asked, weak = [], [], []
    for e, side in sorted(set(edges)):
        weak.append((e, side) in yields)
        given = [(cell, inset) for pos, cell, inset in held if abs(pos - e) <= tol]
        if given:
            d, inset = min(given)
        else:
            d = max(_step_at(e, intervals, max_step, 1e-9 * (hi - lo)), min_step)
            inset = d / 3.0
        inner = e + side * inset
        outer = inner - side * d
        cand.append((e, min(inner, outer), max(inner, outer)))
        asked.append((side, d, bool(given)))

    def crowds(a: float, b: float, p: float) -> bool:
        """Whether a line at ``p`` leaves the cell ``[a, b]`` without its clearance: inside it,
        or within half its length of an end without sitting on that end."""
        gap = 0.5 * (b - a)
        if a + tol < p < b - tol:
            return True
        near = min(abs(p - a), abs(p - b))
        return tol < near < gap - tol

    firm = [p for p, f in lines if f] + [lo, hi]
    good = [True] * len(cand)
    other = {}                          # an edge that keeps its line -> the edge in its way
    while True:
        # an edge that keeps its own line turns into a line the others have to respect
        lost = [n for n, g in enumerate(good) if not g]
        drop = []
        for n, (e, a, b) in enumerate(cand):
            if not good[n]:
                continue
            bad = a < lo - tol or b > hi + tol or any(crowds(a, b, p) for p in firm)
            for m in lost:
                if not bad and crowds(a, b, cand[m][0]):
                    bad = True
                    if weak[m] == weak[n]:
                        other[n] = m
            for m, (_, a2, b2) in enumerate(cand):
                if bad:
                    break
                if m == n or not good[m] or (abs(a2 - a) <= tol and abs(b2 - b) <= tol):
                    continue
                if weak[m] and not weak[n]:
                    continue                                 # that one goes, if the two are too close
                bad = (a2 < b - tol and b2 > a + tol) or crowds(a, b, a2) or crowds(a, b, b2) \
                    or crowds(a2, b2, a) or crowds(a2, b2, b)
                if bad and weak[m] == weak[n]:
                    other[n] = m
            if bad:
                drop.append(n)
        if not drop:
            break
        for n in drop:
            good[n] = False
    if crowded is not None:
        for n, m in sorted(other.items()):
            crowded.append((cand[n][0], *asked[n], cand[m][0], *asked[m]))
    cells = sorted({(a, b) for (e, a, b), g in zip(cand, good) if g})
    fixed = [e for (e, a, b), g in zip(cand, good) if not g]
    fixed += [p for c in cells for p in c]
    # a line that can be given up goes when it crowds an edge cell
    fixed += [p for p, f in lines if f or not any(crowds(a, b, p) for a, b in cells)]

    def moved(p: float) -> float:
        for a, b in cells:
            if crowds(a, b, p):
                return a if abs(p - a) <= abs(p - b) else b
        return p

    out = [(moved(a), moved(b), s) for a, b, s in intervals]
    return fixed, [(a, b, s) for a, b, s in out if b > a], cells


def _hidden(k: int, d: int, regions: list) -> list:
    """The spans of axis ``d`` in which a later region takes the place of ``regions[k]``, see
    :attr:`Region.hides`."""
    r = regions[k]
    return [(q.lo[d], q.hi[d]) for q in regions[k + 1:]
            if q.hides and q.step is not None and np.isfinite(q.step[d]) and q.hi[d] > q.lo[d]
            and (q.hides == "all" or all(q.lo[t] <= r.lo[t] and q.hi[t] >= r.hi[t]
                                         for t in range(3) if t != d))]


def _visible(a: float, b: float, hidden: list) -> list:
    """The parts of ``[a, b]`` outside the spans ``hidden``."""
    out = [(a, b)]
    for low, high in hidden:
        out = [part for p, q in out for part in ((p, min(q, low)), (max(p, high), q))
               if part[1] > part[0]]
    return out


def _axis_spec(d: int, lo: float, hi: float, regions: list, max_step: float, grading: float,
               min_step: float, max_cells: int, mirror: float | None,
               crowded: list | None = None) -> AxisSpec:
    """The description of one axis. With ``mirror`` the axis is the upper half of a domain that is
    symmetric about that position: what lies below is folded onto it. ``crowded`` receives the
    edges that keep their line because of another edge (see :func:`_edge_lines`), each with the
    names of the regions that end there."""
    intervals, lines, edges, held, owners, strong = [], [], [], [], {}, set()
    for number, r in enumerate(regions):
        if r.edge_cell is not None and r.edge_cell[0] == d:
            for pos in (r.lo[d], r.hi[d]):
                held.append((pos,) + tuple(r.edge_cell[1:]))
                if mirror is not None:
                    held.append((2 * mirror - pos,) + tuple(r.edge_cell[1:]))
        hidden = _hidden(number, d, regions)
        spans = [(r.lo[d], r.hi[d], r.snap[d], r.edge[d], hidden)]
        if mirror is not None:
            spans.append((2 * mirror - r.hi[d], 2 * mirror - r.lo[d], r.snap[d][::-1],
                          r.edge[d][::-1], [(2 * mirror - q, 2 * mirror - p) for p, q in hidden]))
        for a0, b0, snap, edge, hidden in spans:
            a, b = max(a0, lo), min(b0, hi)
            if b < a:
                continue
            # the plane of a sheet seen edge-on cannot be given up: the sheet would fall
            # between two grid lines
            firm = r.conductor or b == a
            for pos, cut, side, k in ((a, a0 <= lo, +1, 0), (b, b0 >= hi, -1, 1)):
                if not snap[k] or (not firm and any(p < pos < q for p, q in hidden)):
                    continue
                # a face the domain cut off is not an edge
                if edge[k] and b > a and not cut:
                    edges.append((pos, side))
                    owners.setdefault((pos, side), []).append(r.name)
                    strong |= set() if r.yields else {(pos, side)}
                else:
                    lines.append((pos, firm))
            if b > a:
                asked = [r.step[d]] if r.step is not None else []
                asked += [(b - a) / r.cells[d]] if r.cells[d] > 0 else []
                intervals += [(p, q, step) for step in asked for p, q in _visible(a, b, hidden)]
    found = None if crowded is None else []
    fixed, intervals, cells = _edge_lines(edges, intervals, lines, lo, hi, max_step, min_step,
                                          held, found, set(edges) - strong)
    for e, side, step, given, e2, side2, step2, given2 in found or []:
        crowded.append({"at": (e, e2), "sides": (side, side2), "steps": (step, step2),
                        "held": (given, given2),
                        "names": (owners[(e, side)], owners[(e2, side2)])})
    return AxisSpec(lo, hi, max_step, intervals, fixed, grading, min_step, max_cells, cells)


def grid_lines(lo, hi, regions, max_step, grading: float = 1.4, min_step: float = 0.0,
               symmetric=(False, False, False), max_cells: int = 2_000_000_000) -> list:
    """Grid lines of the three axes of the domain ``[lo, hi]``.

    Args:
        lo, hi: The corners of the domain.
        regions: The :class:`Region` boxes the grid has to resolve. Parts outside the domain are
            ignored.
        max_step: Largest cell anywhere, one number or one per axis.
        grading: Target for the largest ratio between neighbouring cells.
        min_step: Lines closer than this are merged into one.
        symmetric: Per axis, whether the lines must mirror about the middle of the domain (which
            then carries a line itself).
        max_cells: Refuse to produce more cells than this in total.

    Returns:
        Three increasing arrays of line positions.

    Raises:
        MeshError: an axis cannot be meshed, or the grid would have more than ``max_cells`` cells.
    """
    lo, hi, max_step = _triple(lo), _triple(hi), _triple(max_step)
    inside = [r for r in regions
              if all(r.hi[d] >= lo[d] and r.lo[d] <= hi[d] for d in range(3))]
    lines = []
    for d in range(3):
        if symmetric[d]:
            mid = 0.5 * (lo[d] + hi[d])
            half = axis_lines(_axis_spec(d, mid, hi[d], inside, max_step[d], grading, min_step,
                                         20000, mid))
            lines.append(np.concatenate([2 * mid - half[:0:-1], half]))
        else:
            lines.append(axis_lines(_axis_spec(d, lo[d], hi[d], inside, max_step[d], grading,
                                               min_step, 20000, None)))
    total = 1
    for x in lines:
        total *= x.size - 1
    if total > max_cells:
        counts = " x ".join(str(x.size - 1) for x in lines)
        raise MeshError(f"the grid would have {counts} = {total:.3g} cells, more than the limit "
                        f"of {max_cells:.3g}; use fewer cells per wavelength or a smaller domain")
    return lines


def crowded_edges(lo, hi, regions, max_step, min_step: float = 0.0,
                  symmetric=(False, False, False)) -> list:
    """The pairs of free edges of thin conductors that lie too close together for the one-third
    rule on the grid that :func:`grid_lines` makes from the same arguments. Each edge of such a
    pair keeps a grid line on itself, and its conductor then acts larger than drawn by a part of
    the cell beside it.

    Returns:
        One dict per pair: ``axis``; ``at``, the positions of the two edges, the lower one first;
        ``names``, the regions that end at each; ``step``, the larger of the two cells the rule
        had for them; ``room``, the largest cell with which both find room, their two cells then
        half a cell apart (0 when the two edges are in one place: no cell holds both); and
        ``held``, whether the cell of each is given (:attr:`Region.edge_cell`: the edge of a
        gap, which makes room only when the cells of the gap get that small).
    """
    lo, hi, max_step = _triple(lo), _triple(hi), _triple(max_step)
    inside = [r for r in regions
              if all(r.hi[d] >= lo[d] and r.lo[d] <= hi[d] for d in range(3))]
    out = []
    for d in range(3):
        mid = 0.5 * (lo[d] + hi[d]) if symmetric[d] else None
        found = []
        _axis_spec(d, lo[d] if mid is None else mid, hi[d], inside, max_step[d], 1.4, min_step,
                   20000, mid, found)
        pairs = {}
        for c in found:
            both = sorted(zip(c["at"], c["sides"], c["steps"], c["names"], c["held"]),
                          key=lambda v: v[:2])
            (e, side, step, names, held), (e2, side2, step2, names2, held2) = both
            # the cell of the lower edge reaches a third of its length up when its conductor is
            # above the edge and two thirds otherwise; the cell of the upper edge likewise down
            reach = (1 if side > 0 else 2) / 3 + (2 if side2 > 0 else 1) / 3
            pairs[(e, e2, side, side2)] = {
                "axis": d, "at": (e, e2), "names": (sorted(set(names)), sorted(set(names2))),
                "step": max(step, step2), "room": (e2 - e) / (reach + 0.5),
                "held": (held, held2)}
        out += [pairs[key] for key in sorted(pairs)]
    return out


def report(lines: list) -> dict:
    """Numbers that describe a grid: cells per axis and in total, smallest and largest cell and
    the largest ratio between neighbouring cells of each axis, and the smallest cell overall
    (which sets the time step)."""
    axes = [quality(x) for x in lines]
    total = 1
    for q in axes:
        total *= q["cells"]
    return {"cells": [q["cells"] for q in axes], "total_cells": int(total),
            "min_step": [q["min_step"] for q in axes], "max_step": [q["max_step"] for q in axes],
            "max_ratio": [q["max_ratio"] for q in axes],
            "smallest_cell": float(min(q["min_step"] for q in axes))}
