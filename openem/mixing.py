# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Effective permittivity of a stack of shapes on the Yee grid (subpixel averaging).

Every field component takes the permittivity averaged over its own volume
(:mod:`openem.raster`):

    eps = (1 - beta) * sum_m v_m eps_m  +  beta / sum_m (v_m / eps_m)

``v_m`` is the part of the volume in which medium ``m`` is the visible one: a later shape covers
an earlier one, and the background is under all of them. ``beta`` in [0, 1] is the squared
projection of the surface normal on the component axis. With beta = 0 this is the arithmetic
mean, which is right for a field parallel to the interface; with beta = 1 it is the harmonic mean,
right for a field perpendicular to it.

The fractions and beta depend on the geometry only. :func:`mix` computes them once per component
and :meth:`Mix.epsilon` evaluates them for any set of medium values (another frequency, for
instance).

A medium can be staircased instead (a metal: the two means have no meaning for a permittivity
with a negative real part). A cell that holds such a medium next to anything else is not averaged
at all: it takes the medium found at the position of the field component.

How a cell is handled depends on what cuts its volume:

- nothing: the cell is pure, the top-most shape that contains it (or the background);
- one shape: the fraction is exact (see the routines of :mod:`openem.raster`) and the normal comes
  from the shape;
- several shapes that are axis-aligned boxes inside the cell (stacked layers, a ridge on a
  substrate): the visible fractions are exact, by inclusion and exclusion of the boxes;
- anything else (a curved surface meeting another shape inside one cell): the volume is sampled.

Three things happen at the ends of the grid (see :class:`Lattice`). On a periodic axis the volume on
the first grid line continues at the far end of the domain. On a magnetic wall, a plane of symmetry, it
is the half inside the domain. Towards an absorbing layer the geometry
can be frozen: beyond a given grid line every shape is replaced by its cross-section at that line,
so that the medium does not change along the normal of the layer.

Pure numpy; lengths are in the unit of the grid edges.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from openem import raster
from openem.raster import Volumes, transverse

__all__ = ["Box", "Cylinder", "Lattice", "Layer", "Mix", "Prism", "Sampled", "SlantedPrism",
           "Sphere", "mix"]

#: A fraction closer than this to 0 or 1 is taken as 0 or 1.
TOL = 1e-9

#: A position this close to a flat face (um) lies on it, and what lies on a face belongs to the body,
#: or to the later one in the list where two bodies touch there. The grid is laid on the faces, but a
#: line can miss its face by a rounding error (1e-16 to 1e-14 um), and without this the errors of the
#: two faces would decide whether a staircased body has a cell more or less. The straight side walls of a
#: prism are flat faces too. This is for the question
#: which body has a position (``holds``) only; the averaging goes by the numbers as they are (``inside``).
#: A lens of td.CustomMedium with a line 1e-16 um below and one 2e-14 um above it agrees with the reference
#: solver to 2 % of the field when both lines count, and is 55 % off when neither does.
ON_FACE = 1e-9

#: Cells handled per block (bounds the temporaries of the fraction routines).
BLOCK = 100_000

#: Cells classified per slab of the index window of a shape.
SLAB = 2_000_000

#: At most this many boxes in one cell go through inclusion and exclusion (2**k terms); a cell
#: with more is sampled.
MAX_BOXES = 4


# ---------------------------------------------------------------------------------------------
# The averaging volumes of one field component
# ---------------------------------------------------------------------------------------------

@dataclass
class _Stretch:
    """A run of indices along one axis whose volumes see the same variant of the geometry."""

    start: int                 # first lattice index
    coord: np.ndarray          # where the volumes are
    minus: np.ndarray          # their half sizes towards the low and the high side
    plus: np.ndarray
    node: np.ndarray           # where the field component is (differs for a wrapped volume)
    share: np.ndarray          # part of the whole volume that is held, along this axis
    side: np.ndarray           # -1 / +1 where only the lower / upper half is held, else 0
    cut: float | None = None   # the coordinate the geometry is frozen at


@dataclass
class _Zone:
    """A block of the lattice whose volumes, or halves of volumes, see one variant of the
    geometry."""

    lat: "Lattice"
    start: tuple
    share: list
    side: list
    cuts: list                 # (axis, coordinate) pairs

    @property
    def whole(self) -> bool:
        return not self.cuts and all((s == 0).all() for s in self.side)

    def layers(self, layers: list) -> list:
        """The stack as this zone sees it."""
        if not self.cuts:
            return layers
        out = []
        for layer in layers:
            if layer.fixed:
                out.append(layer)
                continue
            shapes = [layer.shape]
            for d, value in self.cuts:
                shapes = [piece for shape in shapes for piece in shape.sliced(d, value)]
            out.extend(Layer(shape, layer.medium) for shape in shapes)
        return out


class Lattice:
    """The averaging volumes of one field component on a rectilinear grid.

    The component along ``axis`` sits at the cell centre along its own axis and on the grid lines
    along the other two; index ``j`` along such an axis is grid line ``j`` (the last grid line
    belongs to the next period, or to the boundary, and has no volume). With ``dual`` they are the
    volumes of a component of H, which lies on the grid lines along its own axis and at the cell
    centres along the other two.

    Args:
        edges: three arrays of grid lines.
        axis: the component axis.
        periodic: per axis. The grid repeats along a periodic axis: the lower half of the volume
            on its first grid line is the last half cell of the domain. On any other axis that
            half reaches into a mirror image of the first cell.
        magnetic: per axis. A magnetic wall stands on the first grid line: what lies behind it is the
            image of what lies before it, so the volume there is the upper half.
        clip: per axis ``(lo, hi)``, grid line indices or None. Below line ``lo`` and above line
            ``hi`` the geometry is frozen: every shape is replaced there by its cross-section at
            that line, extruded outwards, unless its layer is ``fixed``. A pair
            that leaves nothing in between is ignored.
    """

    def __init__(self, edges, axis: int, periodic=(False, False, False), clip=None,
                 magnetic=(False, False, False), dual: bool = False):
        self.axis, self.dual = int(axis), bool(dual)
        self.edges = [np.asarray(e, dtype=np.float64) for e in edges]
        self.shape = tuple(e.size - 1 for e in self.edges)
        self.periodic = tuple(bool(p) for p in periodic)
        self.clip = []
        for d in range(3):
            lo, hi = (None, None) if clip is None or self.periodic[d] else clip[d]
            n = self.shape[d]
            lo = None if lo is None or not 0 < lo < n else int(lo)
            hi = None if hi is None or not 0 < hi < n else int(hi)
            if lo is not None and hi is not None and lo >= hi:
                lo = hi = None
            self.clip.append((lo, hi))
        self.coord, self.minus, self.plus = [], [], []
        for d in range(3):
            e = self.edges[d]
            dl = np.diff(e)
            if self._centred(d):
                self.coord.append(0.5 * (e[1:] + e[:-1]))
                self.minus.append(0.5 * dl)
                self.plus.append(0.5 * dl)
            else:
                below = np.roll(dl, 1)
                if not self.periodic[d]:
                    below[0] = dl[0]
                self.coord.append(e[:-1].copy())
                if magnetic[d]:
                    below[0] = 0.0
                self.minus.append(0.5 * below)
                self.plus.append(0.5 * dl)
        self.node = self.coord

    def _centred(self, d: int) -> bool:
        """Whether the component sits at the cell centres along axis ``d``, and not on the lines."""
        return (d == self.axis) != self.dual

    @classmethod
    def _of(cls, axis: int, parts: list, dual: bool = False) -> "Lattice":
        lat = cls.__new__(cls)
        lat.axis, lat.dual = axis, dual
        lat.coord = [p.coord for p in parts]
        lat.minus = [p.minus for p in parts]
        lat.plus = [p.plus for p in parts]
        lat.node = [p.node for p in parts]
        lat.shape = tuple(p.coord.size for p in parts)
        return lat

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    def span(self, d: int) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper end of the volumes along axis ``d``, per index."""
        return self.coord[d] - self.minus[d], self.coord[d] + self.plus[d]

    def window(self, lo, hi) -> tuple[slice, slice, slice]:
        """The index ranges whose volumes can overlap the box ``[lo, hi]``."""
        out = []
        for d in range(3):
            lo_b, hi_b = self.span(d)
            i0 = int(np.searchsorted(hi_b, lo[d], side="right"))
            i1 = int(np.searchsorted(lo_b, hi[d], side="left"))
            out.append(slice(i0, max(i0, i1)))
        return tuple(out)

    def reach(self, layer) -> tuple[slice, slice, slice]:
        """The index ranges in which a layer can hold the position of the component. A sheet is looked for
        by the positions: one on a seam, on the first line of a periodic axis or on a magnetic wall has no
        part of the volume that begins there."""
        lo, hi = layer.shape.lo, layer.shape.hi
        if np.all(hi > lo):
            return self.window(lo, hi)
        return tuple(slice(int(np.searchsorted(self.node[d], lo[d] - ON_FACE, side="left")),
                           int(np.searchsorted(self.node[d], hi[d] + ON_FACE, side="right")))
                     for d in range(3))

    def volumes(self, i, j, k) -> Volumes:
        idx = (np.asarray(i), np.asarray(j), np.asarray(k))
        a = self.axis
        u, v = transverse(a)
        center = np.stack([self.coord[d][idx[d]] for d in range(3)], axis=1)
        return Volumes(a, center, self.plus[a][idx[a]],
                       np.stack([self.minus[u][idx[u]], self.minus[v][idx[v]]], axis=1),
                       np.stack([self.plus[u][idx[u]], self.plus[v][idx[v]]], axis=1),
                       self.minus[a][idx[a]] if self.dual else None)

    def seams(self, d: int) -> list[int]:
        """The grid lines of an axis on whose lines the component sits whose volumes are held in two
        halves."""
        if self._centred(d):
            return []
        if self.periodic[d]:
            return [0]
        return [c for c in self.clip[d] if c is not None]

    def _stretch(self, d: int, i0: int, i1: int, cut=None, lower=True, upper=True) -> _Stretch:
        """Indices ``i0 .. i1 - 1`` of axis ``d``; ``lower=False`` drops the lower half of the
        first volume, ``upper=False`` the upper half of the last one."""
        minus, plus = self.minus[d][i0:i1].copy(), self.plus[d][i0:i1].copy()
        share, side = np.ones(i1 - i0), np.zeros(i1 - i0, dtype=np.int8)
        whole = minus + plus
        if not lower:
            share[0], side[0], minus[0] = plus[0] / whole[0], 1, 0.0
        if not upper:
            share[-1], side[-1], plus[-1] = minus[-1] / whole[-1], -1, 0.0
        coord = self.coord[d][i0:i1]
        return _Stretch(i0, coord, minus, plus, coord, share, side, cut)

    def _stretches(self, d: int) -> list[_Stretch]:
        n, e = self.shape[d], self.edges[d]
        lo, hi = self.clip[d]
        if self._centred(d):
            # centres: a cell is on one side of a frozen line or on the other
            first, last = (0 if lo is None else lo), (n if hi is None else hi)
            out = [self._stretch(d, first, last)]
            if lo is not None:
                out.append(self._stretch(d, 0, lo, cut=e[lo]))
            if hi is not None:
                out.append(self._stretch(d, hi, n, cut=e[hi]))
            return out
        if self.periodic[d]:
            half = self.minus[d][0]
            whole = half + self.plus[d][0]
            far = _Stretch(0, e[-1:].copy(), np.array([half]), np.zeros(1), e[:1].copy(),
                           np.array([half / whole]), np.array([-1], dtype=np.int8))
            return [self._stretch(d, 0, n, lower=False), far]
        first, last = (0 if lo is None else lo), (n - 1 if hi is None else hi)
        out = [self._stretch(d, first, last + 1, lower=lo is None, upper=hi is None)]
        if lo is not None:
            out.append(self._stretch(d, 0, lo + 1, cut=e[lo], upper=False))
        if hi is not None:
            out.append(self._stretch(d, hi, n, cut=e[hi], lower=False))
        return out

    def zones(self) -> list[_Zone]:
        """The blocks of the lattice that see one variant of the geometry each. A volume on a
        seam (see :meth:`seams`) is held by two of them, half each."""
        out = []
        for parts in itertools.product(*(self._stretches(d) for d in range(3))):
            if any(p.coord.size == 0 for p in parts):
                continue
            out.append(_Zone(Lattice._of(self.axis, list(parts), self.dual), tuple(p.start for p in parts),
                             [p.share for p in parts], [p.side for p in parts],
                             [(d, p.cut) for d, p in enumerate(parts) if p.cut is not None]))
        return out


# ---------------------------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------------------------

def _squares(vec: np.ndarray) -> np.ndarray:
    """Squared direction cosines of the rows of ``vec``; a zero row gives 1/3 each."""
    sq = vec * vec
    tot = sq.sum(axis=1, keepdims=True)
    return np.where(tot > 0, sq / np.where(tot > 0, tot, 1.0), 1.0 / 3.0)


def _dyads(vec: np.ndarray) -> np.ndarray:
    """``n n^T`` of the unit vectors along the rows of ``vec``; zero for a zero row."""
    size2 = np.sum(vec * vec, axis=1)
    return vec[:, :, None] * vec[:, None, :] / np.where(size2 > 0, size2, 1.0)[:, None, None]


def _slab(d: int, lo_d: float, hi_d: float) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.full(3, -np.inf), np.full(3, np.inf)
    lo[d], hi[d] = lo_d, hi_d
    return lo, hi


def _interval_relation(lo_b, hi_b, lo: float, hi: float) -> np.ndarray:
    """+1 where ``[lo_b, hi_b]`` lies inside ``[lo, hi]``, -1 where it lies outside, else 0."""
    out = np.zeros(np.broadcast(lo_b, hi_b).shape, dtype=np.int8)
    out[(lo_b >= lo) & (hi_b <= hi)] = 1
    out[(hi_b <= lo) | (lo_b >= hi)] = -1
    return out


def _combine(*rel) -> np.ndarray:
    """Relation of an intersection: inside all of them, outside any of them, else undecided."""
    rel = np.broadcast_arrays(*rel)
    out = np.zeros(rel[0].shape, dtype=np.int8)
    inside = np.ones(rel[0].shape, dtype=bool)
    for r in rel:
        inside &= r > 0
        out[r < 0] = -1
    out[inside] = 1
    return out


def _between(r, lo, hi, margin) -> np.ndarray:
    """Whether coordinates lie between two flat faces, or within ``margin`` of them."""
    return (r >= lo - margin) & (r <= hi + margin)


class _Shape:
    """What all shapes share: the two ways to ask whether points are in them. A subclass gives
    ``_has(x, y, z, margin)``, where ``margin`` is how far off a flat face still counts."""

    def inside(self, x, y, z) -> np.ndarray:
        """Whether points are inside, for the averaging."""
        return self._has(x, y, z, 0.0)

    def holds(self, x, y, z) -> np.ndarray:
        """Whether the shape has these positions, those on its flat faces (:data:`ON_FACE`) included."""
        return self._has(x, y, z, ON_FACE)

    def sloped(self, lo_b, hi_b) -> np.ndarray:
        """In which boxes a wall that does not run along the grid may pass; arguments as for
        ``relation``."""
        return self.relation(lo_b, hi_b) == 0

    def slopes(self, vol: Volumes) -> tuple[np.ndarray, np.ndarray]:
        """``(f, q)``: the fraction of every volume inside the shape, and ``(n, 3, 3)`` the mean of
        ``n n^T`` over the walls that do not run along the grid, ``n`` their unit normal. Zero where no
        such wall passes. ``measure`` gives the diagonal of this only, with the flat faces in it."""
        f, normal = raster.sampled_fraction(vol, self.inside)
        return f, _dyads(normal)


class Box(_Shape):
    """The axis-aligned box ``[lo, hi]``; infinite bounds are allowed."""

    def __init__(self, lo, hi):
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)
        self.flat_box = (self.lo, self.hi)

    def sloped(self, lo_b, hi_b) -> np.ndarray:
        return np.zeros(np.broadcast(*lo_b).shape, dtype=bool)

    def slopes(self, vol: Volumes):
        return raster.box_fraction(vol, self.lo, self.hi), np.zeros((vol.n, 3, 3))

    def relation(self, lo_b, hi_b) -> np.ndarray:
        return _combine(*[_interval_relation(lo_b[d], hi_b[d], self.lo[d], self.hi[d])
                          for d in range(3)])

    def measure(self, vol: Volumes):
        f = raster.box_fraction(vol, self.lo, self.hi)
        q = np.zeros((vol.n, 3))
        part = np.flatnonzero((f > TOL) & (f < 1 - TOL))
        if part.size:
            sub = vol.take(part)
            # how much of the volume the pair of faces across each axis leaves outside
            w = np.stack([1.0 - raster.box_fraction(sub, *_slab(d, self.lo[d], self.hi[d]))
                          for d in range(3)], axis=1)
            q[part] = _squares(w)
        return f, q, np.ones(vol.n, dtype=bool)

    def _has(self, x, y, z, margin) -> np.ndarray:
        r = (x, y, z)
        out = np.ones(np.broadcast(x, y, z).shape, dtype=bool)
        for d in range(3):
            out &= _between(r[d], self.lo[d], self.hi[d], margin)
        return out

    def sliced(self, d: int, value: float) -> list:
        """The cross-section at ``coordinate d = value``, extruded along ``d`` without end."""
        if not self.lo[d] <= value <= self.hi[d]:
            return []
        lo, hi = self.lo.copy(), self.hi.copy()
        lo[d], hi[d] = -np.inf, np.inf
        return [Box(lo, hi)]


class Sphere(_Shape):
    def __init__(self, center, radius: float):
        self.center = np.asarray(center, dtype=np.float64)
        self.radius = float(radius)
        self.lo, self.hi = self.center - self.radius, self.center + self.radius
        self.flat_box = None

    def relation(self, lo_b, hi_b) -> np.ndarray:
        far2, near2 = 0.0, 0.0
        for d in range(3):
            c = self.center[d]
            far2 = far2 + np.maximum(np.abs(lo_b[d] - c), np.abs(hi_b[d] - c)) ** 2
            near2 = near2 + np.maximum(np.maximum(lo_b[d] - c, c - hi_b[d]), 0.0) ** 2
        out = np.zeros(np.shape(far2), dtype=np.int8)
        out[far2 <= self.radius ** 2] = 1
        out[near2 >= self.radius ** 2] = -1
        return out

    def measure(self, vol: Volumes):
        f = raster.sphere_fraction(vol, self.center, self.radius)
        return f, _squares(vol.center - self.center), np.zeros(vol.n, dtype=bool)

    def slopes(self, vol: Volumes):
        return raster.sphere_fraction(vol, self.center, self.radius), _dyads(vol.center - self.center)

    def _has(self, x, y, z, margin) -> np.ndarray:            # a sphere has no flat face
        c = self.center
        return (x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2 <= self.radius ** 2

    def sliced(self, d: int, value: float) -> list:
        h2 = self.radius ** 2 - (value - self.center[d]) ** 2
        return [Cylinder(self.center, np.sqrt(h2), d, -np.inf, np.inf)] if h2 > 0 else []


class _Extruded(_Shape):
    """A cross-section extruded along a coordinate axis from ``lo_w`` to ``hi_w``.

    A subclass gives the cross-section: ``_section_relation``, ``_fraction``, ``_section_inside``,
    and either ``_side_normal`` or the whole of ``_wall``.
    """

    def _setup(self, axis: int, lo_w: float, hi_w: float, lo_pq, hi_pq) -> None:
        self.axis = int(axis)
        self.lo_w, self.hi_w = float(lo_w), float(hi_w)
        p, q = transverse(self.axis)
        self.lo, self.hi = np.empty(3), np.empty(3)
        self.lo[[p, q]], self.hi[[p, q]] = lo_pq, hi_pq
        self.lo[self.axis], self.hi[self.axis] = self.lo_w, self.hi_w
        # where the side wall does not cut a cell, the shape is this slab inside the cell
        self.flat_box = _slab(self.axis, self.lo_w, self.hi_w)

    def relation(self, lo_b, hi_b) -> np.ndarray:
        w = self.axis
        p, q = transverse(w)
        return _combine(self._section_relation(lo_b[p], hi_b[p], lo_b[q], hi_b[q]),
                        _interval_relation(lo_b[w], hi_b[w], self.lo_w, self.hi_w))

    def sloped(self, lo_b, hi_b) -> np.ndarray:
        p, q = transverse(self.axis)
        return self._section_relation(lo_b[p], hi_b[p], lo_b[q], hi_b[q]) == 0

    def measure(self, vol: Volumes):
        w = self.axis
        p, q = transverse(w)
        lo_b, hi_b = vol.bounds()
        f = np.zeros(vol.n)
        dirs = np.zeros((vol.n, 3))
        flat = np.zeros(vol.n, dtype=bool)
        section = self._section_relation(lo_b[:, p], hi_b[:, p], lo_b[:, q], hi_b[:, q])
        # the cross-section covers the whole volume: there the shape is the slab between its ends
        idx = np.flatnonzero(section > 0)
        if idx.size:
            f[idx] = raster.box_fraction(vol.take(idx), *self.flat_box)
            dirs[idx, w] = 1.0
            flat[idx] = True
        # the side wall cuts the volume
        idx = np.flatnonzero(section == 0)
        if idx.size:
            sub = vol.take(idx)
            f_wall, side = self._wall(sub, lo_b[idx], hi_b[idx])
            f_cut = f_wall.copy()
            cut_cap = np.zeros(idx.size)
            # ... and so does an end of the extrusion
            ends = np.flatnonzero((lo_b[idx, w] < self.lo_w) | (hi_b[idx, w] > self.hi_w))
            if ends.size:
                rim = sub.take(ends)
                f_cut[ends] = self._fraction(rim, self.lo_w, self.hi_w)
                cut_cap[ends] = 1.0 - raster.box_fraction(rim, *self.flat_box)
            f[idx] = f_cut
            vec = np.zeros((idx.size, 3))
            vec[:, p], vec[:, q] = side[:, 0], side[:, 1]
            vec[:, w] = cut_cap
            dirs[idx] = _squares(vec)
            flat[idx] = 1.0 - f_wall <= TOL
        return f, dirs, flat

    def _wall(self, vol: Volumes, lo_b, hi_b):
        """Fraction of each volume inside the cross-section extruded without end, and ``(n, 2)``:
        the normal of the side wall there times the part of the volume the wall cuts off.
        ``lo_b``, ``hi_b`` bound the volumes."""
        p, q = transverse(self.axis)
        f = self._fraction(vol, -np.inf, np.inf)
        return f, (1.0 - f)[:, None] * self._side_normal(vol.center[:, p], vol.center[:, q])

    def slopes(self, vol: Volumes):
        p, q = transverse(self.axis)
        vec = np.zeros((vol.n, 3))
        vec[:, [p, q]] = self._side_normal(vol.center[:, p], vol.center[:, q])
        return self._fraction(vol, self.lo_w, self.hi_w), _dyads(vec)

    def _has(self, x, y, z, margin) -> np.ndarray:
        r = [np.asarray(c) for c in (x, y, z)]
        w = self.axis
        p, q = transverse(w)
        # the cross-section is looked at once for a whole column of points along the extrusion
        section = self._section_inside(*np.broadcast_arrays(r[p], r[q]), margin)
        return section & _between(r[w], self.lo_w, self.hi_w, margin)


class Cylinder(_Extruded):
    """A circular cylinder along the coordinate axis ``axis``; ``center`` needs only its two
    transverse coordinates to be meaningful."""

    def __init__(self, center, radius: float, axis: int, lo_w: float, hi_w: float):
        self.center = np.asarray(center, dtype=np.float64)
        self.radius = float(radius)
        p, q = transverse(axis)
        c2 = self.center[[p, q]]
        self._setup(axis, lo_w, hi_w, c2 - self.radius, c2 + self.radius)

    def _section_relation(self, lo_p, hi_p, lo_q, hi_q) -> np.ndarray:
        p, q = transverse(self.axis)
        cp, cq = self.center[p], self.center[q]
        far2 = (np.maximum(np.abs(lo_p - cp), np.abs(hi_p - cp)) ** 2
                + np.maximum(np.abs(lo_q - cq), np.abs(hi_q - cq)) ** 2)
        near2 = (np.maximum(np.maximum(lo_p - cp, cp - hi_p), 0.0) ** 2
                 + np.maximum(np.maximum(lo_q - cq, cq - hi_q), 0.0) ** 2)
        out = np.zeros(far2.shape, dtype=np.int8)
        out[far2 <= self.radius ** 2] = 1
        out[near2 >= self.radius ** 2] = -1
        return out

    def _fraction(self, vol, lo_w, hi_w):
        return raster.cylinder_fraction(vol, self.center, self.radius, self.axis, lo_w, hi_w)

    def _side_normal(self, p_coord, q_coord):
        p, q = transverse(self.axis)
        d = np.stack([p_coord - self.center[p], q_coord - self.center[q]], axis=1)
        norm = np.linalg.norm(d, axis=1, keepdims=True)
        return np.where(norm > 0, d / np.where(norm > 0, norm, 1.0), np.sqrt(0.5))

    def _section_inside(self, p_coord, q_coord, margin=0.0):    # a round wall is no flat face
        p, q = transverse(self.axis)
        return ((p_coord - self.center[p]) ** 2 + (q_coord - self.center[q]) ** 2
                <= self.radius ** 2)

    def sliced(self, d: int, value: float) -> list:
        w = self.axis
        if d == w:
            if not self.lo_w <= value <= self.hi_w:
                return []
            return [Cylinder(self.center, self.radius, w, -np.inf, np.inf)]
        h2 = self.radius ** 2 - (value - self.center[d]) ** 2
        if h2 <= 0:
            return []
        t = 3 - d - w                                            # the circle becomes a strip
        lo, hi = np.full(3, -np.inf), np.full(3, np.inf)
        lo[t], hi[t] = self.center[t] - np.sqrt(h2), self.center[t] + np.sqrt(h2)
        lo[w], hi[w] = self.lo_w, self.hi_w
        return [Box(lo, hi)]


def _side_dyads(f, row, normal, g, count) -> np.ndarray:
    """``(n, 3, 3)``: the mean of ``n n^T`` over the walls through every volume, each with the weight
    that :func:`_side_directions` gives it, whose arguments these are."""
    lo_g, hi_g = np.ones(f.size), np.zeros(f.size)
    np.minimum.at(lo_g, row, g)
    np.maximum.at(hi_g, row, g)
    hollow = (count > 1) & (f > 0.5 * (lo_g + hi_g))
    weight = np.where(count[row] == 1, 1.0, np.where(hollow[row], g, 1.0 - g)) ** 2
    out, total = np.zeros((f.size, 3, 3)), np.zeros(f.size)
    np.add.at(out, row, weight[:, None, None] * _dyads(normal))
    np.add.at(total, row, weight)
    return out / np.where(total > 0, total, 1.0)[:, None, None]


def _side_directions(f, row, normal, g, count) -> np.ndarray:
    """The normal of the side wall in every volume times the part of the volume it cuts off,
    without signs.

    Args:
        f: ``(n,)`` fraction of each volume between the walls.
        row, normal: the walls that pass through the volumes, one entry per volume and wall.
        g: fraction of the volume on the inner side of that wall alone.
        count: ``(n,)`` number of walls per volume.
    """
    out = np.zeros((f.size, normal.shape[1]))
    one = count[row] == 1
    out[row[one]] = (1.0 - g[one])[:, None] * np.abs(normal[one])
    # several walls: they cut off 1 - f, and the direction is that of the walls together, each
    # weighing in with what it cuts off the volume by itself, as the faces of a box do (where the
    # polygon is hollow: with what it leaves)
    many = ~one
    lo_g, hi_g = np.ones(f.size), np.zeros(f.size)
    np.minimum.at(lo_g, row[many], g[many])
    np.maximum.at(hi_g, row[many], g[many])
    hollow = f > 0.5 * (lo_g + hi_g)
    weight = np.where(hollow[row[many]], g[many], 1.0 - g[many])
    square = np.zeros(out.shape)
    np.add.at(square, row[many], (weight[:, None] * normal[many]) ** 2)
    total = np.sqrt(square.sum(axis=1))
    blend = np.flatnonzero((count > 1) & (total > 0))
    out[blend] = ((1.0 - f[blend]) / total[blend])[:, None] * np.sqrt(square[blend])
    return out


class Prism(_Extruded):
    """A simple polygon extruded along the coordinate axis ``axis``. ``vertices`` are ``(nv, 2)``
    in the two transverse axes, in increasing order, in either orientation."""

    def __init__(self, vertices, axis: int, lo_w: float, hi_w: float):
        self.vertices = np.asarray(vertices, dtype=np.float64)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 2 or len(self.vertices) < 3:
            raise ValueError("a prism needs at least three (p, q) vertices")
        self._setup(axis, lo_w, hi_w, self.vertices.min(axis=0), self.vertices.max(axis=0))

    def sloped(self, lo_b, hi_b) -> np.ndarray:
        edges = np.roll(self.vertices, -1, axis=0) - self.vertices
        if np.all(np.any(edges == 0.0, axis=1)):              # every wall runs along the grid
            return np.zeros(np.broadcast(*lo_b).shape, dtype=bool)
        return super().sloped(lo_b, hi_b)

    def _section_relation(self, lo_p, hi_p, lo_q, hi_q) -> np.ndarray:
        lo_p, hi_p, lo_q, hi_q = np.broadcast_arrays(lo_p, hi_p, lo_q, hi_q)
        # the section does not depend on the position along the extrusion axis: classify one layer
        w = self.axis
        index = [slice(None)] * lo_p.ndim
        if lo_p.ndim == 3:
            index[w] = slice(0, 1)
        index = tuple(index)
        area = raster.polygon_rect_area(self.vertices, lo_p[index], hi_p[index], lo_q[index],
                                        hi_q[index])
        full = (hi_p[index] - lo_p[index]) * (hi_q[index] - lo_q[index])
        layer = np.zeros(area.shape, dtype=np.int8)
        layer[area >= full * (1 - TOL)] = 1
        layer[area <= 0.0] = -1
        return np.broadcast_to(layer, lo_p.shape)

    def _fraction(self, vol, lo_w, hi_w):
        return raster.polyslab_fraction(vol, self.vertices, self.axis, lo_w, hi_w)

    def _edges(self, vol: Volumes, lo_b, hi_b):
        """The edges of the outline that pass through every volume: ``(row, normal, g, count, f)`` as in
        :func:`_side_directions`."""
        p, q = transverse(self.axis)
        row, normal, level = raster.polygon_edges_through(self.vertices, lo_b[:, p], hi_b[:, p],
                                                          lo_b[:, q], hi_b[:, q])
        # the part of the volume on the polygon's side of every edge that passes through it
        sub = vol.take(row)
        plane = np.zeros((row.size, 3))
        plane[:, p], plane[:, q] = normal[:, 0], normal[:, 1]
        g = (raster.halfspace_fraction(sub, plane, level - np.sum(plane * sub.center, axis=1))
             if row.size else np.zeros(0))
        count = np.bincount(row, minlength=vol.n)
        f = np.empty(vol.n)
        # one straight edge: the volume holds a half space, which is exact and needs no slices
        one = count[row] == 1
        f[row[one]] = g[one]
        rest = np.flatnonzero(count != 1)
        if rest.size:
            f[rest] = self._fraction(vol.take(rest), -np.inf, np.inf)
        return row, normal, g, count, f

    def slopes(self, vol: Volumes):
        p, q = transverse(self.axis)
        lo_b, hi_b = vol.bounds()
        row, normal, g, count, f = self._edges(vol, lo_b, hi_b)
        vec = np.zeros((row.size, 3))
        vec[:, [p, q]] = normal
        out = np.flatnonzero((lo_b[:, self.axis] < self.lo_w) | (hi_b[:, self.axis] > self.hi_w))
        whole = f.copy()
        if out.size:
            whole[out] = self._fraction(vol.take(out), self.lo_w, self.hi_w)
        return whole, _side_dyads(f, row, vec, g, count)

    def _wall(self, vol: Volumes, lo_b, hi_b):
        p, q = transverse(self.axis)
        row, normal, g, count, f = self._edges(vol, lo_b, hi_b)
        side = _side_directions(f, row, normal, g, count)
        # no edge through the volume itself (one passes its corner): the nearest edge
        lost = np.flatnonzero(~np.any(side > 0, axis=1) & (f > TOL) & (f < 1 - TOL))
        if lost.size:
            center = vol.center[lost][:, [p, q]]
            reach = np.maximum(center - lo_b[lost][:, [p, q]], hi_b[lost][:, [p, q]] - center)
            side[lost] = (1.0 - f[lost])[:, None] * np.abs(raster.polygon_edge_normal(
                self.vertices, center[:, 0], center[:, 1], reach.max(axis=1)))
        return f, side

    def _section_inside(self, p_coord, q_coord, margin=0.0):
        within = raster.polygon_contains(self.vertices, p_coord, q_coord)
        if margin > 0:
            within |= raster.polygon_on_edge(self.vertices, p_coord, q_coord, margin)
        return within

    def sliced(self, d: int, value: float) -> list:
        w = self.axis
        if d == w:
            if not self.lo_w <= value <= self.hi_w:
                return []
            return [Prism(self.vertices, w, -np.inf, np.inf)]
        p, q = transverse(w)
        t = q if d == p else p
        cross = raster.polygon_crossings(self.vertices, 0 if d == p else 1, value)
        out = []
        for t1, t2 in zip(cross[0::2], cross[1::2]):
            if t2 > t1:
                lo, hi = np.full(3, -np.inf), np.full(3, np.inf)
                lo[t], hi[t] = t1, t2
                lo[w], hi[w] = self.lo_w, self.hi_w
                out.append(Box(lo, hi))
        return out


class SlantedPrism(_Shape):
    """A polygon extruded along the coordinate axis ``axis`` with slanted side walls.

    The cross-section is ``low`` at ``lo_w`` and ``high`` at ``hi_w``, two polygons with the same
    vertices in the same order (``(nv, 2)``, in the two transverse axes in increasing order).
    Between them every vertex runs straight, every edge stays parallel to itself, and the larger
    cross-section contains the smaller one: the polygon is moved in or out evenly all around.
    """

    def __init__(self, low, high, axis: int, lo_w: float, hi_w: float):
        self.axis = int(axis)
        self.walls = raster.Walls(low, high, lo_w, hi_w)
        ends = [Prism(v, axis, lo_w, hi_w) for v in (low, high)]
        ends.sort(key=lambda end: float(np.prod(end.hi - end.lo)))
        self._smallest, self._largest = ends
        self.lo_w, self.hi_w = self._largest.lo_w, self._largest.hi_w
        self.lo, self.hi, self.flat_box = (self._largest.lo, self._largest.hi,
                                           self._largest.flat_box)

    def relation(self, lo_b, hi_b) -> np.ndarray:
        # undecided between the smallest and the largest cross-section, whatever the height
        within, reach = self._smallest.relation(lo_b, hi_b), self._largest.relation(lo_b, hi_b)
        return np.where(reach < 0, reach, np.maximum(within, 0))

    def sloped(self, lo_b, hi_b) -> np.ndarray:
        p, q = transverse(self.axis)
        section = lo_b[p], hi_b[p], lo_b[q], hi_b[q]
        return ((self._largest._section_relation(*section) >= 0)
                & (self._smallest._section_relation(*section) <= 0))

    def _sides(self, vol: Volumes, lo_b, hi_b):
        """The side walls that pass through every volume: ``(row, normal, g, count, f)`` as in
        :func:`_side_directions`."""
        w = self.axis
        p, q = transverse(w)
        row, normal, level = self.walls.through(lo_b[:, p], hi_b[:, p], lo_b[:, q], hi_b[:, q],
                                                lo_b[:, w], hi_b[:, w])
        plane = np.empty(normal.shape)
        plane[:, [p, q, w]] = normal
        sub = vol.take(row)
        # the part of the volume on the inner side of every wall that passes through it
        g = (raster.halfspace_fraction(sub, plane, level - np.sum(plane * sub.center, axis=1))
             if row.size else np.zeros(0))
        count = np.bincount(row, minlength=vol.n)
        f = np.zeros(vol.n)
        # no wall: the volume is between them or outside, all of it
        free = np.flatnonzero(count == 0)
        f[free] = self.walls.contains(vol.center[free, p], vol.center[free, q],
                                      np.clip(vol.center[free, w], self.lo_w, self.hi_w))
        one = count[row] == 1
        f[row[one]] = g[one]
        many = np.flatnonzero(count > 1)
        if many.size:
            f[many] = raster.slanted_fraction(vol.take(many), self.walls, w, -np.inf, np.inf)
        return row, plane, g, count, f

    def slopes(self, vol: Volumes):
        lo_b, hi_b = vol.bounds()
        row, normal, g, count, f = self._sides(vol, lo_b, hi_b)
        dyads = _side_dyads(f, row, normal, g, count)
        out = np.flatnonzero((lo_b[:, self.axis] < self.lo_w) | (hi_b[:, self.axis] > self.hi_w))
        if out.size:
            f[out] = raster.slanted_fraction(vol.take(out), self.walls, self.axis, self.lo_w, self.hi_w)
        return f, dyads

    def measure(self, vol: Volumes):
        w = self.axis
        lo_b, hi_b = vol.bounds()
        row, plane, g, count, f = self._sides(vol, lo_b, hi_b)
        vec = _side_directions(f, row, plane, g, count)
        flat = 1.0 - f <= TOL
        # an end of the extrusion cuts the volume as well
        ends = np.flatnonzero((f > TOL) & ((lo_b[:, w] < self.lo_w) | (hi_b[:, w] > self.hi_w)))
        if ends.size:
            cap = raster.box_fraction(vol.take(ends), *self.flat_box)
            vec[ends, w] = np.hypot(vec[ends, w], 1.0 - cap)
            f[ends] = cap
            rim = ends[~flat[ends]]
            if rim.size:
                f[rim] = raster.slanted_fraction(vol.take(rim), self.walls, w, self.lo_w, self.hi_w)
        return f, _squares(vec), flat

    def _has(self, x, y, z, margin) -> np.ndarray:
        r = [np.asarray(c) for c in (x, y, z)]
        w = self.axis
        p, q = transverse(w)
        # what the smallest cross-section holds, and what the largest one leaves out, is decided
        # for a whole column of points along the extrusion
        column = np.broadcast_arrays(r[p], r[q])
        within, reach = (end._section_inside(*column) for end in (self._smallest, self._largest))
        height = _between(r[w], self.lo_w, self.hi_w, margin)
        out = np.array(within & height)
        rest = np.nonzero(reach & ~within & height)
        if rest[0].size:
            pts = [np.broadcast_to(r[d], out.shape)[rest] for d in (p, q, w)]
            out[rest] = self.walls.contains(*pts)
        return out

    def sliced(self, d: int, value: float) -> list:
        w = self.axis
        if d == w:
            if not self.lo_w <= value <= self.hi_w:
                return []
            return [Prism(self.walls.outline(value), w, -np.inf, np.inf)]
        # between two heights at which a vertex passes the plane, the cut is made of trapezoids
        walls = self.walls
        col = transverse(w).index(d)
        with np.errstate(divide="ignore", invalid="ignore"):
            pass_at = walls.w0 + (value - walls.low[:, col]) / walls.rate[:, col]
        heights = np.unique(np.r_[self.lo_w, self.hi_w,
                                  pass_at[(pass_at > self.lo_w) & (pass_at < self.hi_w)]])
        turn = slice(None) if transverse(d)[1] == w else slice(None, None, -1)
        out = []
        for w1, w2 in zip(heights[:-1], heights[1:]):
            low, high = walls.crossings(col, value, w1, w2)
            for a, b, c, e in zip(low[0::2], low[1::2], high[1::2], high[0::2]):
                corners = [(a, w1), (b, w1), (c, w2), (e, w2)]
                corners = [pt for k, pt in enumerate(corners) if pt != corners[k - 1]]
                if len(corners) >= 3:
                    out.append(Prism(np.array(corners)[:, turn], d, -np.inf, np.inf))
        return out


class Sampled(_Shape):
    """Any shape that can only say whether a point is inside it.

    The fallback for shapes with no dedicated routine. A cell counts as cut when the corners and
    the centre of its volume do not agree, and its fraction is sampled (a few per cent of the
    volume in accuracy); a feature thinner than a cell can slip between the points.

    Args:
        inside: ``inside(x, y, z) -> bool array`` for arrays of equal shape.
        lo, hi: bounding box.
        holds: the same with the points on the flat faces (:data:`ON_FACE`); by default ``inside``.
    """

    def __init__(self, inside, lo, hi, holds=None):
        self._inside, self._holds = inside, holds or inside
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)
        self.flat_box = None

    def relation(self, lo_b, hi_b) -> np.ndarray:
        lo_b = np.broadcast_arrays(*lo_b)
        hi_b = np.broadcast_arrays(*hi_b)
        mid = [0.5 * (a + b) for a, b in zip(lo_b, hi_b)]
        count = self.inside(*mid).astype(np.int8)
        for pick in itertools.product((0, 1), repeat=3):
            pt = [hi_b[d] if pick[d] else lo_b[d] for d in range(3)]
            count = count + self.inside(*pt)
        out = np.zeros(count.shape, dtype=np.int8)
        out[count == 9] = 1
        out[count == 0] = -1
        return out

    def measure(self, vol: Volumes):
        f, normal = raster.sampled_fraction(vol, self.inside)
        return f, _squares(normal), np.zeros(vol.n, dtype=bool)

    def _has(self, x, y, z, margin) -> np.ndarray:
        x, y, z = np.broadcast_arrays(x, y, z)
        return np.asarray((self._holds if margin else self._inside)(x, y, z), dtype=bool)

    def sliced(self, d: int, value: float) -> list:
        if not self.lo[d] <= value <= self.hi[d]:
            return []

        def frozen(inside):
            def there(x, y, z):
                r = [x, y, z]
                r[d] = np.full(np.shape(r[d]), value)
                return inside(*r)
            return there

        lo, hi = self.lo.copy(), self.hi.copy()
        lo[d], hi[d] = -np.inf, np.inf
        return [Sampled(frozen(self._inside), lo, hi, frozen(self._holds))]


# ---------------------------------------------------------------------------------------------
# The stack
# ---------------------------------------------------------------------------------------------

@dataclass
class Layer:
    """One shape of the stack.

    Attributes:
        shape: one of the shapes above.
        medium: index of its medium, 1 or larger (0 is the background).
        fixed: whether it stays as it is drawn beyond the lines at which the lattice freezes the geometry.
    """

    shape: object
    medium: int
    fixed: bool = False


@dataclass
class Mix:
    """Which media fill the volume of every cell of one field component.

    Attributes:
        axis: the component axis.
        top: ``(nx, ny, nz)`` medium index of the cells that hold one medium only.
        cells: ``(m,)`` flat indices of the cells that hold more than one.
        frac: ``(m, n_media)`` visible volume fraction of every medium in those cells.
        beta: ``(m,)`` weight of the harmonic mean in those cells.
        sampled: how many of those cells were sampled rather than computed exactly.
        volumetric: use the arithmetic mean everywhere (beta = 0).
    """

    axis: int
    top: np.ndarray
    cells: np.ndarray
    frac: np.ndarray
    beta: np.ndarray
    sampled: int = 0
    volumetric: bool = False

    def where(self, medium: int) -> tuple | None:
        """The smallest block of cells, three slices, that holds all of a medium; None when no
        cell has any of it."""
        some = self.top == medium
        some.reshape(-1)[self.cells[self.frac[:, medium] > 0]] = True
        out = []
        for d in range(3):
            at = np.flatnonzero(some.any(axis=tuple(a for a in range(3) if a != d)))
            if not at.size:
                return None
            out.append(slice(int(at[0]), int(at[-1]) + 1))
        return tuple(out)

    def epsilon(self, values, volumetric: bool | None = None, varying=()) -> np.ndarray:
        """The effective permittivity, ``(nx, ny, nz)`` complex.

        Args:
            values: ``(n_media,)`` permittivity of every medium for this component; index 0 is
                the background.
            volumetric: use the arithmetic mean everywhere (beta = 0); by default what the
                ``volumetric`` attribute says.
            varying: the media whose permittivity varies in space, as ``(medium, block,
                permittivity in the block)`` with the block of :meth:`where`; a cell takes the
                value at its own position, and the entry in ``values`` is not used.
        """
        values = np.asarray(values, dtype=np.complex128)
        out = values[self.top]
        for medium, block, field in varying:
            pure = self.top[block] == medium
            out[block][pure] = field[pure]
        if self.cells.size:
            if varying:
                values = self._cell_values(values, varying)
                arith = np.sum(self.frac * values, axis=1)
            else:
                arith = self.frac @ values
            if self.volumetric if volumetric is None else volumetric:
                mixed = arith
            else:
                harm = 1.0 / (np.sum(self.frac / values, axis=1) if varying
                              else self.frac @ (1.0 / values))
                mixed = (1.0 - self.beta) * arith + self.beta * harm
            out.reshape(-1)[self.cells] = mixed
        return out

    def _cell_values(self, values: np.ndarray, varying) -> np.ndarray:
        """``(m, n_media)`` permittivity of every medium in the cells that hold more than one."""
        out = np.tile(values, (self.cells.size, 1))
        at = np.unravel_index(self.cells, self.top.shape)
        for medium, block, field in varying:
            some = np.flatnonzero(self.frac[:, medium] > 0)
            out[some, medium] = field[tuple(i[some] - b.start for i, b in zip(at, block))]
        return out


def _grid_arrays(arrays, win) -> list[np.ndarray]:
    """Per-axis arrays cut to the window and shaped to broadcast over it."""
    out = []
    for d in range(3):
        shape = [1, 1, 1]
        shape[d] = -1
        out.append(arrays[d][win[d]].reshape(shape))
    return out


def _collect(lat: Lattice, layers: list[Layer]):
    """First pass: the pure cells, and one entry per (cell, shape) where a shape cuts a cell and
    can be seen there.

    The last shape comes first, and a cell is left alone once a shape fills it. Where a shape cuts
    a cell with flat faces only, it also hides the shapes under it that end, in this cell, within
    its faces: rings drawn as discs one on top of the other all end in the same plane, and only the
    last disc shows. Returns the medium of the pure cells, the entries, and the cells in which a
    shape was left out for this reason.
    """
    most = max((layer.medium for layer in layers), default=0)
    top = np.zeros(lat.shape, dtype=np.int16 if most < 2 ** 15 else np.int32)
    # -1: nothing yet; -2: a shape fills the cell; else the last one looked at that cuts it with flat faces
    over = np.full(lat.shape, -1, dtype=np.int32)
    spans = [lat.span(d) for d in range(3)]
    lo_all, hi_all = [s[0] for s in spans], [s[1] for s in spans]
    entries = []                                          # (cell, layer, f, q, flat)
    thinned = [np.zeros(0, dtype=np.int64)]
    for s in range(len(layers) - 1, -1, -1):
        shape = layers[s].shape
        win = lat.window(shape.lo, shape.hi)
        if any(w.stop <= w.start for w in win):
            continue
        per_slab = max(1, SLAB // max(1, (win[1].stop - win[1].start)
                                      * (win[2].stop - win[2].start)))
        for i0 in range(win[0].start, win[0].stop, per_slab):
            sub = (slice(i0, min(i0 + per_slab, win[0].stop)), win[1], win[2])
            free = over[sub] != -2
            rel = np.broadcast_to(shape.relation(_grid_arrays(lo_all, sub),
                                                 _grid_arrays(hi_all, sub)), free.shape)
            full = (rel > 0) & free
            cand = np.argwhere((rel == 0) & free)
            for b0 in range(0, len(cand), BLOCK):
                blk = cand[b0:b0 + BLOCK]
                index = blk + [w.start for w in sub]
                hidden = _hidden(lat, layers, shape, index, over[sub][tuple(blk.T)])
                if hidden.any():
                    thinned.append(np.ravel_multi_index(tuple(index[hidden].T), lat.shape))
                    blk = blk[~hidden]
                i, j, k = (blk[:, d] + sub[d].start for d in range(3))
                f, q, flat = shape.measure(lat.volumes(i, j, k))
                whole = f >= 1 - TOL
                if whole.any():
                    full[blk[whole, 0], blk[whole, 1], blk[whole, 2]] = True
                part = (f > TOL) & ~whole
                if part.any():
                    cell = np.ravel_multi_index((i[part], j[part], k[part]), lat.shape)
                    entries.append((cell, np.full(cell.size, s, dtype=np.int32), f[part],
                                    q[part], flat[part]))
                    over.reshape(-1)[cell[flat[part]]] = s
            top[sub][full] = layers[s].medium
            over[sub][full] = -2
    return top, entries, np.unique(np.concatenate(thinned))


def _hidden(lat: Lattice, layers: list[Layer], shape, index, over) -> np.ndarray:
    """In which of the cells ``index`` (n, 3) a shape lies wholly within the later one ``over`` it."""
    out = np.zeros(len(index), dtype=bool)
    for s in np.unique(over[over >= 0]):
        here = np.flatnonzero(over == s)
        lo, hi = lat.volumes(*index[here].T).bounds()
        tol = TOL * (hi - lo)
        flat_lo, flat_hi = layers[s].shape.flat_box
        out[here] = np.all((flat_lo <= np.maximum(shape.lo, lo) + tol)
                           & (flat_hi >= np.minimum(shape.hi, hi) - tol), axis=1)
    return out


def _visible_boxes(vol: Volumes, boxes: list[tuple[np.ndarray, np.ndarray]]) -> list[np.ndarray]:
    """Visible fraction of each of several boxes in every volume, the later covering the earlier:
    inclusion and exclusion of the intersections with the later ones. ``boxes`` hold ``(n, 3)``
    lower and upper bounds."""
    k = len(boxes)
    out = []
    for j in range(k):
        later = range(j + 1, k)
        total = np.zeros(vol.n)
        for size in range(0, k - j):
            for pick in itertools.combinations(later, size):
                lo, hi = boxes[j]
                for i in pick:
                    lo, hi = np.maximum(lo, boxes[i][0]), np.minimum(hi, boxes[i][1])
                total += (-1.0) ** size * raster.box_fraction(vol, lo, hi)
        out.append(np.clip(total, 0.0, 1.0))
    return out


def _united_boxes(vol: Volumes, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fraction of every volume that several boxes ``(k, 3)`` fill together, and the squared normal of
    their common surface. Both are sums over the boxes and their intersections, so they follow the faces
    of the boxes without a jump.

    A part of a volume that leaves out more of it below than above lies that much higher than the middle
    of the volume. The normal is the sum of these shifts, weighted with the parts; for one box with a
    face or two in the volume that is the normal of :meth:`Box.measure`.
    """
    total, shift = np.zeros(vol.n), np.zeros((vol.n, 3))
    for size in range(1, len(lo) + 1):
        for pick in map(list, itertools.combinations(range(len(lo)), size)):
            a, b = lo[pick].max(axis=0), hi[pick].min(axis=0)
            if np.any(a >= b):
                continue
            part = (-1.0) ** (size - 1) * raster.box_fraction(vol, a, b)
            total += part
            for d in range(3):
                shift[:, d] += part * (raster.box_fraction(vol, *_slab(d, -np.inf, a[d]))
                                       - raster.box_fraction(vol, *_slab(d, b[d], np.inf)))
    shift[np.abs(shift) < TOL] = 0.0
    return np.clip(total, 0.0, 1.0), _squares(shift)


def _alike(table: np.ndarray) -> list[np.ndarray]:
    """The numbers of the rows of ``table`` in groups of equal rows."""
    if not len(table):
        return []
    which, count = np.unique(table, axis=0, return_inverse=True, return_counts=True)[1:]
    return np.split(np.argsort(np.reshape(which, -1), kind="stable"), np.cumsum(count)[:-1])


def _hits(layers: list[Layer], stack: np.ndarray, x, y, z) -> list[np.ndarray]:
    """For each column of ``stack`` ``(cells, k)``, which hold numbers of layers: whether the points
    ``(cells, n)`` are in the shape of that layer. A shape is asked once for all of its cells."""
    out = []
    for column in stack.T:
        hit = np.empty(x.shape, dtype=bool)
        for at in _alike(column[:, None]):
            hit[at] = layers[column[at[0]]].shape.inside(x[at], y[at], z[at])
        out.append(hit)
    return out


def _joined(lat: Lattice, layers: list[Layer], cells, stack, medium_of, f, q, flat):
    """Shapes of one medium that follow each other in a cell count as one body.

    The face between two pieces of a body is no interface: a waveguide drawn in two parts has the
    averages of the whole one. ``stack`` ``(cells, k)`` are the layers that cut each cell, ``f``,
    ``q`` and ``flat`` what each of them measures alone. Returns ``(f, q)`` with the fraction and
    the squared normal of the joined body in the place of its first piece and a fraction of 0 for
    the others.
    """
    medium = medium_of[stack]
    same = medium[:, 1:] == medium[:, :-1]
    rows = np.flatnonzero(same.any(axis=1))
    if not rows.size:
        return f, q
    f_new, q_new = f.copy(), q.copy()
    for r in _alike(same[rows]):
        r = rows[r]
        for run in np.split(np.arange(stack.shape[1]), np.flatnonzero(~same[r[0]]) + 1):
            if run.size < 2:
                continue
            vol = lat.volumes(*np.unravel_index(cells[r], lat.shape))
            pieces = stack[np.ix_(r, run)]
            total, square = np.zeros(vol.n), np.zeros((vol.n, 3))
            boxes = flat[np.ix_(r, run)].all(axis=1) & (run.size <= MAX_BOXES)
            at = np.flatnonzero(boxes)
            for few in _alike(pieces[at]):
                few = at[few]
                sub = vol.take(few)
                lo, hi = (np.stack(b) for b in zip(*(layers[s].shape.flat_box for s in pieces[few[0]])))
                total[few], square[few] = _united_boxes(sub, lo, hi)
                whole, across, _ = Box(lo.min(axis=0), hi.max(axis=0)).measure(sub)
                one = np.abs(whole - total[few]) < TOL                    # pieces that make up a box
                square[few] = np.where(one[:, None], across, square[few])
            at = np.flatnonzero(~boxes)
            for few in np.split(at, np.arange(BLOCK // 16, at.size, BLOCK // 16)):
                if few.size:
                    total[few], normal = raster.sampled_fraction(
                        vol.take(few), lambda x, y, z: np.any(_hits(layers, pieces[few], x, y, z), axis=0),
                        chunk=few.size)
                    square[few] = _squares(normal)
            filled = (total < TOL) | (total > 1 - TOL)
            f_new[np.ix_(r, run)] = 0.0
            f_new[r, run[0]] = np.where(filled, 0.0, total)
            q_new[r, run[0]] = square
    none = np.all(f_new * (1.0 - f_new) == 0, axis=1)         # no interface left: one medium
    return np.where(none[:, None], f, f_new), np.where(none[:, None, None], q, q_new)


#: How a medium is averaged at its surface (the ``ways`` of :func:`mix`): with the harmonic mean
#: across the surface and the arithmetic one along it; not at all; with the arithmetic mean only,
#: for the components along the surface (at least 60 degrees from its normal) or for all of them.
#: Where media of several kinds meet in a cell, the one that asks for less averaging decides.
POLARIZED, STAIRCASED, ALONG, VOLUMETRIC = 0, 1, 2, 3


def mix(lat: Lattice, layers: list[Layer], n_media: int | None = None, staircased=(),
        ways=None) -> Mix:
    """Visible volume fractions and the weight of the harmonic mean for one field component.

    Args:
        layers: the shapes, the later covering the earlier.
        n_media: number of media, the background included; by default the largest index plus one.
        staircased: indices of the media that are not averaged (0 is the background). A cell in
            which one of them is visible next to anything else, or visible at the position of the
            field component, takes the medium at that position: the last shape that holds it, or
            the background.
        ways: for every medium how it is averaged, in place of ``staircased``.
    """
    if n_media is None:
        n_media = 1 + max((layer.medium for layer in layers), default=0)
    zones = lat.zones()
    if len(zones) == 1 and zones[0].whole:
        top, cells, frac, dirs, sampled = _mix_zone(lat, layers, n_media)
    else:
        top, cells, frac, dirs, sampled = _merge(lat, zones, layers, n_media)
    if ways is None:
        ways = np.full(n_media, POLARIZED)
        ways[[int(m) for m in staircased]] = STAIRCASED
    ways = np.asarray(ways)
    flagged = ways == STAIRCASED
    in_steps = frac[:, flagged].sum(axis=1) > TOL
    if np.any(ways > STAIRCASED):
        across = dirs[:, lat.axis] >= 0.25                    # the squared cosine to the normal
        in_steps |= across & (frac[:, ways == ALONG].sum(axis=1) > TOL)
        plain = frac[:, ways > STAIRCASED].sum(axis=1) > TOL
        dirs = np.where(plain[:, None], 0.0, dirs)            # no harmonic part
    if flagged.any() or in_steps.any():
        mask = np.zeros(lat.shape, dtype=bool)
        mask.reshape(-1)[cells[in_steps]] = True
        blocks = []
        for zone in zones:
            index = tuple(slice(zone.start[d], zone.start[d] + zone.lat.shape[d])
                          for d in range(3))
            stack = zone.layers(layers)
            # a staircased shape also takes the positions at which it is the visible one (a sheet has
            # no volume); a cell that holds nothing but a staircased medium is right as it is
            held = np.zeros(zone.lat.shape, dtype=bool)
            for layer in stack:
                win = zone.lat.reach(layer)
                if not flagged[layer.medium] or any(w.stop <= w.start for w in win):
                    continue
                x, y, z = _grid_arrays(zone.lat.node, win)
                inside = np.broadcast_to(layer.shape.holds(x, y, z),
                                         tuple(w.stop - w.start for w in win))
                held[win] |= inside & ~flagged[top[index][win]]
            if held.any():
                there = top[index].copy()
                _node_media(zone.lat, stack, held, there)
                mask[index] |= held & flagged[there]
            blocks.append((zone, index, stack))
        for zone, index, stack in blocks:
            # a volume on a seam is held by two zones: the one with its upper half sets it
            own = mask[index]
            for d in range(3):
                shape = [1, 1, 1]
                shape[d] = -1
                own = own & (zone.side[d] >= 0).reshape(shape)
            _node_media(zone.lat, stack, own, top[index])
        keep = ~mask.reshape(-1)[cells]
        cells, frac, dirs = cells[keep], frac[keep], dirs[keep]
    return Mix(lat.axis, top, cells, frac, dirs[:, lat.axis], sampled)


def _node_media(lat: Lattice, layers: list[Layer], mask: np.ndarray, out: np.ndarray) -> None:
    """For the cells marked in ``mask``, write into ``out`` the medium at the position of the
    field component: the last shape that holds it, or the background."""
    if not mask.any():
        return
    out[mask] = 0
    for layer in layers:
        win = lat.reach(layer)
        if any(w.stop <= w.start for w in win):
            continue
        ijk = np.argwhere(mask[win])
        if not len(ijk):
            continue
        x, y, z = (lat.node[d][win[d]][ijk[:, d]] for d in range(3))
        hold = ijk[np.asarray(layer.shape.holds(x, y, z), dtype=bool)]
        out[win][hold[:, 0], hold[:, 1], hold[:, 2]] = layer.medium


def _merge(lat: Lattice, zones: list[_Zone], layers: list[Layer], n_media: int):
    """Mix every zone and put the halves of the volumes on the seams together.

    A volume held in halves takes the fractions of its halves, weighted by their share of it. Its
    normal is that of the interfaces inside the halves and, where two halves differ in what they
    hold, of the plane between them.
    """
    most = max((layer.medium for layer in layers), default=0)
    top = np.zeros(lat.shape, dtype=np.int16 if most < 2 ** 15 else np.int32)
    seam = np.zeros(lat.shape, dtype=bool)
    seam_axes = [d for d in range(3) if lat.seams(d)]
    for d in seam_axes:
        index = [slice(None)] * 3
        index[d] = lat.seams(d)
        seam[tuple(index)] = True
    seam_cells = np.flatnonzero(seam)
    total = np.zeros((seam_cells.size, n_media))              # sum of share * fraction
    vec = np.zeros((seam_cells.size, 3))                      # sum of weight * squared cosines
    halves = {d: np.zeros((2, seam_cells.size, n_media)) for d in seam_axes}
    cells, frac, dirs, sampled = [], [], [], 0
    for zone in zones:
        z_top, z_cells, z_frac, z_dirs, count = _mix_zone(zone.lat, zone.layers(layers), n_media)
        sampled += count
        dims = zone.lat.shape
        index = tuple(slice(zone.start[d], zone.start[d] + dims[d]) for d in range(3))
        on_seam = np.zeros(dims, dtype=bool)
        for d in seam_axes:
            shape = [1, 1, 1]
            shape[d] = -1
            on_seam |= (zone.side[d] != 0).reshape(shape)
        np.copyto(top[index], z_top, where=~on_seam)
        where = np.unravel_index(z_cells, dims)
        z_global = np.ravel_multi_index(tuple(where[d] + zone.start[d] for d in range(3)),
                                        lat.shape)
        split = on_seam.reshape(-1)[z_cells]
        cells.append(z_global[~split])
        frac.append(z_frac[~split])
        dirs.append(z_dirs[~split])
        loc = np.argwhere(on_seam)                            # every half held here, in order
        if not len(loc):
            continue
        rows = np.searchsorted(seam_cells, np.ravel_multi_index(
            tuple(loc[:, d] + zone.start[d] for d in range(3)), lat.shape))
        share = np.ones(len(loc))
        for d in seam_axes:
            share *= zone.share[d][loc[:, d]]
        f = np.zeros((len(loc), n_media))
        f[np.arange(len(loc)), z_top[tuple(loc.T)]] = 1.0     # a half that holds one medium
        q = np.zeros((len(loc), 3))
        if split.any():
            pos = np.searchsorted(np.ravel_multi_index(tuple(loc.T), dims), z_cells[split])
            f[pos], q[pos] = z_frac[split], z_dirs[split]
        np.add.at(total, rows, share[:, None] * f)
        np.add.at(vec, rows, (share * np.sum(f * (1.0 - f), axis=1))[:, None] * q)
        for d in seam_axes:
            side = zone.side[d][loc[:, d]]
            for half, sign in ((0, -1), (1, 1)):
                pick = side == sign
                np.add.at(halves[d][half], rows[pick], share[pick, None] * f[pick])
    if seam_cells.size:
        total /= total.sum(axis=1, keepdims=True)
        for d in seam_axes:
            w_lo, w_hi = halves[d][0].sum(axis=1), halves[d][1].sum(axis=1)
            both = (w_lo > 0) & (w_hi > 0)
            differ = np.zeros(seam_cells.size)
            differ[both] = 0.5 * np.abs(halves[d][0][both] / w_lo[both, None]
                                        - halves[d][1][both] / w_hi[both, None]).sum(axis=1)
            vec[:, d] += 2.0 * w_lo * w_hi * differ
        top.reshape(-1)[seam_cells] = total.argmax(axis=1)
        mixed = total.max(axis=1) < 1 - TOL
        norm = vec[mixed].sum(axis=1, keepdims=True)
        cells.append(seam_cells[mixed])
        frac.append(total[mixed])
        dirs.append(np.where(norm > 0, vec[mixed] / np.where(norm > 0, norm, 1.0), 1.0 / 3.0))
    cells = np.concatenate(cells)
    order = np.argsort(cells, kind="stable")
    return (top, cells[order].astype(np.int64), np.concatenate(frac)[order],
            np.concatenate(dirs)[order], sampled)


def _mix_zone(lat: Lattice, layers: list[Layer], n_media: int):
    """One block of volumes against one stack: ``(top, cells, frac, dirs, sampled)`` as in
    :class:`Mix`, with the squared direction cosines of the normal in place of ``beta``."""
    top, entries, thinned = _collect(lat, layers)
    empty = (top, np.zeros(0, dtype=np.int64), np.zeros((0, n_media)), np.zeros((0, 3)), 0)
    if not entries:
        return empty
    cell = np.concatenate([e[0] for e in entries])
    layer_of = np.concatenate([e[1] for e in entries])
    frac_of = np.concatenate([e[2] for e in entries])
    dirs_of = np.concatenate([e[3] for e in entries])
    flat_of = np.concatenate([e[4] for e in entries])
    order = np.lexsort((layer_of, cell))
    cell, layer_of, frac_of, dirs_of, flat_of = (x[order] for x in
                                                 (cell, layer_of, frac_of, dirs_of, flat_of))
    medium_of = np.array([layer.medium for layer in layers], dtype=np.int64)
    # the box each shape reduces to inside a cell it cuts with flat faces only (nan: it has none)
    flat_lo = np.full((len(layers), 3), np.nan)
    flat_hi = np.full((len(layers), 3), np.nan)
    for s, layer in enumerate(layers):
        if layer.shape.flat_box is not None:
            flat_lo[s], flat_hi[s] = layer.shape.flat_box
    cells, start, count = np.unique(cell, return_index=True, return_counts=True)
    base = top.reshape(-1)[cells]                         # the medium under every visible entry
    thinned = np.isin(cells, thinned)
    rows = np.arange(cells.size)
    frac = np.zeros((cells.size, n_media))
    dirs = np.zeros((cells.size, 3))
    sampled = 0

    one = count == 1
    e = start[one]
    np.add.at(frac, (rows[one], base[one]), 1.0 - frac_of[e])
    np.add.at(frac, (rows[one], medium_of[layer_of[e]]), frac_of[e])
    dirs[one] = dirs_of[e]

    for k in np.unique(count[~one]):
        sel = rows[count == k]
        ent = start[sel][:, None] + np.arange(k)[None, :]           # (cells, k) entry indices
        # direction: the entries weighted by how much of an interface each one makes
        f, q = _joined(lat, layers, cells[sel], layer_of[ent], medium_of, frac_of[ent],
                       dirs_of[ent], flat_of[ent])
        weight = f * (1.0 - f)
        dirs[sel] = (np.einsum("ck,ckd->cd", weight, q) / weight.sum(axis=1, keepdims=True))
        exact = flat_of[ent].all(axis=1) if k <= MAX_BOXES else np.zeros(sel.size, dtype=bool)
        idx = np.unravel_index(cells[sel], lat.shape)
        if exact.any():
            rows_x, ent_x = sel[exact], ent[exact]
            vol = lat.volumes(*(i[exact] for i in idx))
            boxes = [(flat_lo[layer_of[ent_x[:, j]]], flat_hi[layer_of[ent_x[:, j]]])
                     for j in range(k)]
            seen = _visible_boxes(vol, boxes)
            for j in range(k):
                np.add.at(frac, (rows_x, medium_of[layer_of[ent_x[:, j]]]), seen[j])
            np.add.at(frac, (rows_x, base[rows_x]), np.clip(1.0 - sum(seen), 0.0, 1.0))
        rest = ~exact
        if rest.any():
            rows_s, ent_s = sel[rest], ent[rest]
            sampled += rows_s.size
            for b0 in range(0, rows_s.size, BLOCK // 16):
                blk = slice(b0, b0 + BLOCK // 16)
                r, stack = rows_s[blk], layer_of[ent_s[blk]]
                vol = lat.volumes(*(i[rest][blk] for i in idx))
                pts, wts = raster.sample_points(vol)
                hit = _hits(layers, stack, pts[..., 0], pts[..., 1], pts[..., 2])
                exact_f = frac_of[ent_s[blk]]                     # (cells, k), each one alone
                # the top-most shape is covered by nothing: its fraction is exact, and the
                # sampled shares of what is under it are scaled to the rest
                on_top = np.full(wts.shape, -1)
                for j in range(k):
                    on_top[hit[j]] = j
                seen = [np.sum(wts * (on_top == j), axis=1) for j in range(k)]
                under = 1.0 - seen[-1]
                scale = np.where(under > 0, (1.0 - exact_f[:, -1])
                                 / np.where(under > 0, under, 1.0), 0.0)
                seen = [x * scale for x in seen[:-1]] + [exact_f[:, -1]]
                if k == 2:
                    # both fractions are known exactly; only their overlap is sampled (not
                    # where a third shape was left out: there it is no better, and the fraction
                    # stays what it is with that shape)
                    both = np.sum(wts * (hit[0] & hit[1]), axis=1)
                    seen[0] = np.where(thinned[r], seen[0], np.clip(exact_f[:, 0] - both, 0.0, 1.0))
                for j in range(k):
                    np.add.at(frac, (r, medium_of[stack[:, j]]), seen[j])
                np.add.at(frac, (r, base[r]), np.clip(1.0 - sum(seen), 0.0, 1.0))
    frac /= frac.sum(axis=1, keepdims=True)
    # a cell whose shapes all hold the medium underneath is not mixed, but keeping it is harmless
    return top, cells.astype(np.int64), frac, dirs, sampled
