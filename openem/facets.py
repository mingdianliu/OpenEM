# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Bodies inside a closed surface of triangles (an STL file) in the averaging of :mod:`openem.mixing`.

Most cells at such a surface are cut by one flat facet. Their fraction and their normal are exact: the
part of the volume on one side of a plane. Only the cells at the edges, where several facets meet, are
sampled. Without this every cell in the box around the body would ask for nine points, and every cell at
its surface for some hundreds.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from openem import raster
from openem.em.triangles import TriangleMesh, by_square, counted
from openem.mixing import Sampled, _dyads, _squares
from openem.raster import Volumes

#: Facets whose normals differ by less than this (and that lie as close to each other at the cell, in
#: units of its size) are one plane: an STL file holds its corners with seven digits.
ONE_PLANE = 1e-4

#: So many points in a row of a table of points are the sample points of one cell.
CLOUD = 64

#: Pairs of a cell and a triangle that are looked at together
CHUNK = 2_000_000


class Facets(Sampled):
    """The body inside the closed surface ``mesh``."""

    def __init__(self, mesh: TriangleMesh):
        super().__init__(mesh.encloses, *mesh.bounds, holds=mesh.inside)
        self._mesh = mesh
        some = np.any(mesh.normals != 0, axis=1)              # a triangle without an area bounds nothing
        self._corners, self._normals = mesh.triangles[some], mesh.normals[some]
        self._offsets = np.einsum("td,td->t", self._normals, self._corners[:, 0])
        self._low, self._high = self._corners.min(axis=1), self._corners.max(axis=1)
        self._n = int(np.clip(3 * np.sqrt(len(self._corners)), 1, 1000))
        self._origin = np.array(mesh.bounds[0][:2])
        self._size = np.maximum(np.array(mesh.bounds[1][:2]) - self._origin, 1e-300) / self._n
        self._starts, self._listed = by_square((self._corners[..., :2] - self._origin) / self._size, self._n)

    def _square(self, points: np.ndarray) -> np.ndarray:
        return np.clip(((points[:, :2] - self._origin) / self._size).astype(int), 0, self._n - 1)

    def relation(self, lo_b, hi_b) -> np.ndarray:
        line = [(1,) * d + (-1,) + (1,) * (2 - d) for d in range(3)]
        lo, hi = [np.ravel(v) for v in lo_b], [np.ravel(v) for v in hi_b]
        if any(np.shape(lo_b[d]) != np.reshape(lo[d], line[d]).shape
               or np.any(np.diff(lo[d]) < 0) or np.any(np.diff(hi[d]) < 0) for d in range(3)):
            return super().relation(lo_b, hi_b)
        shape = tuple(v.size for v in lo)
        mid = [0.5 * (a + b) for a, b in zip(lo, hi)]
        out = np.where(self._mesh.inside_meshgrid(*mid, once=True), 1, -1).astype(np.int8).reshape(-1)
        # the cells that a triangle may reach into: those of the box around it that its plane cuts
        first = np.stack([np.searchsorted(hi[d], self._low[:, d]) for d in range(3)], axis=1)
        last = np.stack([np.searchsorted(lo[d], self._high[:, d], side="right") for d in range(3)], axis=1)
        many = np.maximum(last - first, 0)
        ends = np.searchsorted(np.cumsum(many.prod(axis=1)), np.arange(CHUNK, many.prod(axis=1).sum(), CHUNK))
        for part in np.split(np.arange(len(many)), np.unique(ends) + 1):
            t, k = counted(many[part].prod(axis=1))
            t = part[t]
            i = first[t, 0] + k // (many[t, 1] * many[t, 2])
            j, m = first[t, 1] + k // many[t, 2] % many[t, 1], first[t, 2] + k % many[t, 2]
            away, reach = -self._offsets[t], np.zeros(t.size)
            for d, at in enumerate((i, j, m)):
                away += self._normals[t, d] * mid[d][at]
                reach += np.abs(self._normals[t, d]) * 0.5 * (hi[d][at] - lo[d][at])
            cut = np.abs(away) <= reach
            out[np.ravel_multi_index((i[cut], j[cut], m[cut]), shape)] = 0
        return out.reshape(shape)

    def _cut(self, vol: Volumes) -> tuple[np.ndarray, np.ndarray]:
        """The fraction of every volume inside and ``(n, 3)`` a vector across the surface there."""
        cell, triangle = self._touching(*vol.bounds())
        f, normal = np.zeros(vol.n), np.zeros((vol.n, 3))
        cells, first = np.unique(cell, return_index=True)
        rest = np.setdiff1d(np.arange(vol.n), cells)          # no triangle is there: whole or empty
        f[rest] = self.inside(*vol.center[rest].T)
        if cells.size:
            lead = np.zeros(vol.n, dtype=int)
            lead[cells] = triangle[first]
            n = self._normals[lead[cell]]
            size = np.max(np.subtract(*vol.bounds()[::-1]), axis=1)
            apart = (np.einsum("pd,pd->p", self._normals[triangle] - n, vol.center[cell])
                     - self._offsets[triangle] + self._offsets[lead[cell]])
            other = ((np.abs(self._normals[triangle] - n).max(axis=1) > ONE_PLANE)
                     | (np.abs(apart) > ONE_PLANE * size[cell]))
            many = np.isin(cells, cell[other])
            f[cells[~many]], normal[cells[~many]] = self._one_side(vol.take(cells[~many]), lead[cells[~many]])
            f[cells[many]], normal[cells[many]] = raster.sampled_fraction(vol.take(cells[many]), self.inside)
        return f, normal

    def measure(self, vol: Volumes):
        f, normal = self._cut(vol)
        return f, _squares(normal), np.zeros(vol.n, dtype=bool)

    def slopes(self, vol: Volumes):
        f, normal = self._cut(vol)
        return f, _dyads(normal)

    def _has(self, x, y, z, margin) -> np.ndarray:
        x, y, z = np.broadcast_arrays(x, y, z)
        if margin or x.ndim != 2 or x.shape[1] < CLOUD:
            return super()._has(x, y, z, margin)
        parts = np.array_split(np.stack([x, y, z], axis=-1), len(x) // 2048 + 1)
        return np.concatenate([self._clouds(part) for part in parts])

    def _clouds(self, points: np.ndarray) -> np.ndarray:
        """Which of the points ``(rows, n, 3)`` are inside, where those of a row are the sample points of
        one cell. The planes of the facets there divide the cell into pieces, and no facet lies within a
        piece: one point says whether all of it is inside."""
        shape = points.shape[:2]
        cell, triangle = self._touching(points.min(axis=1), points.max(axis=1))
        first, last = (np.searchsorted(cell, np.arange(shape[0]), side=side) for side in ("left", "right"))
        most = int((last - first).max(initial=0))
        if most > shape[1]:
            return super()._has(*np.moveaxis(points, -1, 0), 0.0)
        names = np.random.default_rng(0).random(most)
        piece, far = np.zeros(shape), np.full(shape, np.inf)
        for k in range(most):
            row = np.flatnonzero(last - first > k)
            t = triangle[first[row] + k]
            off = np.einsum("cpd,cd->cp", points[row], self._normals[t]) - self._offsets[t][:, None]
            piece[row] += names[k] * (off > 0)
            far[row] = np.minimum(far[row], np.abs(off))
        order = np.lexsort((-far, piece), axis=1)             # first the point farthest from the planes
        ranked = np.take_along_axis(piece, order, axis=1)
        new = np.ones(shape, dtype=bool)
        new[:, 1:] = ranked[:, 1:] != ranked[:, :-1]
        row, place = np.nonzero(new)
        held = super()._has(*points[row, order[row, place]].T, 0.0)
        out = np.zeros(shape, dtype=bool)
        np.put_along_axis(out, order, held[np.cumsum(new).reshape(shape) - 1], axis=1)
        return out

    def _one_side(self, vol: Volumes, triangle: np.ndarray):
        """The part of each volume behind the plane of its triangle, and the normal of the plane."""
        normal, offset = self._normals[triangle], self._offsets[triangle]
        away = offset - np.einsum("cd,cd->c", normal, vol.center)
        half = 0.5 * np.subtract(*vol.bounds()[::-1])
        reach = np.sum(np.abs(normal) * half, axis=1)         # of the corner farthest off along the normal
        held = []
        for side in (-1, 1):                                  # a point near that corner on either side
            back = np.minimum(1e-3, 0.5 * (reach - side * away) / reach)
            held.append(self.inside(*(vol.center + (side * (1 - back))[:, None] * half * np.sign(normal)).T))
        behind, before = held
        f = raster.halfspace_fraction(vol, normal, away)
        for d in range(3):                                    # a plane across an axis: without rounding
            for sign in (-1, 1):
                flat = np.flatnonzero(sign * normal[:, d] > 1 - 1e-15)
                lo, hi = np.full((flat.size, 3), -np.inf), np.full((flat.size, 3), np.inf)
                (hi if sign > 0 else lo)[:, d] = sign * offset[flat]
                if flat.size:
                    f[flat] = raster.box_fraction(vol.take(flat), lo, hi)
        # a triangle that is in part within another body may have its normal turned inwards, and a facet
        # with the body on both sides is no surface
        return np.select([behind & before, behind, before], [1.0, f, 1.0 - f], 0.0), normal

    def sliced(self, d: int, value: float) -> list:
        """The cross-section at ``coordinate d = value``, extruded along ``d`` without end."""
        axes = getattr(self, "_axes", ())
        if d in axes:
            return [self]
        piece = self._mesh.section(d, value) if self.lo[d] <= value <= self.hi[d] else None
        return [] if piece is None else [_Endless(piece, axes + (d,))]

    def _touching(self, lo: np.ndarray, hi: np.ndarray) -> tuple:
        """The pairs of a box ``[lo, hi]`` and a triangle that share a point inside the box."""
        first, last = self._square(lo), self._square(hi)
        count = last - first + 1
        box, k = counted(count.prod(axis=1))
        square = (first[box, 0] + k // count[box, 1]) * self._n + first[box, 1] + k % count[box, 1]
        many = self._starts[square + 1] - self._starts[square]
        ends = np.searchsorted(np.cumsum(many), np.arange(CHUNK, many.sum(), CHUNK))
        pairs = [np.zeros((0, 2), dtype=int)]
        half, mid = 0.5 * (hi - lo) * (1 - 1e-9), 0.5 * (hi + lo)   # what ends on a side is not inside
        for part in np.split(np.arange(many.size), np.unique(ends) + 1):
            who, k = counted(many[part])
            b, t = box[part][who], self._listed[self._starts[square[part][who]] + k]
            near = np.all((self._low[t] < mid[b] + half[b]) & (self._high[t] > mid[b] - half[b]), axis=1)
            b, t = b[near], t[near]
            hit = _meet(self._corners[t] - mid[b][:, None], self._normals[t], half[b])
            pairs.append(np.stack([b[hit], t[hit]], axis=1))
        pairs = np.unique(np.concatenate(pairs), axis=0)
        return pairs[:, 0], pairs[:, 1]


class _Endless(Facets):
    """A body without end along the ``axes``: ``mesh`` is a piece of it about 0, longer than any cell."""

    def __init__(self, mesh: TriangleMesh, axes: tuple):
        super().__init__(mesh)
        self._axes = axes
        self.lo[list(axes)], self.hi[list(axes)] = -np.inf, np.inf

    def _has(self, x, y, z, margin) -> np.ndarray:
        r = [np.zeros_like(v) if d in self._axes else v for d, v in enumerate((x, y, z))]
        return np.broadcast_to(super()._has(*r, margin), np.broadcast(x, y, z).shape)

    def relation(self, lo_b, hi_b) -> np.ndarray:
        one = [np.zeros((1, 1, 1)) if d in self._axes else None for d in range(3)]
        out = super().relation([b if o is None else o for b, o in zip(lo_b, one)],
                               [b if o is None else o for b, o in zip(hi_b, one)])
        return np.broadcast_to(out, np.broadcast(*lo_b).shape)

    def _cut(self, vol: Volumes):
        center = vol.center.copy()
        center[:, list(self._axes)] = 0.0
        return super()._cut(replace(vol, center=center))


def _meet(corners: np.ndarray, normals: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Which triangles ``(n, 3, 3)`` share a point with the box of half the size ``half`` ``(n, 3)`` about
    the origin. The boxes around them are known to meet; two convex bodies are apart if they are apart
    along a face normal or along the cross product of two edges."""
    out = np.abs(np.einsum("nd,nd->n", normals, corners[:, 0])) < np.einsum("nd,nd->n", np.abs(normals), half)
    edges = np.roll(corners, -1, axis=1) - corners
    for d in range(3):
        u, v = (d + 1) % 3, (d + 2) % 3
        for e in range(3):                                    # the axis is unit vector d x edge e
            along = corners[..., v] * edges[:, e, u][:, None] - corners[..., u] * edges[:, e, v][:, None]
            reach = half[:, v] * np.abs(edges[:, e, u]) + half[:, u] * np.abs(edges[:, e, v])
            out &= (along.min(axis=1) <= reach) & (along.max(axis=1) >= -reach)   # 0 and 0: no axis
    return out
