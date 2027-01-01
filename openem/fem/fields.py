# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The fields at given points, from the unknowns of a solution."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from openem.fem import assembly
from openem.fem.element import element, shape
from openem.fem.space import Space

#: How far outside an element a point may lie, as a part of its size, to count as inside
SLACK = 1e-6
#: Steps of Newton's method in a curved element
STEPS = 12


class Points:
    """Points ``(n, 3)`` in the unit of the mesh with the elements they lie in.

    Attributes:
        cell: The element of every point, -1 for a point outside the mesh.
        place: The point in the unit element, ``(n, 3)``.
    """

    def __init__(self, space: Space, points: np.ndarray):
        self.space, self.points = space, np.asarray(points, dtype=np.float64).reshape(-1, 3)
        self.cell = np.full(len(self.points), -1)
        self.place = np.zeros_like(self.points)
        if not len(self.points):
            return
        x = space.nodes[space.cells]
        centre = x.mean(axis=1)
        reach = np.linalg.norm(x - centre[:, None], axis=2).max(axis=1) * (1 + SLACK)
        near = np.nonzero(np.all((centre + reach[:, None] >= self.points.min(axis=0))
                                 & (centre - reach[:, None] <= self.points.max(axis=0)), axis=1))[0]
        tree = cKDTree(self.points)
        straight = assembly.flat(space.nodes, space.cells)
        depth = np.full(len(self.points), -np.inf)           # the smallest coordinate of the four corners
        for part in np.array_split(near, max(1, len(near) // 200_000)):
            found = tree.query_ball_point(centre[part], reach[part])
            count = np.fromiter(map(len, found), dtype=np.int64, count=len(found))
            if not count.sum():
                continue
            point = np.concatenate([np.asarray(f, dtype=np.int64) for f in found if f])
            cell = np.repeat(part, count)
            for some in np.array_split(np.arange(len(cell)), max(1, len(cell) // 500_000)):
                p, c = point[some], cell[some]
                r = _inside(x[c], self.points[p], bool(np.all(straight[c])))
                inner = np.minimum(r.min(axis=1), 1 - r.sum(axis=1))
                order = np.argsort(inner, kind="stable")     # the last one written is the deepest
                p, c, r, inner = p[order], c[order], r[order], inner[order]
                better = inner > depth[p]
                p, c, r, inner = p[better], c[better], r[better], inner[better]
                depth[p], self.cell[p], self.place[p] = inner, c, r
        self.cell[depth < -SLACK] = -1

    def fields(self, unknowns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The field and its curl ``(cases, points, 3)`` from unknowns ``(unknowns, cases)``; zero at points
        outside the mesh."""
        cases = unknowns.shape[1]
        field = np.zeros((cases, len(self.points), 3), dtype=np.complex128)
        curl = np.zeros_like(field)
        e, inside = element(3, *self.space.kind), np.nonzero(self.cell >= 0)[0]
        for part in np.array_split(inside, max(1, len(inside) // 50_000)):
            if not len(part):
                continue
            at, cell = self.place[part], self.cell[part]
            j = np.einsum("nkc,nkb->ncb", self.space.nodes[self.space.cells[cell]], shape(at)[1])
            back, det = np.linalg.inv(j), np.linalg.det(j)
            u = unknowns[self.space.unknowns[cell]]          # (points, functions, cases)
            field[:, part] = np.einsum("nac,fna,nfk->knc", back, e.values(at), u, optimize=True)
            j = j / det[:, None, None]
            curl[:, part] = np.einsum("nca,fna,nfk->knc", j, e.curls(at), u, optimize=True)
        return field, curl


def _inside(x: np.ndarray, points: np.ndarray, straight: bool) -> np.ndarray:
    """The places in the unit element of points in elements with the nodes ``x`` ``(n, 10, 3)``, by Newton's
    method from where they would be without the curvature; -1 where it arrives nowhere, as it may for
    points outside."""
    j = (x[:, 1:4] - x[:, :1]).transpose(0, 2, 1)
    r = np.linalg.solve(j, (points - x[:, 0])[..., None])[..., 0]
    if straight:
        return r
    size = np.abs(x[:, 1:4] - x[:, :1]).max(axis=(1, 2))
    for step in range(STEPS + 1):
        r = np.clip(r, -1.0, 2.0)                            # far outside the map folds over
        values, slopes = shape(r)
        off = points - np.einsum("nk,nkc->nc", values, x)
        away = np.abs(off).max(axis=1) > SLACK / 10 * size
        if step == STEPS or not away.any():
            break
        j = np.einsum("nkc,nkb->ncb", x, slopes)
        good = np.abs(np.linalg.det(j)) > 0
        r[good] += np.linalg.solve(j[good], off[good][..., None])[..., 0]
    r[away] = -1.0
    return r
