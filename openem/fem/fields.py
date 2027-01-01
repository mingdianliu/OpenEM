# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The fields at given points, from the unknowns of a solution."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from openem.fem import assembly
from openem.fem.element import EDGES, element, monomials, shape
from openem.fem.linear import host
from openem.fem.space import Space

#: How far outside an element a point may lie, as a part of its size, to count as inside
SLACK = 1e-6
#: Steps of Newton's method in a curved element
STEPS = 12


class Points:
    """Points ``(n, 3)`` in the unit of the mesh with the elements they lie in. ``xp`` is the array library
    that works out the fields there.

    Attributes:
        cell: The element of every point, -1 for a point outside the mesh.
        place: The point in the unit element, ``(n, 3)``.
    """

    def __init__(self, space: Space, points: np.ndarray, xp=np):
        self.space, self.xp, self.points = space, xp, np.asarray(points, dtype=np.float64).reshape(-1, 3)
        self.cell = np.full(len(self.points), -1)
        self.place = np.zeros_like(self.points)
        if len(self.points):
            self._find()
        self._prepare()

    def _find(self) -> None:
        """Set ``cell`` and ``place``."""
        space = self.space
        x = space.nodes[space.cells]
        centre = x.mean(axis=1)
        reach = np.linalg.norm(x - centre[:, None], axis=2).max(axis=1) * (1 + SLACK)
        near = np.nonzero(np.all((centre + reach[:, None] >= self.points.min(axis=0))
                                 & (centre - reach[:, None] <= self.points.max(axis=0)), axis=1))[0]
        tree = cKDTree(self.points)
        bent = ~assembly.flat(space.nodes, space.cells)
        back = np.empty((len(x), 3, 3))                      # of every element as if it had no curvature
        back[near] = assembly.inverse((x[near, 1:4] - x[near, :1]).transpose(0, 2, 1))[0]
        # an element lies among its corners and, for every edge, the point as far again beyond the node on it
        # as that is from the middle of the corners (the points of a quadratic patch of Bezier): none of the
        # four coordinates that hold without curvature goes further down than in the lowest of these
        low = np.zeros((len(x), 4))
        beyond = 2 * x[near, 4:] - x[near, :1] - (x[near][:, EDGES[:, 0]] + x[near][:, EDGES[:, 1]]) / 2
        beyond = np.einsum("nab,nkb->nka", back[near], beyond)
        low[near] = np.minimum(np.concatenate([beyond, 1 - beyond.sum(axis=2, keepdims=True)], axis=2), 0
                               ).min(axis=1) - SLACK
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
                r = np.einsum("nab,nb->na", back[c], self.points[p] - x[c, 0])
                near_by = np.all(np.column_stack([r, 1 - r.sum(axis=1)]) >= low[c], axis=1)
                p, c, r = p[near_by], c[near_by], r[near_by]
                turn = np.nonzero(bent[c])[0]
                r[turn] = _inside(x[c[turn]], self.points[p[turn]], r[turn])
                inner = np.minimum(r.min(axis=1), 1 - r.sum(axis=1))
                good = np.nonzero(inner >= np.maximum(depth[p], -SLACK))[0]
                good = good[np.argsort(inner[good], kind="stable")]              # the last one is the deepest
                depth[p[good]], self.cell[p[good]], self.place[p[good]] = inner[good], c[good], r[good]

    def _prepare(self) -> None:
        """What is the same for all solutions: the slopes of the geometry and the monomials at the points."""
        space, self.inside = self.space, np.nonzero(self.cell >= 0)[0]
        self.functions = element(3, *space.kind)
        count = len(self.inside)
        self.back, self.turned = np.empty((count, 3, 3)), np.empty((count, 3, 3))
        self.monomials = np.empty((count, len(self.functions.exponents)))
        for part in self._parts():
            at = self.place[self.inside[part]]
            x = space.nodes[space.cells[self.cell[self.inside[part]]]]
            j = np.einsum("nkc,nkb->ncb", x, shape(at)[1])
            self.back[part], det = assembly.inverse(j)
            self.turned[part] = j / det[:, None, None]
            self.monomials[part] = monomials(at, self.functions.exponents)

    def _parts(self) -> list:
        return [slice(n, n + 50_000) for n in range(0, len(self.inside), 50_000)]

    def fields(self, unknowns: np.ndarray, factors=(1, 1, 1)) -> tuple[np.ndarray, np.ndarray]:
        """The field and its curl ``(cases, points, 3)`` from unknowns ``(unknowns, cases)``; zero at points
        outside the mesh. The field grows by ``factors`` over a period along x, y and z."""
        cases, e = unknowns.shape[1], self.functions
        out = np.zeros((2, cases, len(self.points), 3), dtype=np.complex128)
        xp, both = self.xp, np.concatenate([e.coefficients, e.curled], axis=1).reshape(e.count, -1)
        both = xp.asarray(both)
        for part in self._parts():
            which = self.inside[part]
            cells = self.cell[which]
            u = unknowns[self.space.unknowns[cells]]              # (points, functions, cases)
            if self.space.shifted.any():
                u = u * self.space.turns(self.space.cells[cells], factors)[..., None]
            u = xp.asarray(u.transpose(2, 0, 1).reshape(-1, e.count))
            sums = u.real @ both + 1j * (u.imag @ both)
            sums = sums.reshape(cases, len(which), 2, *e.coefficients.shape[1:])
            sums = xp.einsum("kntam,nm->tkna", sums, xp.asarray(self.monomials[part]))
            out[0][:, which] = host(xp.einsum("nac,kna->knc", xp.asarray(self.back[part]), sums[0]))
            out[1][:, which] = host(xp.einsum("nca,kna->knc", xp.asarray(self.turned[part]), sums[1]))
        return out[0], out[1]


def _inside(x: np.ndarray, points: np.ndarray, r: np.ndarray) -> np.ndarray:
    """The places in the unit element of points in elements with the nodes ``x`` ``(n, 10, 3)``, by Newton's
    method from ``r``, where they would be without the curvature; -1 where it arrives nowhere, as it may for
    points outside."""
    r, size = r.copy(), np.abs(x[:, 1:4] - x[:, :1]).max(axis=(1, 2))
    left = np.arange(len(x))                                 # those that have not arrived yet
    for step in range(STEPS + 1):
        r[left] = np.clip(r[left], -1.0, 2.0)                # far outside the map folds over
        values, slopes = shape(r[left])
        off = points[left] - np.einsum("nk,nkc->nc", values, x[left])
        # where the element has a flat corner the last digits come slowly
        enough = SLACK / (1000 if step < STEPS else 10)
        away = np.abs(off).max(axis=1) > enough * size[left]
        left, off, slopes = left[away], off[away], slopes[away]
        if not len(left):
            return r
        if step < STEPS:
            j = np.einsum("nkc,nkb->ncb", x[left], slopes)
            good = np.abs(np.linalg.det(j)) > 0
            r[left[good]] += np.einsum("nab,nb->na", assembly.inverse(j[good])[0], off[good])
    r[left] = -1.0
    return r
