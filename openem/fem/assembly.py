# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The matrices of the elements: the curls, the fields, and the fields along a surface.

With W the edge functions, an element with the inverse permeability v and the permittivity e has

    K_ij = integral of  curl W_i . v curl W_j ,        M_ij = integral of  W_i . e W_j ,

and a triangle  S_ij = integral of  W_i . W_j  along it. With J the derivative of the map from the unit
element, W = J^-T w and curl W = J curl w / det J (J. Jin, "The Finite Element Method in
Electromagnetics", chapter 8). At one point of an element K_ij - k^2 M_ij is therefore a sum of twelve
numbers that belong to the element, the entries of  J^T v J  and  J^-1 e J^-T , times twelve that
belong to the pair of functions: :func:`coefficients` and :func:`table`. Where J, v and e are constant
one point is enough, with the integrals over the unit element in the table.

This module is numpy. ``kernels/fem.cu`` does the same sums on a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from openem.fem.element import EDGES, Kind, element, rule, shape

#: Elements that are worked on together
BLOCK = 4096


def flat(nodes: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Which elements have straight edges, with their middle nodes in the middle."""
    x, corners = nodes[cells], {10: 4, 6: 3}[cells.shape[1]]
    pairs = EDGES[np.all(EDGES < corners, axis=1)]
    size = np.abs(x[:, 1] - x[:, 0]).max(axis=1)
    return np.abs(x[:, corners:] - (x[:, pairs[:, 0]] + x[:, pairs[:, 1]]) / 2).max(axis=(1, 2)) < 1e-9 * size


#: The six entries of a symmetric matrix
ENTRIES = np.array([[0, 0], [1, 1], [2, 2], [1, 2], [0, 2], [0, 1]])


@lru_cache(maxsize=None)
def pairs(kind: Kind) -> np.ndarray:
    """The pairs i <= j of functions of a tetrahedron, ``(2, pairs)``."""
    return np.array(np.triu_indices(element(3, *kind).count))


def _products(x: np.ndarray, kind: Kind) -> np.ndarray:
    """For vectors ``(functions, points, 3)`` what each of the :data:`ENTRIES` of a tensor between two of
    them adds to the product of every pair, ``(points, 6, pairs)``."""
    (i, j), (a, b) = pairs(kind), ENTRIES.T
    both = np.einsum("pna,pna->nap", x[i][..., a], x[j][..., b])
    return both + np.where(a != b, 1.0, 0.0)[:, None] * np.einsum("pna,pna->nap", x[i][..., b], x[j][..., a])


@lru_cache(maxsize=None)
def table(kind: Kind, whole: bool) -> np.ndarray:
    """What the numbers of :func:`coefficients` are multiplied by to give the entries of all pairs of
    functions: ``(12 points, pairs)``, or ``(12, pairs)`` with the integrals over the ``whole`` element."""
    at, w = rule(3, kind.order + 1)
    e = element(3, *kind)
    out = np.concatenate([_products(e.curls(at), kind), _products(e.values(at), kind)], axis=1)
    return np.einsum("n,nsp->sp", w, out) if whole else out.reshape(-1, out.shape[2])


@lru_cache(maxsize=None)
def sampled(dimension: int, kind: Kind, points: int) -> tuple:
    """At the points of Gauss's rule: the weights, the values and slopes of the geometry, the functions and
    their curls."""
    at, w = rule(dimension, points)
    return w, *shape(at), element(dimension, *kind).values(at), element(dimension, *kind).curls(at)


def _inverse(j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.linalg.inv(j), np.linalg.det(j)


def inverse(j, xp=np) -> tuple:
    """The inverses and determinants of matrices ``(..., 3, 3)``, from the products of their columns."""
    a, b, c = (j[..., n] for n in range(3))
    back = xp.stack([xp.cross(b, c), xp.cross(c, a), xp.cross(a, b)], axis=-2)
    det = (back[..., 0, :] * a).sum(axis=-1)
    return back / det[..., None, None], det


def coefficients(x: np.ndarray, kind: Kind, k: float, v: np.ndarray, e: np.ndarray, *, straight: bool,
                 stretch=None) -> np.ndarray:
    """The entries of the tensors between the functions of the unit element, such that their product with
    :func:`table` is ``K - k^2 M``, ``(elements, 12 points)``, or ``(elements, 12)`` for ``straight``
    elements.

    Args:
        x: The nodes of the elements, ``(n, 10, 3)``.
        v, e: The symmetric tensors of the inverse permeability and the permittivity, ``(n, 3, 3)``.
        stretch: In matched layers, a function of points ``(n, m, 3)`` that gives the three factors s of
            the coordinates: the tensors become v s_a s_b / (s_x s_y s_z) and e s_x s_y s_z / (s_a s_b).
    """
    if straight:
        j, w = (x[:, None, 1:4] - x[:, None, :1]).transpose(0, 1, 3, 2), 1.0         # dx_a / dr_b
    else:
        w, at, slopes, _, _ = sampled(3, kind, kind.order + 1)
        j = np.einsum("nkc,mkb->nmcb", x, slopes)
    back, det = _inverse(j)
    curl, field = j, back.transpose(0, 1, 3, 2)
    wc, wf = w / np.abs(det), w * np.abs(det) * -k * k
    if stretch is not None:
        s = stretch(np.einsum("mk,nkc->nmc", at, x))
        full = s.prod(axis=2)
        curl, field, wc, wf = curl * s[..., None], field / s[..., None], wc / full, wf * full
    a, b = ENTRIES.T
    out = [np.einsum("nmcs,ncd,nmds,nm->nms", t[..., a], tensor, t[..., b], weight, optimize=True)
           for t, tensor, weight in ((curl, v, wc), (field, e, wf))]
    return np.concatenate(out, axis=2).reshape(len(x), -1)


def surface(x: np.ndarray, kind: Kind, direction=None) -> np.ndarray:
    """S of triangles with the nodes ``x`` ``(n, 6, 3)``. With ``direction``, a function of points
    ``(n, m, 3)`` that returns unit vectors along the surface, only the components along them count."""
    w, at, slopes, values, _ = sampled(2, kind, kind.order + 2)
    j = np.einsum("nkc,mkb->nmcb", x, slopes)
    back, det = _inverse(np.einsum("nmca,nmcb->nmab", j, j))
    f = np.einsum("nmca,nmab,imb->nmci", j, back, values, optimize=True)
    if direction is not None:
        f = np.einsum("nmc,nmci->nmi", direction(np.einsum("mk,nkc->nmc", at, x)), f)[:, :, None]
    f = (f * np.sqrt(w * np.sqrt(det))[..., None, None]).reshape(len(x), -1, values.shape[0])
    return f.transpose(0, 2, 1) @ f


def along(x: np.ndarray, kind: Kind, field, turned=None) -> np.ndarray:
    """The integrals over triangles of their functions times a vector field, ``(n, functions)``; ``field``
    is a function of points ``(n, m, 3)`` that returns vectors ``(n, m, 3)``. With ``turned``, 1, -1 or 0 for
    each triangle, ``normal x field`` takes its place, with the normal of the triangle times that."""
    w, at, slopes, values, _ = sampled(2, kind, kind.order + 2)
    j = np.einsum("nkc,mkb->nmcb", x, slopes)
    back, det = _inverse(np.einsum("nmca,nmcb->nmab", j, j))
    f, w = field(np.einsum("mk,nkc->nmc", at, x)), w * np.sqrt(det)
    if turned is not None:
        normal = np.cross(j[..., 0], j[..., 1]) * (turned[:, None] / np.sqrt(det))[..., None]
        f = np.cross(normal, f)
    on = np.einsum("nmcb,nmc->nmb", j, f)
    return np.einsum("nm,nmab,nmb,ima->ni", w, back, on, values, optimize=True)


def within(x, kind: Kind, curl, field, *, straight: bool, xp=np):
    """The integrals over elements with the nodes ``x`` ``(n, 10, 3)`` of ``curl W_i . curl + W_i . field``,
    both functions of points ``(n, m, 3)`` that return some vectors ``(n, m, 3, cases)`` each:
    ``(n, functions, cases)``. The arrays are those of the library ``xp``."""
    w, at, slopes, values, curls = (xp.asarray(a) for a in sampled(3, kind, kind.order + 2))
    j = xp.einsum("nkc,mkb->nmcb", x, slopes[:1] if straight else slopes)
    back, det = inverse(j, xp)
    points, w = xp.einsum("mk,nkc->nmc", at, x), w * xp.abs(det)
    c = j.transpose(0, 1, 3, 2) @ curl(points) * (w / det)[..., None, None]
    f = back @ field(points) * w[..., None, None]
    out = sum(xp.tensordot(part, table, axes=([1, 2], [1, 2])) for part, table in ((c, curls), (f, values)))
    return out.transpose(0, 2, 1)


@dataclass
class Layers:
    """Matched layers around a box: the coordinate beyond a side is stretched by
    ``1 + i strength (d / depth)^2`` at the distance d from it (W. C. Chew and W. H. Weedon, Microw. Opt.
    Technol. Lett. 7, 599 (1994)). A wave that crosses them, meets the wall behind them and comes back
    is ``exp(-2 k strength depth / 3)`` of what it was, with its wave number k across the layers. Another
    field, which dies away as exp(-q d) without them, does so faster with an imaginary part of the strength
    below zero: to ``exp(2 q depth (imag / 3 - 1))`` of what it was."""

    low: np.ndarray
    high: np.ndarray
    depth: float
    strength: complex = 0.0

    def __call__(self, points, xp=np):
        low, high = xp.asarray(self.low), xp.asarray(self.high)
        beyond = xp.maximum(xp.maximum(low - points, points - high), 0.0)
        return 1 + 1j * self.strength * (beyond / self.depth) ** 2

    def sources(self, of, k: float, curls, fields, xp=np) -> tuple:
        """Two functions of points, as :func:`within` takes them, for what the tensors ``curls`` and
        ``fields`` make of the curl of a wave and of the wave itself, which goes on along the stretched
        coordinates."""
        low, high = xp.asarray(self.low), xp.asarray(self.high)
        curl, electric = of.curl(k, xp), of.electric(k, xp)

        def at(x):
            beyond = xp.maximum(x - high, 0.0) - xp.maximum(low - x, 0.0)
            s = 1 + 1j * self.strength * (beyond / self.depth) ** 2
            return x + (s - 1) * beyond / 3, s

        def turning(x):
            x, s = at(x)
            return curl(x) @ curls * s

        def driving(x):
            x, s = at(x)
            return electric(x) @ fields * s.prod(axis=-1, keepdims=True) / s
        return turning, driving


class Cells:
    """All elements of a mesh, for the matrix ``K - k^2 M`` at one frequency after the other.

    Args:
        nodes, cells: As in :class:`openem.fem.space.Space`.
        rows: The equation of every function of every element, -1 for none.
        bodies: The number of the body each element belongs to.
        matched: Which bodies lie in the matched layers.
        pattern: A :class:`openem.fem.linear.Pattern`.
    """

    def __init__(self, nodes, cells, kind: Kind, rows, bodies, matched, pattern):
        self.nodes, self.cells, self.kind = nodes, cells, kind
        self.rows, self.bodies, self.pattern = rows, bodies, pattern
        inside = ~np.asarray(matched)[bodies]
        straight = flat(nodes, cells)
        self.sets = [(name, np.nonzero(which)[0]) for name, which in (
            ("flat", inside & straight), ("curved", inside & ~straight), ("matched", ~inside))]

    def small(self, k: float, v: np.ndarray, e: np.ndarray, layers: Layers | None = None, only=None):
        """The entries of the elements (of those with a mark in ``only``) for all pairs of functions, in
        blocks ``(elements, entries)``, for the wave number ``k`` of empty space in the unit of the mesh
        and the tensors ``v`` (inverse permeability) and ``e`` (permittivity) of every body,
        ``(bodies, 3, 3)``."""
        for name, which in self.sets:
            which = which if only is None else which[only[which]]
            for first in range(0, len(which), BLOCK):
                part = which[first:first + BLOCK]
                mine, straight = self.bodies[part], name == "flat"
                c = coefficients(self.nodes[self.cells[part]], self.kind, k, v[mine], e[mine],
                                 straight=straight, stretch=layers if name == "matched" else None)
                yield part, self.summed(c, table(self.kind, straight))

    def summed(self, c: np.ndarray, t: np.ndarray) -> np.ndarray:
        """The product of complex entries of the tensors with a table."""
        return c.real @ t + 1j * (c.imag @ t)

    def values(self, *args) -> np.ndarray:
        """The entries of the matrix, with the arguments of :meth:`small`, and one more behind them that
        takes what belongs to no equation."""
        out = np.zeros(len(self.pattern.columns) + 1, dtype=np.complex128)
        for part, small in self.small(*args):
            self.pattern.add_small(out, self.rows[part], small)
        return out
