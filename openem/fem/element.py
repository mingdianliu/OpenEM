# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Edge elements on triangles and tetrahedra: Nedelec's first family, of any order.

Following J. C. Nedelec, "Mixed finite elements in R3", Numer. Math. 35 (1980): the functions of order p
are the vector polynomials of degree p - 1 together with the homogeneous ones of degree p that are
perpendicular to the position, and a function is fixed by its moments

* on every edge, of its component along the edge with the polynomials of degree p - 1,
* on every face, of its two components along the face with the polynomials of degree p - 2,
* inside a tetrahedron, of its three components with the polynomials of degree p - 3.

:class:`Element` works out the functions that have one of these moments equal to 1 and the others to 0.
The moments are integrals of a field along curves and surfaces, so that they do not change when the
element is mapped (covariantly), and a field given by a formula is interpolated by its moments, too.

The corners of an element are taken in the order of their numbers in the mesh. An edge and a face then
have the same direction seen from all elements around them, and no signs are needed.
"""

from __future__ import annotations

import itertools
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy.special import roots_jacobi

#: Edges and faces of a tetrahedron by its corners; the first three edges and the first face are those of
#: a triangle
EDGES = np.array([[0, 1], [0, 2], [1, 2], [0, 3], [1, 3], [2, 3]])
FACES = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
#: The edges of each face, in the order of the edges of a triangle
FACE_EDGES = np.array([[0, 1, 2], [0, 3, 4], [1, 3, 5], [2, 4, 5]])


@lru_cache(maxsize=None)
def rule(dimension: int, points: int) -> tuple[np.ndarray, np.ndarray]:
    """Points ``(n, dimension)`` and weights of Gauss's rule with ``points`` points along each direction
    of the unit simplex: exact for polynomials of degree ``2 points - 1``.

    The simplex is a cube with one side drawn together (Stroud's conical product): the k-th direction
    from the end carries the weight ``(1 - x)^k``, which is that of Jacobi's polynomials."""
    axes = []
    for k in range(dimension - 1, -1, -1):
        x, w = roots_jacobi(points, k, 0)
        axes.append(((1 + x) / 2, w / 2 ** (k + 1)))
    at = np.stack(np.meshgrid(*(x for x, _ in axes), indexing="ij"), axis=-1).reshape(-1, dimension)
    weights = np.ones(1)
    for _, w in axes:
        weights = np.outer(weights, w).ravel()
    left = np.ones(len(at))
    for k in range(dimension):
        at[:, k] *= left
        left = left - at[:, k]
    return at, weights


def powers(dimension: int, degree: int) -> np.ndarray:
    """The exponents of the monomials up to a degree, ``(n, dimension)``, by their degree."""
    every = itertools.product(range(degree + 1), repeat=dimension)
    return np.array(sorted((e for e in every if sum(e) <= degree), key=lambda e: (sum(e), e)))


def monomials(x: np.ndarray, exponents: np.ndarray) -> np.ndarray:
    """``(points, monomials)``."""
    return np.prod(x[:, None, :] ** exponents[None], axis=2)


def _slopes(coefficients: np.ndarray, exponents: np.ndarray) -> np.ndarray:
    """The coefficients of the slopes of polynomials: ``(..., monomials)`` becomes ``(..., d, monomials)``."""
    place = {tuple(e): n for n, e in enumerate(exponents)}
    out = np.zeros((*coefficients.shape[:-1], exponents.shape[1], len(exponents)))
    for n, e in enumerate(exponents):
        for b in np.nonzero(e)[0]:
            out[..., b, place[tuple(e - np.eye(len(e), dtype=int)[b])]] += e[b] * coefficients[..., n]
    return out


@lru_cache(maxsize=None)
def _orthonormal(dimension: int, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Polynomials that are orthonormal on the unit simplex: exponents and coefficients."""
    exponents = powers(dimension, degree)
    at, weights = rule(dimension, degree + 1)
    m = monomials(at, exponents)
    return exponents, np.linalg.inv(np.linalg.cholesky(m.T @ (weights[:, None] * m)))


def orthonormal(x: np.ndarray, degree: int) -> np.ndarray:
    """Values ``(points, polynomials)`` of orthonormal polynomials on the unit simplex."""
    exponents, rows = _orthonormal(x.shape[1], degree)
    return monomials(x, exponents) @ rows.T


@lru_cache(maxsize=None)
def moments(size: int, order: int) -> tuple[np.ndarray, np.ndarray]:
    """The moments on an edge (``size`` 1), a face (2) or an interior (3): points ``(n, size)`` of the unit
    simplex and weights ``(moments, n, size)``. The moments of a field u are the sums over the points
    of the weights times the components of u along the directions ``dx / d(point)``."""
    at, weights = rule(size, order + 2)
    q = orthonormal(at, order - size) * weights[:, None]
    out = np.zeros((q.shape[1], size, len(at), size))
    for s in range(size):
        out[:, s, :, s] = q.T
    return at, out.reshape(-1, len(at), size)


class _Vectors:
    """Functions with a direction on the unit triangle or tetrahedron, as sums of monomials.

    Attributes:
        count: How many there are.
        exponents: Those of the monomials, ``(monomials, dimension)``.
        coefficients, curled: The coefficients of the functions and of their curls, ``(functions, components,
            monomials)``; on a triangle the curls have one component.
    """

    count: int
    exponents: np.ndarray
    coefficients: np.ndarray
    curled: np.ndarray

    def values(self, x: np.ndarray) -> np.ndarray:
        """The functions at points of the unit simplex, ``(functions, points, components)``."""
        return np.einsum("fdk,nk->fnd", self.coefficients, monomials(x, self.exponents))

    def curls(self, x: np.ndarray) -> np.ndarray:
        """Their curls, ``(functions, points, 3)``, or ``(functions, points, 1)`` on a triangle."""
        return np.einsum("fdk,nk->fnd", self.curled, monomials(x, self.exponents))


class Element(_Vectors):
    """The edge functions of one order on the unit triangle or tetrahedron, in the order of
    the edges, the faces and the interior: p (p + 2) on a triangle, p (p + 2) (p + 3) / 2 on a tetrahedron.

    Attributes:
        on_edge, on_face, inside: How many belong to one edge, one face and one interior.
    """

    def __init__(self, dimension: int, order: int):
        self.dimension, self.order = dimension, order
        self.on_edge, self.on_face = order, order * (order - 1)
        self.inside = order * (order - 1) * (order - 2) // 2 if dimension == 3 else 0
        self.exponents = powers(dimension, order)
        space = self._space()
        corners, rows = np.vstack([np.zeros(dimension), np.eye(dimension)]), []
        for size, cells in ((1, EDGES), (2, FACES), (3, np.arange(4)[None])):
            if size > min(dimension, order):
                break
            at, t = moments(size, order)
            for cell in cells[np.all(cells <= dimension, axis=1)]:
                along = corners[cell[1:]] - corners[cell[0]]
                rows.append(np.einsum("mns,sd,nk,fdk->mf", t, along, monomials(
                    corners[cell[0]] + at @ along, self.exponents), space, optimize=True))
        self.coefficients = np.einsum("fm,fdk->mdk", np.linalg.inv(np.concatenate(rows)), space)
        self.count, t = len(self.coefficients), _slopes(self.coefficients, self.exponents)
        turns = [(2, 1), (0, 2), (1, 0)] if dimension == 3 else [(1, 0)]
        self.curled = np.stack([t[:, a, b] - t[:, b, a] for a, b in turns], axis=1)

    def _space(self) -> np.ndarray:
        """A set of polynomials that span the space, as coefficients of monomials."""
        n, d, full = len(self.exponents), self.dimension, self.exponents.sum(axis=1)
        low = np.nonzero(full < self.order)[0]
        space = np.zeros((d * len(low), d, n))
        for c in range(d):
            space[c * len(low) + np.arange(len(low)), c, low] = 1.0
        # the homogeneous ones with x . u = 0: the null space of the product with the position
        top = np.nonzero(full == self.order)[0]
        above = {tuple(e): i for i, e in enumerate(powers(d, self.order + 1))}
        product = np.zeros((len(above), d * len(top)))
        for c in range(d):
            for j, e in enumerate(self.exponents[top] + np.eye(d, dtype=int)[c]):
                product[above[tuple(e)], c * len(top) + j] = 1.0
        _, s, v = np.linalg.svd(product)
        null = v[int(np.sum(s > 1e-9)):]
        extra = np.zeros((len(null), d, n))
        extra[:, :, top] = null.reshape(len(null), d, len(top))
        return np.concatenate([space, extra])


class WithGradients(_Vectors):
    """The gradients of the functions of :class:`Nodal` and behind them the edge functions of the same order.

    The gradients are among the edge functions already, so that some of these have to go
    (:meth:`openem.fem.space.Space.split`). Their curl is zero here, and not what is left of the curls of
    several functions: that is what a field needs whose wavelength is thousands of elements long.

    Attributes:
        gradients: What the :attr:`Nodal.count` gradients are as sums of the edge functions,
            ``(edge functions, gradients)``.
    """

    def __init__(self, dimension: int, order: int):
        self.nodal, self.edge = Nodal(dimension, order), element(dimension, order)
        self.count = self.nodal.count + self.edge.count
        at = rule(dimension, order + 2)[0]
        rows = [f.reshape(len(f), -1).T for f in (self.edge.values(at), self.nodal.slopes(at))]
        found = np.linalg.lstsq(*rows, rcond=None)[0]
        self.gradients = np.where(np.abs(found) < 1e-12, 0.0, found)
        self.exponents, size = self.edge.exponents, self.nodal.count
        self.coefficients = np.concatenate([self.nodal.sloped, self.edge.coefficients])
        self.curled = np.concatenate([np.zeros((size, *self.edge.curled.shape[1:])), self.edge.curled])


class Kind(NamedTuple):
    """Which functions an element has: the edge functions of an order, and before them the gradients of the
    nodal ones if it has ``potentials``."""

    order: int
    potentials: bool = False


@lru_cache(maxsize=None)
def element(dimension: int, order: int, potentials: bool = False):
    if order not in (1, 2, 3):
        raise ValueError(f"the order of the elements must be 1, 2 or 3, not {order}")
    return (WithGradients if potentials else Element)(dimension, order)


class Nodal:
    """The functions of one order on the unit triangle or tetrahedron that are 1 at one node and 0 at the
    others: their gradients are among the edge functions of the same order. The nodes are the corners, equal
    steps along the :data:`EDGES`, and those inside the :data:`FACES`.

    Attributes:
        count: How many there are.
        on_edge, on_face: How many belong to one edge without its ends, and to one face without its edges.
    """

    def __init__(self, dimension: int, order: int):
        corner = np.vstack([np.zeros(dimension), np.eye(dimension)])
        steps = np.arange(1, order)[:, None] / order
        edges = [corner[a] + steps * (corner[b] - corner[a])
                 for a, b in EDGES[np.all(EDGES <= dimension, axis=1)]]
        inner = np.reshape([[i, j] for i in range(1, order) for j in range(1, order - i)], (-1, 2)) / order
        faces = [corner[a] + inner @ (corner[[b, c]] - corner[a])
                 for a, b, c in FACES[np.all(FACES <= dimension, axis=1)]]
        nodes = np.concatenate([corner, *edges, *faces])
        self.dimension, self.exponents, self.count = dimension, powers(dimension, order), len(nodes)
        self.on_edge, self.on_face = order - 1, len(inner)
        self.coefficients = np.linalg.inv(monomials(nodes, self.exponents)).T         # (functions, monomials)
        self.sloped = _slopes(self.coefficients, self.exponents)

    def values(self, x: np.ndarray) -> np.ndarray:
        """``(functions, points)``."""
        return self.coefficients @ monomials(x, self.exponents).T

    def slopes(self, x: np.ndarray) -> np.ndarray:
        """``(functions, points, components)``."""
        return np.einsum("fdk,nk->fnd", self.sloped, monomials(x, self.exponents))


def shape(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The quadratic functions of the geometry at points ``(n, d)`` of a simplex: values ``(n, nodes)`` and
    slopes ``(n, nodes, d)``. The nodes are the corners and the middles of :data:`EDGES`."""
    d = x.shape[1]
    corner = np.hstack([1 - x.sum(axis=1, keepdims=True), x])
    slope = np.vstack([-np.ones(d), np.eye(d)])
    a, b = EDGES[np.all(EDGES <= d, axis=1)].T
    values = np.hstack([corner * (2 * corner - 1), 4 * corner[:, a] * corner[:, b]])
    slopes = np.concatenate([(4 * corner - 1)[:, :, None] * slope,
                             4 * (corner[:, a, None] * slope[b] + corner[:, b, None] * slope[a])], axis=1)
    return values, slopes
