# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The system of linear equations: where its entries lie, and the programs that solve it.

:class:`Pattern` finds the entries that the elements touch. A solver is made once for a pattern; its
``factor(values)`` takes the entries at one frequency and ``solve(sides, more)`` any number of right-hand
sides ``(unknowns, sides)`` at once, with ``more`` as in :func:`with_more` for what the entries leave out.
Without a GPU this is :class:`SuperLU`, with one :class:`openem.fem.cudss.CuDSS`.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse import linalg


class Pattern:
    """The upper half of the entries of a symmetric matrix that is a sum of small ones, by rows.

    Args:
        groups: Arrays ``(n, m)`` with the equations that one small matrix each joins; -1 for none.
        size: The number of equations.
        xp: The array library, numpy or cupy.
        mirrored: Whether the lower half has entries of its own, at the mirrored places: the values of a
            matrix are then those of the upper half with those of the lower one behind them, each in the
            order of the upper one (:meth:`add_turned`).

    Attributes:
        start, columns: The rows of the matrix, as in :class:`scipy.sparse.csr_matrix`.
    """

    def __init__(self, groups, size: int, xp=np, mirrored: bool = False):
        self.size, self.xp, self.mirrored, self._whole = size, xp, mirrored, None
        keys = xp.zeros(0, dtype=np.int64)
        for rows in groups:
            i, j = np.triu_indices(rows.shape[1])
            for block in np.array_split(rows, max(1, len(rows) * len(i) // 20_000_000)):
                block = xp.asarray(block)
                new = self._keys(block[:, xp.asarray(i)], block[:, xp.asarray(j)])
                new = xp.unique(new)
                keys = xp.unique(xp.concatenate([keys, new[new < size * size]]))
        self.keys = keys
        self.start = xp.searchsorted(keys, xp.arange(size + 1, dtype=np.int64) * size).astype(np.int32)
        self.columns = (keys % size).astype(np.int32)

    def _keys(self, a, b):
        """Row and column of the entries between equations as one number, size^2 for no entry."""
        xp = self.xp
        low, high = xp.minimum(a, b).astype(np.int64), xp.maximum(a, b)
        return xp.where(low >= 0, low * self.size + high, self.size * self.size)

    def places(self, a, b):
        """Where the entries between the equations ``a`` and ``b`` lie; one behind the last for none."""
        return self.xp.searchsorted(self.keys, self._keys(a, b))

    def add(self, values, a, b, small) -> None:
        """Add the entries ``small`` between ``a`` and ``b`` to ``values``, which has one entry more than the
        matrix. An entry and its mirror image are given once."""
        a, b, small = (self.xp.asarray(x) for x in (a, b, small))
        add_at(values, self.places(a, b), small, self.xp)

    def add_small(self, values, rows, small) -> None:
        """The same for small matrices between the equations ``rows`` ``(n, m)``, given by their pairs
        i <= j ``(n, pairs)``. Two functions of one matrix may have the same equation."""
        i, j = np.triu_indices(rows.shape[1])
        a, b = rows[:, i], rows[:, j]
        self.add(values, a, b, np.where((a == b) & (i != j), 2, 1) * small)

    def add_turned(self, upper, lower, rows, small, turns) -> None:
        """What changes in both halves, each with one entry more than it has, when small matrices as in
        :meth:`add_small` have unknowns that are ``turns`` ``(n, m)``, numbers of size 1, times those of the
        equations ``rows``, and sources that are the same conjugate numbers times what they were."""
        i, j = np.triu_indices(rows.shape[1])
        a, b, change = rows[:, i], rows[:, j], turns[:, i].conj() * turns[:, j] - 1
        which, pair = np.nonzero(change)
        a, b, small, change = (x[which, pair] for x in (a, b, small, change))
        change = np.where(a <= b, change, change.conj())      # of the row with the smaller number
        for half, factor in ((upper, change), (lower, change.conj())):
            self.add(half, a, b, small * np.where(a == b, 2 * change.real, factor))

    def whole(self) -> tuple:
        """Both halves by rows: the place of every entry among the values, its column, and the starts of the
        rows."""
        if self._whole is None:
            xp, rows = self.xp, self.keys // self.size
            off = xp.nonzero(rows != self.columns)[0]
            a = xp.concatenate([rows, self.columns[off]])
            b = xp.concatenate([self.columns, rows[off]])
            order = xp.argsort(a * self.size + b)
            source = xp.concatenate([xp.arange(len(rows)), off + len(rows) * self.mirrored])
            self._whole = source[order], b[order].astype(np.int32), xp.searchsorted(
                a[order], xp.arange(self.size + 1)).astype(np.int32)
        return self._whole

    def scaled(self, values) -> tuple:
        """Factors for the rows and columns that bring the entries of the matrix to about 1, and its entries
        with them."""
        rows, halves = self.keys // self.size, values.reshape(1 + self.mirrored, -1)
        scale = scales(rows, self.columns, self.xp.abs(halves).max(axis=0), self.size, self.xp)
        return scale, (halves * (scale[rows] * scale[self.columns])).ravel()

    def product(self, values):
        """The function that multiplies the whole matrix with ``(size, n)``."""
        if self.xp is np:
            from scipy import sparse as of
        else:
            from cupyx.scipy import sparse as of
        source, columns, start = self.whole()        # a product with a transposed matrix is slow
        whole = of.csr_matrix((values[source], columns, start), shape=(self.size, self.size))
        return lambda x: whole @ x


def add_at(out, at, values, xp) -> None:
    """Add complex ``values`` to the entries ``at`` of ``out``, some of which come more than once."""
    at, values = at.ravel(), values.ravel()
    if xp is np:
        out += np.bincount(at, values.real, len(out)) + 1j * np.bincount(at, values.imag, len(out))
    else:                                                    # cupy adds only real numbers this way
        xp.add.at(out.real, at, values.real)
        xp.add.at(out.imag, at, values.imag)


def scales(rows, columns, values, size: int, xp):
    """Factors for the rows and columns of a symmetric matrix that bring its entries to about 1."""
    largest, each = xp.zeros(size), xp.abs(values)
    for at in (rows, columns):
        xp.maximum.at(largest, at, each)
    return 1 / xp.sqrt(largest)


#: The residual, as a part of the right-hand side, that a solution must have, the one that it gets where that
#: takes no more than a few solves (a magnetic field that is a small difference of large numbers, as at a low
#: frequency, takes its digits from there), and how many solves there may be at most.
RESIDUAL, AIM, SOLVES = 1e-10, 1e-13, 30
#: A solution is given with a warning if its residual, or the error of something it rests on, is above this
DOUBTFUL = 1e-6


def corrected(solve, times, sides, xp, aim: float = AIM) -> tuple:
    """Solutions ``(unknowns, n)`` with the approximate ``solve``: every solve, for what the residual is then,
    gives one more direction, and the solution is the sum of all of them that leaves the smallest residual
    (S. C. Eisenstat, H. C. Elman and M. H. Schultz, SIAM J. Numer. Anal. 20, 345 (1983)).

    Returns:
        ``(solutions, residual, solves)``: the largest residual of them as a part of its right-hand side.
    """
    def dot(a, b):
        return xp.einsum("nk,nk->k", a.conj(), b)
    size = xp.linalg.norm(sides, axis=0)
    size = xp.where(size == 0, 1.0, size)
    left, x, last, past = sides / size, xp.zeros_like(sides), 1.0, []
    for solves in range(1, SOLVES + 1):
        way = solve(left)
        makes = times(way)
        for _ in range(2):                                   # twice, for the digits that the first time costs
            for other, made in past:
                part = dot(made, makes)
                way, makes = way - part * other, makes - part * made
        length = xp.linalg.norm(makes, axis=0)
        length = xp.where(length == 0, 1.0, length)
        past.append((way / length, makes / length))
        part = dot(past[-1][1], left)
        x, left = x + part * past[-1][0], left - part * past[-1][1]
        residual = float(xp.linalg.norm(left, axis=0).max())
        if not residual < last or residual < aim or last < RESIDUAL and residual > last / 2:
            break
        last = residual
    return x * size, float(xp.linalg.norm(sides / size - times(x), axis=0).max()), solves


#: Up to this size all eigenvalues are calculated. Above it the search goes on with so many vectors at once,
#: as many as can share one frequency by symmetry, and with no more than this number of them.
DENSE, AT_ONCE, VECTORS = 300, 3, 2000


def eigenvectors(times, start, chosen, xp) -> tuple:
    """Eigenvalues at the edge of the spectrum of the matrix that ``times`` multiplies with, and their vectors
    ``(unknowns, n)``: the block method of Arnoldi without restarts (Y. Saad, "Numerical Methods for Large
    Eigenvalue Problems", chapter 6), from the vectors ``start``.

    Args:
        chosen: Is asked now and then with all eigenvalues of the matrix in the space of the vectors so far,
            and by how much each misses its equation. It returns the numbers of those that are wanted, or None
            to go on."""
    size, wide = start.shape
    if size <= DENSE:
        found, vectors = np.linalg.eig(host(times(xp.eye(size, dtype=np.complex128))))
        order = chosen(found, np.zeros(size))
        return found[order], xp.asarray(vectors[:, order])
    most, have, check = min(size, VECTORS) - wide, 0, 8 * wide
    basis = xp.empty((size, 2 * check), dtype=np.complex128)
    small = np.zeros((most + wide,) * 2, dtype=np.complex128)
    block, _ = xp.linalg.qr(start)
    while have + wide <= most:
        if have + wide > basis.shape[1]:
            basis = xp.concatenate([basis, xp.empty_like(basis)], axis=1)
        basis[:, have:have + wide] = block
        last, have = have, have + wide
        block, known = times(block), basis[:, :have]
        for _ in range(2):                                   # twice, for the digits that the first time costs
            part = known.conj().T @ block
            block = block - known @ part
            small[:have, last:have] += host(part)
        block, part = xp.linalg.qr(block)
        small[have:have + wide, last:have] = part = host(part)
        if have >= check:
            found, vectors = np.linalg.eig(small[:have, :have])
            order = chosen(found, np.linalg.norm(part @ vectors[last:], axis=0))
            if order is not None:
                return found[order], known @ xp.asarray(vectors[:, order])
            check = 1.25 * have
    raise RuntimeError(f"the search for resonances did not end with {have} vectors: ask for fewer of them, "
                       "or in a narrower band")


def with_more(solve, times, up, small, xp) -> tuple:
    """``solve`` and ``times`` for the matrix with the term ``up small up^T`` more, a full part of a low rank
    that the formula of Woodbury keeps out of the factors."""
    answers = solve(up)
    inner = np.eye(up.shape[1]) + host(up.T @ answers) @ small
    back, small = xp.asarray(small @ np.linalg.inv(inner)), xp.asarray(small)

    def solve_all(sides):
        x = solve(sides)
        return x - answers @ (back @ (up.T @ x))
    return solve_all, lambda x: times(x) + up @ (small @ (up.T @ x))


def host(a) -> np.ndarray:
    """An array of either library as one of numpy."""
    return a if isinstance(a, np.ndarray) else a.get()


class SuperLU:
    """scipy's factorization, without a GPU.

    Attributes:
        residual, solves: How good the last solution is, and how many solves it took (:func:`corrected`).
        single: Whether the factors are in single precision: never here.
    """

    single = False

    def __init__(self, pattern: Pattern):
        self.pattern, self.residual, self.solves = pattern, 0.0, 0
        source, columns, start = pattern.whole()
        self.full = sparse.csr_matrix((source + 1.0, columns, start), shape=(pattern.size,) * 2).tocsc()
        self.source = self.full.data.astype(np.int64) - 1

    def factor(self, values) -> None:
        full, (self.scale, values) = self.full, self.pattern.scaled(values)
        self.times = self.pattern.product(values)
        matrix = sparse.csc_matrix((values[self.source], full.indices, full.indptr), shape=full.shape)
        self.factors = linalg.splu(matrix, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                                   options=dict(SymmetricMode=True))

    def solve(self, sides, more: tuple | None = None, aim: float = AIM) -> np.ndarray:
        scale, how = self.scale[:, None], (self.factors.solve, self.times)
        if more is not None:
            how = with_more(*how, more[0] * scale, more[1], np)
        x, self.residual, self.solves = corrected(*how, sides * scale + 0j, np, aim)
        return x * scale
