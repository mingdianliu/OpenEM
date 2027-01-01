# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Planes that let waves of one direction and wave number out (:class:`openem.model.OneWay`).

On such a plane the tangential E obeys the wave equation of one direction (B. Engquist and
A. Majda, Math. Comp. 31, 629, 1977; G. Mur, IEEE Trans. Electromagn. Compat. 23, 377, 1981),
taken at the middle of the cell in front of the plane and of the step:

    dE/dz = -(1/c) d(n E)/dt - alpha E

:func:`table` lists the values of E on all planes of a scene, for kernels/oneway.cu and for
:class:`NumpyPlanes`."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openem.cpml import MU_0
from openem.model import Scene


@dataclass(frozen=True)
class Table:
    """One entry per value of E on a plane. The first ``n_first`` have in front of them a value that
    the curl of H gives, the others one on another plane, which has to be there before."""

    comp: np.ndarray            # component of E
    at: np.ndarray              # flat index of the value; -1 on the end of the domain, not stored
    front: np.ndarray           # that of the value one node in front of the plane
    k: np.ndarray               # (3, n) factors of the new front, the old value and the old front
    pole: np.ndarray            # (3, n) w, g and 1 / (1 + a + b)
    terms: np.ndarray           # (3, m, n) w, d and g of the oscillators with loss, 0 where there are fewer
    h_comp: np.ndarray          # an entry that is not stored: the H in the last cell takes
    h_factor: np.ndarray        # h_factor E, which its curl was without; 0 for the others
    axis: np.ndarray            # the normal axis: two entries can meet at one H, but not of one axis
    n_first: int


def table(sc: Scene) -> Table | None:
    if not sc.one_way:
        return None
    parts, most = [], max(len(p.terms) for p in sc.one_way)
    for p in sc.one_way:
        last = p.node == sc.shape[p.axis]
        step = sc.dt / MU_0 / float(sc.grid.axes[p.axis].dl[-1])
        for c, where, a, b in zip(p.comps, p.ranges, p.a, p.b):
            across = [np.arange(*w) for w in where]
            shape = tuple(x.size for x in across)

            def cells(i: int) -> np.ndarray:
                index = list(across)
                index.insert(p.axis, np.array([i]))
                return np.ravel_multi_index(np.meshgrid(*index, indexing="ij"), sc.shape).ravel()

            n = int(np.prod(shape))
            a, b = (np.broadcast_to(np.asarray(v, np.float64), shape).ravel() for v in (a, b))
            turn = 1.0 / (1.0 + a + b)
            w, g = p.pole or (0.0, 0.0)
            front, terms = cells(p.node - p.way), np.zeros((most, 3))
            terms[:len(p.terms)] = np.reshape(p.terms, (-1, 3))
            parts.append(dict(
                comp=np.full(n, c), at=np.full(n, -1) if last else cells(p.node), front=front,
                k=np.stack([1 - a - b, a - 1 - b, 1 + a - b]) * turn,
                pole=np.stack([np.full(n, w), np.full(n, g), turn]),
                terms=np.repeat(terms.T[..., None], n, axis=2),
                h_comp=np.full(n, 3 - p.axis - c), axis=np.full(n, p.axis),
                h_factor=np.full(n, (step if (p.axis - c) % 3 == 1 else -step) if last else 0.0)))
    out = {name: np.concatenate([q[name] for q in parts], axis=-1) for name in parts[0]}
    size = int(np.prod(sc.shape))
    at, front = (np.where(out[x] < 0, -1, out["comp"] * size + out[x]) for x in ("at", "front"))
    # the edge that two planes share is stepped with the first of them
    first = np.zeros(at.size, dtype=bool)
    first[np.unique(at, return_index=True)[1]] = True
    keep = first | (at < 0)
    # a conductor holds E at zero on the plane as well, also where there is none in front of it
    held = [c * size + np.asarray(cells) for c, cells in enumerate((sc.pec_ex, sc.pec_ey, sc.pec_ez))
            if cells is not None]
    keep &= ~np.isin(at, np.concatenate([np.zeros(0, np.int64), *held]))
    later = np.isin(front, at[keep])
    order = np.concatenate([np.flatnonzero(keep & ~later), np.flatnonzero(keep & later)])
    return Table(**{name: v[..., order] for name, v in out.items()},
                 n_first=int(np.count_nonzero(keep & ~later)))


class NumpyPlanes:
    """The planes of a scene with their state, for the numpy solver."""

    def __init__(self, sc: Scene, kind):
        t = self.table = table(sc)
        self.k, self.pole, self.h_factor, self.terms = (
            v.astype(np.float32) for v in (t.k, t.pole, t.h_factor, t.terms))
        self.old, self.old_front, self.q, self.q_before = np.zeros((4, t.comp.size), kind)
        self.more = np.zeros((2, *t.terms.shape[1:]), kind)
        self.rows = [np.flatnonzero(t.comp == c) for c in range(3)]
        self.turns = [[i[i < t.n_first] for i in self.rows], [i[i >= t.n_first] for i in self.rows]]
        self.ends = [(c, np.flatnonzero((t.h_comp == c) & (t.axis == a) & (t.h_factor != 0)))
                     for c in range(3) for a in range(3) if a != c]

    def half(self, h) -> None:
        """After the curl in the H step; ``h`` are three arrays."""
        for c, i in self.ends:
            h[c].reshape(-1)[self.table.front[i]] += self.h_factor[i] * self.old[i]

    def whole(self, e) -> None:
        """After everything else in the E step."""
        t = self.table
        for turn in self.turns:
            for c, i in enumerate(turn):
                flat, (k1, k2, k3), (w, g, share) = e[c].reshape(-1), self.k[:, i], self.pole[:, i]
                before, q = self.q_before[i], self.q[i]
                both = self.old[i] + self.old_front[i]
                after = 2 * q - before - w * q + g * both
                self.old[i] = (k1 * flat[t.front[i]] + k2 * self.old[i] + k3 * self.old_front[i]
                               - share * (after - q))
                self.q_before[i], self.q[i] = q, after
                for (w, d, g), state in zip(self.terms[..., i].swapaxes(0, 1), self.more.swapaxes(0, 1)):
                    q, before = state[:, i]
                    after = 2 * q - before - w * q + d * (before - q) + g * both
                    self.old[i] -= share * (after - q)
                    state[:, i] = after, q
                stored = t.at[i] >= 0
                flat[t.at[i[stored]]] = self.old[i[stored]]
        for c, i in enumerate(self.rows):
            self.old_front[i] = e[c].reshape(-1)[t.front[i]]
