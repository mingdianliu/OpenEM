# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Many frequencies from a few solutions.

The fields of a structure change little by little over a band: soon the field at any other frequency is a sum
of those found so far. With these as the columns of V the equation A x = b becomes the small one
V^T A V y = V^T b, whose matrix is known at every frequency: in a body it is a sum of integrals over the
fields in V times the entries of its tensors there, whatever they do over the band. In the matched layers the
integrals themselves change, as functions of the frequency f with poles at i times a real number. Seen over
log f the nearest pole is pi / 2 away from every band, and a polynomial through the points of Chebyshev gives
them to :data:`DIGITS`.

What the small equation leaves of the large one, b - A V y, is measured with a few random vectors, the same at
all frequencies: the mean square of their products with it is its size squared (O. Balabanov and A. Nouy, Adv.
Comput. Math. 45, 2969 (2019)). The next solution is where it is largest. As A is symmetric the S-parameters
between the ports that are driven miss by its square (with the sources as b, by the product of what is left
with the error of the field).

It ends when two solutions, one after the other, have moved no S-parameter at any frequency by more than the
tolerance, each at the frequency where the most was left.
"""

from __future__ import annotations

import math

import numpy as np

from openem.cpml import ETA_0
from openem.fem import assembly
from openem.fem.linear import host

#: The accuracy of the integrals over the matched layers, between the frequencies they are made at
DIGITS = 1e-10
#: Random vectors that measure what is left of the sources
PROBES = 10
#: A solution whose part outside the span of the others is smaller than this adds nothing to it
SAME = 1e-9
#: Bytes of fields at the points of elements that are worked on together
AT_ONCE = 2e8


class Small:
    """The equation of a :class:`openem.fem.problem.Problem` for fields that are sums of a few.

    Args:
        low, high: The band, in Hz.
        scale: What brings the equations to about the same size, one number for each.

    Attributes:
        fields: V, ``(unknowns, n)``, orthogonal to each other with the unknowns over ``scale``.
        probes: The random vectors ``(unknowns, PROBES)``.
    """

    def __init__(self, problem, low: float, high: float, scale: np.ndarray):
        self.problem, self.low, self.high = problem, low, high
        nodes = 1
        if problem.matched and high > low:
            away = math.pi / math.log(high / low)              # of the poles, where the band is from -1 to 1
            nodes = math.ceil(-math.log(DIGITS) / math.log(away + math.hypot(1, away)))
        self.places = np.cos(np.pi * (np.arange(nodes) + 0.5) / nodes)
        self.at = np.sqrt(low * high) * (high / low) ** (self.places / 2)
        random = np.random.default_rng(0).standard_normal((problem.size, PROBES))
        self.probes = problem.gather.T @ (random * scale[:, None])
        self.weights = np.zeros(problem.space.count)           # of the unknowns in the product of two fields
        self.weights[problem.free] = 1 / scale[problem.equations[problem.free]] ** 2
        self.room, self.count = np.empty((problem.space.count, 16), dtype=np.complex128, order="F"), 0
        tensors = np.abs([t for f in (low, math.sqrt(low * high), high) for t in problem.tensors(f)])
        self.pairs = [(a, b) for a in range(3) for b in range(3) if a == b or tensors[..., a, b].any()]
        self.layered = [nodes if b in problem.matched else 1 for b in range(len(problem.media))]
        shape = (len(self.pairs), PROBES, 0)
        self.curls, self.electric = ([np.empty((n, *shape), dtype=np.complex128) for n in self.layered]
                                     for _ in range(2))
        self.sheets = [np.empty(shape[1:], dtype=np.complex128) for _ in problem.surfaces]

    @property
    def fields(self) -> np.ndarray:
        return self.room[:, :self.count]

    def add(self, found: np.ndarray) -> None:
        """Take in solutions ``(unknowns, cases)``."""
        xp, old = self.problem.pattern.xp, self.count
        weights, many = xp.asarray(self.weights), PROBES + old
        # one column after the other, so that a product with some of them takes no copy
        every = xp.empty((len(found), many + found.shape[1]), dtype=np.complex128, order="F")
        every[:, :PROBES] = xp.asarray(self.probes)
        for n in range(old):
            every[:, PROBES + n] = xp.asarray(self.room[:, n])
        for x in xp.asarray(found).T:
            size = xp.linalg.norm(x * xp.sqrt(weights))
            for _ in range(2):                             # twice, for the digits that the first time costs
                x = x - every[:, PROBES:many] @ ((weights * x).conj() @ every[:, PROBES:many]).conj()
            left = xp.linalg.norm(x * xp.sqrt(weights))
            if left > SAME * size:
                every[:, many] = x / left
                many += 1
        if many == PROBES + old:
            return
        every = every[:, :many]
        curls, electric = self._bodies(every, xp.ascontiguousarray(every[:, PROBES + old:]))
        new = host(every[:, PROBES + old:])
        self.count += new.shape[1]
        if self.count > self.room.shape[1]:
            room = np.empty((len(new), 3 * self.count // 2), dtype=np.complex128, order="F")
            room[:, :old], self.room = self.fields[:, :old], room
        self.room[:, old:self.count] = new
        sheets = self._surfaces(new)
        back = [self.pairs.index((b, a)) for a, b in self.pairs]

        def grown(before, more, swapped):
            """The probes come first, then the fields; the products of the old ones with the new are those of
            the new with the old."""
            other = np.swapaxes(more[..., PROBES:PROBES + old, :], -1, -2)
            return np.concatenate([np.concatenate([before, other[:, swapped] if other.ndim == 4 else other],
                                                  axis=-2), more], axis=-1)
        self.curls = [grown(a, b, back) for a, b in zip(self.curls, curls)]
        self.electric = [grown(a, b, back) for a, b in zip(self.electric, electric)]
        self.sheets = [grown(a, b, None) for a, b in zip(self.sheets, sheets)]

    def _bodies(self, every, new) -> tuple[list, list]:
        """For every body the integrals of the components of the curls of the probes and all fields, in
        ``every``, times those of the ``new`` fields, and of the components of all these themselves,
        ``(frequencies, pairs, PROBES + n, new)``."""
        problem = self.problem
        xp, kind = problem.pattern.xp, problem.space.kind
        w, at, slopes, *tables = (xp.asarray(a) for a in assembly.sampled(3, kind, kind.order + 1))
        tables = [table.reshape(len(table), -1).T for table in tables]      # (points and axes, functions)
        sides = [every, new]
        nodes, lower = xp.asarray(problem.nodes), xp.asarray(self.at[0] / self.at)
        many, more = (side.shape[1] for side in sides)
        out = [[xp.zeros((len(self.pairs), many, count * more), dtype=np.complex128)
                for count in self.layered] for _ in range(2)]
        block = max(1, int(AT_ONCE / (len(w) * 48 * (many + more * len(self.at)))))

        def components(u, table, turn):
            """Of the fields with the unknowns ``u``, ``(elements, points, 3, fields)``."""
            u = (table @ u.view(np.float64)).reshape(len(turn), len(w), 3, -1).view(np.complex128)
            return sum(turn[..., a, None] * u[:, :, None, a] for a in range(3))
        for b, count in enumerate(self.layered):
            which = np.nonzero(problem.bodies == b)[0]
            for part in np.split(which, np.arange(block, len(which), block)):
                x, rows = nodes[xp.asarray(problem.cells[part])], xp.asarray(problem.space.unknowns[part])
                j = xp.einsum("nkc,mkb->nmcb", x, slopes)
                back, det = assembly.inverse(j, xp)
                size = (w * xp.abs(det))[..., None]
                weights = [[size] * len(self.pairs)] * 2
                if count > 1:                                  # the stretch less 1 goes as one over f
                    points = xp.einsum("mk,nkc->nmc", at, x)
                    s = 1 + (problem._layers(self.at[0])(points, xp) - 1)[..., None] * lower
                    full = s[:, :, 0] * s[:, :, 1] * s[:, :, 2]
                    shares = [s[:, :, m] * s[:, :, n] / full for m, n in self.pairs]
                    weights = [[size * share for share in shares], [size / share for share in shares]]
                for kept, table, turn, each in zip(out, tables[::-1], (
                        j / det[..., None, None], back.transpose(0, 1, 3, 2)), weights):
                    a, c = (components(side[rows], table, turn) for side in sides)
                    for p, ((m, n), weight) in enumerate(zip(self.pairs, each)):
                        c_n = weight[..., None] * c[:, :, n, None]
                        kept[b][p] += a[:, :, m].reshape(-1, many).T @ c_n.reshape(-1, count * more)
        return tuple([host(t).reshape(len(t), many, -1, more).transpose(2, 0, 1, 3) for t in kept]
                     for kept in out)

    def _surfaces(self, new: np.ndarray) -> list:
        """The same for the fields along every surface."""
        return [np.einsum("nik,nil->kl", np.concatenate([self.probes[rows], self.fields[rows]], axis=2),
                          small @ new[rows], optimize=True)
                for rows, small in zip(self.problem.along, self.problem.sheets)]

    def matrix(self, freq: float) -> np.ndarray:
        """The matrix between the probes and then the fields, and the fields, ``(PROBES + n, n)``."""
        problem, k = self.problem, self.problem.wave_number(freq)
        t = math.log(freq ** 2 / self.low / self.high) / math.log(self.high / self.low or 1.0)
        between = [np.prod([(t - b) / (a - b) for b in self.places if b != a]) for a in self.places]
        v, e = (np.array([each[:, a, b] for a, b in self.pairs]).T for each in problem.tensors(freq))
        out = 0.0
        for b, count in enumerate(self.layered):
            weights = np.array(between if count > 1 else [1.0])
            for tensor, form in ((v[b], self.curls[b]), (-k * k * e[b], self.electric[b])):
                out = out + np.tensordot(np.outer(weights, tensor), form, axes=([0, 1], [0, 1]))
        for surface, form in zip(problem.surfaces, self.sheets):
            out = out - 1j * k * ETA_0 / surface.impedance(freq) * form
        return out

    def times(self, sides: np.ndarray) -> np.ndarray:
        """The products of the probes and the fields with right-hand sides ``(unknowns, cases)``."""
        return np.vstack([self.probes.T @ sides, self.fields.T @ sides])

    def port(self, k: float, modes) -> tuple[np.ndarray, np.ndarray]:
        """What the port with these :class:`openem.fem.guide.Modes` adds to :meth:`matrix`, and the products
        of the probes and the fields with their currents, ``(PROBES + n, modes)``."""
        up, small = modes.port(k)
        up = np.vstack([self.probes[modes.at].T @ up, self.fields[modes.at].T @ up])
        return up @ small @ up[PROBES:].T, up[:, :len(modes.b)]

    @staticmethod
    def solve(matrix: np.ndarray, sides: np.ndarray) -> tuple[np.ndarray, float]:
        """The fields as sums of V, ``(n, cases)``, and what they leave of the sources, as a part of them."""
        y = np.linalg.solve(matrix[PROBES:], sides[PROBES:])
        size = np.linalg.norm(sides[:PROBES], axis=0)
        left = np.linalg.norm(sides[:PROBES] - matrix[:PROBES] @ y, axis=0)
        return y, float((left / np.where(size == 0, 1.0, size)).max())


def over_a_band(solve, ports, solved, freqs: np.ndarray, tolerance: float) -> tuple[dict, float]:
    """The voltages and amplitudes of ports at all of ``freqs`` from solutions at some of them.

    Args:
        solve: Solves at a frequency and returns the fields ``(unknowns, cases)``.
        ports: The ports, with ``small_answers`` and ``scattering``.
        solved: ``{frequency: fields}`` of those there are.
        tolerance: By how much the last two solutions may move an S-parameter at any frequency.

    Returns:
        ``({frequency: (voltages, amplitudes)}, moved)``: by how much the last solution moved an S-parameter,
        at the frequency where it did most.
    """
    small, last, moved, quiet = None, None, math.inf, 0
    wanted = list(dict.fromkeys([float(f) for f in (freqs[0], freqs[-1], freqs[len(freqs) // 2])]))
    fields, have = dict(solved), set()
    while True:
        for f in wanted:
            if f not in fields:
                fields[f] = solve(f)
        if small is None:
            every = np.append(freqs, list(fields))
            small = Small(ports.problem, every.min(), every.max(), host(ports.problem.solver.scale))
        for f in [f for f in fields if f not in have]:
            small.add(fields[f])
            have.add(f)
            fields[f] = None
        answers, left = ports.small_answers(small, freqs)
        now = ports.scattering(*(np.array(part) for part in zip(*answers)), freqs)
        if last is not None:
            moved = float(np.abs(now - last).max())
            quiet = quiet + 1 if moved < tolerance else 0
        # while the fields are far from enough, as much is left everywhere: then in the middle of a gap
        left = left * np.abs(freqs[:, None] - list(have)).min(axis=1)
        open_ones = np.nonzero(~np.isin(freqs, list(have)))[0]
        if quiet == 2 or not len(open_ones):
            return dict(zip(freqs.tolist(), answers)), 0.0 if last is None else moved
        wanted, last = [float(freqs[open_ones[np.argmax(left[open_ones])]])], now
