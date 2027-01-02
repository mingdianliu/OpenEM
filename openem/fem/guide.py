# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The modes of a guide on the triangles of its cross-section, and the port that they make.

A mode goes as ``exp(i b z - i w t)`` along the guide. With E for its field across the guide and ``i b f``
for the one along it, the equation of :mod:`openem.fem.problem` becomes (J. Jin, "The Finite Element
Method in Electromagnetics", the chapter on waveguides, with another choice of the second field)

    A E = -b^2 (B E - G f) ,    D f = G^T E

with the integrals A of curl W . v curl W - k^2 W . e W, B of W . v W, G of W . v grad N and D of
grad N . v grad N - k^2 N e N. The W are the edge functions and the N nodal functions of the same order, so
that the gradients of the N are among the W. With f taken from the second equation, -b^2 are the
eigenvalues that are left. None of them lies below -k^2 times the largest e mu; the search starts there and
finds them in the order of falling b^2, first the modes that propagate and then those that fade.

On a cross-section that the guide goes on behind, the field is a sum of the modes E_m with the amplitudes
a_m of those that enter and b_m of those that leave, and n x H is the sum of (a_m - b_m) n x H_m, n
pointing out of the mesh. Modes are orthogonal, integral E_m . (n x H_l) = 2 for m = l and 0 otherwise, so
that a_m + b_m is half of the integral of E . (n x H_m): the field along the surface gives n x H there,
which is what the equation needs. What no mode accounts for meets the wave impedance of empty space.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import LinearOperator, eigs, splu

from openem.cpml import ETA_0
from openem.fem.assembly import sampled
from openem.fem.element import element, rule
from openem.fem.linear import DOUBTFUL, scales
from openem.fem.space import Space, gradients

#: How far below the lowest possible eigenvalue the search starts, as a part of it
BELOW = 0.1
#: Modes whose b differ by less than this part are taken for two of the same b
SAME = 1e-3
#: A sample of a field counts as one of the largest from this part of the largest
LARGE = 0.9
#: Modes whose b differ by less than this part are a pair that a port can turn, and that it has whole
PAIR = 0.01
#: Modes that are looked for beyond the one of a port, to begin with
MORE = 3


@dataclass
class Modes:
    """Modes of a cross-section at one frequency. One that propagates carries 1 W.

    Attributes:
        b: Their propagation constants in 1 / unit of the mesh, in the order of falling b^2; a mode that
            fades has a positive imaginary part.
        at: The unknowns of the mesh that lie on the cross-section; the others have no part in what follows.
        fields: What they are for the fields of the modes across the guide, ``(len(at), modes)``.
        currents: The integrals of their functions times n x H, ``(len(at), modes)``.
        overlaps: The integrals of their functions times the fields, ``(len(at), modes)``.
        line: The impedance ``2 P / |I|^2`` of each in ohm, with its power P and the current I that runs one
            way along the conductors and back in the others: that of a line of two conductors. None
            without two conductors that are apart.
    """

    b: np.ndarray
    at: np.ndarray
    fields: np.ndarray
    currents: np.ndarray
    overlaps: np.ndarray
    line: np.ndarray | None = None

    def first(self, count: int) -> Modes:
        """The first ``count`` of them."""
        return Modes(self.b[:count], self.at, self.fields[:, :count], self.currents[:, :count],
                     self.overlaps[:, :count], None if self.line is None else self.line[:count])

    def fades(self) -> np.ndarray:
        """Which of them do not propagate."""
        return self.b.imag > np.abs(self.b.real)

    def port(self, k: float) -> tuple[np.ndarray, np.ndarray]:
        """What a port with these modes adds to a matrix that has the wave impedance of empty space on the
        cross-section: ``(U, C)`` for ``U C U^T``, with the rows ``at`` of U and the ``currents`` as its first
        columns."""
        count = len(self.b)
        one, both = np.eye(count), self.fields.T @ self.overlaps
        small = np.block([[one / 2 + both / (4 * ETA_0), -one / (2 * ETA_0)], [-one / (2 * ETA_0), 0 * one]])
        return np.hstack([self.currents, self.overlaps]), -1j * k * ETA_0 * small


class Section:
    """A flat cross-section across an axis.

    Args:
        space: The unknowns of the whole mesh.
        triangles: ``(n, 6)`` nodes, from :func:`openem.fem.space.arranged`.
        axis: The axis along the guide, 0, 1 or 2.
        conducting: For every unknown of ``space`` whether it lies on a conductor.

    Attributes:
        cells: The element next to each triangle.
    """

    def __init__(self, space: Space, triangles: np.ndarray, axis: int, conducting: np.ndarray):
        self.space, self.axis, self.cells = space, axis, space.beside(triangles)
        self.triangles, own = triangles, Space(
            space.nodes, triangles, space.order, potentials=True, same=space.same)
        nodal, points = element(2, *own.kind).nodal, rule(2, space.order + 2)[0]
        w, at, slopes, values, curls = sampled(2, own.kind, space.order + 2)
        x = space.nodes[triangles]
        j = np.einsum("nkc,mkb->nmcb", x, slopes)
        metric = np.einsum("nmca,nmcb->nmab", j, j)
        area = np.sqrt(np.linalg.det(metric))
        up, root = j @ np.linalg.inv(metric), np.sqrt(w * area)
        self.points = np.einsum("mk,nkc->nmc", at, x)
        # the functions times the root of the weights of the points
        self.root = root
        self.edge = np.einsum("nmcb,imb,nm->nimc", up, values, root, optimize=True)
        self.curl = np.einsum("imq,nm->nim", curls, root / area)
        self.slope = np.einsum("nmcb,imb,nm->nimc", up, nodal.slopes(points), root, optimize=True)
        self.node = np.einsum("im,nm->nim", nodal.values(points), root)

        # the unknowns of the field across the guide are numbered as those of a whole mesh, with potentials
        potentials, self.along = np.split(own.unknowns, [nodal.count], axis=1)
        self.only_edges, self.unknowns = self.edge[:, nodal.count:], np.empty(own.edge_count, dtype=int)
        self.unknowns[self.along] = space.along_triangles(triangles)
        fixed = np.append(conducting[self.unknowns], np.zeros(own.count - own.edge_count, dtype=bool))
        equations = own.split(fixed, triangles[:0])
        self.rows, self.size = equations[own.unknowns], int(equations.max()) + 1
        edge, node, weight = gradients(own.unknowns, space.order)
        each = np.arange(own.edge_count)
        parts = sparse.csr_matrix((np.append(np.ones(len(each)), weight), (
            np.append(each, edge), np.append(each, node))), shape=(len(each), own.count))
        use = np.nonzero(equations >= 0)[0]
        self.as_edges = parts[:, use] @ sparse.csr_matrix(
            (np.ones(len(use)), (np.arange(len(use)), equations[use])), shape=(len(use), self.size))
        # the field along the guide, whose nodal functions are zero on conductors
        metal = np.nonzero(fixed[:own.first_face:own.on_edge])[0]
        held = np.zeros(own.count, dtype=bool)
        held[own.edge_count + own.edges[metal]] = True
        first, each = own.edge_count + own.size, own.node_on_edge
        held[first + each * metal[:, None] + np.arange(each)] = True
        # the equations of the conductors but for the one with the potential 0
        self.conductors = np.unique(equations[held])
        self.conductors = self.conductors[self.conductors >= 0]
        names, nodes = np.unique(np.where(held[potentials], -1, potentials), return_inverse=True)
        self.nodes = nodes.reshape(potentials.shape) - int(names[0] < 0)
        self.sheet = self._matrix(self.only_edges, np.eye(3)[None], self.edge, self.along, self.rows)
        # where the unknowns of the edge functions are among all on the cross-section, and the matrix that
        # completes integrals over edge functions with those over the gradients, which are sums of them
        every = space.on_triangles(triangles)
        self.at = np.unique(every)
        self.place, self.complete = np.searchsorted(self.at, self.unknowns), None
        if space.kind.potentials:
            edge, node, weight = gradients(every, space.order)
            places, size = (np.searchsorted(self.at, node), np.searchsorted(self.at, edge)), len(self.at)
            self.complete = sparse.eye_array(size, format="csr") + sparse.csr_array(
                (weight, places), shape=(size, size))

    @staticmethod
    def _matrix(a, tensor, b, rows, columns) -> sparse.csc_matrix:
        """The integrals of the functions ``a . tensor b``, or of products of numbers."""
        small = (np.einsum("nimc,ncd,njmd->nij", a, np.broadcast_to(tensor, (len(a), 3, 3)), b, optimize=True)
                 if a.ndim == 4 else np.einsum("nim,n,njm->nij", a, tensor, b, optimize=True))
        i, j = np.broadcast_arrays(rows[:, :, None], columns[:, None, :])
        use = (i >= 0) & (j >= 0)
        return sparse.csc_matrix((small[use], (i[use], j[use])),
                                 shape=(int(rows.max()) + 1, int(columns.max()) + 1))

    def modes(self, k: float, v: np.ndarray, e: np.ndarray, count: int, near: float = 0.0) -> Modes:
        """The first ``count`` modes at the wave number ``k`` of empty space, with the inverse permeability
        ``v`` and the permittivity ``e`` of every triangle, ``(triangles, 3, 3)``. One that runs along the
        surface of a metal may have a larger index than any medium: ``near`` is about that index."""
        z, others = self.axis, [a for a in range(3) if a != self.axis]
        for name, t in (("permittivity", e), ("permeability", v)):
            if np.abs(t[:, others, z]).max() > 1e-9 * np.abs(t).max():
                raise NotImplementedError(f"a wave port needs a {name} with a principal axis along the guide")
        turn = np.cross(np.eye(3), np.eye(3)[z])
        around, size = turn @ v @ turn.T, self.size
        A = (self._matrix(self.curl, v[:, z, z], self.curl, self.rows, self.rows)
             - k * k * self._matrix(self.edge, e, self.edge, self.rows, self.rows))
        B = self._matrix(self.edge, around, self.edge, self.rows, self.rows)
        along_edges = [self._matrix(self.only_edges, around, self.edge, self.along, self.rows)]
        holds = self.nodes.max() >= 0                         # without a node every mode has f = 0
        if holds:
            G = self._matrix(self.edge, around, self.slope, self.rows, self.nodes)
            along_edges.append(self._matrix(self.only_edges, around, self.slope, self.along, self.nodes))
            D = (self._matrix(self.slope, around, self.slope, self.nodes, self.nodes)
                 - k * k * self._matrix(self.node, e[:, z, z], self.node, self.nodes, self.nodes))
            inner = splu(D.astype(np.complex128))

        def currents(x, parts):
            """The integrals of the functions in ``parts`` times (E - grad f) v."""
            return parts[0] @ x - parts[1] @ inner.solve(G.T @ x) if holds else parts[0] @ x
        densest = np.max(np.abs(np.trace(e, axis1=1, axis2=2)) / np.abs(np.trace(v, axis1=1, axis2=2)))
        start = -(1 + BELOW) * k * k * max(densest, near * near)
        whole, across = A - start * B, [B, G] if holds else [B]
        if holds:
            whole = sparse.bmat([[whole, start * G], [start * G.T, -start * D]])
        whole = whole.tocoo()
        scale = scales(whole.row, whole.col, whole.data, whole.shape[0], np)
        whole.data = whole.data * scale[whole.row] * scale[whole.col]
        whole = splu(whole.tocsc().astype(np.complex128))
        if size < count + 2:
            raise ValueError("the elements on a wave port are too large for its modes: raise the density")

        def apply(x):
            side = np.zeros(whole.shape[0], dtype=np.complex128)
            side[:size] = currents(x.ravel(), across)
            return (whole.solve(side * scale) * scale)[:size]
        found, x = eigs(LinearOperator((size, size), apply, dtype=np.complex128), count, tol=1e-10,
                        v0=np.random.default_rng(0).normal(size=size) + 0j)
        square = -(start + 1 / found)
        order = np.argsort(-square.real, kind="stable")
        b, x = np.sqrt(square[order]), x[:, order]
        b = np.where(b.imag < -1e-9 * np.abs(b), -b, b)
        x = self._chosen(b, x, lambda x: currents(x, across))
        fields, all_currents, overlaps = (np.zeros((len(self.at), count), dtype=np.complex128)
                                          for _ in range(3))
        fields[self.place] = self.as_edges @ x
        all_currents[self.place] = currents(x, along_edges) * b / (k * ETA_0)
        power = np.sqrt(2 / np.sum(fields * all_currents, axis=0))
        overlaps[self.place] = self.sheet @ x
        if self.complete is not None:
            all_currents, overlaps = self.complete @ all_currents, self.complete @ overlaps
        fields, all_currents = fields * power, all_currents * power
        mixed = np.abs(fields.T @ all_currents / 2 - np.eye(count)).max()
        if not mixed < DOUBTFUL:
            warnings.warn(f"the modes of a wave port carry {mixed:.1e} of the power of each other: the "
                          "port is too small for the wavelength", stacklevel=2)
        line = None
        if len(self.conductors):
            # the integral with the function that is 1 on a conductor is its current
            each = (currents(x, across) * b / (k * ETA_0) * power)[self.conductors]
            one_way = (np.abs(each).sum(axis=0) + np.abs(each.sum(axis=0))) / 2
            line = np.sum(fields * all_currents.conj(), axis=0) / one_way ** 2
        return Modes(b, self.at, fields, all_currents, overlaps * power, line)

    def _chosen(self, b, x, currents) -> np.ndarray:
        """The fields of the modes with their sign, and for those of the same b the combinations, that
        :class:`openem.waveguide.Modes` has: along the first axis of the cross-section as far as possible, and
        with a positive component where the largest one is, or at the first place of several."""
        first, second = (a for a in range(3) if a != self.axis)
        one = np.zeros((3, 3))
        one[first, first] = 1.0
        share = self._matrix(self.edge, one[None], self.edge, self.rows, self.rows)
        out, n = np.empty_like(x), 0
        while n < len(b):
            last = n + 1
            while last < len(b) and abs(b[last] - b[n]) < SAME * abs(b[n]):
                last += 1
            group = x[:, n:last]
            group = group @ linalg.sqrtm(np.linalg.inv(group.T @ currents(group))).astype(complex)
            part = group.T @ (share @ group)
            out[:, n:last] = group @ np.linalg.eigh((part + part.conj().T).real / 2)[1][:, ::-1]
            n = last
        full = np.vstack([out, np.zeros(len(b))])            # the last one for what has no equation
        for n in range(len(b)):
            field = np.einsum("nimc,ni,nm->nmc", self.edge, full[self.rows, n], 1 / self.root, optimize=True)
            least = LARGE * np.abs(field).max()
            for a in (first, second):
                t, m = np.nonzero(np.abs(field[..., a]) >= least)
                if len(t):
                    place = np.argmin(self.points[t, m, first] + 1e-3 * self.points[t, m, second])
                    value = field[t[place], m[place], a]
                    out[:, n] *= 1.0 if value.real >= 0 else -1.0
                    break
        return out

    def mixed(self, modes: Modes, first: int, angle: float) -> np.ndarray:
        """How much of each mode is in the mixture of ``first`` and the next one whose electric field,
        averaged over the cross-section, points along ``angle``: counted from the first of the two axes across
        the guide, in the order x, y, z, towards the second."""
        two, out = slice(first, first + 2), np.zeros(len(modes.b), dtype=np.complex128)
        values = modes.fields[self.place][self.along][..., two]
        mean = np.einsum("nimc,nir,nm->cr", self.only_edges, values, self.root, optimize=True)
        mean, b = mean[[a for a in range(3) if a != self.axis]], modes.b[two]
        if abs(b[1] - b[0]) > PAIR * abs(b[0]) or np.linalg.cond(mean) > 100.0:
            raise ValueError(f"modes {first} and {first + 1} are no pair that can be turned: it takes two "
                             "modes with the same index whose electric fields point in two directions, as "
                             "TE11 of a round guide has them")
        mix = np.linalg.solve(mean, [math.cos(angle), math.sin(angle)])
        out[two] = mix / np.sqrt(mix @ mix)
        return out if (mean @ out[two]).real @ [math.cos(angle), math.sin(angle)] > 0 else -out

    def enough(self, k: float, v: np.ndarray, e: np.ndarray, index: int, near: float = 0.0) -> Modes:
        """The modes that a port for the mode ``index`` needs: all that propagate, and a few that fade. The
        last one has all others of the same index with it, as TE11 and TM11 of a rectangular guide have one: a
        step in front of the port excites both, and the port would take up the power of the one that it does
        not know."""
        count = index + 1 + MORE
        while True:
            out = self.modes(k, v, e, min(count + 1, self.size - 2), near)
            if len(out.b) <= count:
                return out
            last, following = out.b[-2:]
            if not out.fades()[-2]:
                count *= 2
            elif abs(following - last) < PAIR * abs(last):
                count += 1
            else:
                return out.first(count)
