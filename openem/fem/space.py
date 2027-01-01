# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The unknowns of a mesh of tetrahedra: which of them belong to an edge, a face, an element.

The corners of all elements are put in the order of their numbers (:func:`arranged`), so that an edge or
a face has one direction in all elements around it. :class:`Space` numbers first the unknowns of the
edges, then those of the faces, then those inside the elements, in the order of the functions of
:class:`openem.fem.element.Element`.

At low frequencies k^2 times a field stands beside its curl as a small number beside a large one. What is lost
is the part of the field without a curl, that of the charges, when the elements are a small part of a
wavelength. With ``potentials`` the nodal functions stand for that part, behind the other unknowns, and
:meth:`Space.split` takes away as many edge functions: along the edges of a tree that reaches every node from
a conductor (R. Albanese and G. Rubinacci, IEE Proc. A 135, 457 (1988)), and those that the gradients of
higher order replace.
"""

from __future__ import annotations

import numpy as np

from openem.fem.element import EDGES, FACE_EDGES, FACES, Kind, element, moments, shape

#: Column of the node in the middle of corners a and b of a tetrahedron of Gmsh: 01 12 02 03 23 13. In a
#: triangle it is one less.
_MIDDLE = np.array([[0, 4, 6, 7], [4, 0, 5, 9], [6, 5, 0, 8], [7, 9, 8, 0]])


def arranged(cells: np.ndarray, same: np.ndarray | None = None) -> np.ndarray:
    """Curved elements ``(n, 10)`` or triangles ``(n, 6)``, given in the order of Gmsh, with their corners
    sorted and the nodes in the middle of the edges in the order of :data:`openem.fem.element.EDGES`. With
    ``same`` the corners go by the numbers it gives them (:class:`Space`)."""
    cells = np.asarray(cells, dtype=np.int64)
    corners = 4 if cells.shape[1] == 10 else 3
    names = cells[:, :corners]
    turn = np.argsort(names if same is None else same[names], axis=1)
    pairs = EDGES[np.all(EDGES < corners, axis=1)]
    middle = _MIDDLE[turn[:, pairs[:, 0]], turn[:, pairs[:, 1]]] + corners - 4
    return np.take_along_axis(cells, np.hstack([turn, middle]), axis=1)


def with_middles(nodes: np.ndarray, *cells) -> tuple:
    """Nodes in the middle of the edges for elements ``(n, 4)`` and triangles ``(n, 3)`` with straight edges:
    the nodes with the new ones behind them, and each set of cells in the order of Gmsh."""
    order = {4: [[0, 1], [1, 2], [0, 2], [0, 3], [2, 3], [1, 3]], 3: [[0, 1], [1, 2], [0, 2]]}
    pairs = [np.sort(c[:, order[c.shape[1]]], axis=2) for c in cells]
    keys = [p[..., 0].astype(np.int64) * len(nodes) + p[..., 1] for p in pairs]
    every = np.unique(np.concatenate([k.ravel() for k in keys]))
    middles = (nodes[every // len(nodes)] + nodes[every % len(nodes)]) / 2
    return (np.concatenate([nodes, middles]),
            *(np.hstack([c, len(nodes) + np.searchsorted(every, k)]) for c, k in zip(cells, keys)))


class Space:
    """The unknowns of one order on a mesh.

    Args:
        nodes: ``(n, 3)``.
        cells: ``(elements, 10)``, from :func:`arranged`.
        same: For every node the number of the one it is the same as, for two sides of the mesh with the same
            fields: edges and faces whose corners are the same are one, and have one set of unknowns.
        shifted: For every node how far it lies from that one: the sum of 1, 2 and 4 for a period along x, y
            and z. The fields may grow by a factor over each of them (:meth:`turns`).

    Attributes:
        edges, faces: Their corners, ``(n, 2)`` and ``(n, 3)``, as ``same`` names them.
        count: The number of unknowns.
        unknowns: Those of every element, ``(elements, functions)``.
        kind: The :class:`openem.fem.element.Kind` of the functions.
    """

    def __init__(self, nodes: np.ndarray, cells: np.ndarray, order: int, potentials: bool = False,
                 same: np.ndarray | None = None, shifted: np.ndarray | None = None):
        self.shifted = np.zeros(len(nodes), dtype=np.int8) if shifted is None else np.asarray(shifted)
        self.nodes, self.cells, self.order, self.kind = nodes, cells, order, Kind(order, potentials)
        self.same = np.arange(len(nodes)) if same is None else np.asarray(same, dtype=np.int64)
        dimension = {10: 3, 6: 2}[cells.shape[1]]
        corners = self.same[cells[:, :dimension + 1]]
        pairs, sides = (c[np.all(c <= dimension, axis=1)] for c in (EDGES, FACES))
        self.size = int(corners.max()) + 1
        keys = corners[:, pairs[:, 0]] * self.size + corners[:, pairs[:, 1]]
        self._edge_keys, of_edge = np.unique(keys, return_inverse=True)
        of_edge = of_edge.reshape(keys.shape)
        self.edges = np.stack([self._edge_keys // self.size, self._edge_keys % self.size], axis=1)
        # a face is its first edge and its last corner
        keys = of_edge[:, FACE_EDGES[:len(sides), 0]] * self.size + corners[:, sides[:, 2]]
        self._face_keys, of_face = np.unique(keys, return_inverse=True)
        self.of_face = of_face = of_face.reshape(keys.shape)
        self.faces = np.hstack([self.edges[self._face_keys // self.size],
                                (self._face_keys % self.size)[:, None]])
        e = element(dimension, order)
        self.on_edge, self.on_face, self.inside = e.on_edge, e.on_face, e.inside
        self.first_face = self.on_edge * len(self.edges)
        self.first_inside = self.first_face + self.on_face * len(self.faces)
        self.count = self.first_inside + self.inside * len(cells)
        inner = self.first_inside + self.inside * np.arange(len(cells))[:, None] + np.arange(self.inside)
        self.unknowns = np.hstack([self._of(of_edge, self.on_edge, 0),
                                   self._of(of_face, self.on_face, self.first_face), inner])
        self.edge_count, e = self.count, element(dimension, order, True).nodal
        self.node_on_edge, self.node_on_face = e.on_edge, e.on_face
        if potentials:
            self.unknowns = np.hstack([self._potentials(corners, of_edge, of_face), self.unknowns])
            self.count += self.size + e.on_edge * len(self.edges) + e.on_face * len(self.faces)

    def _potentials(self, corners, edges, faces) -> np.ndarray:
        """The unknowns of the nodal functions of elements or triangles."""
        first = self.edge_count + self.size
        return np.hstack([self.edge_count + corners, self._of(edges, self.node_on_edge, first), self._of(
            faces, self.node_on_face, first + self.node_on_edge * len(self.edges))])

    @staticmethod
    def _of(which: np.ndarray, each: int, first: int) -> np.ndarray:
        return (first + each * which[:, :, None] + np.arange(each)).reshape(len(which), each * which.shape[1])

    def shifts(self, cells: np.ndarray) -> np.ndarray:
        """For elements or triangles with sorted corners the number in ``shifted`` of every function, in the
        order of the unknowns: an edge or a face has what its corners share, as it lies on the sides that all
        of them lie on."""
        corners = 4 if cells.shape[1] == 10 else 3
        at = self.shifted[cells[:, :corners]]

        def of(which):
            return np.bitwise_and.reduce(at[:, which], axis=2)
        edges, faces = (of(c[np.all(c < corners, axis=1)]) for c in (EDGES, FACES))
        out = [np.repeat(edges, self.on_edge, axis=1), np.repeat(faces, self.on_face, axis=1)]
        if corners == 4:
            out.append(np.zeros((len(cells), self.inside), dtype=at.dtype))
        if self.kind.potentials:
            out = [at, np.repeat(edges, self.node_on_edge, axis=1),
                   np.repeat(faces, self.node_on_face, axis=1), *out]
        return np.hstack(out)

    def turns(self, cells: np.ndarray, factors) -> np.ndarray:
        """What the unknowns of every element or triangle are multiplied with to give the field there, when it
        grows by the three ``factors``, numbers of size 1, over a period along x, y and z."""
        bits = np.arange(8)[:, None] >> np.arange(3) & 1
        return np.prod(np.where(bits, np.asarray(factors), 1), axis=1)[self.shifts(cells)]

    def find_edges(self, corners: np.ndarray) -> np.ndarray:
        """Numbers of the edges with these sorted corners, -1 for what is no edge."""
        corners = np.asarray(corners, dtype=np.int64)
        return _look_up(self._edge_keys, corners[:, 0] * self.size + corners[:, 1])

    def find_faces(self, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Numbers of the three edges and of the face of triangles with sorted corners."""
        corners = self.same[np.asarray(triangles)[:, :3]]
        edges = np.stack([self.find_edges(corners[:, pair]) for pair in EDGES[:3]], axis=1)
        faces = _look_up(self._face_keys, edges[:, 0] * self.size + corners[:, 2])
        if edges.min(initial=0) < 0 or faces.min(initial=0) < 0:
            raise ValueError("a triangle is not the face of any element")
        return edges, faces

    def outward(self, triangles: np.ndarray) -> np.ndarray:
        """For triangles with sorted corners, 1 where the product of their first two edges points out of the
        mesh, -1 where it points into it, and 0 inside the mesh, with an element on either side."""
        cell, side, count = self._next_to(triangles)
        x = self.nodes[np.asarray(triangles)[:, :3]]
        normal = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        opposite = self.nodes[self.cells[cell, 3 - side]]    # face 0 lacks corner 3, face 3 corner 0
        out = -np.sign(np.einsum("nc,nc->n", normal, opposite - x[:, 0]))
        return np.where(count == 1, out, 0)

    def _next_to(self, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For triangles with sorted corners an element that has it as a face, which of its faces it is, and
        how many elements have it."""
        order = np.argsort(self.of_face, axis=None, kind="stable")
        ordered = self.of_face.ravel()[order]
        face = self.find_faces(triangles)[1]
        first, last = np.searchsorted(ordered, face), np.searchsorted(ordered, face, side="right")
        return *np.unravel_index(order[first], self.of_face.shape), last - first

    def beside(self, triangles: np.ndarray) -> np.ndarray:
        """An element that has each of the triangles, with sorted corners, as a face."""
        return self._next_to(triangles)[0]

    def along_triangles(self, triangles: np.ndarray) -> np.ndarray:
        """The unknowns of the edge functions on faces ``(n, 3 or 6)`` with sorted corners, in the order of
        the functions of a triangle."""
        edges, faces = self.find_faces(triangles)
        return np.hstack([self._of(edges, self.on_edge, 0),
                          self._of(faces[:, None], self.on_face, self.first_face)])

    def on_triangles(self, triangles: np.ndarray) -> np.ndarray:
        """All unknowns on these faces, in the order of the functions of a triangle."""
        out = self.along_triangles(triangles)
        if not self.kind.potentials:
            return out
        edges, faces = self.find_faces(triangles)
        corners = self.same[np.asarray(triangles)[:, :3]]
        return np.hstack([self._potentials(corners, edges, faces[:, None]), out])

    def split(self, fixed: np.ndarray, conductors: np.ndarray) -> np.ndarray:
        """The equation of every unknown, -1 for none, in a space with potentials.

        Args:
            fixed: For every unknown whether it is one along a conductor.
            conductors: The triangles on conductors, ``(n, 6)`` with sorted corners.

        A conductor has one potential. In every part of the mesh that hangs together one of them, the one with
        the most corners, or else one corner, has the potential 0. So has a conductor that goes on through two
        sides whose fields differ by a factor: what charges it is left to the edge functions.
        """
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import breadth_first_order, connected_components
        metal = fixed[:self.on_edge * len(self.edges):self.on_edge]
        a, b = self.edges.T

        def graph(a, b, size):
            return coo_matrix((np.ones(len(a)), (a, b)), shape=(size, size))
        count, name = connected_components(graph(a[metal], b[metal], self.size), directed=False)
        corners = np.unique(self.edges)
        weight = np.bincount(name[corners], minlength=count)
        # a tree over the conductors and the other corners, from a root that is tied to one of each part
        a, b = name[a].astype(np.int64), name[b].astype(np.int64)
        parts, part = connected_components(graph(a, b, count), directed=False)
        order = np.lexsort((-weight, part))
        zero = order[np.searchsorted(part[order], np.arange(parts))]
        zero = zero[weight[zero] > 0]
        ends = self.cells[:, EDGES if self.shifted.any() else []].reshape(-1, 2)
        ends = ends[self.shifted[ends[:, 0]] != self.shifted[ends[:, 1]]]
        ends = np.sort(self.same[ends], axis=1)
        through = np.unique(self.find_edges(ends)) if len(ends) else np.empty(0, dtype=np.int64)
        zero = np.union1d(zero, name[self.edges[through[metal[through]], 0]])
        every = graph(np.concatenate([a, np.full(len(zero), count)]), np.concatenate([b, zero]), count + 1)
        before = breadth_first_order(every.tocsr(), count, directed=False)[1][:count]
        keys = np.minimum(a, b) * count + np.maximum(a, b)
        names, edge_of = np.unique(keys, return_index=True)
        reached = np.nonzero((before >= 0) & (before < count))[0]
        low, high = np.sort([reached, before[reached]], axis=0)
        tree = edge_of[np.searchsorted(names, low * count + high)]

        equations = np.zeros(self.count, dtype=np.int64)
        edge = equations[:self.on_edge * len(self.edges)].reshape(-1, self.on_edge)
        edge[:, 1:] = edge[tree] = -1
        if self.node_on_face:                 # of the functions of a face, the one the gradient has most of
            e = element(2, *self.kind)
            inner = np.abs(e.gradients[3 * self.on_edge:, 3 + 3 * self.node_on_edge:])
            face = equations[self.first_face:self.first_inside].reshape(-1, self.on_face)
            face[:, np.argmax(inner[:, 0])] = -1
        equations[:self.edge_count][fixed[:self.edge_count]] = -1
        # one number for all nodes of a conductor: that of its corners, and -1 for the potential 0
        potential = np.full(count, -1)
        potential[reached] = np.arange(len(reached))
        first = self.edge_count + self.size
        nodes = np.full(self.count - self.edge_count, -2)
        nodes[corners] = potential[name[corners]]
        on_edges = nodes[self.size:self.size + self.node_on_edge * len(self.edges)]
        on_edges.reshape(len(self.edges), -1)[metal] = potential[name[self.edges[metal, 0]]][:, None]
        if self.node_on_face and len(conductors):
            faces = self.find_faces(conductors)[1]
            nodes[first - self.edge_count + len(on_edges):][faces] = potential[
                name[self.same[conductors[:, 0]]]]
        nodes[:self.size][np.setdiff1d(np.arange(self.size), corners)] = -1
        free = np.nonzero(nodes == -2)[0]
        nodes[free] = len(reached) + np.arange(len(free))
        edges = np.nonzero(equations[:self.edge_count] == 0)[0]
        equations[edges] = len(reached) + len(free) + np.arange(len(edges))
        equations[self.edge_count:] = nodes
        return equations

    def interpolate(self, field, triangles: np.ndarray, factors=(1, 1, 1)) -> np.ndarray:
        """The unknowns on triangles ``(n, 6)``, in the order of :meth:`along_triangles`, of a field given by
        a function of points ``(..., 3)`` that returns vectors ``(..., 3)``: its moments along the edges and
        faces. ``factors`` are those of :meth:`turns`."""
        x = self.nodes[triangles]
        corner = np.vstack([np.zeros(2), np.eye(2)])
        rows = []
        for size in range(1, min(self.order, 2) + 1):
            at, t = moments(size, self.order)
            for cell in (EDGES[:3] if size == 1 else FACES[:1]):
                along = corner[cell[1:]] - corner[cell[0]]
                values, slopes = shape(corner[cell[0]] + at @ along)
                moved = np.einsum("nkd,sd,tkc->tnsc", slopes, along, x)
                points = np.einsum("nk,tkc->tnc", values, x)
                rows.append(np.einsum("mns,tnsc,tnc->tm", t, moved, field(points)))
        out = np.hstack(rows)
        return out * self.turns(triangles, factors)[:, -out.shape[1]:].conj() if self.shifted.any() else out


def gradients(rows: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The gradients of nodal functions as sums of edge functions, from the unknowns ``rows`` of triangles:
    for every part the edge function, the nodal function and the factor."""
    e = element(2, order, True)
    i, j = np.nonzero(e.gradients)
    pairs = np.stack([rows[:, e.nodal.count + i].ravel(), rows[:, j].ravel()])
    (edge, node), first = np.unique(pairs, axis=1, return_index=True)
    return edge, node, np.tile(e.gradients[i, j], len(rows))[first]


def _look_up(keys: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    at = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
    return np.where(keys[at] == wanted, at, -1)
