# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Meshes of domains without extent along one axis or two.

Nothing changes along such an axis. The plane, or the line, that is left is meshed by itself and drawn out
along the axis by one layer of tetrahedra, between walls that force nothing on the field: electric ones
where it points along the axis and magnetic ones where it lies across it. Where it does both, the two sides
are periodic, with three layers between them.
"""
from __future__ import annotations

import numpy as np

#: Elements of Gmsh by the number of their corners: the kind with straight edges, the one with nodes in the
#: middle of its edges, and these edges in the order of their nodes
KINDS = {1: (15, 15, ()), 2: (1, 8, ((0, 1),)), 3: (2, 9, ((0, 1), (1, 2), (0, 2))),
         4: (4, 11, ((0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3)))}


def lies(model, part: tuple, axis: int, level: float) -> bool:
    """Whether ``part``, a pair (dimension, number), lies in the plane at ``level`` across an axis."""
    box = model.getBoundingBox(*part)
    return max(abs(box[axis] - level), abs(box[axis + 3] - level)) < 1e-5


def layers(frame, axis: int) -> int:
    """Layers of elements along an axis without extent. Between periodic sides an edge from one to the other
    would be the same as one within them if there were fewer than three."""
    return 3 if "periodic" in frame.sides[axis] else 1


def generate(gmsh, frame) -> None:
    """Mesh the plane or the line at the low end of every axis of ``frame.flat`` and draw it out along
    them."""
    model, axes = gmsh.model, frame.flat

    def at_the_low_end(along) -> list:
        return [part for part in model.getEntities()
                if all(lies(model, part, a, frame.low[a]) for a in along)]
    model.setVisibility(model.getEntities(), 0)
    model.setVisibility(at_the_low_end(axes), 1)
    gmsh.option.setNumber("Mesh.MeshOnlyVisible", 1)
    try:
        model.mesh.generate(3 - len(axes))
    finally:
        gmsh.option.setNumber("Mesh.MeshOnlyVisible", 0)
        model.setVisibility(model.getEntities(), 1)
    for n, axis in enumerate(axes):
        _draw_out(model, frame, axis, at_the_low_end(axes[n:]), at_the_low_end(axes[n + 1:]))
    model.mesh.rebuildNodeCache()
    model.mesh.rebuildElementCache()


def _draw_out(model, frame, axis: int, parts: list, every: list) -> None:
    """Draw the mesh of ``parts``, at the low end of an axis, out to its high end, all among the parts
    ``every``. A line gives two triangles in each layer and a triangle three tetrahedra: an edge between the
    two sides of a layer goes up from the corner with the lower number, so that neighbours fit."""
    mesh, count, every = model.mesh, layers(frame, axis), set(every)
    curved = any(8 in mesh.getElementTypes(*part) for part in parts)
    levels = count * (2 if curved else 1)                      # with nodes, above the low end
    nodes = {part: mesh.getNodes(*part)[:2] for part in parts}
    places = np.zeros((int(mesh.getMaxNodeTag()) + 1, 3))
    for tags, xyz in nodes.values():
        places[tags.astype(np.int64)] = np.reshape(xyz, (-1, 3))
    last = int(mesh.getMaxElementTag())

    def above(tags, level):
        """The numbers of the nodes at a level above others."""
        return tags + np.asarray(level) * len(places)

    def add(part, kind, rows) -> None:
        nonlocal last
        mesh.addElementsByType(part, kind, np.arange(last + 1, last + 1 + len(rows)), rows.ravel())
        last += len(rows)
    targets = {}
    for d, n in parts:
        body, = (m for m in map(int, model.getAdjacencies(d, n)[0])
                 if (d + 1, m) in every and not lies(model, (d + 1, m), axis, frame.low[axis]))
        top, = (int(m) for m in model.getAdjacencies(d + 1, body)[1]
                if lies(model, (d, m), axis, frame.high[axis]))
        targets[d, n] = body, top
        tags = nodes[d, n][0].astype(np.int64)
        for level in range(1, levels + 1) if len(tags) else ():
            to = places[tags]
            to[:, axis] += (frame.high - frame.low)[axis] * level / levels
            mesh.addNodes(*((d + 1, body) if level < levels else (d, top)), above(tags, level), to.ravel())
    for (d, n), (body, top) in targets.items():
        straight, bent, edges = KINDS[d + 1]
        kind = bent if curved else straight
        rows = mesh.getElementsByType(kind, n)[1].astype(np.int64) if d else nodes[d, n][0].astype(np.int64)
        rows = rows.reshape(-1, d + 1 + (len(edges) if curved else 0))
        add(top, kind, above(rows, levels))
        between = np.diag(np.arange(d + 1))                    # the node between two corners
        for node, (i, j) in enumerate(edges):
            between[i, j] = between[j, i] = d + 1 + node
        order, row = np.argsort(rows[:, :d + 1], axis=1), np.arange(len(rows))[:, None]
        straight, bent, edges = KINDS[d + 2]
        for turn in range(d + 1):
            # the corners up to this one below, and from it on above
            corner = np.hstack([order[:, :turn + 1], order[:, turn:]])
            up = np.tile([0] * (turn + 1) + [1] * (d + 1 - turn), (len(rows), 1))
            if d == 2:                                         # Gmsh wants them the right way round
                x = places[rows[row, corner]]
                x[..., axis] += up
                other = np.linalg.det(x[:, 1:] - x[:, :1]) < 0
                corner[other, :2], up[other, :2] = corner[other, 1::-1], up[other, 1::-1]
            for layer in range(count):
                if curved:
                    i, j = np.array([*((k, k) for k in range(d + 2)), *edges]).T
                    new = above(rows[row, between[corner[:, i], corner[:, j]]],
                                2 * layer + up[:, i] + up[:, j])
                else:
                    new = above(rows[row, corner], layer + up)
                add(body, bent if curved else straight, new)
