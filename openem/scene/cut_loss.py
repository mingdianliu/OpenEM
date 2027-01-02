# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Ohmic loss of conductors whose surface cuts the cells (:mod:`openem.scene.conformal`).

A metal with a loss and a round or slanted surface is, with the conformal treatment, cut out of
the grid as a perfect conductor is: an H component takes Faraday's law over the part ``A`` of its
face that lies outside. The wall within the face then belongs to the path around that part, and
the E along it is that of the surface impedance, ``E_t = Zs n x H``. This module works out what
that adds to the H of every such face.

**The rule.** The loss is ``Rs / 2`` times the integral of ``|H|^2 = Hx^2 + Hy^2 + Hz^2`` over the
wall (at a wall H has no normal part). The integral of ``H_c^2`` is taken slice by slice, on the
planes across the axis ``c`` on which the grid has its H_c: a slice stands for a piece of the
wall as wide as the cell along ``c``, and a line of the length ``s`` on a wall with the normal
``n`` for the area ``s d_c / sqrt(1 - n_c^2)``. With the power that this takes from the H of a
face with the sides ``d_a`` and ``d_b``, the update of that H gains the magnetic conductivity

    Rs * (sum of s / sqrt(1 - n_c^2)) / (d_a d_b)        over the whole face, and over A
                                                         once Faraday's law is divided by it

The H of a face that is cut is the one at the middle of the whole face, also where that lies in
the conductor, so over a wall that passes through the cells at every height it is on the average
the H at the wall. (The same sum is what the resonance of the cells moves by when the whole wall
moves: the rule is the derivative of the treatment it goes with.)

What the lines are is read off the cell on either side of the face, as it is seen from inside
that cell, each with the half of ``d_c`` that lies there:

- **a wall on a grid line** is an edge of the face that conducts: ``s`` is its length, ``n_c`` is
  zero, and the term is ``Rs / d`` with the cell ``d`` across the wall. This is the rule of
  :mod:`openem.scene.surface` to the last digit but rounding;
- **a slanted or round wall** is the straight line between the two cuts of the face. Its normal is
  that of the wall in the two cells beside the face and in those next to them in its plane
  (:func:`_normal_sum`). The area of the wall in a cell is a vector: the difference of the parts
  outside of opposite sides of the cell. ``1 / sqrt(1 - n_c^2)`` is held below :data:`STEEP`, where
  H_c is next to nothing;
- **a wall that touches a grid line**, as a round rod on the lines does where it is widest, or that
  passes through a node, leaves the cell beyond whole with a conducting edge. It is no wall on a grid
  line, whose whole side of the cell conducts: the edge counts with the slope of the wall there;
- **an inner corner**, as between the round side and the flat end of a cavity, has both: the cut,
  and the part of the edge at the foot of the wall that lies outside the wall, although the whole
  edge is in a conductor;
- **an outer corner**, as at the end of a rod, has the part of an edge that is covered by the end.

**How close it comes.** Errors of the quality factor against the closed forms, as the largest of
several placements on the grid, with 12, 24 and 48 cells across the hollow:

- a wall on a grid line, a square tube along the grid: 1.6, 0.4 and 0.1 %, as without this module;
- slanted walls, the same tube turned by 10 to 45 degrees, in the mode TM11, whose H vanishes in the
  corners: 1.0, 0.2 and 0.04 %;
- a round wall with flat ends on grid lines, a cylinder twice as long as wide: 0.5, 0.4 and 0.3 % in
  the mode TM010, 0.7, 0.1 and 0.04 % in TE111;
- both walls of a coaxial line, the outer 2.3 times as wide as the inner: 4.3, 1.9 and 0.9 %, and 2.7,
  0.7 and 0.4 % as the root of the mean square. Most of it is the rod, which is 5, 10 and 21 cells thick:
  the slices over a thin rod are few. One of 8 cells is off by 3 %;
- a wave that travels along a coaxial line, the attenuation between two planes (the validation case
  ``coax_loss``), in the middle of the band: 3.8, 4.4, 2.0 and 2.5 % too high with 18, 24, 36 and 48 cells
  across the outer wall and 8, 10, 16 and 20 across the rod. Staircases are off by -1.3, -2.7, -2.9 and
  -0.7 % on the same grids. With the exact H the rule is off by 3.4, 1.1 and 1.5 % on the last three, and
  by 0.3 % with 72 cells. Both treatments rise by about 1 % from the low to the high end of the band;
- a hollow sphere, whose wall has every slope: 2.2, 0.9 and 0.6 %. The loss is always too high, and with
  96 cells it still is by 0.4 %. The rule is not the reason: with the exact H it is right to 0.04 % with
  48 cells. In the small faces that are altered for the sake of the time step (see
  :mod:`openem.scene.conformal`) H scatters by about a fifth, and the mean of the square of that stays. A
  shorter step alters fewer of them: with a ``timestep_reduction`` of 0.8 in place of 0.3 the error is
  0.3 and 0.15 % with 24 and 48 cells;
- **an inner corner within a cell** is cut off by the straight line between the two cuts, which is up to
  29 % shorter than the two walls. That counts where H runs along the corner: the tube in the mode TE11
  loses too little, by 4, 2 and 0.9 % on the average and 9, 4 and 1.5 % at worst. An outer corner within
  a cell is cut off in the same way. Corners on grid lines do not have this error.

This needs the corners of a cell as they are from within it. :class:`openem.scene.conformal._Window`
asks every node at the eight points beside it, and the one that points into the cell is the corner.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from openem.scene import conformal
from openem.scene._util import E_KEYS

#: A line in a face stands for no more than this many times its length on the wall.
STEEP = 10.0
#: Two pieces of a wall are of one surface when the cosine between their normals is above this.
SAME = 0.7
#: How often the place of a cut at the foot of a wall is halved.
HALVINGS = 12


class Faces(NamedTuple):
    """The H components of one axis beside a wall that cuts the cells.

    Attributes:
        cell: ``(n,)`` their flat cell indices, each once.
        sigma: ``(n,)`` magnetic conductivity over the whole face, in ohm/m.
        share: ``(n,)`` how much of the cell of each, along its axis, this stands for: 1, or less
            where the cell on one side is not cut. The rest is the staircase's.
    """

    cell: np.ndarray
    sigma: np.ndarray
    share: np.ndarray


def _resistance_of_edges(w, a: int, shape: tuple, pec: np.ndarray, rs: np.ndarray) -> np.ndarray:
    """The surface resistance of the conducting edges along ``a`` of a window; 0 on the others.
    ``pec`` are the conducting cells of that component in rising order and ``rs`` is theirs."""
    cells = w.whole(np.arange(int(np.prod(shape))).reshape(shape), a)
    if not pec.size:
        return np.zeros(cells.shape)
    place = np.minimum(np.searchsorted(pec, cells), pec.size - 1)
    return np.where(pec[place] == cells, rs[place], 0.0)


def _resistance_at_nodes(w, parts: list, metal: np.ndarray, where: np.ndarray) -> np.ndarray:
    """The surface resistance at the nodes ``where`` (a mask) of a window: that of the last
    structure among those the eight points beside the node are in. ``metal`` is the resistance of
    every structure, with a 0 at the end."""
    out = np.zeros(where.shape)
    index = np.nonzero(where)
    last = np.full(index[0].size, -1)
    for signs in conformal.BESIDE:
        points = [w.at[d][index[d]] + signs[d] * w.margins[d] for d in range(3)]
        place = conformal._last_at(parts, *points)
        solid = np.array([*(p.kind == conformal.SOLID for p in parts), False])[place]
        last = np.maximum(last, np.where(solid, place, -1))
    out[index] = metal[last]
    return out


class _Cells:
    """The cells of a window that a wall passes through or that have an edge partly in a conductor,
    and those beyond a conducting edge of them, which the wall may touch: their corners and the
    outside parts of their edges as they are seen from within."""

    def __init__(self, w, parts: list):
        self.window = w
        corners = {}
        for of in np.ndindex(2, 2, 2):
            inward = conformal.BESIDE[tuple(1 - 2 * o for o in of)]
            corners[of] = (w.beside[tuple((conformal.LO, conformal.HI)[o] for o in of)] & inward) != 0
        held = sum(c.astype(np.int8) for c in corners.values())
        touched = (held > 0) & (held < 8)
        for a in range(3):
            partly = (w.part[a] > 0.0) & (w.part[a] < 1.0)
            b, c = (a + 1) % 3, (a + 2) % 3
            for at_b in (conformal.LO, conformal.HI):
                for at_c in (conformal.LO, conformal.HI):
                    touched |= conformal._take(partly, {b: at_b, c: at_c})
        beyond = np.zeros_like(touched)
        for a in range(3):
            b, c = (a + 1) % 3, (a + 2) % 3
            around = [{b: at_b, c: at_c} for at_b in (conformal.LO, conformal.HI)
                      for at_c in (conformal.LO, conformal.HI)]
            edges = np.zeros(w.part[a].shape, dtype=bool)
            for at in around:
                conformal._take(edges, at)[...] |= touched
            edges &= w.part[a] == 0.0
            for at in around:
                beyond |= conformal._take(edges, at)
        self.index = np.nonzero(touched | (beyond & (held < 8)))
        self.corners = {of: c[self.index] for of, c in corners.items()}
        self.part = {(a, *of): self._seen(parts, a, of)
                     for a in range(3) for of in np.ndindex(2, 2, 2) if of[a] == 0}

    def node(self, of: tuple) -> tuple:
        """The nodes of the window at the corner ``of`` of every cell."""
        return tuple(i + o for i, o in zip(self.index, of))

    def _seen(self, parts: list, a: int, of: tuple) -> np.ndarray:
        """The outside part, seen from within, of the edge along ``a`` that starts at ``of``."""
        w = self.window
        to = tuple(1 if d == a else o for d, o in enumerate(of))
        low, high = self.corners[of], self.corners[to]
        node = self.node(of)
        part = np.where(low & high, 0.0, 1.0)
        cut = low != high
        usual = cut & (w.solid[node] == low) & (w.solid[self.node(to)] == high)
        part[usual] = w.part[a][node][usual]
        rest = cut & ~usual
        if rest.any():
            aside = [0.0 if d == a else (1 - 2 * of[d]) * w.margins[d] for d in range(3)]
            part[rest] = w.outside(parts, a, tuple(n[rest] for n in node), low[rest], aside, HALVINGS)
        return part


def faces(cut: conformal.Cut, grid, pec: dict, rs: dict, metal: list) -> list[Faces]:
    """The loss of the H components beside walls that cut the cells, per axis.

    Args:
        cut: what the surfaces of the conductors cut, once the staircase is settled.
        grid: the :class:`openem.grid.Grid` of the scene (lengths in metres).
        pec: per component of E the flat indices of the conducting cells, in rising order.
        rs: per component the surface resistance of each of those cells in ohm per square.
        metal: the surface resistance of each of ``cut.parts``, 0 for what has none.
    """
    shape = grid.shape
    size = [np.asarray(axis.dl, dtype=np.float64) for axis in grid.axes]
    metal = np.array([*metal, 0.0])
    found: list = [[] for _ in range(3)]
    for w in cut.windows:
        cells = _Cells(w, cut.parts)
        if not cells.index[0].size:
            continue
        needed = np.zeros(w.solid.shape, dtype=bool)
        for of in cells.corners:
            needed[cells.node(of)] = True
        at_node = _resistance_at_nodes(w, cut.parts, metal, needed & w.solid)
        on_edge = [_resistance_of_edges(w, a, shape, pec[key], rs[key]) for a, key in enumerate(E_KEYS)]
        place = [i + lo for i, (lo, _) in zip(cells.index, w.box)]
        d = [size[a][place[a]] for a in range(3)]

        def edge(a: int, of: tuple) -> tuple:
            """The part outside of an edge seen from within the cell, and the resistance times the
            length of what of it is a wall: the part that is in a conductor nevertheless."""
            node = cells.node(of)
            seen, kept = cells.part[(a, *of)], w.part[a][node]
            ends = [at_node[cells.node(tuple(e if i == a else o for i, o in enumerate(of)))]
                    for e in (0, 1)]
            r = np.where(kept > 0.0, np.maximum(*ends), on_edge[a][node])
            return seen, r * np.maximum(seen - kept, 0.0) * d[a], kept

        def corner(c: int, side: int, i: int, j: int) -> tuple:
            """The corner (i, j) of the face across ``c`` on the ``side`` of the cell."""
            return tuple(side if x == c else i if x == (c + 1) % 3 else j for x in range(3))

        # how much of every edge is in a conductor that cannot be seen from within the cell
        hidden = {(a, *of): part - w.part[a][cells.node(of)] for (a, *of), part in cells.part.items()}

        def on_line(c: int, side: int, b: int, at_b: int) -> np.ndarray:
            """Whether the wall at the edge of that face on the side ``at_b`` along ``b`` lies on that
            side of the cell: then it goes on along ``c`` from there. Otherwise it only touches the edge."""
            a = 3 - b - c
            ends = [tuple(e if x == a else at_b if x == b else 0 for x in range(3)) for e in (0, 1)]
            return np.maximum(*(hidden[(c, *of)] for of in ends)) > 2.0 * conformal.SNAP

        sides = {}
        for c in range(3):
            a, b = (c + 1) % 3, (c + 2) % 3
            for side in (0, 1):
                around = [edge(a, corner(c, side, 0, 0)), edge(a, corner(c, side, 0, 1)),
                          edge(b, corner(c, side, 0, 0)), edge(b, corner(c, side, 1, 0))]
                la0, la1, lb0, lb1 = (e[0] for e in around)
                at = [corner(c, side, *ij) for ij in ((0, 0), (1, 0), (1, 1), (0, 1))]
                held = [cells.corners[of] for of in at]
                count = sum(h.astype(np.int8) for h in held)
                r = sum(h * at_node[cells.node(of)] for h, of in zip(held, at)) / np.maximum(count, 1)
                line = np.hypot((lb1 - lb0) * d[b], (la1 - la0) * d[a])
                wall = w.wall[c][cells.node(corner(c, side, 0, 0))]
                sides[c, side] = (conformal._open_area(held, la0, la1, lb0, lb1, wall), r * line,
                                  [e[1] for e in around], sum(e[2] for e in around) > 0.0)
        # the area of the wall in every cell, as a vector
        wall = [(sides[a, 1][0] - sides[a, 0][0]) * d[(a + 1) % 3] * d[(a + 2) % 3] for a in range(3)]
        for (c, side), (_, line, foot, live) in sides.items():
            a, b = (c + 1) % 3, (c + 2) % 3
            flat = np.zeros(line.size)
            for lost, at in zip(foot, ((b, 0), (b, 1), (a, 0), (a, 1))):
                lies = on_line(c, side, *at)
                flat += np.where(lies, lost, 0.0)
                line = line + np.where(lies, 0.0, lost)
            n = shape[c]
            at = place[c] + side
            wraps = cut.wrap[c] or n == 1
            there = wraps | (at < n)
            before, after = size[c][(at - 1) % n], size[c][at % n]
            share = np.where(wraps | (at > 0), (after if side == 0 else before) / (before + after), 1.0)
            node = [p if x != c else at % n for x, p in enumerate(place)]
            cell = (node[0] * shape[1] + node[1]) * shape[2] + node[2]
            area = size[(c + 1) % 3][place[(c + 1) % 3]] * size[(c + 2) % 3][place[(c + 2) % 3]]
            found[c].append(np.stack([cell, share, share * line / area, share * flat / area, *wall,
                                      live])[:, there])

    out = []
    for c, blocks in enumerate(found):
        table = np.concatenate(blocks, axis=1) if blocks else np.zeros((8, 0))
        cell, which = np.unique(table[0].astype(np.int64), return_inverse=True)
        share, line, flat, *wall, live = (np.bincount(which, row, cell.size) for row in table[1:])
        wall = _normal_sum(cell, np.stack(wall), c, shape, cut.wrap)
        along = np.hypot(wall[(c + 1) % 3], wall[(c + 2) % 3])
        steep = np.hypot(along, wall[c]) / np.where(along > 0.0, along, np.inf)
        sigma = line * np.clip(steep, 1.0, STEEP) + flat
        live = live > 0.0
        out.append(Faces(cell[live], sigma[live], np.minimum(share[live], 1.0)))
    return out


def _normal_sum(cell: np.ndarray, wall: np.ndarray, c: int, shape: tuple, wrap: list) -> np.ndarray:
    """The area ``(3, n)`` of the wall around every face across ``c``, as a vector along its normal.
    ``wall`` is that in the two cells beside the face. Where the wall leaves them it goes on in the
    cells next to them in the plane of the face, and those count as well, so that what is seen of the
    wall reaches equally far to either side; another wall there, which faces elsewhere by more than
    :data:`SAME`, does not. Where the two cells have none the wall is that of the cells next to them."""
    place = np.stack(np.unravel_index(cell, shape))
    beside = []
    for step in np.ndindex(3, 3):
        other, here = place.copy(), np.ones(cell.size, dtype=bool)
        for axis, by in (((c + 1) % 3, step[0] - 1), ((c + 2) % 3, step[1] - 1)):
            other[axis] += by
            if wrap[axis]:
                other[axis] %= shape[axis]
            here &= (other[axis] >= 0) & (other[axis] < shape[axis])
            if shape[axis] == 1 and by:                     # the same cells once more
                here[:] = False
        if step == (1, 1) or not cell.size:
            continue
        flat = np.ravel_multi_index(tuple(other), shape, mode="clip")
        at = np.minimum(np.searchsorted(cell, flat), cell.size - 1)
        beside.append(np.where(here & (cell[at] == flat), wall[:, at], 0.0))
    facing = np.where(np.any(wall != 0.0, axis=0), wall, sum(beside))
    size = np.sqrt((facing ** 2).sum(axis=0))
    out = wall.copy()
    for other in beside:
        extent = np.sqrt((other ** 2).sum(axis=0))
        out += np.where((facing * other).sum(axis=0) > SAME * size * extent, other, 0.0)
    return out
