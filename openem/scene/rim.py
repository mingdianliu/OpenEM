# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The loss at the rim of a conducting sheet that stands for a foil of a given thickness.

The surface current of a sheet without thickness grows towards its rim as one over the square
root of the distance. With the current ``A / (2 sqrt(rho))`` on each face at the distance
``rho`` from the rim, the two faces lose ``Rs A^2 / (2 rho)`` per unit area, and the integral of
that up to the rim has no bound: it grows with the logarithm of the distance at which something
ends the growth.

On the grid the cell ends it. The loss that :mod:`openem.scene.surface` puts on the faces adds
up to the integral cut off at a distance ``stop`` from the rim, 0.074 of a cell on a square
lattice. In a foil the thickness ends it: a foil of the thickness ``t`` with a square end, many
skin depths thick and thin against the width of the sheet, loses what the integral gives when
it is cut off at

    t / (4 pi e^pi) = t / 290.8

(L. Lewin, IEEE Trans. Microwave Theory Tech. 32, 717, 1984; C. L. Holloway and E. F. Kuester,
IEEE Trans. Microwave Theory Tech. 43, 2695, 1995). The grid is therefore short of the loss of
the foil by

    Rs (A^2 / 2) ln(290.8 stop / t)

per length of rim. For a foil of 35 um on cells of 0.2 mm the logarithm is 4.8, and the strip of
a 50 ohm microstrip line loses a third too little without it.

This module puts that loss at the rim. It needs the amplitude ``A``, and two quantities on the
grid measure it:

- the H beyond the rim, in the plane of the sheet and normal to it, half a cell outside the last
  conducting edge (it has that one conducting edge around it and already takes the term of the
  faces once);
- the current of the edge on the rim, the circulation of H around that last conducting edge.

Next to the rim the field is ``A`` times the field of the edge of a half plane, plus ``B`` times
the next field that vanishes on the sheet (it grows as the distance to the power 3/2), plus a
field that is even along the sheet. The even field enters neither quantity. The second field
enters both, the H beyond the rim with the sign of the first and the current of the edge with
the opposite sign. The missing loss is therefore shared between the two,

    more * Rs / d             more magnetic conductivity on the H beyond the rim
    edge * Rs / d             a resistance per length of the edge on the rim

(``d`` is the cell beyond the rim), with the two weights such that the terms in ``A^2`` and in
``A B`` both come out as those of the foil. The H beyond the rim alone would give 9 % too little
on a strip six cells wide, the edge alone 7 % too much, and the two together are within 1 %.

The numbers that this takes (``stop``, what the two quantities are per unit ``A`` and ``B``, and
what the faces lose too little in ``A B``) depend on the cells around the rim. They come from
the same problem on those cells in the static limit, which is what the grid makes of the field
that close to the rim: the edge of a half plane on the cells of the scene next to the rim,
continued by equal cells and then by growing ones, with the field of the continuum far away
(:func:`rim_field`). The potential of that problem is the E along the rim, and the differences
of the potential are the H across it.

What this leaves out: a foil that is not thin against the sheet carries its current over more
surface and loses less: in a microstrip line by 1.5 to 2 times the thickness over the width of
the strip (2.7 % for 35 um on a strip of 2.4 mm), and in a stripline, whose strip has the same
field on its two faces, by 2 to 2.4 times the thickness over the width (5.5 % for 35 um on a
strip of 1.3 mm; ``validation/README.md``, "A stripline of foil"). And a foil that is not
several skin depths thick. A rim that crosses the grid in steps and the two rims of a gap one
cell wide keep the loss of the faces alone: two coupled lines with such a gap lose 40 % too
little in their odd mode. A sheet a few cells wide, or one with another conductor a few cells
from its rim, is taken as the edge of a half plane all the same: a strip six cells wide, three
cells above its ground plane, is within 1 % of the foil, and the strips of two coupled lines
whose rims face each other across two to seven cells are within 3.3 % of two strips of that foil
in their even mode and 2.6 % in their odd mode. That holds while the gap is many times the foil:
with a gap of less than six times the foil, whose walls then face each other, the strips lose
2.5 to 4.7 % too little in the odd mode (``validation/README.md``, "Two strips side by side").
In a coplanar line over a ground plane the same walls draw the return current from the ground
plane to the sheets beside the strip, and the sheets lose up to 11 % too little ("A coplanar
line of foil").
"""

from __future__ import annotations

import functools
import math
from typing import NamedTuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

__all__ = ["STOP", "RimField", "rim_field", "rim_on_grid", "rim_weights", "rims"]

#: A foil of the thickness ``t`` with a square end loses what a sheet without thickness loses
#: when the integral over its two faces is cut off at ``t / STOP`` from the rim.
STOP = 4.0 * math.pi * math.exp(math.pi)
#: The cells of the scene kept on each side of the rim, across the sheet and normal to it.
KEEP = 4
#: They are continued by this many equal cells, then by cells that grow by the ratio
#: :data:`GROW` out to the distance :data:`FAR`, in units of the cell beyond the rim.
EVEN = 30
GROW = 1.1
FAR = 3000.0
#: The lines beyond the rim on which the field is matched to that of the continuum, and the
#: lines of the sheet whose faces are summed over (both counted from the rim).
MATCH = (6, 26)
SUMMED = 22


class RimField(NamedTuple):
    """What the grid makes of the field at the rim of a sheet. Lengths are in units of the cell
    beyond the rim; ``A`` and ``B`` are the amplitudes of the field of the edge of a half plane,
    ``Re sqrt(x + i z)``, and of the next one, ``Re (x + i z)^(3/2)``.

    Attributes:
        reach: how far beyond its last line the sheet acts as if it reached.
        stop: the distance from there at which the loss on the faces cuts the integral off.
        short: what the faces lose too little in ``A B``, per ``Rs A B``.
        beyond: the loss ``Rs H^2`` times area of the H beyond the rim per ``Rs A^2``, and its
            cross term per ``Rs A B`` (half of what the loss has in ``A B``).
        current: the current of the edge on the rim per ``A`` and per ``B``.
    """

    reach: float
    stop: float
    short: float
    beyond: tuple[float, float]
    current: tuple[float, float]


def _lines(minus: tuple, plus: tuple) -> tuple[np.ndarray, int]:
    """Grid lines through 0 with the given cells on its two sides, continued as the constants
    of the module say; and the index of the line at 0."""
    def side(cells) -> np.ndarray:
        steps = [*cells, *([cells[-1]] * EVEN)]
        total = sum(steps)
        while total < FAR:
            steps.append(GROW * steps[-1])
            total += steps[-1]
        return np.cumsum(steps)

    low, high = side(minus), side(plus)
    return np.concatenate([-low[::-1], [0.0], high]), low.size


def _dual(d: np.ndarray) -> np.ndarray:
    """Per line, half of the two cells it separates (of the one cell at an end)."""
    out = np.zeros(d.size + 1)
    out[:-1] += 0.5 * d
    out[1:] += 0.5 * d
    return out


def _static(x: np.ndarray, z: np.ndarray, held: np.ndarray):
    """The static limit of the grid in a plane across the rim, on the nodes of the lines ``x``
    and ``z``: the E along the rim is a potential, the H across it are its differences between
    neighbours over the cell between them, and Ampere's law at a node without current says that
    they sum to zero around it, each over the size of its own cell.

    Returns:
        A function that takes the values on the nodes ``held`` (an array over all nodes, read
        only there) and returns the potential on all of them.
    """
    dx, dz = np.diff(x), np.diff(z)
    node = np.arange(x.size * z.size).reshape(x.size, z.size)
    one = np.concatenate([node[:-1].ravel(), node[:, :-1].ravel()])
    other = np.concatenate([node[1:].ravel(), node[:, 1:].ravel()])
    weight = np.concatenate([np.outer(1.0 / dx, _dual(dz)).ravel(),
                             np.outer(_dual(dx), 1.0 / dz).ravel()])
    matrix = sparse.coo_matrix(
        (np.concatenate([weight, weight, -weight, -weight]),
         (np.concatenate([one, other, one, other]), np.concatenate([one, other, other, one]))),
        shape=(node.size, node.size)).tocsr()
    free = ~held.ravel()
    inner = splu(matrix[free][:, free].tocsc())
    outer = matrix[free][:, ~free]

    def solve(values: np.ndarray) -> np.ndarray:
        out = np.array(values, dtype=np.float64).ravel()
        out[free] = inner.solve(-(outer @ out[~free]))
        return out.reshape(values.shape)

    return solve


@functools.lru_cache(maxsize=1024)
def rim_field(inward: tuple, outward: tuple, below: tuple, above: tuple) -> RimField:
    """The field at the rim of a sheet on given cells, in the static limit.

    Args:
        inward: the cells across the sheet from its last line inwards, in units of the first
            cell of ``outward``.
        outward: the cells from that line outwards, the first of them 1.
        below: the cells normal to the sheet from its plane to one side.
        above: and to the other side.
    """
    x, rim = _lines(inward, outward)
    z, plane = _lines(below, above)
    dx, dz = np.diff(x), np.diff(z)
    wide, high = _dual(dx), _dual(dz)
    held = np.zeros((x.size, z.size), dtype=bool)
    held[[0, -1], :] = held[:, [0, -1]] = True
    held[:rim + 1, plane] = True
    solve = _static(x, z, held)

    def field(power: float, edge: float) -> np.ndarray:
        value = (((x[:, None] - edge) + 1j * z[None, :]) ** power).real
        value[:rim + 1, plane] = 0.0
        return solve(value)

    # the first field, with A = 1: beyond the rim its square rises evenly with the distance
    # from the place where the sheet seems to end
    match = np.arange(rim + MATCH[0], rim + MATCH[1] + 1)
    first = field(0.5, 1.0 / 3.0)
    slope, cut = np.polyfit(x[match], first[match, plane] ** 2, 1)
    reach = float(-cut / slope)
    first /= math.sqrt(slope)
    # the next field, with B = 1 and nothing of the first in it
    second = field(1.5, reach)
    r = x[match] - reach
    b, a = np.linalg.lstsq(np.column_stack([r ** 1.5, r ** 0.5]), second[match, plane],
                           rcond=None)[0]
    second = (second - a * first) / b

    def parts(p: np.ndarray) -> tuple:
        """The H beyond the rim, and the H above and below each line of the sheet."""
        return (p[rim + 1, plane] / dx[rim], p[:rim + 1, plane + 1] / dz[plane],
                p[:rim + 1, plane - 1] / dz[plane - 1])

    (o1, u1, d1), (o2, u2, d2) = parts(first), parts(second)
    start = rim - SUMMED
    span = reach - (x[start] - 0.5 * dx[start - 1])       # of the faces that are summed over
    faces = wide[start:rim + 1]
    lost = float(((u1[start:] ** 2 + d1[start:] ** 2) * faces).sum() + o1 ** 2 * high[plane])
    cross = float(2 * ((u1[start:] * u2[start:] + d1[start:] * d2[start:]) * faces).sum()
                  + 2 * o1 * o2 * high[plane])
    # the continuum loses ln(span / stop) / 2 in A^2 and -3 span in A B over the same faces
    return RimField(
        reach=reach, stop=float(span * math.exp(-2.0 * lost)), short=float(-3.0 * span - cross),
        beyond=(float(o1 ** 2 * high[plane]), float(o1 * o2 * high[plane])),
        current=(float(wide[rim] * (u1[rim] + d1[rim]) + high[plane] * o1),
                 float(wide[rim] * (u2[rim] + d2[rim]) + high[plane] * o2)))


def rim_weights(field: RimField, thickness: float) -> tuple[float, float]:
    """How the loss that the faces are short of is put at the rim of a foil.

    Args:
        field: the field at the rim on the cells of the scene.
        thickness: of the foil, in units of the cell beyond the rim.

    Returns:
        ``(more, edge)``: the term of the H beyond the rim is raised by ``more`` times itself,
        and the edge on the rim takes the resistance ``edge * Rs`` per length, per cell beyond
        the rim. Both are zero for a foil so thick that the faces alone lose enough.
    """
    log = math.log(STOP * field.stop / thickness)
    if not log > 0:
        return 0.0, 0.0
    (beyond, beyond_next), (current, current_next) = field.beyond, field.current
    more, edge = np.linalg.solve([[beyond, current ** 2],
                                  [2 * beyond_next, 2 * current * current_next]],
                                 [0.5 * log, field.short])
    if not (more >= -1.0 and edge >= 0.0):      # no loss may turn into a gain: the first alone
        more, edge = 0.5 * log / beyond, 0.0
    return float(more), float(edge)


def _moved(a: np.ndarray, at: np.ndarray, axis: int, step: int, wrap: bool, beyond):
    """``a`` at the cells ``at`` (one row per axis) moved by ``step`` along ``axis``, and those
    cells. Past an end that does not wrap it reads as ``beyond``."""
    to = at.copy()
    to[axis] += step
    size = a.shape[axis]
    if wrap:
        to[axis] %= size
        return a[tuple(to)], to
    inside = (to[axis] >= 0) & (to[axis] < size)
    to[axis] = np.clip(to[axis], 0, size - 1)
    return np.where(inside, a[tuple(to)], beyond), to


def _cells(axis, start: np.ndarray, step: int) -> np.ndarray:
    """Per entry of ``start``, the sizes of :data:`KEEP` cells of an axis from that cell on in
    the direction ``step``. Past an end the axis wraps round or its last cell repeats."""
    index = start[:, None] + step * np.arange(KEEP)[None, :]
    index = index % axis.n if axis.is_periodic else np.clip(index, 0, axis.n - 1)
    return np.asarray(axis.dl, dtype=np.float64)[index]


def _key(cells: np.ndarray, unit: float) -> tuple:
    return tuple(float(v) for v in np.round(cells / unit, 6))


def rim_on_grid(across, normal, line: int, level: int, out: int, thickness: float) -> tuple:
    """:func:`rim_weights` for one rim on the cells of a grid, per length.

    Args:
        across: the :class:`openem.grid.Axis` across the rim, in the plane of the sheet.
        normal: the axis normal to the sheet.
        line: the line of ``across`` on which the sheet ends.
        level: the line of ``normal`` in which the sheet lies.
        out: +1 when the sheet ends towards higher ``across``, -1 towards lower.
        thickness: of the foil, in the unit of the lines.

    Returns:
        ``(more, edge)`` over the size of the cell beyond the rim [1 / the unit of the lines]:
        the H beyond the rim takes ``more * Rs`` more magnetic conductivity, and the edge on
        the rim the resistance ``edge * Rs`` per length.
    """
    i, k = np.array([line]), np.array([level])
    outward = _cells(across, i if out > 0 else i - 1, out)[0]
    inward = _cells(across, i - 1 if out > 0 else i, -out)[0]
    above, below = _cells(normal, k, 1)[0], _cells(normal, k - 1, -1)[0]
    d = float(outward[0])
    sides = sorted((_key(below, d), _key(above, d)))
    more, edge = rim_weights(rim_field(_key(inward, d), _key(outward, d), *sides), thickness / d)
    return more / d, edge / d


def rims(grid, low, wrap, conducts, resistance, thickness, around):
    """The rims of the lossy sheets of a scene that have a thickness, and their loss.

    An E edge is on the rim of a sheet when it conducts with a loss and a thickness, the edge
    beside it on one side in the plane of the sheet conducts too, and the three H components
    that it drives on the other sides (beyond the rim, above it and below it) have no other
    conducting edge around them. A wall of the domain and the outer side of an absorber count
    as conductors, so a sheet that runs into one has no rim there.

    Args:
        grid: the :class:`openem.grid.Grid` of the scene.
        low: per axis, the cell of the grid at which the box of the arrays below starts.
        wrap: per axis, whether it is periodic (the box then spans it).
        conducts: per E component, whether each edge of the box conducts.
        resistance: per E component, the surface resistance of each edge [ohm].
        thickness: per E component, the thickness of the foil each edge stands for [m]; 0 for
            none.
        around: per H component, how many of the four E edges around it conduct.

    Returns:
        ``(more, comp, cell, ohm)``: per H component the magnetic conductivity to add in the
        box [ohm/m]; and for the edges on the rims their component, flat cell in the grid and
        the ratio of their E to the curl of H there [ohm m].
    """
    shape = grid.shape
    more = [np.zeros(conducts[0].shape) for _ in range(3)]
    comps, cells, ohms = [], [], []
    for a in range(3):
        at = np.stack(np.nonzero((resistance[a] > 0) & (thickness[a] > 0)))
        if not at.shape[1]:
            continue
        up = around[(a + 1) % 3][tuple(at)], around[(a + 2) % 3][tuple(at)]
        for b, n, count_up in (((a + 1) % 3, (a + 2) % 3, up[0]),
                               ((a + 2) % 3, (a + 1) % 3, up[1])):
            # the sheet lies across b with its normal along n; H_b at the cell of the edge is
            # the one above it, H_b one cell back along n the one below
            count_down, _ = _moved(around[b], at, n, -1, wrap[n], 0)
            for out in (1, -1):
                inner, _ = _moved(conducts[a], at, b, -out, wrap[b], False)
                count_out, h_out = _moved(around[n], at, b, min(out, 0), wrap[b], 0)
                found = inner & (count_out == 1) & (count_up == 1) & (count_down == 1)
                if not found.any():
                    continue
                edge, h_out = at[:, found], h_out[:, found]
                rs, foil = resistance[a][tuple(edge)], thickness[a][tuple(edge)]
                line, level = edge[b] + low[b], edge[n] + low[n]
                rows, which = np.unique(np.stack([line, level, foil]), axis=1,
                                        return_inverse=True)
                which = np.asarray(which).ravel()
                weights = np.array([rim_on_grid(grid.axes[b], grid.axes[n], int(i), int(k), out,
                                                float(t)) for i, k, t in rows.T]).T
                more[n][tuple(h_out)] += weights[0][which] * rs
                area = (np.asarray(grid.axes[b].dl_dual)[line]
                        * np.asarray(grid.axes[n].dl_dual)[level])
                keep = weights[1][which] > 0
                grid_cell = [edge[ax] + low[ax] for ax in range(3)]
                comps.append(np.full(int(keep.sum()), a, dtype=np.int32))
                cells.append(((grid_cell[0] * shape[1] + grid_cell[1]) * shape[2]
                              + grid_cell[2])[keep].astype(np.int64))
                ohms.append((weights[1][which] * rs * area)[keep])
    if not comps:
        return more, np.zeros(0, np.int32), np.zeros(0, np.int64), np.zeros(0)
    return more, np.concatenate(comps), np.concatenate(cells), np.concatenate(ohms)
