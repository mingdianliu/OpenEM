# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The field beside the edges of conductors with a volume, where two of their flat sides meet.

At such an edge the field is singular, and a grid takes it as uniform over a cell: a strip with a
thickness comes out wider than it is, and its impedance some per cent too low. Close to the edge the
field is known. With ``a`` the angle outside the conductor and ``t`` the angle from one of its sides, the
potential and its flux function in the plane across the edge are (J. Meixner, IEEE Transactions on
Antennas and Propagation 20, 442, 1972)

    phi = r^n sin(n t),      psi = -r^n cos(n t),      n = pi / a

and the magnetic field that goes with a current along the edge has the same form. So for an edge of the
grid in that plane the voltage along it is a difference of ``phi`` and the flux through the face of the
dual grid that it crosses a difference of ``psi``. The ratio

    q = (flux / size of the dual face) / (voltage / length of the edge)

is 1 in a uniform field. The permittivity of the edge is multiplied by ``q`` and the permeability of the
face of the grid beside it, which carries the flux of the magnetic field of the same form, divided by it:
in the table of the cut cells (:mod:`openem.scene.conformal`) both parts become ``1 / q``. A wave along the
edge keeps its speed, and only factors on the diagonal change, so that the time stepping stays stable under
the same bound as for cut cells, which holds for parts above 1 as well.

Within the conductor ``psi`` goes on over the nearer side. Beside one flat side (n = 1) that is the rule of
Dey and Mittra, which the cut cells follow: the two fit together. The edges of the grid within one cell of
the corner are corrected, those with an end in the conductor and free ones; farther off the field is close
to uniform over a cell. Where the voltage and the flux do not have the same sign an edge stays as it is.

**With a loss** the power that the two sides take near the edge is known as well: that of ``phi`` at the
wall is ``n r^(n-1)``, whose square has an integral up to the corner, and what there is of this field
follows from the H in the faces beside the corner that have a part of the wall. So the magnetic conductivity
of each of these faces is the surface resistance times the integral of the square of the field over their
parts of the wall, over that over their areas. One by one the faces would not do: where a side passes close
to the middle of an edge, H there is next to nothing and says little of that at the wall. This is for
bodies; the rim of a sheet with a thickness has a rule of its own (:mod:`openem.scene.rim`), and no edge has
both.

**How close it comes.** The capacitance of a bar whose sides lie on grid lines, 4 x 1 in a box of 12 x 5,
is 2.8, 1.1 and 0.44 % too large with 2, 4 and 8 cells across its thickness, and 0.1, 0.04 and 0.01 % with
the correction. Squares turned by 10 to 45 degrees, on the average over their places on the grid: 1.8 to
3.3, 1.1 to 1.9 and 0.5 to 1.0 % off with cut cells alone, 1.5 to 2.0, up to 0.34 and up to 0.28 % with the
correction. What is left on a graded grid is often the grading itself: cells that grow by 1.4 from one to the
next leave 0.35 % in the impedance of a strip, on fine grids as well.

The loss of strips 5 to 10 times as wide as thick is 16 % too low with 4 cells across the thickness and
within 0.7 % of Wheeler's rule with the correction; that of squares turned by 20 and 45 degrees 1 to 5 % too
low on the average, and 15 % at worst, where the tip of a square passes between two nodes. The cells beside
a strip are to be no wider than it is thick: with cells twice as wide the strip of a microstrip line loses
10 % too little, with cells six times as wide 20 to 26 %. Lines of copper with sloping sides, by the same rule
and on seven meshes, the finest with cells a third as large as the coarsest: two strips side by side between
two planes 0.7 to 2.6 % too little in both modes, a strip between two grounds over a plane 0.4 to 4.6 %.

**Which edges.** Those of boxes and of polygons drawn along an axis, where they run along an axis of the
grid, have an angle outside above 180 degrees and sides longer than a cell, and where nothing else touches
them. The ends of an edge, where three sides of a box meet, keep the cells as they are: the field there has
another form. A dielectric that ends at the conductor changes the exponent a little; the correction takes
none.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from openem.ports import ATTRS_KEY, CORNERS
from openem.scene.kinds import name_of

if TYPE_CHECKING:
    import tidy3d as td

#: An edge of the grid is corrected when its middle is within so many cells of the corner.
REACH = 1.0
#: Where around an edge its surroundings are looked at, in cells.
AROUND = 0.1


class Corner(NamedTuple):
    """An edge of a conductor along ``axis`` from ``low`` to ``high``, in um. ``at``: where it lies along
    the two other axes, in ascending order. Seen from there the space outside begins at the angle ``start``
    and is ``outside`` wide, in radians; ``sides`` are the lengths of the two sides, that at ``start``
    first."""

    axis: int
    at: tuple
    start: float
    outside: float
    sides: tuple
    low: float
    high: float

    def polar(self, u, v) -> tuple:
        """Distance and angle from the first side, 0 to 2 pi, of points along the two other axes."""
        x, y = np.asarray(u) - self.at[0], np.asarray(v) - self.at[1]
        return np.hypot(x, y), (np.arctan2(y, x) - self.start) % (2 * np.pi)

    def potential(self, u, v) -> np.ndarray:
        r, t = self.polar(u, v)
        n = np.pi / self.outside
        return np.where(t < self.outside, r ** n * np.sin(n * np.minimum(t, self.outside)), 0.0)

    def flux(self, u, v) -> np.ndarray:
        """The flux function, which goes on within the conductor over the nearer side."""
        r, t = self.polar(u, v)
        t = np.where(t > np.pi + 0.5 * self.outside, t - 2 * np.pi, t)
        n = np.pi / self.outside
        return -r ** n * np.cos(n * t)

    def holds(self, u, v) -> np.ndarray:
        """Whether points are in the conductor or on its sides."""
        r, t = self.polar(u, v)
        return (t > self.outside - 1e-9) | (t < 1e-9) | (t > 2 * np.pi - 1e-9) | (r == 0.0)

    def wall(self, along: int, low, high, before, after, dead, near) -> tuple:
        """The integral over the two sides of the square of the component of the magnetic field along one of
        the two axes (``along``, 0 or 1) where they are between ``low`` and ``high`` along this axis,
        ``(1, n)``, and in the cells from ``before`` to ``after`` along the other, ``(m, 1)``. ``dead``
        ``(m, n)``: where a cell has no such field, as it is in the conductor; its part of a side goes to
        the next one outside. With it ``near``, with the cells that take a part from one of these. A side on
        the line between two cells is in the one outside."""
        n = np.pi / self.outside
        total, near = np.zeros(dead.shape), near.copy()
        for angle, turn in ((self.start, 0.5 * np.pi), (self.start + self.outside, -0.5 * np.pi)):
            way = np.array([np.cos(angle), np.sin(angle)])
            out = np.array([np.cos(angle + turn), np.sin(angle + turn)])
            way[np.abs(way) < 1e-12] = 0.0
            begin, end = np.zeros(dead.shape), np.full(dead.shape, np.inf)
            for axis, lo, hi in ((along, low, high), (1 - along, before, after)):
                lo, hi = lo - self.at[axis], hi - self.at[axis]
                shift = 1e-6 * (hi - lo) * np.sign(out[axis])
                if way[axis] == 0.0:
                    begin = np.where((lo < shift) & (shift < hi), begin, np.inf)
                else:
                    ends = lo / way[axis], hi / way[axis]
                    begin, end = np.maximum(begin, np.minimum(*ends)), np.minimum(end, np.maximum(*ends))
            there = end > begin
            begin, end = np.where(there, begin, 0.0), np.where(there, end, 0.0)
            lost = way[along] ** 2 * n * n / (2 * n - 1) * (end ** (2 * n - 1) - begin ** (2 * n - 1))
            step = 1 if out[1 - along] > 0.0 else -1
            for i in range(lost.shape[0])[::step]:              # from within outwards
                if 0 <= i + step < lost.shape[0]:
                    lost[i + step] += np.where(dead[i], lost[i], 0.0)
                    near[i + step] |= near[i] & dead[i] & (lost[i] > 0.0)
                lost[i] = np.where(dead[i], 0.0, lost[i])
            total += lost
        return total, near & ~dead


def wanted(sim: td.Simulation) -> bool:
    """Whether ``sim`` asks for the correction (``attrs["openem"]["corners"]``)."""
    return bool(((sim.attrs or {}).get(ATTRS_KEY) or {}).get(CORNERS))


def _of_polygon(axis: int, points: np.ndarray, low: float, high: float) -> list:
    """The edges along ``axis`` of a polygon in the plane across it, where its corners point outwards."""
    points = points[np.any(points != np.roll(points, 1, axis=0), axis=1)]
    x, y = points.T
    if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0.0:
        points = points[::-1]                                       # counterclockwise
    out = []
    for before, at, after in zip(np.roll(points, 1, axis=0), points, np.roll(points, -1, axis=0)):
        back, on = before - at, after - at
        start = math.atan2(back[1], back[0])
        outside = (math.atan2(on[1], on[0]) - start) % (2 * math.pi)
        if outside > math.pi * (1.0 + 1e-6):
            out.append(Corner(axis, (float(at[0]), float(at[1])), start, outside,
                              (float(np.hypot(*back)), float(np.hypot(*on))), low, high))
    return out


def _of_box(low, high, axes=(0, 1, 2)) -> list:
    """The edges of a box along ``axes``; those at infinity are none."""
    out = []
    for axis in axes:
        u, v = (a for a in range(3) if a != axis)
        points = np.array([(low[u], low[v]), (high[u], low[v]), (high[u], high[v]), (low[u], high[v])])
        big = np.clip(points, -1e30, 1e30)
        out += [c for c in _of_polygon(axis, big, low[axis], high[axis]) if max(map(abs, c.at)) < 1e30]
    return out


def of(geometry) -> list[Corner]:
    """The edges of a geometry where the correction knows the field."""
    kind = name_of(geometry)
    if kind == "GeometryGroup":
        return [c for part in geometry.geometries for c in of(part)]
    if kind == "Box":
        low, high = geometry.bounds
        return _of_box(low, high) if all(h > l for l, h in zip(low, high)) else []
    if kind != "PolySlab" or geometry.sidewall_angle or geometry.dilation or any(
            getattr(geometry, "bulges", None) or ()):
        return []
    (low, high), w = geometry.slab_bounds, geometry.axis
    if not high > low:
        return []
    points = np.asarray(geometry.vertices, dtype=float)
    out = _of_polygon(w, points, low, high)
    # the rims at the two ends, along the sides that run along an axis of the grid
    across = [a for a in range(3) if a != w]
    x, y = points.T
    turn = np.sign(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        for along in (0, 1):
            if a[1 - along] != b[1 - along] or a[along] == b[along]:
                continue
            # the conductor lies to the left of a side that runs counterclockwise
            inward = turn * np.sign(b[along] - a[along]) * (1.0 if along == 0 else -1.0)
            box = [[0.0] * 3, [0.0] * 3]
            deep = float(np.ptp(points[:, 1 - along]))
            ends = sorted((float(a[1 - along]), float(a[1 - along] + inward * deep)))
            for side, values in enumerate(zip(sorted((float(a[along]), float(b[along]))), ends, (low, high))):
                for d, value in zip((across[along], across[1 - along], w), values):
                    box[side][d] = value
            edges = _of_box(*box, axes=(across[along],))
            place = sorted((across[1 - along], w)).index(across[1 - along])
            out += [c for c in edges if c.at[place] == float(a[1 - along])]
    return out


def _middles(lines: np.ndarray) -> np.ndarray:
    """The nodes of the dual grid, with the two ends of the axis."""
    return np.concatenate([lines[:1], 0.5 * (lines[1:] + lines[:-1]), lines[-1:]])


class Factors(NamedTuple):
    """What one corner does in the plane across it: for the edges of the grid along each of its two axes
    the index of the first cell and node, and ``part`` = 1 / q, NaN where an edge stays as it is, with the
    distance of their middles from the corner in cells. ``wall``: for the face beside each the integral of
    the square of its H over the wall in it, NaN where that is left to the rule for a wall alone, and that
    of the square of the H the grid has there over the face, 0 where it has no wall. Their sums over the
    faces beside a corner give the loss."""

    first: tuple
    part: tuple
    distance: tuple
    wall: tuple


def factors(corner: Corner, u: np.ndarray, v: np.ndarray) -> Factors | None:
    """The factors of the edges between the grid lines ``u`` and ``v`` that are near ``corner``; None where a
    side of it is shorter than the cells there, along it."""
    lines = u, v
    if any(x.size < 3 or not x[0] <= c <= x[-1] for x, c in zip(lines, corner.at)):
        return None
    place = [float(np.interp(c, x, np.arange(x.size))) for x, c in zip(lines, corner.at)]
    near = [min(int(p), x.size - 2) for x, p in zip(lines, place)]
    size = [x[i + 1] - x[i] for x, i in zip(lines, near)]
    for long, angle in zip(corner.sides, (corner.start, corner.start + corner.outside)):
        if math.hypot(long * math.cos(angle) / size[0], long * math.sin(angle) / size[1]) < 1.0 - 1e-6:
            return None
    more = math.ceil(REACH)
    first = tuple(max(int(math.floor(p)) - more, 0) for p in place)
    last = tuple(min(int(math.ceil(p)) + more, x.size - 1) for x, p in zip(lines, place))
    dual = [_middles(x) for x in lines]
    parts, distances, walls = [], [], []
    for along in (0, 1):
        other = 1 - along
        cells, nodes = np.arange(first[along], last[along]), np.arange(first[other], last[other] + 1)
        x, y = lines[along], lines[other]

        def at(where, a, b):
            return where(*((a, b) if along == 0 else (b, a)))

        voltage = (at(corner.potential, x[cells + 1][:, None], y[nodes][None])
                   - at(corner.potential, x[cells][:, None], y[nodes][None])) / np.diff(x)[cells][:, None]
        middle, side = 0.5 * (x[cells] + x[cells + 1])[:, None], dual[other]
        flux = (at(corner.flux, middle, side[nodes + 1][None])
                - at(corner.flux, middle, side[nodes][None])) / np.diff(side)[nodes][None]
        flux = flux if along == 0 else -flux
        low, high = side[nodes][None], side[nodes + 1][None]
        distance = np.maximum(np.abs(cells + 0.5 - place[along])[:, None], np.abs(nodes - place[other])[None])
        ends = [at(corner.holds, x[cells + k][:, None], y[nodes][None]) for k in (0, 1)]
        dead = ends[0] & ends[1]
        near = distance <= REACH + 1e-6
        lost, taken = corner.wall(other, low, high, x[cells][:, None], x[cells + 1][:, None], dead, near)
        with np.errstate(divide="ignore", invalid="ignore"):
            part = np.where(voltage * flux > 0.0, voltage / flux, np.nan)
        part[~near], lost[~taken] = np.nan, np.nan
        field = np.where(lost > 0.0, flux ** 2 * (high - low) * np.diff(x)[cells][:, None], 0.0)
        parts.append(part if along == 0 else part.T)
        distances.append(distance if along == 0 else distance.T)
        walls.append(np.stack([lost, field] if along == 0 else [lost.T, field.T]))
    return Factors(first, tuple(parts), tuple(distances), tuple(walls))


def alone(corner: Corner, kind_at, w: np.ndarray, size: float, solid: int) -> np.ndarray:
    """Whether at each place ``w`` along the corner its surroundings are what it says: the conductor within
    its sides and nothing that conducts outside. ``kind_at(x, y, z)`` names what a point is in, ``size`` is
    that of the smallest cell beside it, ``solid`` the kind of a conductor whose surface cuts the cells."""
    inside = 2 * np.pi - corner.outside
    angle = corner.start + np.concatenate([corner.outside * np.linspace(0.05, 0.95, 12),
                                           corner.outside + inside * np.linspace(0.15, 0.85, 4)])
    u = corner.at[0] + AROUND * size * np.cos(angle)
    v = corner.at[1] + AROUND * size * np.sin(angle)
    points = [None] * 3
    for d, x in zip((a for a in range(3) if a != corner.axis), (u, v)):
        points[d] = np.broadcast_to(x[:, None], (angle.size, w.size))
    points[corner.axis] = np.broadcast_to(w, (angle.size, w.size))
    found = kind_at(*points)
    return np.all(found[:12] == 0, axis=0) & np.all(found[12:] == solid, axis=0)
