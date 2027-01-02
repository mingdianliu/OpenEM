# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Ohmic loss on the faces of conductors with a finite conductivity.

At microwave frequencies the current of a good conductor flows within a skin depth of its
surface (0.9 um in copper at 5 GHz), far below the size of a cell. Such a conductor
(``LossyMetalMedium``) therefore stays a perfect conductor on the grid, in the same cells as a
``PECMedium``, and its loss is described by the surface resistance of the Leontovich condition
``E_t = Rs n x H``::

    Rs = sqrt(pi f mu0 / sigma)        ohm per square

taken at one frequency, the middle of the frequency range the medium is given for. A simulation
that asks for losses over a band (``sim.attrs["openem"]["loss_band"]``, see
:mod:`openem.scene.wideband`) gets the whole surface impedance instead,

    Zs = sqrt(j w mu0 / sigma) = Rs (1 + j)

over that band: a resistance that grows as the square root of the frequency with a reactance of
the same size, which is the inductance of the field inside the metal. Everything below is the
same for the two, a factor per H component or per edge that multiplies ``Rs`` or ``Zs``; the
table then carries the relaxation terms that make ``(j w)^(1/2)`` out of a resistance at the
middle of the band (:class:`openem.model.SurfaceLoss`, :func:`openem.wideband.inverse_root`).

On the grid the tangential E of a conductor is zero on the cell edges that lie in it, and each
H component is driven by the four E edges around it (Faraday's law on its cell face). With
``E_t = Rs n x H`` in place of the zero on an edge of a lossy conductor, where H is the component
that is being updated, half a cell from that edge, the update gains a magnetic conductivity::

    mu0 dH/dt = -curl E - (Rs / d) H

where ``d`` is the size of the cell of that H across the edge. Every H component takes this term
once for each lossy edge around it, so the two sides of a sheet lose according to the current
each of them carries, and nothing has to be said about which side that is. An H component whose
four edges all conduct lies inside a conductor or on a face of it; it stays zero and takes none.
A conducting wall of the domain counts as a conductor in this, one without loss, and so does
the outer side of an absorber. A sheet that is to lose power in place of a wall lies on the low
wall of its axis, or at least a cell inside the domain.

With the conformal treatment (:mod:`openem.scene.conformal`) a round or slanted wall cuts the cells, and
the H of a face that is cut takes the loss of the wall within it (:mod:`openem.scene.cut_loss`) in place
of what the steps would give. Such a simulation has the reactance of the surface at one frequency too:
the inductance ``Rs / w0`` of the field inside the metal, for which the part of every face beside a
lossy wall is larger by ``(Rs / d) / (w0 mu0)``, half a skin depth.

Two things keep this right on a wall that does not follow the grid and is drawn in steps (every E
component is sampled at its own place):

- The four edges around an H component are two pairs, the edges of a pair a cell apart. A pair
  whose two edges both conduct is the two walls of a gap one cell wide, and counts twice, only
  while the other pair is free. With a conducting edge in the other pair the place of H itself
  lies in the conductor, whose surface passes between it and the one free edge: the pair is
  then the inside of the conductor and counts for nothing. Such H components are found beside
  the steps of a wall, and their pairs would otherwise add up to a second wall.
- The steps have more area than the wall they stand for and carry the same current. Along a
  wall whose normal has the components ``n1`` and ``n2`` across the axis it is parallel to,
  an H that runs along that axis is the same on every step and sees ``|n1| + |n2|`` times
  the area. An H that runs around the axis is shared out over the steps unevenly, and the
  steps lose less than the wall: between ``1 / sqrt(2)`` of it at 45 degrees and all of it
  along the grid (:func:`steps_loss`). The walls of cylinders along a grid axis are known
  (:func:`round_walls`), and the terms of the H components beside them are divided by these
  factors.

The current of a sheet crowds at its rim on a scale below the cell, and the loss of a sheet
without thickness grows with the logarithm of the cell size there. What ends that growth in a
foil is its thickness: a lossy metal that carries one (``LossyMetalMedium.thickness``) takes the
loss of the rim of such a foil as well, on the H beyond the rim and on the edge on the rim
itself (:mod:`openem.scene.rim`). Without a thickness a sheet has the loss of its faces alone,
and a strip loses too little.

What this leaves out: without a band, the change of ``Rs`` with the frequency and, unless a lossy wall
cuts the cells, the inductive half of the surface impedance; with one, whatever keeps the surface
impedance of a conductor from going as the square root of the frequency (a foil that is not several skin
depths thick at the low end of the band, a rough surface). In both: conductors that are not
several skin depths thick, the current that crowds at the outer edges of a body, unless the simulation
asks for it (:mod:`openem.scene.corners`), the steps of walls other than those cylinders (a sphere, the
slanted side of a polygon), and the two side walls of a gap one cell wide in the one cell where a wall
closes the gap, whose H component has the same three conducting edges around it as that of a
step.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

from openem import wideband
from openem.grid import ABSORBING, unravel_cells
from openem.model import SurfaceLoss
from openem.scene import cut_loss, media, rim
from openem.scene import wideband as scene_wideband
from openem.scene._util import E_KEYS
from openem.scene.kinds import is_a, name_of
from openem.units import UM

if TYPE_CHECKING:
    import tidy3d as td

__all__ = ["build", "edge_resistance", "edge_thickness", "foil_thickness",
           "magnetic_conductivity", "per_ohm", "round_walls", "steps_loss", "surface_resistance"]

MU_0 = 4e-7 * math.pi                    # H/m
#: Cells kept around the lossy conductors when the table is worked out. One is enough: an H
#: component next to a lossy edge has the index of that edge or the one before it, and the other
#: edges around it lie at most one further.
MARGIN = 1
#: :func:`steps_loss` is worked out for the slopes ``b / a`` with ``a`` up to this, and read off
#: straight lines between them: those are within 0.15 % of it at every slope.
STEP_SLOPES = 8


def surface_resistance(medium, freq: float | None = None) -> float:
    """Surface resistance of a lossy metal in ohm per square at ``freq`` in Hz, which is the
    middle of its frequency range when none is given: the one the solver takes.

    Tidy3D's own formula is used where the medium has it: it also knows the roughness and the
    thickness the medium may carry.
    """
    f0 = float(np.mean(medium.frequency_range)) if freq is None else float(freq)
    own = getattr(medium, "surface_impedance", None)
    if own is not None:
        return float(np.real(np.asarray(own(np.array([f0])))).ravel()[0])
    return math.sqrt(math.pi * f0 * MU_0 / (float(medium.conductivity) * 1e6))


def _middle(kinds: list) -> float:
    """The frequency in Hz at which the surface resistance of the metals ``kinds`` is taken."""
    middles = {float(np.mean(k.frequency_range)) for k in kinds}
    if max(middles) > (1.0 + 1e-9) * min(middles):
        raise NotImplementedError(
            "metals with a loss and a surface that cuts the cells take their surface impedance at one "
            "frequency, and these have frequency_range with different middles: give them the same")
    return middles.pop()


def foil_thickness(medium) -> float:
    """The thickness of the foil that a sheet of a lossy metal stands for, in metres; 0 when
    the medium gives none."""
    return float(getattr(medium, "thickness", None) or 0.0) * UM


def _owners(sim: td.Simulation, pec: dict | None, freq: float | None = None, near: list | None = None
            ) -> tuple[list, dict | None]:
    """The lossy metals of a simulation, and for every cell of the PEC masks ``pec`` which of
    them it belongs to (-1 for a perfect conductor), per component in the order of the mask.
    Where conductors meet, a component belongs to the one that is listed last
    (:func:`openem.scene.media.conductors_at`). Without a lossy metal the list is empty. ``freq`` is
    that at which the media are asked for, by default the one of the sources and monitors, and ``near``
    the cells in which the conductors are looked for, all by default."""
    kinds: list = []
    if pec is None:
        return kinds, None
    for st in sim.structures:
        if media.is_lossy_metal(st.medium) and not any(st.medium == k for k in kinds):
            kinds.append(st.medium)
    if not kinds:
        return kinds, None
    perfect = any(name_of(st.medium) == "PECMedium" for st in sim.structures)
    if len(kinds) == 1 and not perfect:
        return kinds, {key: np.zeros(pec[key].size, dtype=np.int64) for key in E_KEYS}
    # The metal of the structure at every place; the last entry, read by -1, is for none.
    metal = np.full(len(sim.structures) + 1, -1, dtype=np.int64)
    for place, st in enumerate(sim.structures):
        if media.is_lossy_metal(st.medium):
            metal[place] = next(i for i, kind in enumerate(kinds) if st.medium == kind)
    places = media.conductors_at(sim, pec, freq or media.reference_freq_pair(sim)[0], near)
    return kinds, {key: metal[places[key]] for key in E_KEYS}


def _per_edge(owner: dict, values: list) -> dict:
    """A value per conductor as a value per edge; 0 on the edges of a perfect conductor."""
    table = np.array([*values, 0.0], dtype=np.float64)       # the last is read by -1
    return {key: table[index] for key, index in owner.items()}


def edge_resistance(sim: td.Simulation, pec: dict | None) -> dict | None:
    """For every cell of the PEC masks ``pec``, the surface resistance (ohm per square) of the
    conductor it belongs to; 0 for a perfect conductor. Per component, in the order of the mask.
    None when the simulation has no lossy metal."""
    kinds, owner = _owners(sim, pec)
    return _per_edge(owner, [surface_resistance(k) for k in kinds]) if kinds else None


def edge_thickness(sim: td.Simulation, pec: dict | None) -> dict | None:
    """As :func:`edge_resistance`, the thickness in metres of the foil that the conductor of
    each cell stands for; 0 where it gives none."""
    kinds, owner = _owners(sim, pec)
    return _per_edge(owner, [foil_thickness(k) for k in kinds]) if kinds else None


def _next(a: np.ndarray, axis: int, wrap: bool, beyond=0) -> np.ndarray:
    """``a`` read one cell further along ``axis``. Past the end it wraps round, or reads as
    ``beyond``: what lies there is a wall of the domain or cells that are of no concern."""
    out = np.roll(a, -1, axis)
    if not wrap:
        last = [slice(None)] * a.ndim
        last[axis] = -1
        out[tuple(last)] = beyond
    return out


def _along(v: np.ndarray, axis: int) -> np.ndarray:
    shape = [1, 1, 1]
    shape[axis] = -1
    return np.asarray(v, dtype=np.float64).reshape(shape)


def round_walls(sim: td.Simulation) -> list[tuple]:
    """The cylinders of a simulation that lie along a grid axis, of whatever medium: the wall of
    a conductor is the side of a metal cylinder or of a hole in metal.

    Returns:
        Per cylinder ``(axis, centre, radius, low end, high end)`` in metres.
    """
    found: list[tuple] = []

    def add(geometry) -> None:
        if is_a(geometry, "GeometryGroup"):
            for member in geometry.geometries:
                add(member)
        elif is_a(geometry, "ClipOperation"):
            add(geometry.geometry_a)
            add(geometry.geometry_b)
        elif name_of(geometry) == "Cylinder" and not geometry.sidewall_angle:
            axis, centre = int(geometry.axis), np.asarray(geometry.center, dtype=np.float64) * UM
            half = 0.5 * float(geometry.length) * UM
            found.append((axis, centre, float(geometry.radius) * UM,
                          centre[axis] - half, centre[axis] + half))

    for st in sim.structures:
        add(st.geometry)
    return found


@functools.lru_cache(maxsize=None)
def steps_loss(a: int, b: int) -> float:
    """What the steps of a straight wall lose over what the wall itself loses, for the H across
    the steps. The normal of the wall lies along ``(a, b)``, whole numbers without a common
    factor, in the plane of the two axes it is not parallel to.

    In the static limit that H is the difference of a potential between neighbouring grid lines.
    The potential is zero behind the wall, the same at all the points of one level
    ``l = a i + b j`` in front of it, where it obeys

        4 f(l) = f(l + a) + f(l - a) + f(l + b) + f(l - b)

    and far away it rises evenly with the level. The steps are the links from the levels below
    ``a`` and below ``b`` to the points behind the wall, and their loss is the sum of the squares
    of f there. A wall along the grid gives 1, one at 45 degrees ``1 / sqrt(2)`` and one of slope
    1:2 ``4 / sqrt(5) - 1``.
    """
    a, b = max(abs(a), abs(b)), min(abs(a), abs(b))
    if b == 0:
        return 1.0
    depth = 20 * a + 60                 # the levels kept: f is even beyond them to 1e-12
    m, rhs = 4.0 * np.eye(depth), np.zeros(depth)
    for level in range(depth):
        for step in (a, -a, b, -b):
            if level + step >= depth:   # f there is f here plus the step
                m[level, level] -= 1.0
                rhs[level] += step
            elif level + step >= 0:
                m[level, level + step] -= 1.0
    f = np.linalg.solve(m, rhs)
    return float(((f[:a] ** 2).sum() + (f[:b] ** 2).sum()) / (a * a + b * b) ** 1.5)


@functools.lru_cache(maxsize=None)
def _steps_table() -> tuple[np.ndarray, np.ndarray]:
    """:func:`steps_loss` at the slopes of :data:`STEP_SLOPES`, by the angle of the normal from
    the nearer axis (0 to 45 degrees, in radians)."""
    slopes = sorted({Fraction(b, a) for a in range(1, STEP_SLOPES + 1) for b in range(a + 1)})
    return (np.array([math.atan2(v.numerator, v.denominator) for v in slopes]),
            np.array([steps_loss(v.denominator, v.numerator) for v in slopes]))


def _steps_across(n1: np.ndarray, n2: np.ndarray) -> np.ndarray:
    """:func:`steps_loss` of a wall whose normal has the sizes ``n1`` and ``n2`` along the two
    axes."""
    angle, loss = _steps_table()
    return np.interp(np.arctan2(np.minimum(n1, n2), np.maximum(n1, n2)), angle, loss)


def _step_weight(lines: list, c: int, cross: int, walls) -> np.ndarray | float:
    """For H_c in a box of cells, what the term of the wall crossed along ``cross`` is
    multiplied by: 1, or less the surplus of the steps where that wall is a round one.

    The wall is round where the side of one of the cylinders ``walls`` passes between the two
    edges of the pair, which lie on the grid lines along ``cross`` before and after H_c, or within
    half a cell of one of them: that far in front of the side an edge may conduct that closes the
    steps (:func:`openem.scene.media.conducting_edges`). Its normal is taken at the place of H_c.

    Args:
        lines: per axis the grid lines that bound the cells of the box.
        c: the component.
        cross: the axis along which the two edges of the pair lie a cell apart.
    """
    out = None
    centres = [0.5 * (v[1:] + v[:-1]) for v in lines]
    at = [lines[a][:-1] if a == c else centres[a] for a in range(3)]      # where H_c lies
    shape = tuple(v.size for v in at)
    for axis, centre, radius, low, high in walls:
        if cross == axis or radius <= 0:
            continue                              # an end of the cylinder: a flat wall
        s, t = (a for a in range(3) if a != axis)
        # the part of the box that the side of the cylinder can reach
        keep = []
        for a in range(3):
            size = np.diff(lines[a]).max()
            if a == axis:
                span = (low - 1e-6 * size, high + 1e-6 * size)
            else:
                span = (centre[a] - radius - size, centre[a] + radius + size)
            keep.append(slice(int(np.searchsorted(at[a], span[0], "left")),
                              int(np.searchsorted(at[a], span[1], "right"))))
        if any(k.start >= k.stop for k in keep):
            continue

        def offset(a, values):
            return _along(values[keep[a]] - centre[a], a)

        def squared(a_values):
            return offset(s, a_values[s]) ** 2 + offset(t, a_values[t]) ** 2

        # how far outside the two edges lie
        before = np.sqrt(squared([lines[a][:-1] if a == cross else at[a] for a in range(3)])) - radius
        after = np.sqrt(squared([lines[a][1:] if a == cross else at[a] for a in range(3)])) - radius
        half = 0.5 * np.maximum(*(_along(np.diff(lines[a])[keep[a]], a) for a in (s, t)))
        between = (before * after <= 0) | (np.minimum(np.abs(before), np.abs(after)) <= 1.000001 * half)
        r = np.sqrt(squared(at))
        n1 = np.abs(offset(s, at[s])) / np.maximum(r, 1e-300)
        n2 = np.abs(offset(t, at[t])) / np.maximum(r, 1e-300)
        surplus = n1 + n2 if c == axis else _steps_across(n1, n2)
        weight = np.where(between & (r > 0), 1.0 / np.maximum(surplus, 0.5), 1.0)
        weight = np.broadcast_to(weight, tuple(k.stop - k.start for k in keep))
        if out is None:
            out = np.ones(shape)
        block = out[tuple(keep)]
        out[tuple(keep)] = np.where(weight != 1.0, weight, block)
    return 1.0 if out is None else out


def magnetic_conductivity(grid, pec: dict, rs: dict, walls=(),
                          thickness: dict | None = None, cut=None, corners=None) -> SurfaceLoss | None:
    """The magnetic conductivity of the H components next to the edges of lossy conductors, and
    the resistance of the edges on the rims of sheets that have a thickness.

    Args:
        grid: the :class:`openem.grid.Grid` of the scene (lengths in metres).
        pec: per component (``"ex"``, ``"ey"``, ``"ez"``) the flat indices of the perfectly
            conducting cells.
        rs: per component the surface resistance of each of those cells, 0 for a perfect
            conductor (:func:`edge_resistance`).
        walls: the cylinders whose sides are round walls (:func:`round_walls`).
        thickness: per component the thickness in metres of the foil each of those cells stands
            for, 0 for none (:func:`edge_thickness`). Without it no sheet has one.
        cut: per component of H the faces beside a wall that cuts the cells, with their magnetic
            conductivity (:class:`openem.scene.cut_loss.Faces`), which takes the place of that of the
            staircase. None where every wall is one.
        corners: per component of H the faces beside the edge of a conductor whose field is known, with what
            the two walls that meet there give them
            (:meth:`openem.scene.conformal.Cut.walls_at_corners`). None for none.

    Returns:
        None when no edge is lossy.
    """
    shape = grid.shape
    where = [unravel_cells(np.asarray(pec[key])[np.asarray(rs[key]) > 0], shape)
             for key in E_KEYS]
    where += [unravel_cells(f.cell, shape) for f in cut or ()]
    if not any(w[0].size for w in where):
        return None
    wrap = [a.is_periodic for a in grid.axes]
    lo, hi = [], []
    for ax in range(3):
        at = np.concatenate([w[ax] for w in where])
        whole = wrap[ax]
        lo.append(0 if whole else max(int(at.min()) - MARGIN, 0))
        hi.append(shape[ax] if whole else min(int(at.max()) + MARGIN + 1, shape[ax]))
    box = tuple(h - low for low, h in zip(lo, hi))
    p, r, foil = [], [], []     # per component: conducting or not, surface resistance, thickness
    for key in E_KEYS:
        cell = unravel_cells(np.asarray(pec[key]), shape)
        keep = np.ones(cell[0].size, dtype=bool)
        for ax in range(3):
            keep &= (cell[ax] >= lo[ax]) & (cell[ax] < hi[ax])
        at = tuple(cell[ax][keep] - lo[ax] for ax in range(3))
        p.append(np.zeros(box, dtype=bool))
        r.append(np.zeros(box, dtype=np.float64))
        foil.append(np.zeros(box, dtype=np.float64))
        p[-1][at] = True
        r[-1][at] = np.asarray(rs[key], dtype=np.float64)[keep]
        if thickness is not None:
            foil[-1][at] = np.asarray(thickness[key], dtype=np.float64)[keep]
    d = [np.asarray(a.dl, dtype=np.float64)[low:h] for a, low, h in zip(grid.axes, lo, hi)]
    lines = [np.asarray(a.edges, dtype=np.float64)[low:h + 1]
             for a, low, h in zip(grid.axes, lo, hi)]
    # On a conducting wall of the domain, and on the outer side of an absorber, the tangential
    # E is held at zero as on a perfect conductor. The edges there conduct without loss: those
    # at the low end are the first of their axis, those at the high end lie past its last.
    held = ("PECBoundary", *ABSORBING)
    wall = [a.boundary_hi in held and h == n for a, h, n in zip(grid.axes, hi, shape)]
    for ax in range(3):
        if grid.axes[ax].boundary_lo in held and lo[ax] == 0:
            first = [slice(None)] * 3
            first[ax] = 0
            for c in range(3):
                if c != ax:
                    p[c][tuple(first)] = True

    # The edges around H_c, with u and v the other two axes: E_u here and one cell on along v,
    # which the cell of H_c separates by its size along v; E_v here and one cell on along u,
    # separated by its size along u.
    pairs = []
    for c in range(3):
        u, v = (c + 1) % 3, (c + 2) % 3
        pairs.append(((p[u], _next(p[u], v, wrap[v], wall[v])),         # the E_u edges
                      (p[v], _next(p[v], u, wrap[u], wall[u]))))        # the E_v edges
    more, edges = [0.0, 0.0, 0.0], (np.zeros(0, np.int32), np.zeros(0, np.int64), np.zeros(0))
    if any(f.any() for f in foil):
        around = [sum(e.astype(np.int8) for pair in both for e in pair) for both in pairs]
        more, *edges = rim.rims(grid, lo, wrap, p, r, foil, around)

    comp, cell, sigma = [], [], []
    for c in range(3):
        u, v = (c + 1) % 3, (c + 2) % 3
        pair_v, pair_u = pairs[c]
        across_v = (r[u] + _next(r[u], v, wrap[v])) / _along(d[v], v)
        across_u = (r[v] + _next(r[v], u, wrap[u])) / _along(d[u], u)
        # a pair of conducting edges beside a conducting edge of the other pair is the inside
        # of the conductor (all four: H_c stays zero)
        across_v[pair_v[0] & pair_v[1] & (pair_u[0] | pair_u[1])] = 0.0
        across_u[pair_u[0] & pair_u[1] & (pair_v[0] | pair_v[1])] = 0.0
        across_v = across_v * _step_weight(lines, c, v, walls)
        across_u = across_u * _step_weight(lines, c, u, walls)
        total = across_v + across_u
        if cut is not None:
            here = tuple(i - low for i, low in zip(unravel_cells(cut[c].cell, shape), lo))
            total[here] = cut[c].sigma + (1.0 - cut[c].share) * total[here]
        if corners is not None:
            at_corner, sigma_there, along = corners[c]
            here = tuple(i - low for i, low in zip(unravel_cells(at_corner, shape), lo))
            # the walls along the edge of the conductor are those of the E along it
            total[here] = sigma_there + np.where(along == u, across_u[here], across_v[here])
        total = total + more[c]
        at = np.nonzero(total)
        comp.append(np.full(at[0].size, c, dtype=np.int32))
        cell.append(((at[0] + lo[0]) * shape[1] + (at[1] + lo[1])) * shape[2] + at[2] + lo[2])
        sigma.append(total[at])
    out = SurfaceLoss(comp=np.concatenate(comp), cell=np.concatenate(cell).astype(np.int64),
                      sigma=np.concatenate(sigma), edge_comp=edges[0], edge_cell=edges[1],
                      edge_ohm=edges[2])
    return out if out.n_entry else None


def _with_parts(loss: SurfaceLoss, conf, omega: float | None) -> SurfaceLoss:
    """``loss`` with the part of every face that lies outside the conductors, by the table ``conf`` of
    the faces that are cut: what the magnetic conductivity over the whole face is divided by. With the
    angular frequency ``omega`` the walls have the reactance of the surface impedance ``Rs (1 + j)``
    as well. It is the inductance ``Rs / omega``, which adds to the permeability as the loss adds to
    the magnetic conductivity: the field reaches half a skin depth into the metal, and the part of the
    face is larger by that."""
    size = 1 + int(max(loss.cell.max(), conf.face_cell.max(initial=0)))
    cut, order = conf.face_comp.astype(np.int64) * size + conf.face_cell, np.argsort(
        conf.face_comp.astype(np.int64) * size + conf.face_cell)
    mine = loss.comp.astype(np.int64) * size + loss.cell
    place = np.minimum(np.searchsorted(cut[order], mine), max(cut.size - 1, 0))
    part = np.ones(mine.size)
    if cut.size:
        part = np.where(cut[order][place] == mine, conf.face_part[order][place], 1.0)
    if omega is not None:
        part = part + loss.sigma / (omega * MU_0)
    return dataclasses.replace(loss, sigma=loss.sigma / part, part=part)


def per_ohm(sim: td.Simulation, grid, pec: dict, freq: float, cut=None) -> list[tuple]:
    """``[(metal, table)]``: for every lossy metal of a simulation the :class:`openem.model.SurfaceLoss`
    that its walls would have with a surface resistance of 1 ohm per square, and the others none. The
    loss is a sum of these, each times the resistance of its metal, so that it is known at every
    frequency from one table each. ``pec`` may be a part of the masks of the scene, cells that are next
    to each other; ``freq`` is one at which the media are known; ``cut`` as for :func:`build`, and
    ``sigma`` is then over whole faces."""
    near = []
    for axis, n in enumerate(grid.shape):
        at = np.concatenate([unravel_cells(pec[key], grid.shape)[axis] for key in E_KEYS])
        if not at.size:
            return []
        near.append((max(int(at.min()) - 2, 0), min(int(at.max()) + 3, n)))
    kinds, owner = _owners(sim, pec, freq, near)
    if not kinds:
        return []
    each = [_per_edge(owner, [float(k == i) for k in range(len(kinds))]) for i in range(len(kinds))]
    faces = at_corners = [None] * len(kinds)
    if cut is not None:
        ohms = [[float(media.is_lossy_metal(p.medium) and p.medium == metal) for p in cut.parts]
                for metal in kinds]
        faces = [cut_loss.faces(cut, grid, pec, rs, of) for of, rs in zip(ohms, each)]
        at_corners = [cut.walls_at_corners(of) for of in ohms]
        if not any(np.any(f.sigma) for of in faces for f in of):
            faces = [None] * len(kinds)
    foil = _per_edge(owner, [foil_thickness(k) for k in kinds])
    steps = round_walls(sim) if faces[0] is None else ()
    tables = [magnetic_conductivity(grid, pec, rs, steps, foil, of, at)
              for rs, of, at in zip(each, faces, at_corners)]
    return [(metal, table) for metal, table in zip(kinds, tables) if table is not None]


def build(sim: td.Simulation, grid, pec: dict | None, cut=None, conf=None) -> SurfaceLoss | None:
    """The surface loss of a simulation, or None when all its conductors are perfect. ``cut`` and
    ``conf`` are what the surfaces of its conductors cut and the table of it
    (:mod:`openem.scene.conformal`), where they have the conformal treatment.

    Without a band it is that of the surface resistance of every metal at the middle of its own
    frequency range. With one (:func:`openem.scene.wideband.band`) it is that of the surface
    impedance over the band: the table holds the resistances at the middle of the band and the
    relaxation terms that take them over the band."""
    kinds, owner = _owners(sim, pec)
    if not kinds:
        return None
    limits = scene_wideband.band(sim)
    f0 = None if limits is None else 0.5 * (limits[0] + limits[1])
    rs = _per_edge(owner, [surface_resistance(k, f0) for k in kinds])
    foil = _per_edge(owner, [foil_thickness(k) for k in kinds])
    faces = at_corners = omega = None
    if cut is not None:
        metal = [surface_resistance(p.medium, f0) if media.is_lossy_metal(p.medium) else 0.0
                 for p in cut.parts]
        faces = cut_loss.faces(cut, grid, pec, rs, metal)
        if not any(np.any(f.sigma) for f in faces):
            faces = None                     # the surfaces that are cut are those of perfect conductors
        at_corners = cut.walls_at_corners(metal)
    # the walls that are cut have no steps to weigh
    loss = magnetic_conductivity(grid, pec, rs, round_walls(sim) if faces is None else (), foil, faces,
                                 at_corners)
    if loss is not None and (faces is not None or at_corners is not None):
        if limits is None:
            omega = 2.0 * math.pi * _middle(kinds)
        loss = _with_parts(loss, conf, omega)
    if loss is None or limits is None:
        return loss
    terms = wideband.inverse_root(*limits, tolerance=wideband.SURFACE_TOLERANCE)
    return dataclasses.replace(loss, rates=terms.rates, weights=terms.weights,
                               omega=2.0 * math.pi * f0)
