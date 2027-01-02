# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Conductors whose surfaces do not follow the grid: the conformal treatment.

A staircase gives every E component either wholly to a conductor or wholly to the space around
it, so a round or slanted surface lies up to half a cell off, and the error falls only slowly as
the grid is refined. The conformal treatment of Dey and Mittra (IEEE Microwave and Guided Wave
Letters 7, 273, 1997) keeps the grid and puts the surface where it is: Faraday's law is taken
over the part of every cell face that lies outside the conductor,

    mu0 (part of the face outside) dH/dt = -(sum of E along the parts of its edges outside)

With the E of an edge stored as its average over the whole edge, zero on the part inside, that
sum is the curl the solver takes anyway. What changes is

- the E of an edge that is partly inside: the curl of H is multiplied by the part of the edge
  that is outside;
- the H of a face that is partly inside: what a time step adds to it is divided by the part of
  the face that is outside.

Both are tables of the cells at the surface (:class:`openem.model.Conformal`); the rest of the
grid, and a scene whose conductors all follow the grid, is untouched.

**Where the surface is.** A grid node is in a conductor when one of the eight points beside it is
(:data:`openem.scene.media.SURFACE_MARGIN`, as for the staircase: a surface on a grid line belongs to the
conductor whichever way the last bit falls; with a loss within :data:`SNAP` of a cell). An edge with one end
in a conductor with a volume and the other in no conductor is cut, and the place is found by halving. A face
takes its part from its four corners and the cuts of its edges, the surface being a straight line between
them, or the two walls along the grid that meet in the face at a right angle
(:meth:`_Window.inner_corners`). Every other edge is what the staircase makes of it, which also keeps
conductors thinner than a cell and sheets as they were: the treatment is for conductors with a volume. One
thing is set right: the corner of a hollow can poke through the middle of an edge whose two ends are in the
conductor, and a round hollow can touch an edge there where it is widest. The staircase takes such an edge
as open and with it a whole cell beyond the wall, so it is taken as conducting here (:meth:`_Window._tips`).
Square tubes turned by 45 degrees resonated up to 1.5 % low with 22 cells a side, and a round guide 15 cells
wide had its cut-off 1.8 % low.

**A thin wall.** A wall across the grid can pass through two opposite corners of a face and leave the two
others outside, one on either side of it. One value of H for what is outside on both sides would be a hole in
the wall: behind a wall of one cell at 45 degrees there was a field, and behind its staircase none. So the
smaller of the two parts is closed, with the two edges around it (:meth:`_Window._across_walls`), and a wall
is as tight as its staircase: from the largest of ``|nx|``, ``|ny|``, ``|nz|`` on, in cells across it, with
``n`` normal to it. Where not the conductor but the space between two conductors goes from corner to corner,
the face stays whole. And where the two parts meet around the conductor within the next cell, beside the
widest place of a round wire or at the rim of a plate, there is no wall: nothing is closed, and the face has
the area of both parts.

**Which conductors.** Perfect ones, and metals with a loss whose treatment gives up the time step this
takes (``SurfaceImpedance.timestep_reduction`` above 0; 0.3 is what it needs). Without it a metal with
a loss stays a staircase. The loss of the surface that is cut is in :mod:`openem.scene.cut_loss`.

**The time step.** A small face with long edges is stiff. With ``l`` the outside part of an
edge and ``A`` that of a face, the update is stable when, for every edge, the sum over its four
faces of

    Q = (c dt)^2 / A * sum over the edges of the face of l / (eps_r d d')

stays below 4 (``d``, ``d'``: the cell size across the face and the spacing of the dual grid
there; on a uniform grid ``Q = (c dt / d)^2 sum(l) / A``). This follows from the Cauchy-Schwarz
inequality on the curl of every face, and it holds for whole faces whenever the time step is
0.7 of the usual limit or less, which is what Tidy3D takes for its conformal treatment
(``PECConformal.timestep_reduction`` = 0.3). A face may take a quarter of the budget, and
what the other faces of an edge leave unused is divided among those that ask for more. What is done
with a face that asks for more than that depends on the conductors:

- **Perfect conductors: the part of the face is raised** until it fits. The count of these faces is in
  the table (``limited``).
- **With a loss: the edges along the wall are made slower.** Two cut faces that share an edge along the
  wall share the current there as one over their parts. Where one of them is raised, the field of that
  edge drives the H of the other up, and the loss comes out too high: by some 2 % on the average with
  24 cells across a tube and 1.4 % with 48. So the faces keep their parts. A long edge of a small face
  runs along the wall at a small distance from it, where E is next to nothing, and its permittivity is
  raised instead (:attr:`Cut.slower`), that of the edges with the largest share of Q first
  (:func:`_share`). Only where the edges are mostly in the conductor (:data:`ALONG`), as those of a
  small triangle at the corner of a cell, is the part raised: such edges run into the wall and have the
  full E there.

On perfect spheres neither rule is the better one throughout. With slower edges the four lowest modes
of a hollow sphere come closer at 12 to 48 cells across (rms 0.70 to 0.64 %, 0.079 to 0.064 %), and the
backscatter of two spheres is farther off at 20 and 40 cells per wavelength (mean 5.3 to 5.6 %, 1.8 to
1.9 %). So perfect conductors keep the simpler one.

A short time step raises hardly any face, and there the rounding needs a limit of its own. The H
update adds ``1 / A - 1`` times the change of H, which single precision knows to some 1e-7 of H:
with a face of a millionth of its cell every step added some per cent of H at random, and the
fields grew although the update is stable. No face is taken smaller than :data:`LEAST`.

The cells are cut inside the absorbing layers as well: a round line that went on into them as steps
sent back a part of what arrives, a coaxial line with 20 cells across -30 dB instead of -81 dB.
"""

from __future__ import annotations

import contextlib
import contextvars
import itertools
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from openem import knobs
from openem.model import Conformal
from openem.ports import ATTRS_KEY, CONFORMAL
from openem.scene import corners, media
from openem.scene import geometry as _geometry
from openem.scene._util import E_KEYS
from openem.scene.boundaries import PERIODIC, boundary_types
from openem.scene.kinds import is_a
from openem.scene.poles import is_pec_like
from openem.units import UM

if TYPE_CHECKING:
    import tidy3d as td

#: What a point is in: nothing that conducts, a conductor that stays a staircase, or a conductor
#: with a volume whose surface cuts the cells.
FREE, OTHER, SOLID = 0, 1, 2

#: An edge with less than this part outside is conducting, with less than this inside it is free.
SNAP = 1e-3

#: No cut face is taken smaller than this part of its cell: see "The time step" above.
LEAST = 1e-3

#: Parts of edges are multiples of this, so that the E update keeps its table of coefficients.
STEP = 1.0 / 4096

#: Whether the parts are left as they are found, see :func:`exact`.
_EXACT = contextvars.ContextVar("openem_conformal_exact", default=False)

#: With a loss, an edge is made slower only when at least this part of it is outside.
ALONG = 0.8

#: At so many places between two corners of a face a wall is looked for.
ACROSS = 15

#: How often the place of a cut is halved.
HALVINGS = 30

#: What the sum of Q over the faces of an edge may reach; 4 is the limit of the time stepping.
BUDGET = 3.9

#: How far from where two walls would meet it is looked whether they do, over what is open of a cell.
INNER = 0.05

C_0 = 299792458.0
LO, HI = slice(0, -1), slice(1, None)


@contextlib.contextmanager
def exact():
    """Within it the places of the cuts are not rounded to :data:`STEP`: for the derivative of the
    tables with respect to a shape that moves by a small part of a cell."""
    token = _EXACT.set(True)
    try:
        yield
    finally:
        _EXACT.reset(token)


def _treats_conductors(subpixel) -> bool:
    """Whether the averaging of a simulation (True, False or a ``SubpixelSpec``) covers perfect
    conductors; True stands for the default of a ``SubpixelSpec``, which does."""
    return type(subpixel.pec).__name__ == "PECConformal" if hasattr(subpixel, "pec") else bool(subpixel)


def wanted(sim: td.Simulation) -> bool:
    """Whether ``sim`` is to have the conformal treatment: its perfect conductors are set to
    ``PECConformal`` (also where all its conductors have a loss), and it asks for it
    (``attrs["openem"]["conformal"]``, as a description with ``mesh.conformal`` does).
    ``OPENEM_PEC=conformal`` gives it to every simulation set to ``PECConformal``, Tidy3D's
    default; ``OPENEM_PEC=staircase`` to none."""
    mode = knobs.env("PEC")
    if mode == "staircase" or not _treats_conductors(sim.subpixel):
        return False
    if mode == "conformal":
        return True
    return bool(((sim.attrs or {}).get(ATTRS_KEY) or {}).get(CONFORMAL))


def _take(arr: np.ndarray, cuts: dict) -> np.ndarray:
    """``arr`` with the slice ``cuts[axis]`` along every axis named: a view."""
    index = [slice(None)] * 3
    for axis, part in cuts.items():
        index[axis] = part
    return arr[tuple(index)]


def _along(values: np.ndarray, axis: int) -> np.ndarray:
    """A vector laid along ``axis`` of a three-dimensional array."""
    shape = [1, 1, 1]
    shape[axis] = -1
    return np.asarray(values).reshape(shape)


class Part(NamedTuple):
    """A structure as the cut cells see it: the test of a point, what it is (:data:`FREE`,
    :data:`OTHER`, :data:`SOLID`), its bounds, its medium and its shape."""

    inside: object
    kind: int
    low: np.ndarray
    high: np.ndarray
    medium: object
    shape: object


def _cuts(sim: td.Simulation, medium) -> bool:
    """Whether the surface of a conductor of ``medium`` cuts the cells: that of a perfect one, and
    that of a metal with a loss where its treatment gives up the time step that this takes."""
    return not media.is_lossy_metal(medium) or bool(
        getattr(getattr(sim.subpixel, "lossy_metal", None), "timestep_reduction", 0.0))


def _parts(sim: td.Simulation, margins, beside=None) -> list:
    """The structures of ``sim`` as :class:`Part`, the later one winning. The shapes are those the
    staircase asks (:func:`openem.scene.media.conducting`): sheets with a thickness, round shapes
    that are no conductors a little larger. ``beside``: how far beside the plane of a sheet it is asked for,
    if not by ``margins``."""
    out = []
    for st in sim.scene.sorted_structures:
        if is_a(st.medium, "Medium2D"):
            continue
        shape = media.with_thickness(st.geometry, beside or margins)
        sheet = shape is not st.geometry
        if not is_pec_like(st.medium):
            shape, kind = media.with_round_surface_out(shape, margins), FREE
        elif not sheet and _cuts(sim, st.medium):
            kind = SOLID
        else:
            kind = OTHER
        low, high = shape.bounds
        out.append(Part(_geometry._inside(shape), kind, np.asarray(low, float),
                        np.asarray(high, float), st.medium, shape))
    return out


#: A medium with this conductivity in S/m or more conducts like a metal, also where its inside is solved.
CONDUCTS = 1e4


def conductors(sim: td.Simulation, margins) -> list:
    """The structures as :func:`_parts` gives them, with a medium of a high conductivity as a conductor that
    stays a staircase: what a port can stand on, and what closes a wall."""
    bodies = [s for s in sim.scene.sorted_structures if not is_a(s.medium, "Medium2D")]
    # the conductivity of a medium that varies in space may be None
    sigma = [getattr(s.medium, "conductivity", None) for s in bodies]
    return [p._replace(kind=OTHER) if p.kind == FREE and v is not None and np.max(v) / UM >= CONDUCTS else p
            for v, p in zip(sigma, _parts(sim, margins))]


def _last_at(parts: list, x, y, z) -> np.ndarray:
    """The place in ``parts`` of the last structure that holds each point; -1 for none."""
    found = np.full(np.shape(x), -1, dtype=np.int32)
    flat = found.reshape(-1)
    x, y, z = (np.ravel(v) for v in (x, y, z))
    for place, (inside, _, low, high, *_) in enumerate(parts):
        near = np.flatnonzero((x >= low[0]) & (x <= high[0]) & (y >= low[1]) & (y <= high[1])
                              & (z >= low[2]) & (z <= high[2]))
        if near.size:
            flat[near[np.asarray(inside(x[near], y[near], z[near]), dtype=bool)]] = place
    return found


def _kind_at(parts: list, x, y, z) -> np.ndarray:
    """What the points are in: the kind of the last structure that holds each."""
    return np.array([*(p.kind for p in parts), FREE], dtype=np.int8)[_last_at(parts, x, y, z)]


def _boxes(parts: list, lines: list, margins, within=None) -> list:
    """The ranges of grid nodes around the conductors whose surfaces cut the cells, first and last
    node per axis, with a node to spare on every side; ranges that meet are one. The last node of an axis
    of ``n`` cells is the node ``n`` on its high side.
    ``within`` limits them to a range per axis."""
    boxes = []
    for _, kind, low, high, *_ in parts:
        if kind != SOLID:
            continue
        box = []
        for a in range(3):
            n = lines[a].size - 1
            if n == 1:                      # flat: nothing changes along this axis
                box.append((0, 1))
                continue
            first = int(np.searchsorted(lines[a], low[a] - margins[a], side="left")) - 1
            last = int(np.searchsorted(lines[a], high[a] + margins[a], side="right"))
            low_most, high_most = (0, n) if within is None else within[a]
            box.append((max(first, low_most), min(last, high_most)))
        if all(hi > lo for lo, hi in box):
            boxes.append(box)
    merged = True
    while merged:
        merged = False
        for i, j in itertools.combinations(range(len(boxes)), 2):
            if all(a[0] <= b[1] and b[0] <= a[1] for a, b in zip(boxes[i], boxes[j])):
                boxes[i] = [(min(a[0], b[0]), max(a[1], b[1]))
                            for a, b in zip(boxes[i], boxes[j])]
                del boxes[j]
                merged = True
                break
    return boxes


#: The bits of :attr:`_Window.beside`: one for each of the eight points beside a node.
BESIDE = {signs: 1 << i for i, signs in enumerate(itertools.product((-1, 1), repeat=3))}


def _open_area(corner: list, la0, la1, lb0, lb1, wall=False) -> np.ndarray:
    """The part of a face outside the conductor, whose surface is straight between its cuts. An edge that is
    open between two corners in the conductor crosses a gap of one cell: there the conductor is at each of
    the two by itself.

    Args:
        corner: whether the four corners are in the conductor, in the order (0, 0), (1, 0), (1, 1),
            (0, 1) of their places along the axes ``a`` and ``b`` of the face.
        la0, la1: the parts outside of the two edges along ``a``, before and after the face.
        lb0, lb1: those of the two edges along ``b``.
        wall: where the conductor goes from corner to corner, so that what is outside are two triangles.
    """
    pair = [(la0, lb0), (la0, lb1), (la1, lb1), (la1, lb0)]   # the edges at a corner
    n_in = sum(p.astype(np.int8) for p in corner)
    clipped = sum(p * 0.5 * (1.0 - u) * (1.0 - v) for p, (u, v) in zip(corner, pair))
    left = sum(~p * 0.5 * u * v for p, (u, v) in zip(corner, pair))
    along_a = (corner[0] & corner[1]) | (corner[3] & corner[2])
    along_b = (corner[0] & corner[3]) | (corner[1] & corner[2])
    area = np.ones(n_in.shape)
    area = np.where(n_in == 1, 1.0 - clipped, area)
    area = np.where(n_in == 2, np.where(along_a, 0.5 * (lb0 + lb1),
                                        np.where(along_b, 0.5 * (la0 + la1),
                                                 1.0 - clipped)), area)
    area = np.where((n_in == 3) | wall, left, area)
    gap = np.any([p & q & (part > 0.0) for p, q, part in (
        (corner[0], corner[1], la0), (corner[3], corner[2], la1),
        (corner[0], corner[3], lb0), (corner[1], corner[2], lb1))], axis=0)
    return np.where(n_in == 4, 0.0, np.where(gap, 1.0 - clipped, area))


def _share(q: list, room: np.ndarray) -> np.ndarray:
    """The largest ``t`` for which the sum of ``min(q, t)`` over the edges of a face is within
    ``room``; above every ``q`` where their whole sum is."""
    if not q:
        return np.full(room.shape, np.inf)
    largest = -np.sort(-np.stack(q), axis=0)
    rest = largest.sum(axis=0) - np.cumsum(largest, axis=0)
    return np.max([(room - r) / (k + 1) for k, r in enumerate(rest)], axis=0)


def _slow_beside(w: _Window, axes: tuple, unit: np.ndarray, weight: list, metric: list, room: np.ndarray,
                 slower: list) -> np.ndarray:
    """Make the faces of a window across one axis fit into ``room`` (see "The time step" in the text of
    this module): raise the factors ``slower`` of the edges along their walls, and return the factor by
    which the part of each face is raised.

    Args:
        axes: the two axes the faces extend along.
        unit: ``(c dt)^2`` over the part of each face, 0 for a face that is not cut.
        weight: per axis the outside part of every edge over its permittivity.
        metric: per axis the size of every cell times the spacing of the dual grid at its two ends.
    """
    q, along = {}, {}
    for axis, across in (axes, axes[::-1]):
        lo, hi = w.box[across]
        for end, side in enumerate((LO, HI)) if across not in w.flat_axes else ():
            at = axis, across, end
            q[at] = unit * _take(weight[axis], {across: side}) / _along(metric[across][end][lo:hi], across)
            along[at] = _take(w.part[axis], {across: side}) >= ALONG
    if not q:
        return np.ones(room.shape)
    into = sum(np.where(along[at], 0.0, of) for at, of in q.items())
    alone = ~np.any([along[at] & (of > 0.0) for at, of in q.items()], axis=0)
    raised = np.maximum(1.0, into / np.where(alone, 1.0, 0.75) / room)
    most = _share([np.where(along[at], of / raised, 0.0) for at, of in q.items()], room - into / raised)
    for at, of in q.items():
        axis, across, end = at
        beside = _take(slower[axis], {across: (LO, HI)[end]})
        here = along[at] & (of > 0.0)
        beside[here] = np.maximum(beside, of / raised / np.where(here, most, 1.0))[here]
    return raised


class _Window:
    """The nodes of one range around conductors: which of them are in a conductor, the edges that
    the surface cuts, and after :meth:`take` the outside part of every edge.

    The arrays of the grid have no place for the node on the high side of an axis. Along a periodic
    axis that node is the first one of the grid, along an axis of one cell the two nodes are one, and
    elsewhere it is the last of the domain. The window holds it like every other, and what belongs to
    it goes into no table (:meth:`once`).

    Attributes:
        beside: per node, which of the eight points beside it are in a conductor whose surface cuts
            the cells (:data:`BESIDE`).
        solid: per node, whether one of them is.
        cuts: per axis, the edges that are cut and their parts outside (:meth:`_cut`).
        held: per axis, the edges along a wall that are conducting whatever the staircase says of
            them: where the ``margins`` are wider than those of the staircase (``wide``).
        tips: per axis, the edges that the corner of a hollow pokes through (:meth:`_tips`).
        wall: per axis, the faces across it that a conductor passes through from corner to corner.
        closed: per axis, the edges that are closed behind such a wall (:meth:`_across_walls`).
        part: per axis, the outside part of every edge.
        beside_corner: where the field beside the edges of the conductors is taken into account, per
            axis what stands for the part of every edge of the grid and of every face across the axis, NaN
            where neither is near such an edge (:meth:`take_corners`); else None.
        wall_at_corner: then also per axis, for every face across it, the two integrals of
            :class:`openem.scene.corners.Factors`, NaN and 0 away from such edges, and the place in
            ``found`` of the edge they belong to.
        found: then the edges, each with the place of its conductor in ``parts``.
    """

    def __init__(self, parts: list, lines: list, margins, box: list, wrap: list, wide: bool = False):
        self.box, self.margins = box, margins
        self.coords = [lines[a][lo:hi + 1] for a, (lo, hi) in enumerate(box)]
        self.at = [c.copy() for c in self.coords]                       # where a node is asked
        self.last = [a for a, (_, hi) in enumerate(box) if hi == lines[a].size - 1]
        self.flat_axes = [a for a in self.last if lines[a].size == 2]
        self.wrap = [a for a in self.last if wrap[a] or a in self.flat_axes]
        for a in self.wrap:
            self.at[a][-1] = lines[a][0]
        for a in self.flat_axes:                    # nothing changes along an axis of one cell
            self.coords[a] = self.at[a] = np.full(2, lines[a].mean())
        shape = tuple(c.size for c in self.coords)
        self.beside = np.zeros(shape, dtype=np.uint8)
        other = np.zeros(shape, dtype=bool)
        for signs, bit in BESIDE.items():
            x, y, z = np.meshgrid(*(c + sign * m for c, sign, m
                                    in zip(self.at, signs, margins)), indexing="ij")
            kind = _kind_at(parts, x, y, z)
            self.beside[kind == SOLID] |= np.uint8(bit)
            other |= kind == OTHER
        self.solid = self.beside != 0
        other &= ~self.solid
        self.cuts = [self._cut(parts, other, a) for a in range(3)]
        none = (np.zeros(0, dtype=np.int64),) * 3
        self.held = [self._beside_middle(parts, a) if wide else none for a in range(3)]
        self.tips = self._tips(parts)
        self.wall, self.closed = self._across_walls(parts, other)
        self.part = [None, None, None]
        self.beside_corner = None

    def _cut(self, parts: list, other: np.ndarray, a: int) -> tuple:
        """The edges along ``a`` with one end in a conductor with a volume and the other in no
        conductor: the indices of their lower nodes and the part of each that is outside."""
        p0, p1 = _take(self.solid, {a: LO}), _take(self.solid, {a: HI})
        cut = (p0 != p1) & ~np.where(p0, _take(other, {a: HI}), _take(other, {a: LO}))
        index = np.nonzero(cut)
        if not index[0].size:
            return index, np.zeros(0)
        part = self.outside(parts, a, index, p0[index])
        if not _EXACT.get():
            part = np.round(part / STEP) * STEP
        part[part < SNAP] = 0.0
        part[part > 1.0 - SNAP] = 1.0
        return index, part

    def _beside_middle(self, parts: list, a: int) -> tuple:
        """The edges along ``a`` with both ends in a conductor and one of the eight points beside
        their middle as well."""
        index = np.nonzero(_take(self.solid, {a: LO}) & _take(self.solid, {a: HI}))
        at = [self.at[d][index[d]] for d in range(3)]
        at[a] = 0.5 * (self.coords[a][index[a]] + self.coords[a][index[a] + 1])
        held = np.zeros(index[0].size, dtype=bool)
        for signs in BESIDE:
            held |= _kind_at(parts, *(x + s * m for x, s, m in zip(at, signs, self.margins))) == SOLID
        return tuple(i[held] for i in index)

    def _tips(self, parts: list) -> list:
        """Per axis, the edges that the corner of a hollow pokes through, or the side of a round one
        touches: both ends are in a conductor and the middle is in none. The staircase takes such an edge
        as open, and with it a whole cell beyond the wall. It is conducting where the face beyond has its
        four corners in conductors and no other open edge, and the face on the near side has a corner
        outside. Along a slot narrower than a cell the faces have more than one open edge, or all corners
        in conductors on both sides: it stays open."""
        gap = []                            # the edges with both ends in a conductor, open between them
        for a in range(3):
            both = _take(self.solid, {a: LO}) & _take(self.solid, {a: HI})
            index = np.nonzero(both)
            at = [self.at[d][index[d]] for d in range(3)]
            at[a] = 0.5 * (self.coords[a][index[a]] + self.coords[a][index[a] + 1])
            kinds = [_kind_at(parts, *(x + s * m for x, s, m in zip(at, signs, self.margins)))
                     for signs in BESIDE]
            both[index] = np.all(~np.isin(kinds, (SOLID, OTHER)), axis=0)
            gap.append(both)
        tips = [np.zeros(g.shape, dtype=bool) for g in gap]
        for a, b in itertools.permutations(range(3), 2):        # the faces that an edge along a has across b
            inside = np.logical_and.reduce(
                [_take(self.solid, {a: s, b: t}) for s in (LO, HI) for t in (LO, HI)])
            n_open = sum(_take(gap[of], {to: side}).astype(np.int8)
                         for of, to in ((a, b), (b, a)) for side in (LO, HI))
            last = inside & (n_open == 1)
            # with the faces past the two ends of the window, where nothing is known of them but on a period
            pad = [(1, 1) if d == b else (0, 0) for d in range(3)]
            if b in self.wrap and self.box[b][0] == 0:
                inside, last = np.pad(inside, pad, "wrap"), np.pad(last, pad, "wrap")
            else:
                inside, last = np.pad(inside, pad, constant_values=True), np.pad(last, pad)
            tips[a] |= gap[a] & ((_take(last, {b: HI}) & ~_take(inside, {b: LO}))
                                 | (_take(last, {b: LO}) & ~_take(inside, {b: HI})))
        return [np.nonzero(t) for t in tips]

    def _across_walls(self, parts: list, other: np.ndarray) -> tuple[list, list]:
        """Per axis the faces across it with two opposite corners in a conductor that fills the line between
        them, and the edges that are closed there: the two around the smaller one of the parts outside.
        Where the conductor does not fill that line, the other two corners see each other through a gap.

        Nothing is closed where these two corners are joined by free nodes around the face, over the plane of
        nodes before or behind it. At a wall that is tight on the steps they never are: every edge is shorter
        across it than the wall is thick, so none has its two ends on either side. ``other``: the nodes in
        other conductors."""
        part, cut = [], []
        for a, (index, of) in enumerate(self.cuts):
            part.append(np.zeros([n - (d == a) for d, n in enumerate(self.solid.shape)]))
            cut.append(np.zeros(part[a].shape, dtype=bool))
            part[a][index], cut[a][index] = of, True
        walls, closed = [], [np.zeros(p.shape, dtype=bool) for p in part]
        for c in range(3):
            a, b = (c + 1) % 3, (c + 2) % 3
            low = _take(self.solid, {a: LO, b: LO})
            index = np.nonzero(np.logical_and.reduce(
                [_take(cut[of], {to: side}) for of, to in ((a, b), (b, a)) for side in (LO, HI)])
                & (low == _take(self.solid, {a: HI, b: HI})))
            wall = np.zeros(low.shape, dtype=bool)
            walls.append(wall)
            if not index[0].size:
                continue
            rising = low[index]                                     # the line from (0, 0) to (1, 1)
            at = [self.at[d][index[d]][:, None] for d in range(3)]
            along = (np.arange(ACROSS) + 0.5) / ACROSS
            for d, way in ((a, along), (b, np.where(rising[:, None], along, 1.0 - along))):
                first, size = self.coords[d][index[d]], np.diff(self.coords[d])[index[d]]
                at[d] = first[:, None] + way * size[:, None]
            at = np.broadcast_arrays(*at)
            filled = np.zeros(at[0].shape, dtype=bool)
            for side in (-1, 1):                                    # the face may lie on a surface
                beside = [x + side * self.margins[d] * (d == c) for d, x in enumerate(at)]
                filled |= _kind_at(parts, *beside) != FREE
            held = filled.all(axis=1)
            wall[index] = held
            held &= ~self._joined_around(~self.solid & ~other, c, index, rising)
            index, rising = tuple(i[held] for i in index), rising[held]
            # the two corners outside: at the low and at the high end along b
            ends = [[], []]
            for of, to, high in ((a, b, (0, 1)), (b, a, (rising, ~rising))):
                for end in (0, 1):
                    node = list(index)
                    node[to] = node[to] + np.asarray(high[end], dtype=np.int64)
                    ends[end].append((of, tuple(node)))
            size = [np.prod([part[of][node] for of, node in end], axis=0) for end in ends]
            for end, smaller in zip(ends, (size[0] < size[1], size[0] >= size[1])):
                for of, node in end:
                    closed[of][tuple(i[smaller] for i in node)] = True
        for a, edges in enumerate(closed):
            for d in self.wrap:
                if d != a:                              # the first and the last node are one
                    ends = np.moveaxis(edges, d, 0)
                    ends[[0, -1]] = ends[0] | ends[-1]
        return walls, closed

    def _joined_around(self, free: np.ndarray, c: int, index: tuple, rising: np.ndarray) -> np.ndarray:
        """Whether the two free corners of the faces ``index`` across the axis ``c`` are joined by free nodes
        in the plane of nodes before or behind them. ``rising``: the corners (0, 0) and (1, 1) along the other
        two axes are in the conductor, and not (0, 1) and (1, 0)."""
        a, b = (c + 1) % 3, (c + 2) % 3
        joined, n = np.zeros(rising.shape, dtype=bool), free.shape[c]
        for side in (-1, 1):
            plane = index[c] + side
            if c in self.wrap:
                plane = plane % (n - 1)                             # the first and the last node are one
            there = (plane >= 0) & (plane < n)

            def at(high_a, high_b):
                node = [None] * 3
                node[a], node[b], node[c] = index[a] + high_a, index[b] + high_b, np.clip(plane, 0, n - 1)
                return free[tuple(node)]

            corners = [at(0, rising.astype(int)), at(1, (~rising).astype(int))]            # the free ones
            between = at(0, (~rising).astype(int)) | at(1, rising.astype(int))
            joined |= there & corners[0] & corners[1] & between
        return joined

    def outside(self, parts: list, a: int, index: tuple, low_in: np.ndarray, aside=(0, 0, 0),
                halvings: int = HALVINGS) -> np.ndarray:
        """The part outside the conductor of edges along ``a``: ``index`` are their lower nodes and
        ``low_in`` says which of their two ends is the one in the conductor. ``aside``: per axis, by
        how much the edges are looked at beside their place."""
        low = [self.at[d][index[d]] + aside[d] for d in range(3)]
        low[a] = self.coords[a][index[a]]
        high = list(low)
        high[a] = self.coords[a][index[a] + 1]
        start = [np.where(low_in, u, v) for u, v in zip(low, high)]      # the end inside
        end = [np.where(low_in, v, u) for u, v in zip(low, high)]
        near, far = np.zeros(low_in.size), np.ones(low_in.size)
        for _ in range(halvings):
            mid = 0.5 * (near + far)
            inside = _kind_at(parts, *(s + mid * (e - s) for s, e in zip(start, end))) == SOLID
            near, far = np.where(inside, mid, near), np.where(inside, far, mid)
        return 1.0 - 0.5 * (near + far)

    def cells(self, a: int) -> tuple:
        """The slices of the grid that hold the edges along ``a`` of this window, without those on
        the node past the last cell."""
        return tuple(slice(lo, hi) if d == a or d in self.last else slice(lo, hi + 1)
                     for d, (lo, hi) in enumerate(self.box))

    def once(self, values: np.ndarray, a: int) -> np.ndarray:
        """``values`` of the edges along ``a`` without those on the node past the last cell, which
        the grid has no place for."""
        return _take(values, {d: LO for d in self.last if d != a})

    def whole(self, values: np.ndarray, a: int) -> np.ndarray:
        """``values`` of the grid at the edges along ``a`` of this window, with those on the node
        past the last cell: the first ones of a periodic axis, and the last ones elsewhere."""
        index = [np.arange(lo, hi if d == a else hi + 1) for d, (lo, hi) in enumerate(self.box)]
        for d in self.last:
            if d != a:
                index[d][-1] = 0 if d in self.wrap else index[d][-1] - 1
        return values[np.ix_(*index)]

    def take(self, a: int, mask: np.ndarray) -> None:
        """Given the staircase of the E components along ``a`` (a boolean array of the grid),
        settle the outside part of every edge of the window and write back which of them are
        conducting: the cut ones by their part, the others as the staircase has them."""
        part = np.where(self.whole(mask, a), 0.0, 1.0)
        for d in set(self.last) - {a, *self.wrap}:      # an edge the staircase does not have
            end = {d: slice(-1, None)}
            held = _take(self.solid, end)
            _take(part, end)[...] = ~(_take(held, {a: LO}) & _take(held, {a: HI}))
        index, cut = self.cuts[a]
        part[index] = cut
        part[self.held[a]] = 0.0
        part[self.tips[a]] = 0.0
        part[self.closed[a]] = 0.0
        mask[self.cells(a)] = self.once(part, a) == 0.0
        self.part[a] = part

    def take_corners(self, parts: list, lines: list, found: list) -> None:
        """Set :attr:`beside_corner` and :attr:`wall_at_corner` from the corners ``found``, each with the
        place of its conductor in ``parts``; of two near an edge of the grid the nearer one counts."""
        size = self.solid.shape
        of_edges = [np.full([n - (d == a) for d, n in enumerate(size)], np.nan) for a in range(3)]
        of_faces = [np.full([n - (d != a) for d, n in enumerate(size)], np.nan) for a in range(3)]
        of_walls, fields = ([np.full(x.shape, of) for x in of_faces] for of in (np.nan, 0.0))
        whose = [np.zeros(x.shape, dtype=int) for x in of_faces]
        nearest = [[np.full(x.shape, np.inf) for x in arrays] for arrays in (of_edges, of_faces, of_walls)]
        for number, (_, corner) in enumerate(found):
            w, across = corner.axis, [a for a in range(3) if a != corner.axis]
            if any(not self.coords[a][0] <= at <= self.coords[a][-1] for a, at in zip(across, corner.at)):
                continue
            factors = corners.factors(corner, *(lines[a] for a in across))
            if factors is None:
                continue
            # the cells along the corner that it passes through, one more than the window has at each end
            (lo, hi), n = self.box[w], lines[w].size - 1
            cells = np.arange(max(lo - 1, 0), min(hi + 1, n))
            low, high = lines[w][cells], lines[w][cells + 1]
            small = min(float(np.diff(lines[a])[max(int(np.searchsorted(lines[a], at)) - 1, 0)])
                        for a, at in zip(across, corner.at))
            whole = corners.alone(corner, lambda *at: _kind_at(parts, *at), 0.5 * (low + high), small, SOLID)
            whole &= (low >= corner.low - self.margins[w]) & (high <= corner.high + self.margins[w])
            along = {k: bool(v) for k, v in zip(cells, whole)}
            on_cells = [k - lo for k in range(lo, hi) if along[k]]
            # at a node both cells beside it, or the one that there is at an end of the axis
            on_nodes = [k - lo for k in range(lo, hi + 1)
                        if along.get(k - 1, k == 0) and along.get(k, k == n)]
            for way in (0, 1):
                for kind, values, axis, places in ((0, factors.part[way], across[way], on_nodes),
                                                   (1, factors.part[way], across[1 - way], on_cells),
                                                   (2, factors.wall[way][0], across[1 - way], on_cells)):
                    i, j = np.nonzero(np.isfinite(values))
                    value, far = values[i, j], factors.distance[way][i, j]
                    i = i + factors.first[0] - self.box[across[0]][0]
                    j = j + factors.first[1] - self.box[across[1]][0]
                    arrays = (of_edges, of_faces, of_walls)[kind][axis]
                    here = ((i >= 0) & (i < arrays.shape[across[0]]) & (j >= 0)
                            & (j < arrays.shape[across[1]]))
                    index = [None] * 3
                    index[across[0]], index[across[1]] = i[here][:, None], j[here][:, None]
                    index[w] = np.asarray(places, dtype=np.int64)[None]
                    index = tuple(np.broadcast_arrays(*index))
                    closer = far[here][:, None] < nearest[kind][axis][index]
                    index = tuple(x[closer] for x in index)
                    arrays[index] = np.broadcast_to(value[here][:, None], closer.shape)[closer]
                    nearest[kind][axis][index] = np.broadcast_to(far[here][:, None], closer.shape)[closer]
                    if kind == 2:
                        field = factors.wall[way][1][np.isfinite(values)][here]
                        fields[axis][index] = np.broadcast_to(field[:, None], closer.shape)[closer]
                        whose[axis][index] = number
        self.beside_corner = of_edges, of_faces
        self.wall_at_corner, self.found = list(zip(of_walls, fields, whose)), found

    def flat(self, index: tuple, shape: tuple) -> np.ndarray:
        """Flat cell indices of the grid for node indices of the window."""
        i, j, k = (index[d] + self.box[d][0] for d in range(3))
        return ((i * shape[1] + j) * shape[2] + k).astype(np.int64)

    def inner_corners(self, parts: list, lines: list, c: int) -> np.ndarray:
        """The outside parts of the faces across ``c`` with one corner outside, where two walls along the grid
        meet at a right angle: the rectangle between them, twice the triangle that the line between the two
        cuts leaves. NaN elsewhere."""
        a, b = (x for x in range(3) if x != c)
        corner = [[_take(self.solid, {a: i, b: j}) for j in (LO, HI)] for i in (LO, HI)]
        out = np.full(corner[0][0].shape, np.nan)
        three = sum(x.astype(np.int8) for row in corner for x in row) == 3
        for i, j in itertools.product((0, 1), repeat=2):
            # the two edges that end at the corner outside, and the two between the others
            u, v, *held = (_take(self.part[d], {across: (LO, HI)[side]}) for d, across, side in (
                (a, b, j), (b, a, i), (a, b, 1 - j), (b, a, 1 - i)))
            index = np.nonzero(three & ~corner[i][j] & (held[0] == 0.0) & (held[1] == 0.0))
            u, v = u[index], v[index]
            at = [lines[d][index[d] + self.box[d][0]] for d in range(3)]
            for d, far, outside in ((a, i, u), (b, j, v)):          # just off where the walls would meet
                place = (1.0 - INNER) * outside
                size = lines[d][index[d] + self.box[d][0] + 1] - at[d]
                at[d] = at[d] + size * (1.0 - place if far else place)
            out[index] = np.where(_kind_at(parts, *at) == FREE, u * v, np.nan)
        return out


class Cut:
    """What the surfaces of the conductors of ``sim`` with a volume cut. Made before the staircase
    is asked; :meth:`take` then corrects the staircase of every E component, and :meth:`table`
    makes the table for the solver. ``within``: the only grid nodes of interest, the first and
    the last per axis.

    Attributes:
        slower: once the table is made, per component of E (``ex``/``ey``/``ez``) the flat indices of
            the edges whose permittivity is to be raised, and the factors. Nothing where no conductor
            with a loss is cut. See "The time step" in the text of this module.
    """

    def __init__(self, sim: td.Simulation, within=None):
        self.lines = [np.asarray(getattr(sim.grid.boundaries, a), dtype=float) for a in "xyz"]
        self.wrap = [ends[0] in PERIODIC for ends in boundary_types(sim)]
        margins = media.surface_margins(sim)
        self.parts = _parts(sim, margins)
        boxes = _boxes(self.parts, self.lines, margins, within)
        if self.lossy:                      # a node that close to a wall is on it, as its edges are
            margins, staircase = tuple(SNAP * float(np.diff(v).min()) for v in self.lines), margins
            self.parts = _parts(sim, staircase, margins)
        self.windows = [_Window(self.parts, self.lines, margins, box, self.wrap, self.lossy) for box in boxes]
        if corners.wanted(sim):
            found = [(i, c) for i, p in enumerate(self.parts) if p.kind == SOLID for c in corners.of(p.shape)]
            for w in self.windows:
                w.take_corners(self.parts, self.lines, found)

    @property
    def lossy(self) -> bool:
        """Whether one of the conductors that are cut has a loss."""
        return any(p.kind == SOLID and media.is_lossy_metal(p.medium) for p in self.parts)

    @property
    def n_cut(self) -> int:
        """How many edges are partly in a conductor."""
        return sum(int(np.count_nonzero((part > 0.0) & (part < 1.0) & np.all(
            [index[d] < w.solid.shape[d] - 1 for d in w.last if d != a], axis=0)))
                   for w in self.windows for a, (index, part) in enumerate(w.cuts))

    @property
    def has_corners(self) -> bool:
        """Whether an edge of the grid is beside an edge of a conductor whose field is known."""
        return any(np.any(np.isfinite(x))
                   for w in self.windows if w.beside_corner for x in w.beside_corner[0])

    def walls_at_corners(self, metal: list) -> list | None:
        """Per axis the faces across it beside an edge of a conductor with a loss: their flat cell
        indices, the magnetic conductivity that the walls along the edge give them, in ohm/m over the whole
        face, and the axis the edge runs along. ``metal``: the surface resistance of each of the
        :attr:`parts`. None where there are none."""
        if not self.has_corners or not any(metal):
            return None
        shape = tuple(v.size - 1 for v in self.lines)
        blocks = [[] for _ in range(3)]
        for w in self.windows:
            axis = np.array([corner.axis for _, corner in w.found], dtype=int)
            ohm = np.array([metal[owner] for owner, _ in w.found])
            faces, sums = [], np.zeros((2, len(w.found), max(w.solid.shape)))
            for c, (lost, field, whose) in enumerate(w.wall_at_corner):
                index = np.nonzero(np.isfinite(lost))
                number = whose[index]
                # the faces beside an edge go by the cells along it
                cell = np.choose(axis[number], index)
                for total, of in zip(sums, (lost, field)):
                    np.add.at(total, (number, cell), of[index])
                faces.append((index, number, cell, lost[index] > 0.0))
            wide = 1e6 * sums[0] / np.where(sums[1] > 0.0, sums[1], 1.0)
            for c, (index, number, cell, wall) in enumerate(faces):
                keep = (ohm[number] > 0.0) & ((c not in w.last) | (index[c] < w.solid.shape[c] - 1))
                index = tuple(i[keep] for i in index)
                sigma = np.where(wall, ohm[number] * wide[number, cell], 0.0)[keep]
                blocks[c].append((w.flat(index, shape), sigma, axis[number[keep]]))
        out = [tuple(np.concatenate(x) for x in zip(*of)) for of in blocks]
        return out if any(cell.size for cell, *_ in out) else None

    def take(self, a: int, mask: np.ndarray) -> np.ndarray:
        """The staircase ``mask`` of the E components along ``a`` with the cut edges settled:
        conducting only where nothing of the edge is outside (changed in place)."""
        for w in self.windows:
            w.take(a, mask)
        return mask

    def table(self, sim: td.Simulation, eps: dict) -> Conformal | None:
        """The table for the solver, with the parts of the faces raised where the time step of
        ``sim`` needs it, or with a loss the edges beside them made :attr:`slower`. ``eps``: the
        relative permittivity at the E components, by ``ex``/``ey``/``ez``, as the solver gets it.

        Raises:
            NotImplementedError: the time step is too long for whole faces, so no raising of
                cut ones could make the update stable.
        """
        shape = tuple(v.size - 1 for v in self.lines)
        scale = (C_0 * float(sim.dt)) ** 2
        size = [np.diff(v) * 1e-6 for v in self.lines]                  # of the cells, m
        # at the nodes, the first and the last of a periodic axis being one
        dual = [0.5 * (np.append(d, d[0 if wrap else -1]) + np.insert(d, 0, d[-1 if wrap else 0]))
                for d, wrap in zip(size, self.wrap)]
        # of the two edges along another axis that a cell has across each axis: size times spacing there
        metric = [(size[d] * dual[d][:-1], size[d] * dual[d][1:]) for d in range(3)]
        quarter = BUDGET / 4.0
        edges = {name: [] for name in ("comp", "cell", "part")}
        faces = {name: [] for name in ("comp", "cell", "part")}
        limited = 0
        self.slower = {key: [] for key in E_KEYS}
        for w in self.windows:
            lo = [b[0] for b in w.box]
            hi = [b[1] for b in w.box]
            length, whole_edge = w.part, [None] * 3
            if w.beside_corner is not None:
                whole_edge = [~np.isfinite(x) | (part == 0.0) for x, part in zip(w.beside_corner[0], w.part)]
                near = w.beside_corner[0] if _EXACT.get() else [
                    np.maximum(np.round(x / STEP), 1.0) * STEP for x in w.beside_corner[0]]
                length = [np.where(keep, part, x) for keep, part, x in zip(whole_edge, w.part, near)]
            # l / eps_r of every edge
            weight = [length[a] / np.asarray(w.whole(eps[E_KEYS[a]], a), dtype=float)
                      for a in range(3)]
            used = [np.zeros(w.part[a].shape) for a in range(3)]       # by the faces of an edge
            # across an axis of one cell the two faces of an edge are one, whose parts cancel: they count,
            # one for each of the two nodes that are summed below, and use nothing
            count = [np.full(w.part[a].shape, float(any(d != a for d in w.flat_axes))) for a in range(3)]
            asking = [np.zeros(w.part[a].shape) for a in range(3)]
            slower = [np.ones(w.part[a].shape) for a in range(3)]
            found = []
            for c in range(3):
                a, b = (c + 1) % 3, (c + 2) % 3
                la0, la1 = _take(w.part[a], {b: LO}), _take(w.part[a], {b: HI})
                lb0, lb1 = _take(w.part[b], {a: LO}), _take(w.part[b], {a: HI})
                corner = [_take(w.solid, {a: s, b: t})
                          for s, t in ((LO, LO), (HI, LO), (HI, HI), (LO, HI))]
                n_in = sum(p.astype(np.int8) for p in corner)
                area = _open_area(corner, la0, la1, lb0, lb1, w.wall[c])
                inner = w.inner_corners(self.parts, self.lines, c)
                area = np.where(np.isfinite(inner), inner, area)
                cut = (n_in >= 1) & (n_in <= 3)
                if w.beside_corner is not None:
                    for axis, across in ((a, b), (b, a)):
                        for side in (LO, HI):
                            cut |= ~_take(whole_edge[axis], {across: side})
                    # a gap of one cell between two conductors, whose four corners are all in one
                    across = np.maximum(np.maximum(la0, la1), np.maximum(lb0, lb1)) > 0.0
                    area = np.where((n_in == 4) & across, 1.0, area)
                    near = w.beside_corner[1][c]
                    area = np.where(np.isfinite(near) & (area > 0.0), near, area)
                # Q times the part of the face
                ga, gb = weight[a] * (b not in w.flat_axes), weight[b] * (a not in w.flat_axes)
                stiff = scale * (
                    (_take(ga, {b: LO}) * _along(1.0 / dual[b][lo[b]:hi[b]], b)
                     + _take(ga, {b: HI}) * _along(1.0 / dual[b][lo[b] + 1:hi[b] + 1], b))
                    * _along(1.0 / size[b][lo[b]:hi[b]], b)
                    + (_take(gb, {a: LO}) * _along(1.0 / dual[a][lo[a]:hi[a]], a)
                       + _take(gb, {a: HI}) * _along(1.0 / dual[a][lo[a] + 1:hi[a] + 1], a))
                    * _along(1.0 / size[a][lo[a]:hi[a]], a))
                if np.any(stiff[~cut] > quarter):
                    raise NotImplementedError(
                        "the time step is too long for the conformal treatment of conductors: it takes "
                        "0.7 of the usual limit or less (a timestep_reduction of 0.3 in the PECConformal "
                        "of perfect conductors, or in the SurfaceImpedance of metals with a loss)")
                with np.errstate(divide="ignore", invalid="ignore"):
                    ask = np.where(cut, np.where(stiff > 0.0, stiff / area, 0.0), stiff)
                more = cut & (ask > quarter)
                share = np.minimum(ask, quarter)
                times = 0.5 if c in w.flat_axes else 1.0    # the face is here at both nodes
                for axis, across in ((a, b), (b, a)):
                    for side in (LO, HI) if across not in w.flat_axes else ():
                        _take(used[axis], {across: side})[...] += times * share
                        _take(count[axis], {across: side})[...] += times
                        _take(asking[axis], {across: side})[...] += times * more
                found.append((c, a, b, cut, area, stiff))
            for sums in (used, count, asking):
                for a in range(3):
                    for d in w.flat_axes:
                        if d != a:                  # the faces at both nodes are those of one edge
                            sums[a][...] = sums[a].sum(axis=d, keepdims=True)
            # what the faces of an edge leave unused, for each of those that ask for more
            spare = []
            for a in range(3):
                left = BUDGET - used[a] - (4.0 - count[a]) * quarter
                spare.append(np.where(w.part[a] > 0.0, left / np.maximum(asking[a], 1.0), np.inf))
            for c, a, b, cut, area, stiff in found:
                room = quarter + np.minimum.reduce(
                    [_take(spare[axis], {across: side}) for axis, across in ((a, b), (b, a))
                     for side in (LO, HI) if across not in w.flat_axes])
                least = np.maximum(area, LEAST)
                if self.lossy:
                    unit = np.where(cut, scale / least, 0.0)
                    least = least * _slow_beside(w, (a, b), unit, weight, metric, room, slower)
                else:
                    least = np.maximum(least, stiff / room)
                part = np.where(cut & (stiff > 0.0), least, 1.0)
                # a face across ``c`` lies at a node along ``c`` and between two along ``a`` and ``b``
                index = np.nonzero(np.abs(_take(part, {c: LO} if c in w.last else {}) - 1.0) > 1e-6)
                limited += int(np.count_nonzero(part[index] > area[index] + 1e-9))
                faces["comp"].append(np.full(index[0].size, c, dtype=np.int32))
                faces["cell"].append(w.flat(index, shape))
                faces["part"].append(part[index])
            for a, key in enumerate(E_KEYS):
                for d in range(3):
                    if d != a and d in w.wrap:              # the first and the last node are one
                        ends = np.moveaxis(slower[a], d, 0)
                        ends[[0, -1]] = np.maximum(ends[0], ends[-1])
                factor = w.once(slower[a], a)
                index = np.nonzero(factor > 1.0 + 1e-9)
                factor = factor[index]
                if not _EXACT.get():        # powers of 2^(1/4), for the table of coefficients of the E update
                    factor = 2.0 ** (np.ceil(4.0 * np.log2(factor) - 1e-6) / 4.0)
                self.slower[key].append((w.flat(index, shape), factor))
                part = w.once(length[a], a)
                index = np.nonzero((part > 0.0) & (part != 1.0))
                edges["comp"].append(np.full(index[0].size, a, dtype=np.int32))
                edges["cell"].append(w.flat(index, shape))
                edges["part"].append(length[a][index])
        edges = {name: np.concatenate(v) if v else np.zeros(0) for name, v in edges.items()}
        faces = {name: np.concatenate(v) if v else np.zeros(0) for name, v in faces.items()}
        self.slower = {key: tuple(np.concatenate(x) for x in zip(*v)) for key, v in self.slower.items() if v}
        if not edges["comp"].size and not faces["comp"].size:
            return None
        return Conformal(
            edge_comp=edges["comp"].astype(np.int32), edge_cell=edges["cell"].astype(np.int64),
            edge_part=edges["part"].astype(np.float64),
            face_comp=faces["comp"].astype(np.int32), face_cell=faces["cell"].astype(np.int64),
            face_part=faces["part"].astype(np.float64), limited=limited)


def cut(sim: td.Simulation, within=None) -> Cut | None:
    """What the surfaces of the conductors of ``sim`` cut; None when ``sim`` does not ask
    for the treatment (:func:`wanted`) or all its conductors follow the grid, and the
    staircase is then the whole of it, but for the field beside their edges where that is
    asked for. ``within``: see :class:`Cut`."""
    if not wanted(sim):
        return None
    found = Cut(sim, within)
    return found if found.n_cut or found.has_corners else None


def on_plane(table: Conformal | None, shape: tuple, normal: int, at: int) -> tuple:
    """What ``table`` says of the cells ``at`` along the axis ``normal`` of a grid of ``shape``
    cells: the parts outside the conductors of the edges of Ex, Ey and Ez and of the faces of Hx,
    Hy and Hz, as two lists of arrays over the two other axes."""
    across = tuple(n for a, n in enumerate(shape) if a != normal)
    out = ([np.ones(across) for _ in range(3)], [np.ones(across) for _ in range(3)])
    if table is not None:
        for parts, comp, cell, part in ((out[0], table.edge_comp, table.edge_cell, table.edge_part),
                                        (out[1], table.face_comp, table.face_cell, table.face_part)):
            place = np.unravel_index(cell, shape)
            here = place[normal] == at
            i, j = (place[a][here] for a in range(3) if a != normal)
            for c in range(3):
                mine = comp[here] == c
                parts[c][i[mine], j[mine]] = part[here][mine]
    return out
