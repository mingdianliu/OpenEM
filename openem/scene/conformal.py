# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Perfect conductors whose surfaces do not follow the grid: the conformal treatment.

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

**Where the surface is.** A grid node is in a conductor when one of the eight points beside it
is (:data:`openem.scene.media.SURFACE_MARGIN`, as for the staircase: a surface on a grid line
belongs to the conductor whichever way the last bit falls). An edge with one end in a perfect
conductor and the other in no conductor is cut, and the place is found by halving. A face takes
its part from its four corners and the cuts of its edges, the surface being a straight line
between them. Every other edge is what the staircase makes of it, which also keeps conductors
thinner than a cell, sheets and conductors with a loss as they were: the treatment is for
perfect conductors with a volume.

**The time step.** A small face with long edges is stiff. With ``l`` the outside part of an
edge and ``A`` that of a face, the update is stable when, for every edge, the sum over its four
faces of

    Q = (c dt)^2 / A * sum over the edges of the face of l / (eps_r d d')

stays below 4 (``d``, ``d'``: the cell size across the face and the spacing of the dual grid
there; on a uniform grid ``Q = (c dt / d)^2 sum(l) / A``). This follows from the Cauchy-Schwarz
inequality on the curl of every face, and it holds for whole faces whenever the time step is
0.7 of the usual limit or less, which is what Tidy3D takes for its conformal treatment
(``PECConformal.timestep_reduction`` = 0.3). A face that asks for more than its share has its
part raised until it fits: a face may take a quarter of the budget, and what the other faces of
an edge leave unused is divided among those that ask for more. The raised faces are small ones,
and their count is in the table (``limited``).

A short time step raises hardly any face, and there the rounding needs a limit of its own. The H
update adds ``1 / A - 1`` times the change of H, which single precision knows to some 1e-7 of H:
with a face of a millionth of its cell every step added some per cent of H at random, and the
fields grew although the update is stable. No face is taken smaller than :data:`LEAST`.

Inside the absorbing layers the staircase stays.
"""

from __future__ import annotations

import contextlib
import contextvars
import itertools
from typing import TYPE_CHECKING

import numpy as np

from openem import knobs
from openem.model import Conformal
from openem.ports import ATTRS_KEY, CONFORMAL
from openem.scene import geometry as _geometry
from openem.scene import media
from openem.scene._util import E_KEYS
from openem.scene.kinds import is_a, name_of
from openem.scene.poles import is_pec_like

if TYPE_CHECKING:
    import tidy3d as td

#: What a point is in: nothing that conducts, a conductor that stays a staircase, or a perfect
#: conductor with a volume.
FREE, OTHER, PERFECT = 0, 1, 2

#: An edge with less than this part outside is conducting, with less than this inside it is free.
SNAP = 1e-3

#: No cut face is taken smaller than this part of its cell: see "The time step" above.
LEAST = 1e-3

#: Parts of edges are multiples of this, so that the E update keeps its table of coefficients.
STEP = 1.0 / 4096

#: Whether the parts are left as they are found, see :func:`exact`.
_EXACT = contextvars.ContextVar("openem_conformal_exact", default=False)

#: How often the place of a cut is halved.
HALVINGS = 30

#: What the sum of Q over the faces of an edge may reach; 4 is the limit of the time stepping.
BUDGET = 3.9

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
    ``PECConformal`` (which is what gives it the time step), and it asks for it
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


def _parts(sim: td.Simulation, margins) -> list:
    """The structures of ``sim``, the later one winning, as ``(inside, kind, low, high)``: the
    test of a point, what the structure is (:data:`FREE`, :data:`OTHER`, :data:`PERFECT`) and
    its bounds. The shapes are those the staircase asks (:func:`openem.scene.media.conducting`):
    sheets with a thickness, round shapes that are no conductors a little larger."""
    out = []
    for st in sim.scene.sorted_structures:
        if is_a(st.medium, "Medium2D"):
            continue
        shape = media.with_thickness(st.geometry, margins)
        sheet = shape is not st.geometry
        if not is_pec_like(st.medium):
            shape, kind = media.with_round_surface_out(shape, margins), FREE
        elif name_of(st.medium) == "PECMedium" and not sheet:
            kind = PERFECT
        else:
            kind = OTHER
        low, high = shape.bounds
        out.append((_geometry._inside(shape), kind, np.asarray(low, float),
                    np.asarray(high, float)))
    return out


def _kind_at(parts: list, x, y, z) -> np.ndarray:
    """What the points are in: the kind of the last structure that holds each."""
    kind = np.full(np.shape(x), FREE, dtype=np.int8)
    flat = kind.reshape(-1)
    x, y, z = (np.ravel(v) for v in (x, y, z))
    for inside, what, low, high in parts:
        near = np.flatnonzero((x >= low[0]) & (x <= high[0]) & (y >= low[1]) & (y <= high[1])
                              & (z >= low[2]) & (z <= high[2]))
        if near.size:
            flat[near[np.asarray(inside(x[near], y[near], z[near]), dtype=bool)]] = what
    return kind


def _boxes(sim: td.Simulation, parts: list, lines: list, margins, within=None) -> list:
    """The ranges of grid nodes around the perfect conductors, first and last node per axis,
    with a node to spare on every side and without the absorbing layers; ranges that meet are
    one. ``within`` limits them to a range per axis."""
    layers = sim.num_pml_layers
    boxes = []
    for _, kind, low, high in parts:
        if kind != PERFECT:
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
            box.append((max(first, int(layers[a][0]), low_most),
                        min(last, n - 1 - int(layers[a][1]), high_most)))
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


class _Window:
    """The nodes of one range around perfect conductors: which of them are in a conductor, the
    edges that the surface cuts, and after :meth:`take` the outside part of every edge."""

    def __init__(self, parts: list, lines: list, margins, box: list):
        self.box = box
        self.coords = [lines[a][lo:hi + 1] for a, (lo, hi) in enumerate(box)]
        # along an axis of one cell the two nodes are one, whose place is the middle
        self.flat_axes = [a for a in range(3) if lines[a].size == 2]
        for a in self.flat_axes:
            self.coords[a] = np.full(2, lines[a].mean())
        shape = tuple(c.size for c in self.coords)
        self.perfect = np.zeros(shape, dtype=bool)
        other = np.zeros(shape, dtype=bool)
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            x, y, z = np.meshgrid(*(c + sign * m for c, sign, m
                                    in zip(self.coords, signs, margins)), indexing="ij")
            kind = _kind_at(parts, x, y, z)
            self.perfect |= kind == PERFECT
            other |= kind == OTHER
        other &= ~self.perfect
        self.cuts = [self._cut(parts, other, a) for a in range(3)]
        self.part = [None, None, None]

    def _cut(self, parts: list, other: np.ndarray, a: int) -> tuple:
        """The edges along ``a`` with one end in a perfect conductor and the other in no
        conductor: the indices of their lower nodes and the part of each that is outside."""
        p0, p1 = _take(self.perfect, {a: LO}), _take(self.perfect, {a: HI})
        cut = (p0 != p1) & ~np.where(p0, _take(other, {a: HI}), _take(other, {a: LO}))
        index = np.nonzero(cut)
        if not index[0].size:
            return index, np.zeros(0)
        low_in = p0[index]
        low = [self.coords[d][index[d]] for d in range(3)]
        high = list(low)
        high[a] = self.coords[a][index[a] + 1]
        start = [np.where(low_in, u, v) for u, v in zip(low, high)]      # the end inside
        end = [np.where(low_in, v, u) for u, v in zip(low, high)]
        near, far = np.zeros(low_in.size), np.ones(low_in.size)
        for _ in range(HALVINGS):
            mid = 0.5 * (near + far)
            inside = _kind_at(parts, *(s + mid * (e - s) for s, e in zip(start, end))) == PERFECT
            near, far = np.where(inside, mid, near), np.where(inside, far, mid)
        part = 1.0 - 0.5 * (near + far)
        if not _EXACT.get():
            part = np.round(part / STEP) * STEP
        part[part < SNAP] = 0.0
        part[part > 1.0 - SNAP] = 1.0
        return index, part

    def cells(self, a: int) -> tuple:
        """The slices of the grid that hold the edges along ``a`` of this window (or, with the
        number of a normal, the faces across it: see :meth:`faces`). Along an axis of one cell it is
        that one."""
        return tuple(slice(lo, hi) if d == a or d in self.flat_axes else slice(lo, hi + 1)
                     for d, (lo, hi) in enumerate(self.box))

    def take(self, a: int, mask: np.ndarray) -> None:
        """Given the staircase of the E components along ``a`` (a boolean array of the grid),
        settle the outside part of every edge of the window and write back which of them are
        conducting: the cut ones by their part, the others as the staircase has them."""
        view = mask[self.cells(a)]
        part = np.where(view, 0.0, 1.0)
        for d in self.flat_axes:
            if d != a:
                part = np.repeat(part, 2, axis=d)
        index, cut = self.cuts[a]
        part[index] = cut
        view[...] = self.once(part) == 0.0
        self.part[a] = part

    def once(self, values: np.ndarray) -> np.ndarray:
        """``values`` of edges or faces, each of them once: along an axis of one cell the second
        node is the first."""
        return _take(values, {d: slice(0, 1) for d in self.flat_axes})

    def flat(self, index: tuple, shape: tuple) -> np.ndarray:
        """Flat cell indices of the grid for node indices of the window."""
        i, j, k = (index[d] + self.box[d][0] for d in range(3))
        return ((i * shape[1] + j) * shape[2] + k).astype(np.int64)


class Cut:
    """What the surfaces of the perfect conductors of ``sim`` cut. Made before the staircase is
    asked; :meth:`take` then corrects the staircase of every E component, and :meth:`table`
    makes the table for the solver. ``within``: the only grid nodes of interest, the first and
    the last per axis."""

    def __init__(self, sim: td.Simulation, within=None):
        self.lines = [np.asarray(getattr(sim.grid.boundaries, a), dtype=float) for a in "xyz"]
        margins = media.surface_margins(sim)
        parts = _parts(sim, margins)
        self.windows = [_Window(parts, self.lines, margins, box)
                        for box in _boxes(sim, parts, self.lines, margins, within)]

    @property
    def n_cut(self) -> int:
        """How many edges are partly in a conductor."""
        return sum(int(np.count_nonzero((part > 0.0) & (part < 1.0) & np.all(
            [index[d] == 0 for d in w.flat_axes], axis=0)))
                   for w in self.windows for index, part in w.cuts)

    def take(self, a: int, mask: np.ndarray) -> np.ndarray:
        """The staircase ``mask`` of the E components along ``a`` with the cut edges settled:
        conducting only where nothing of the edge is outside (changed in place)."""
        for w in self.windows:
            w.take(a, mask)
        return mask

    def table(self, sim: td.Simulation, eps: dict) -> Conformal | None:
        """The table for the solver, with the parts of the faces raised where the time step of
        ``sim`` needs it. ``eps``: the relative permittivity at the E components, by
        ``ex``/``ey``/``ez``, as the solver gets it.

        Raises:
            NotImplementedError: the time step is too long for whole faces, so no raising of
                cut ones could make the update stable.
        """
        shape = tuple(v.size - 1 for v in self.lines)
        scale = (C_0 * float(sim.dt)) ** 2
        size = [np.diff(v) * 1e-6 for v in self.lines]                  # of the cells, m
        # at the nodes, with the first once more for an axis of one cell
        dual = [0.5 * (d + np.concatenate([d[:1], d[:-1]])) for d in size]
        dual = [np.append(d, d[:1]) for d in dual]
        quarter = BUDGET / 4.0
        edges = {name: [] for name in ("comp", "cell", "part")}
        faces = {name: [] for name in ("comp", "cell", "part")}
        limited = 0
        for w in self.windows:
            lo = [b[0] for b in w.box]
            hi = [b[1] for b in w.box]
            # l / eps_r of every edge
            weight = [w.part[a] / np.asarray(eps[E_KEYS[a]][w.cells(a)], dtype=float)
                      for a in range(3)]
            used = [np.zeros(w.part[a].shape) for a in range(3)]       # by the faces of an edge
            # across an axis of one cell the two faces of an edge are one, whose parts cancel: they count,
            # one for each of the two nodes that are summed below, and use nothing
            count = [np.full(w.part[a].shape, float(any(d != a for d in w.flat_axes))) for a in range(3)]
            asking = [np.zeros(w.part[a].shape) for a in range(3)]
            found = []
            for c in range(3):
                a, b = (c + 1) % 3, (c + 2) % 3
                la0, la1 = _take(w.part[a], {b: LO}), _take(w.part[a], {b: HI})
                lb0, lb1 = _take(w.part[b], {a: LO}), _take(w.part[b], {a: HI})
                corner = [_take(w.perfect, {a: s, b: t})
                          for s, t in ((LO, LO), (HI, LO), (HI, HI), (LO, HI))]
                pair = [(la0, lb0), (la0, lb1), (la1, lb1), (la1, lb0)]   # the edges at a corner
                n_in = sum(p.astype(np.int8) for p in corner)
                # the part of the face outside, the surface being straight between its cuts
                clipped = sum(p * 0.5 * (1.0 - u) * (1.0 - v) for p, (u, v) in zip(corner, pair))
                left = sum(~p * 0.5 * u * v for p, (u, v) in zip(corner, pair))
                along_a = (corner[0] & corner[1]) | (corner[3] & corner[2])
                along_b = (corner[0] & corner[3]) | (corner[1] & corner[2])
                area = np.ones(n_in.shape)
                area = np.where(n_in == 1, 1.0 - clipped, area)
                area = np.where(n_in == 2, np.where(along_a, 0.5 * (lb0 + lb1),
                                                    np.where(along_b, 0.5 * (la0 + la1),
                                                             1.0 - clipped)), area)
                area = np.where(n_in == 3, left, area)
                cut = (n_in >= 1) & (n_in <= 3)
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
                        "the time step is too long for the conformal treatment of perfect "
                        "conductors: it takes 0.7 of the usual limit or less (set the perfect "
                        "conductors to PECConformal, whose timestep_reduction does that)")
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
                part = np.where(cut & (stiff > 0.0), np.maximum(np.maximum(area, LEAST), stiff / room), 1.0)
                index = np.nonzero(w.once(part) < 1.0 - 1e-6)
                limited += int(np.count_nonzero(part[index] > area[index] + 1e-9))
                faces["comp"].append(np.full(index[0].size, c, dtype=np.int32))
                faces["cell"].append(w.flat(index, shape))
                faces["part"].append(part[index])
            for a in range(3):
                index = np.nonzero((w.once(w.part[a]) > 0.0) & (w.once(w.part[a]) < 1.0))
                edges["comp"].append(np.full(index[0].size, a, dtype=np.int32))
                edges["cell"].append(w.flat(index, shape))
                edges["part"].append(w.part[a][index])
        edges = {name: np.concatenate(v) if v else np.zeros(0) for name, v in edges.items()}
        faces = {name: np.concatenate(v) if v else np.zeros(0) for name, v in faces.items()}
        if not edges["comp"].size and not faces["comp"].size:
            return None
        return Conformal(
            edge_comp=edges["comp"].astype(np.int32), edge_cell=edges["cell"].astype(np.int64),
            edge_part=edges["part"].astype(np.float64),
            face_comp=faces["comp"].astype(np.int32), face_cell=faces["cell"].astype(np.int64),
            face_part=faces["part"].astype(np.float64), limited=limited)


def cut(sim: td.Simulation, within=None) -> Cut | None:
    """What the surfaces of the perfect conductors of ``sim`` cut; None when ``sim`` does not ask
    for the treatment (:func:`wanted`) or all its perfect conductors follow the grid, and the
    staircase is then the whole of it. ``within``: see :class:`Cut`."""
    if not wanted(sim):
        return None
    found = Cut(sim, within)
    return found if found.n_cut else None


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
