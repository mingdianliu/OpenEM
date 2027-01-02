# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The permittivity tensor of the cells that a slanted or curved surface cuts, and its use in the update.

A surface that does not run along the grid turns the field: E across it and D along it are what a cell
has in common, and none of the two is along a grid axis. The averaged permittivity of such a cell is a
tensor, and :mod:`openem.mixing` keeps its diagonal. What that leaves out is of first order in the cell
size, so a slanted wall converges slowly. This module works out the whole tensor.

**One cell.** The average goes over the plain cell, the box around the edge. In a part of it that no flat
face crosses, with the volume shares ``v_m`` of the media and the unit normal ``n`` of the surface,

    eps = A (1 - n n^T) + H n n^T,     A = sum v_m eps_m,     1/H = sum v_m / eps_m.

Flat faces (the top of a guide, the substrate at the foot of a slanted wall) cut the cell into such parts,
which are then put together as layers: across a face the normal D and the tangential E go on unchanged. With
faces across several axes, the axis whose face shows over the largest part of the cell comes last: at the foot
of a wall on a substrate the two sides of the wall are joined first, and then the substrate.

Cells that flat faces alone cut are worked out in the same way, without couplings: a wall along the grid, and
the foot of an upright wall, where three media meet. Where the faces do not lie on grid lines,
:mod:`openem.mixing` is off by the first order in the cell size: its volumes move a wall back and forth by up
to 0.1 cells, and it takes one average over all three media with one direction for both faces. The layers over
the plain cell are not.

**The update.** With ``k = eps^-1`` taken at every edge, the field is ``E = K D``. ``K_pp`` is the diagonal
element at edge ``p``. A component of D in another direction lies on the four edges around it, and the
pair of edges ``p`` and ``q`` has the coefficient

    K_pq = (V_p k(p) + V_q k(q)) / (8 V_p),

``V`` being the volumes of the cells: each edge takes the mean over its four neighbours, weighted half with
its own off-diagonal element and half with theirs. So ``V_p K_pq = V_q K_qp``, and the scheme keeps an
energy, which the averages with an edge's own element alone do not (Werner and Cary, J. Comput. Phys. 226,
1085, 2007, on such averages). K also has to stay positive. It is as long as the coupling of every edge is
smaller than its diagonal, in the measure of :func:`_held_back`; where a surface between media far apart
breaks that, the couplings there are scaled down.

Pure numpy; lengths are in the unit of the grid edges.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openem import raster
from openem.mixing import TOL, Lattice, _dyads
from openem.raster import Volumes, transverse

__all__ = ["Rows", "couple", "inverse_rows", "neighbours"]

#: At most this many flat faces across one axis divide a cell.
MAX_FACES = 3

#: Parts of cells worked on at a time.
BLOCK = 400_000

#: The couplings of an edge add up to at most this part of its diagonal element.
MARGIN = 0.95


@dataclass
class Rows:
    """The row of ``eps^-1`` that belongs to one field component, in the cells where it has more than
    the diagonal element: ``cells`` ``(n,)`` flat indices in increasing order and ``row`` ``(n, 3)``."""

    cells: np.ndarray
    row: np.ndarray


# ---------------------------------------------------------------------------------------------
# The tensor of a cell
# ---------------------------------------------------------------------------------------------

def inverse_rows(lat: Lattice, layers: list, eps) -> Rows:
    """:class:`Rows` of the component of ``lat`` in the cells that hold more than one medium.

    Args:
        layers: the shapes, the later covering the earlier (:class:`openem.mixing.Layer`).
        eps: ``(n_media,)`` real permittivity of every medium, the background first; NaN for a medium
            that has no part in this: a cell that holds any of it is left out.
    """
    eps = np.asarray(eps, dtype=np.float64)
    cells = np.union1d(_curved(lat, layers, np.isfinite(eps)), _crossed(lat, layers))
    at = np.stack(np.unravel_index(cells, lat.shape), axis=1)
    tensor = np.tile(np.eye(3), (cells.size, 2, 2, 2, 1, 1))  # of the lower and the upper half along
    width = np.zeros((cells.size, 3, 2))                      # each axis, where a cell is held in two
    slanted = np.zeros(cells.size, dtype=bool)
    for zone in lat.zones():
        local = at - zone.start
        here = np.flatnonzero(np.all((local >= 0) & (local < zone.lat.shape), axis=1))
        if not here.size:
            continue
        local = local[here]
        whole, cut = _tensors(zone.lat, zone.layers(layers), local, eps)
        slanted[here] |= cut
        side = np.stack([np.asarray(zone.side[d])[local[:, d]] for d in range(3)], axis=1)
        half = (side > 0).astype(int)
        tensor[here, half[:, 0], half[:, 1], half[:, 2]] = whole
        for d in range(3):
            lo, hi = zone.lat.span(d)
            width[here, d, half[:, d]] = (hi - lo)[local[:, d]]
    tensor, width, cells = tensor[slanted], width[slanted], cells[slanted]
    for d in range(3):                                        # the first axis left is put together first
        tensor = _layered(tensor, width[:, d], d)
    some = np.all(np.isfinite(tensor), axis=(1, 2))
    return Rows(cells[some], np.linalg.inv(tensor[some])[:, lat.axis])


def _curved(lat: Lattice, layers: list, simple: np.ndarray) -> np.ndarray:
    """The cells, as flat indices, that a slanted or curved wall may cut and no later shape fills.
    ``simple`` says of every medium whether it takes part: a shape of another one clears its cells."""
    out = np.zeros(lat.shape, dtype=bool)
    for zone in lat.zones():
        here = out[tuple(slice(i, i + n) for i, n in zip(zone.start, zone.lat.shape))]
        spans = [zone.lat.span(d) for d in range(3)]
        cut = np.zeros(zone.lat.shape, dtype=bool)
        for one in zone.layers(layers):
            win = zone.lat.window(one.shape.lo, one.shape.hi)
            if any(w.stop <= w.start for w in win):
                continue
            box = [[spans[d][side][win[d]].reshape([-1 if a == d else 1 for a in range(3)])
                    for d in range(3)] for side in (0, 1)]
            relation = np.broadcast_to(one.shape.relation(*box), cut[win].shape)
            if simple[one.medium]:
                cut[win] = (cut[win] | one.shape.sloped(*box)) & (relation <= 0)
            else:
                cut[win] &= relation < 0
        here |= cut
    return np.flatnonzero(out)


def _crossed(lat: Lattice, layers: list) -> np.ndarray:
    """The cells, as flat indices, that flat faces of the shapes cross."""
    out = np.zeros(lat.shape, dtype=bool)
    for zone in lat.zones():
        here = out[tuple(slice(i, i + n) for i, n in zip(zone.start, zone.lat.shape))]
        for one in zone.layers(layers):
            win = zone.lat.window(one.shape.lo, one.shape.hi)
            if one.shape.flat_box is None or any(w.stop <= w.start for w in win):
                continue
            for d in range(3):
                lo, hi = (side[win[d]] for side in zone.lat.span(d))
                for face in (one.shape.flat_box[0][d], one.shape.flat_box[1][d]):
                    here[win][(slice(None),) * d + (np.flatnonzero((lo < face) & (face < hi)),)] = True
    return np.flatnonzero(out)


def _joined(value: np.ndarray, width: list) -> np.ndarray:
    """``(n, kx, ky, kz, 3, 3)`` tensors of the parts of ``n`` cells, ``width[d]`` ``(n, k_d)`` thick, as one
    for each cell. The axis whose faces show over the largest part of the cell is put together last."""
    shown = np.zeros((len(value), 3))
    scale = np.abs(value).max(axis=(1, 2, 3, 4, 5))[:, None, None, None]
    for d in range(3):
        step = np.abs(np.diff(value, axis=d + 1)).max(axis=(-2, -1)) > 1e-9 * scale
        for a in range(3):                                    # the share of the cell beside every face
            if a != d:
                share = width[a] / width[a].sum(axis=1, keepdims=True)
                step = step * share.reshape([len(value)] + [-1 if b == a else 1 for b in range(3)])
        shown[:, d] = step.sum(axis=(1, 2, 3))
    order = np.argsort(np.round(shown, 9), axis=1, kind="stable")
    out = np.empty((len(value), 3, 3))
    for axes in np.unique(order, axis=0):
        same = np.flatnonzero(np.all(order == axes, axis=1))
        part = np.transpose(value[same], (0, *(1 + axes), 4, 5))
        for d in axes:
            part = _layered(part, width[d][same], d)
        out[same] = part
    return out


def _layered(tensor: np.ndarray, width: np.ndarray, d: int) -> np.ndarray:
    """``(n, k, ..., 3, 3)`` tensors of layers across the axis ``d``, ``(n, k)`` thick, as one: E along
    the layers and D across them are the same in all."""
    share = width / width.sum(axis=1, keepdims=True)
    share = share.reshape(share.shape + (1,) * (tensor.ndim - 4))
    t = [a for a in range(3) if a != d]
    nn = tensor[..., d, d]
    across = np.sum(share / nn, axis=1)
    mixed = np.sum((share / nn)[..., None] * tensor[..., d, t], axis=1)
    along = np.sum(share[..., None, None] * (
        tensor[..., t, :][..., t]
        - tensor[..., t, d][..., :, None] * tensor[..., d, t][..., None, :] / nn[..., None, None]), axis=1)
    out = np.empty(across.shape + (3, 3))
    out[..., d, d] = 1.0 / across
    for i, a in enumerate(t):
        out[..., d, a] = out[..., a, d] = mixed[..., i] / across
        for j, b in enumerate(t):
            out[..., a, b] = along[..., i, j] + mixed[..., i] * mixed[..., j] / across
    return out


def _tensors(lat: Lattice, layers: list, at: np.ndarray, eps) -> tuple[np.ndarray, np.ndarray]:
    """``(n, 3, 3)`` the tensors of the cells ``at`` ``(n, 3)`` of one zone, and whether they hold more than
    one medium. A cell that more flat faces cross than are kept apart here, and no slanted surface, is left to
    :mod:`openem.mixing`, which has any number of parallel layers right."""
    lo, hi = (np.stack(b, axis=1) for b in zip(*(
        (low[at[:, d]], high[at[:, d]]) for d, (low, high) in ((d, lat.span(d)) for d in range(3)))))
    cell, layer = _meeting(lat, layers, at)
    faces, more = zip(*(_faces(layers, cell, layer, lo, hi, d) for d in range(3)))
    more = np.any(more, axis=0)
    count = np.stack([np.sum(np.isfinite(f), axis=1) for f in faces], axis=1)
    first = np.searchsorted(cell, np.arange(len(at) + 1))
    out, cut = np.tile(np.eye(3), (len(at), 1, 1)), np.zeros(len(at), dtype=bool)
    for kind in np.unique(count, axis=0):
        same = np.flatnonzero(np.all(count == kind, axis=1))
        parts = kind + 1
        for block in np.array_split(same, same.size * parts.prod() // BLOCK + 1):
            if not block.size:
                continue
            line = [np.concatenate([lo[block, d, None], faces[d][block, :kind[d]], hi[block, d, None]],
                                   axis=1) for d in range(3)]
            grid = np.stack(np.meshgrid(*(np.arange(n) for n in parts), indexing="ij"), -1).reshape(-1, 3)
            low = np.stack([line[d][:, grid[:, d]] for d in range(3)], axis=-1).reshape(-1, 3)
            high = np.stack([line[d][:, grid[:, d] + 1] for d in range(3)], axis=-1).reshape(-1, 3)
            # every layer that meets a cell is asked about all of its parts
            n_of = first[block + 1] - first[block]
            own = np.repeat(np.arange(block.size), n_of)
            entry = np.arange(own.size) - np.repeat(np.cumsum(n_of) - n_of, n_of) + np.repeat(first[block],
                                                                                               n_of)
            k = len(grid)
            part = (own[:, None] * k + np.arange(k)).reshape(-1)
            value, slanted, mixed = _parts(layers, part, np.repeat(layer[entry], k), low, high, lat.axis, eps)
            each = value[:, 0, 0].reshape(block.size, k)
            several = mixed.reshape(block.size, k).any(axis=1) | (np.ptp(each, axis=1) > 1e-9 * each[:, 0])
            out[block] = _joined(value.reshape(block.size, *parts, 3, 3), [np.diff(x, axis=1) for x in line])
            cut[block] = slanted.reshape(block.size, k).any(axis=1) | (several & ~more[block])
    return out, cut


def _meeting(lat: Lattice, layers: list, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The pairs of a cell of ``at`` and a layer whose bounds meet, ordered by the cell."""
    number = np.full(lat.shape, -1, dtype=np.int32)
    number[tuple(at.T)] = np.arange(len(at))
    cell, layer = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)]
    for s, one in enumerate(layers):
        here = number[lat.window(one.shape.lo, one.shape.hi)]
        here = here[here >= 0]
        cell.append(here.astype(np.int64))
        layer.append(np.full(here.size, s, dtype=np.int64))
    cell, layer = np.concatenate(cell), np.concatenate(layer)
    order = np.lexsort((layer, cell))
    return cell[order], layer[order]


def _faces(layers: list, cell, layer, lo, hi, d: int) -> tuple[np.ndarray, np.ndarray]:
    """``(n, MAX_FACES)``: where flat faces across the axis ``d`` cross the cells, in increasing order,
    filled up with inf; and whether there are more of them."""
    none = np.full((len(layers), 2), np.nan)
    for s, one in enumerate(layers):
        if one.shape.flat_box is not None:
            none[s] = one.shape.flat_box[0][d], one.shape.flat_box[1][d]
    at, where = np.repeat(cell, 2), none[layer].reshape(-1)
    tol = 1e-6 * (hi[at, d] - lo[at, d])
    inside = (where > lo[at, d] + tol) & (where < hi[at, d] - tol)
    at, where, tol = at[inside], where[inside], tol[inside]
    order = np.lexsort((where, at))
    at, where, tol = at[order], where[order], tol[order]
    new = np.ones(at.size, dtype=bool)
    new[1:] = (at[1:] != at[:-1]) | (where[1:] - where[:-1] > tol[1:])
    at, where = at[new], where[new]
    rank = np.arange(at.size) - np.searchsorted(at, at)
    out = np.full((len(lo), MAX_FACES), np.inf)
    keep = rank < MAX_FACES
    out[at[keep], rank[keep]] = where[keep]
    return out, np.bincount(at, minlength=len(lo)) > MAX_FACES


def _parts(layers: list, part, layer, lo, hi, axis: int, eps) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The tensors of boxes ``[lo, hi]`` that no flat face crosses, whether a slanted surface does, and
    whether they hold more than one medium. ``part`` and ``layer`` are the pairs of a box and a layer that
    may meet."""
    u, v = transverse(axis)
    size = 0.5 * (hi - lo)
    vol = Volumes(axis, 0.5 * (lo + hi), size[:, axis], size[:, [u, v]], size[:, [u, v]], cell=True)
    base = np.zeros(len(lo), dtype=np.int64)                  # the medium under what cuts a box
    filled = np.zeros(len(lo), dtype=bool)
    found = []
    order = np.argsort(layer, kind="stable")
    part, layer = part[order], layer[order]
    ends = np.r_[np.flatnonzero(np.diff(layer)) + 1, layer.size]
    for stop, start in zip(ends[::-1], np.r_[0, ends[:-1]][::-1]):
        if stop == start:
            continue
        s, here = int(layer[start]), part[start:stop]
        here = here[~filled[here]]
        if not here.size:
            continue
        f, dyads = layers[s].shape.slopes(vol.take(here))
        full = f >= 1 - TOL
        base[here[full]], filled[here[full]] = layers[s].medium, True
        some = (f > TOL) & ~full
        found.append((here[some], np.full(np.count_nonzero(some), s), f[some], dyads[some]))
    mean, inverse = eps[base], 1.0 / eps[base]
    square = np.zeros((len(lo), 3, 3))
    if found:
        at, s, f, dyads = (np.concatenate(x) for x in zip(*found))
        order = np.lexsort((s, at))
        at, s, f, dyads = at[order], s[order], f[order], dyads[order]
        medium = np.array([one.medium for one in layers])
        parts, first, count = np.unique(at, return_index=True, return_counts=True)
        one = count == 1
        p, e = parts[one], first[one]
        for out, values in ((mean, eps), (inverse, 1.0 / eps)):
            out[p] = (1.0 - f[e]) * values[base[p]] + f[e] * values[medium[s[e]]]
        square[p] = dyads[e]
        for k in np.unique(count[~one]):
            sel = count == k
            entry = first[sel][:, None] + np.arange(k)
            for block in np.array_split(np.arange(len(entry)), len(entry) // 4000 + 1):
                if block.size:
                    p, e = parts[sel][block], entry[block]
                    mean[p], inverse[p], square[p] = _several(vol.take(p), layers, s[e], f[e], dyads[e],
                                                              base[p], medium, eps)
    off = np.abs(square[:, [0, 0, 1], [1, 2, 2]]).max(axis=1)
    mixed = np.abs(mean * inverse - 1.0) > 1e-9
    return mean[:, None, None] * np.eye(3) + (1.0 / inverse - mean)[:, None, None] * square, (
        mixed & (off > 1e-6)), mixed


def _several(vol: Volumes, layers: list, stack, f, dyads, base, medium, eps):
    """``(mean, mean of the inverse, n n^T)`` of boxes that several shapes cut, by points. ``stack``
    ``(n, k)`` are the shapes, ``f`` and ``dyads`` what each of them has by itself. Shapes of one medium
    that follow each other count as one body, without a surface in between."""
    points, weight = raster.sample_points(vol)
    k = stack.shape[1]
    hit = np.zeros((k,) + weight.shape, dtype=bool)
    for j in range(k):
        for s in np.unique(stack[:, j]):
            rows = np.flatnonzero(stack[:, j] == s)
            hit[j, rows] = layers[s].shape.inside(*np.moveaxis(points[rows], -1, 0))
    value = np.repeat(eps[base][:, None], weight.shape[1], axis=1)
    for j in range(k):
        value = np.where(hit[j], eps[medium[stack[:, j]]][:, None], value)
    mean, inverse = np.sum(weight * value, axis=1), np.sum(weight / value, axis=1)
    f, dyads = f.copy(), dyads.copy()
    for j in range(k - 2, -1, -1):                            # a body takes in the piece listed after it
        joined = np.flatnonzero(medium[stack[:, j]] == medium[stack[:, j + 1]])
        if joined.size:
            hit[j, joined] |= hit[j + 1, joined]
            inside = hit[j, joined].astype(np.float64)
            f[joined, j], f[joined, j + 1] = np.sum(weight[joined] * inside, axis=1), 0.0
            dyads[joined, j] = _dyads(_slope(points[joined], weight[joined], inside))
    share = f * (1.0 - f)
    total = share.sum(axis=1)
    return mean, inverse, (np.einsum("nk,nkab->nab", share, dyads)
                           / np.where(total > 0, total, 1.0)[:, None, None])


def _slope(points, weight, inside) -> np.ndarray:
    """``(n, 3)``: the slope of the linear function that fits a body best at the points of every box."""
    rel = points - np.sum(weight[..., None] * points, axis=1, keepdims=True)
    size = np.abs(rel).max(axis=1, keepdims=True)
    rel = rel / size
    spread = np.einsum("np,npa,npb->nab", weight, rel, rel)
    moment = np.sum((weight * inside)[..., None] * rel, axis=1)
    return np.linalg.solve(spread, moment[..., None])[..., 0] / size[:, 0]


# ---------------------------------------------------------------------------------------------
# The couplings between the edges
# ---------------------------------------------------------------------------------------------

def neighbours(at: np.ndarray, comp: int, tables: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The eight edges of the other two directions around the edges ``at`` ``(n, 3)`` of component
    ``comp``, in the order of ``kernels/tensor.cu``: for either direction ``b``, lowest first, the four
    with ``comp`` at 0 and +1 and, within that, ``b`` at 0 and -1.

    Args:
        tables: per axis ``nxt``, ``prv`` and their masks ``mnx``, ``mpv``
            (:meth:`openem.grid.Axis.index_tables`).

    Returns:
        ``(8,)`` the directions, ``(n, 8, 3)`` the cells, and ``(n, 8)`` whether there is such an edge, or
        its image in a wall, at all.
    """
    others = [b for b in range(3) if b != comp]
    where = np.repeat(at[:, None, :], 8, axis=1)
    there = np.ones((len(at), 8), dtype=bool)
    for i, b in enumerate(others):
        for ahead in (0, 1):
            for back in (0, 1):
                j = 4 * i + 2 * ahead + back
                if ahead:
                    there[:, j] &= tables[comp]["mnx"][at[:, comp]] != 0
                    where[:, j, comp] = tables[comp]["nxt"][at[:, comp]]
                if back:
                    there[:, j] &= tables[b]["mpv"][at[:, b]] != 0
                    where[:, j, b] = tables[b]["prv"][at[:, b]]
    return np.repeat(others, 4), where, there


def couple(rows: list[Rows], diagonal, axes: list, bloch=(0.0, 0.0, 0.0), barred=None):
    """The entries of the update of the cells in ``rows``, one :class:`Rows` per component.

    Args:
        diagonal: ``diagonal(comp, cells)`` gives ``K_pp``.
        axes: the three :class:`openem.grid.Axis` of the grid.
        bloch: the Bloch vector, as :meth:`openem.grid.Axis.index_tables` takes it.
        barred: ``barred(comp, cells)`` says which edges take no part (they hold a conductor, a lossy or
            a dispersive medium, or lie in an absorber).

    Returns:
        ``(comp, cell, own, near)``: ``(m,)``, ``(m,)``, ``(m,)`` and ``(m, 8)``, with ``own`` the diagonal
        elements and ``near`` the couplings to the :func:`neighbours`. The edges that only neighbours couple
        to are in it as well.
    """
    shape = tuple(a.n for a in axes)
    tables = [a.index_tables(bloch_k=float(k)) if k else a.index_tables() for a, k in zip(axes, bloch)]
    step, dual = [a.dl for a in axes], [a.dl_dual for a in axes]
    mirror = [a.boundary_lo == "PMCBoundary" or a.boundary_lo.startswith("Symmetry") for a in axes]

    def volume(comp, at):
        out = np.ones(at.shape[:-1])
        for d in range(3):
            out = out * (step if d == comp else dual)[d][at[..., d]]
        return out

    def element(comp, flat, other):
        """The off-diagonal element between ``comp`` and ``other`` at cells of ``comp``."""
        held = rows[comp].cells
        pos = np.minimum(np.searchsorted(held, flat), max(held.size - 1, 0))
        return (np.where(held[pos] == flat, rows[comp].row[pos, other], 0.0) if held.size
                else np.zeros(np.shape(flat)))

    barred = barred or (lambda comp, cells: np.zeros(np.shape(cells), dtype=bool))
    size = int(np.prod(shape))
    members = []
    for c in range(3):                                        # the edges that couple, and those around them
        at = np.stack(np.unravel_index(rows[c].cells, shape), axis=1)
        other, where, there = neighbours(at, c, tables)
        flat = np.ravel_multi_index(tuple(np.moveaxis(where, -1, 0)), shape)
        members += [c * size + rows[c].cells, (other * size + flat)[there]]
    members = np.unique(np.concatenate(members))
    comp, cell = members // size, members % size
    own, near = np.empty(members.size), np.zeros((members.size, 8))
    partner = np.full((members.size, 8), -1, dtype=np.int64)
    for c in range(3):
        mine = np.flatnonzero(comp == c)
        if not mine.size:
            continue
        flat = cell[mine]
        at = np.stack(np.unravel_index(flat, shape), axis=1)
        own[mine] = diagonal(c, flat)
        other, where, there = neighbours(at, c, tables)
        v_p, out_p = volume(c, at), barred(c, flat)
        for j, b in enumerate(other):
            q = np.ravel_multi_index(tuple(where[:, j].T), shape)
            there_j = there[:, j] & ~out_p & ~barred(b, q)
            # the image in a wall: the element between two directions, one of them across it, changes sign
            turned = np.where(mirror[b] & (j % 2 == 1) & (at[:, b] == 0), -1.0, 1.0)
            v_q = volume(b, where[:, j])
            value = (v_p * element(c, flat, b) + turned * v_q * element(b, q, c)) / (8.0 * v_p)
            near[mine, j] = np.where(there_j, value, 0.0)
            partner[mine, j] = np.searchsorted(members, b * size + q)
    partner = np.where(near != 0, partner, np.arange(members.size)[:, None])
    weight = np.concatenate([volume(c, np.stack(np.unravel_index(cell[comp == c], shape), axis=1))
                             for c in range(3)])
    near *= _held_back(own, near, partner, weight)
    keep = np.any(near != 0, axis=1)
    keep[partner[near != 0]] = True
    return comp[keep].astype(np.int32), cell[keep], own[keep], near[keep]


def _held_back(own, near, partner, weight) -> np.ndarray:
    """``(m, 8)`` factors up to 1 that keep K positive.

    In the variables ``sqrt(V_p / K_pp) E_p`` the scheme has the symmetric matrix 1 + M with ``M_pq = K_pq
    sqrt(V_p / (V_q K_pp K_qq))``; it is positive where the sizes of every row of M add up to less than 1
    (Gershgorin). A pair gets the smaller of the factors that its two edges ask for."""
    scaled = np.abs(near) * np.sqrt(weight[:, None] / (weight[partner] * own[:, None] * own[partner]))
    total = scaled.sum(axis=1)
    factor = np.minimum(1.0, MARGIN / np.where(total > 0, total, 1.0))
    return np.minimum(factor[:, None], factor[partner])
