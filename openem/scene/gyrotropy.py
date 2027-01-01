# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Ferrites: the cells whose magnetization precesses, and the H components it acts on.

The magnetization ``M`` of a saturated ferrite (:class:`openem.em.Ferrite`) has its two components across the
static field at the middle of the cells, while every component of B and H lies on a face of them. With ``A``
the mean of the two faces of a cell, ``f`` the part of a cell that is ferrite and ``A^T`` the mean over the
volume of a face of the cells on its two sides,

    B = H + A^T f M,        dM/dt = b x (w0 M - wm (A B - N M) + a dM/dt) .

``A B - N M`` is the H inside the ferrite. ``N`` is 1 in a full cell. In one that a surface cuts, B runs on
across the surface, so N is 1 for the component along its normal; H runs on along it, where the mean B is
``H + f M``, so N is f for the others.

One step, at the end of that of H. The update has added to H what it adds to B. So B is known at both ends
of the step, and M follows in every cell on its own, from two equations taken in the middle of the step;
then H is B less the new M. Both ``H = B - A^T f M`` and ``A B - N M`` are slopes of one energy,

    |B|^2 / 2 - (f A B) . M + f (N + w0 / wm) |M|^2 / 2 >= |H|^2 / 2,

which the step keeps, but for what the damping takes. So the time step is that of empty space.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from openem.grid import Grid, ravel_cells
from openem.model import Conformal, Gyrotropy, Permeability
from openem.scene import boundaries
from openem.units import UM

if TYPE_CHECKING:
    import tidy3d as td

#: Samples along each edge of a cell for the part of it that is ferrite
SAMPLES = 6


def is_gyrotropic(medium) -> bool:
    return type(getattr(medium, "permeability", None)).__name__ == "Ferrite"


def any_gyrotropic(sim: td.Simulation) -> bool:
    return is_gyrotropic(sim.medium) or any(is_gyrotropic(st.medium) for st in sim.structures)


def _filled(sim: td.Simulation, grid: Grid, ferrites: list) -> dict:
    """``{number of the ferrite: part of every cell that it fills, (nx, ny, nz)}``."""
    edges = [np.asarray(axis.edges, dtype=np.float64) / UM for axis in grid.axes]
    at = [(x[:-1, None] + np.diff(x)[:, None] * (np.arange(SAMPLES) + 0.5) / SAMPLES).ravel() for x in edges]
    number = [ferrites.index(st.medium.permeability) if is_gyrotropic(st.medium) else -1
              for st in sim.structures]
    start = ferrites.index(sim.medium.permeability) if is_gyrotropic(sim.medium) else -1
    out = {n: np.zeros(grid.shape) for n in range(len(ferrites))}
    for k in range(grid.shape[2]):                         # a layer of cells at a time, for the memory
        z = at[2][k * SAMPLES:(k + 1) * SAMPLES]
        held = np.full((at[0].size, at[1].size, SAMPLES), start, dtype=np.int16)
        for n, st in zip(number, sim.structures):
            low, high = st.geometry.bounds
            window = [slice(*np.searchsorted(x, (lo, hi))) for x, lo, hi in zip((*at[:2], z), low, high)]
            if any(w.stop <= w.start for w in window):
                continue
            inside = st.geometry.inside_meshgrid(*(x[w] for x, w in zip((*at[:2], z), window)))
            held[tuple(window)][inside] = n
        for n, fill in out.items():
            hits = (held == n).reshape(grid.shape[0], SAMPLES, grid.shape[1], SAMPLES * SAMPLES)
            fill[:, :, k] = hits.mean(axis=(1, 3))
    return out


def _inner(fill: np.ndarray, grid: Grid) -> np.ndarray:
    """``N`` of every cell along x, y and z: ``f + (1 - f) n^2``, with the normal n from the slope of f."""
    slope = np.stack([np.gradient(fill, axis.centers, axis=a) if axis.n > 1 else np.zeros_like(fill)
                      for a, axis in enumerate(grid.axes)])
    size = np.sum(slope ** 2, axis=0)
    return fill + (1 - fill) * slope ** 2 / np.where(size > 0, size, 1.0)


def build(sim: td.Simulation, grid: Grid) -> Gyrotropy | None:
    """The table of the cells with a ferrite and of the H components around them."""
    if not any_gyrotropic(sim):
        return None
    ferrites = []
    for medium in (sim.medium, *(st.medium for st in sim.structures)):
        if is_gyrotropic(medium) and medium.permeability not in ferrites:
            ferrites.append(medium.permeability)
    size = int(np.prod(grid.shape))
    rates, inner, keys, slots, weights, count = [], [], [], [], [], 0
    for n, fill in _filled(sim, grid, ferrites).items():
        cells = np.stack(np.nonzero(fill))
        if not cells.shape[1]:
            continue
        part, axis = fill[tuple(cells)], ferrites[n].axis
        rates.append(np.repeat(np.array(ferrites[n].rates())[:, None], part.size, axis=1))
        both, own = ((axis + 1) % 3, (axis + 2) % 3), []
        inner.append(_inner(fill, grid)[(slice(None), *cells)][list(both)].T)
        for d, across in enumerate(both):
            x = grid.axes[across]
            for step in (0, 1):                            # the face below the cell and the one above
                face = cells.copy()
                face[across] += step
                there = face[across] < x.n
                if x.is_periodic:
                    face[across] %= x.n
                    there[:] = True
                face = np.where(there, face, 0)
                own.append(np.where(there, across * size + ravel_cells(*face, grid.shape), -1))
                slots.append(2 * (count + np.arange(part.size)) + d)
                weights.append(part * np.asarray(x.dl)[cells[across]] / (2 * x.dl_dual[face[across]]))
        keys.append(np.stack(own, axis=1))
        count += part.size
    if not count:
        return None
    each = np.concatenate([k.T.ravel() for k in keys])
    slots, weights = np.concatenate(slots), np.concatenate(weights)
    faces = np.unique(each[each >= 0])
    used = np.flatnonzero(each >= 0)
    order = used[np.argsort(each[used], kind="stable")]
    place = np.concatenate([np.where(k >= 0, np.searchsorted(faces, k), -1) for k in keys])
    ofs = np.searchsorted(each[order], np.append(faces, 3 * size))
    w0, wm, a = np.concatenate(rates, axis=1)
    return Gyrotropy(w0=w0, wm=wm, damping=a, inner=np.concatenate(inner), faces=place.astype(np.int32),
                     comp=(faces // size).astype(np.int32), cell=faces % size, ofs=ofs.astype(np.int32),
                     slot=slots[order].astype(np.int32), weight=weights[order])


def check(sim: td.Simulation, grid: Grid, table: Gyrotropy | None, magnets: Permeability | None,
          cut: Conformal | None) -> None:
    """Refuse what the step of a ferrite does not go together with."""
    if table is None:
        return

    def refuse(what: str, instead: str) -> None:
        raise NotImplementedError(f"a ferrite {what} is not supported yet: {instead}")

    size = int(np.prod(grid.shape))
    mine = table.comp.astype(np.int64) * size + table.cell
    if magnets is not None and np.isin(magnets.comp.astype(np.int64) * size + magnets.cell, mine).any():
        refuse("that touches another medium with a permeability", "leave a cell between the two")
    if any(boundaries.bloch_vector(sim)):
        refuse("together with a phase from one period to the next (Bloch boundaries)", "take periodic ones")
    if (cut is not None and cut.n_face
            and np.isin(cut.face_comp.astype(np.int64) * size + cut.face_cell, mine).any()):
        refuse("at a magnetic conductor, or at the round or slanted surface of an electric one with the "
               "conformal treatment", "let the conductor end on grid lines there, or leave the treatment out")
    media = (sim.medium, *(st.medium for st in sim.structures))
    ferrites = [m.permeability for m in media if is_gyrotropic(m)]
    if any(sim.symmetry[a] for a in range(3) if any(f.axis != a for f in ferrites)):
        refuse("in a simulation with a symmetry plane along its static field",
               "a mirror turns that field round, so simulate the whole domain")
    for axis, x in enumerate(grid.axes):
        if "PMCBoundary" in (x.boundary_lo, x.boundary_hi):
            refuse("with a magnetic wall around the simulation", "take another boundary")
