# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The cells that a slanted or curved surface cuts, with their whole permittivity tensor in the update
(:mod:`openem.slanted`), where ``OPENEM_AVERAGING=tensor`` asks for it. The cells that flat faces cut take
their diagonal from there too.

It holds for surfaces between lossless dielectrics that are the same in every direction. An edge in a
conductor, in a lossy, dispersive or time-varying medium or in an absorbing layer that works by a
conductivity keeps the diagonal rule.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from openem import knobs, slanted
from openem.model import TensorEps
from openem.scene import boundaries, geometry, media
from openem.scene._util import COORD_KEYS, E_KEYS

if TYPE_CHECKING:
    import tidy3d as td

__all__ = ["entries", "wanted"]


def wanted(sim: td.Simulation) -> bool:
    """Whether the whole tensor is asked for and ``sim`` has its dielectrics averaged that way."""
    choice = knobs.env("AVERAGING").strip().lower()
    if choice not in ("diagonal", "tensor"):
        raise ValueError(f"OPENEM_AVERAGING must be diagonal or tensor, not {choice!r}")
    if choice == "diagonal" or not sim.subpixel or not geometry.is_polarized(sim):
        return False
    if media.has_tensor(sim):
        raise NotImplementedError("OPENEM_AVERAGING=tensor together with a fully anisotropic medium is not "
                                  "supported yet")
    if not media.own_averaging(sim, COORD_KEYS[0]):
        raise NotImplementedError("OPENEM_AVERAGING=tensor needs OpenEM's own averaging: set "
                                  "OPENEM_SUBPIXEL=native")
    return True


def entries(sim: td.Simulation, grid, eps: dict, sigma: dict, others: list, pec: dict | None
            ) -> TensorEps | None:
    """The table of the cells that a slanted surface couples to each other, or None without any. ``eps``
    gets the diagonal elements in place. ``others`` are the tables (or None) whose cells have an update
    of their own, each with ``comp`` and ``cell``."""
    key = media.mix_key(sim)
    closed = []                                               # per component: the edges that take no part
    for c, name in enumerate(E_KEYS):
        out = np.zeros(grid.shape, dtype=bool)
        if sigma[name] is not None:
            out |= np.asarray(sigma[name]) != 0
        if pec is not None:
            out.reshape(-1)[pec[name]] = True
        for table in others:
            if table is not None and table.cell.size:
                out.reshape(-1)[table.cell[table.comp == c]] = True
        for ax, first, last in boundaries.lossy_layers(sim, grid):
            out[(slice(None),) * ax + (slice(first, last),)] = True
        closed.append(out.reshape(-1))
    rows = []
    for c, name in enumerate(E_KEYS):
        found = geometry.rows_of(sim, c, key)
        keep = ~closed[c][found.cells]
        rows.append(slanted.Rows(found.cells[keep], found.row[keep]))
        eps[name].reshape(-1)[rows[c].cells] = 1.0 / rows[c].row[:, c]
    if not any(r.cells.size for r in rows):
        return None
    comp, cell, own, near = slanted.couple(
        rows, lambda c, cells: 1.0 / np.real(eps[E_KEYS[c]].reshape(-1)[cells]), grid.axes,
        boundaries.bloch_vector(sim), lambda c, cells: closed[c][cells])
    if not comp.size:
        return None
    full = np.tile(np.eye(3), (comp.size, 1, 1))
    full[np.arange(comp.size), comp, comp] = 1.0 / own
    return TensorEps(comp=comp, cell=cell, eps=full, sigma=np.zeros_like(full), near=near)
