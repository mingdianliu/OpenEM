# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Perfect magnetic conductors (``PMCMedium``): the H components inside them are held at zero.

They are staircased like perfect electric conductors: a component of H belongs to the conductor when
its position lies in it. On the surface itself the components along the surface are zero and the one
that points out of it is not. Of a wall that lies on a plane of grid lines, the H along it is half a
cell inside, so the wall that a wave meets is there. The E of the cells sees the media as they would
be without the conductor; inside, where no H drives it, it stays zero.

The solver has one correction of H after the plain update already, that of the faces which are partly
in an electric conductor (:class:`openem.model.Conformal`). A face that takes no field however large
the curl of E around it is one whose part outside is infinite, and that is how these are written.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from openem.model import Conformal, Permeability
from openem.scene._util import yee_coords
from openem.scene.kinds import is_a, name_of, pinned_grid
from openem.scene.media import _assert_same_grid

if TYPE_CHECKING:
    import tidy3d as td


def _is_pmc(medium) -> bool:
    return name_of(medium) == "PMCMedium"


def take_out(sim: td.Simulation) -> tuple:
    """``(simulation without its magnetic conductors, their H components)``: per component the flat
    indices of the cells. The simulation comes back as it is, with None, when it has none."""
    if _is_pmc(sim.medium):
        raise NotImplementedError("a perfect magnetic conductor cannot be the background medium: "
                                  "there would be no field anywhere")
    if not any(_is_pmc(st.medium) for st in sim.structures):
        return sim, None
    _refuse_in_mode_planes(sim)
    held = []
    for axis, comp in enumerate("xyz"):
        at = yee_coords(sim, comp, magnetic=True, meters=False)
        # On a surface that the component points out of, one of the two places just before and
        # just behind it is outside
        step = 1e-3 * float(np.min(np.diff(getattr(sim.grid.boundaries, comp))))
        inside = [_within(sim, [r + side * step * (a == axis) for a, r in enumerate(at)])
                  for side in (-1, 1)]
        held.append(np.flatnonzero(inside[0] & inside[1]))
    rest = sim.updated_copy(structures=[st for st in sim.structures if not _is_pmc(st.medium)],
                            grid_spec=pinned_grid(sim))
    _assert_same_grid(sim, rest, "taking out the magnetic conductors")
    return rest, held


def _within(sim: td.Simulation, at: list) -> np.ndarray:
    """Whether the points of a grid lie in a magnetic conductor that nothing listed later fills."""
    at = np.meshgrid(*at, indexing="ij")
    free, inside = np.ones(at[0].shape, dtype=bool), np.zeros(at[0].shape, dtype=bool)
    for st in reversed(sim.scene.sorted_structures):
        here = free & np.asarray(st.geometry.inside(*at), dtype=bool)
        free &= ~here
        if _is_pmc(st.medium):
            inside |= here
    return inside


def _refuse_in_mode_planes(sim: td.Simulation) -> None:
    """The modes of a cross-section are worked out from its permittivity alone."""
    planes = [*(s for s in sim.sources if is_a(s, "ModeSource")),
              *(m for m in sim.monitors if is_a(m, "AbstractModeMonitor", "ModeMonitor"))]
    for st in sim.structures:
        if not _is_pmc(st.medium):
            continue
        low, high = st.geometry.bounds
        for plane in planes:
            lo, hi = plane.bounds
            if all(low[a] <= hi[a] and lo[a] <= high[a] for a in range(3)):
                raise NotImplementedError(
                    f"a perfect magnetic conductor reaches into the plane of the {type(plane).__name__} "
                    f"{plane.name!r}, whose modes would not know of it: not supported yet")


def without(table: Permeability | None, held: list | None, shape: tuple) -> Permeability | None:
    """The media with a permeability less the H components in the magnetic conductors, which stay zero."""
    if table is None or held is None:
        return table
    size = int(np.prod(shape))
    gone = np.concatenate([c * size + cells for c, cells in enumerate(held)])
    keep = ~np.isin(table.comp.astype(np.int64) * size + table.cell, gone)
    return table.taken(keep)


def faces(held: list | None, cut: Conformal | None) -> Conformal | None:
    """The table ``cut`` of the faces partly in electric conductors with those H components
    added."""
    if held is None or not any(cells.size for cells in held):
        return cut
    comp = np.repeat(np.arange(3, dtype=np.int32), [cells.size for cells in held])
    cell = np.concatenate(held)
    none = np.zeros(0)
    if cut is None:
        cut = Conformal(none.astype(np.int32), none.astype(np.int64), none,
                        none.astype(np.int32), none.astype(np.int64), none)
    size = 1 + max(int(cell.max()), int(cut.face_cell.max(initial=0)))
    keep = ~np.isin(cut.face_comp.astype(np.int64) * size + cut.face_cell,
                    comp.astype(np.int64) * size + cell)
    return Conformal(cut.edge_comp, cut.edge_cell, cut.edge_part,
                     np.concatenate([cut.face_comp[keep], comp]),
                     np.concatenate([cut.face_cell[keep], cell]),
                     np.concatenate([cut.face_part[keep], np.full(cell.size, np.inf)]), cut.limited)
