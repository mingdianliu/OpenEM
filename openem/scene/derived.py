# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Monitors whose data are worked out from the fields that other monitors record.

:func:`recorded` gives the ``FieldMonitor`` s that the solver runs with in place of such a monitor;
:mod:`openem.nb.derived` turns what they recorded into the data:

- the overlap with a beam (GaussianOverlapMonitor, AstigmaticGaussianOverlapMonitor,
  ThinLensOverlapMonitor) needs the fields on its plane;
- a cloud of points (PointCloudFieldMonitor, DipoleEmissionMonitor) needs those around its points,
  in as many boxes as the points fall into;
- the media at given places (MediumMonitor, PointCloudPermittivityMonitor) need no field at all.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from openem.model import MODE_PLANE_SUFFIX
from openem.scene.kinds import is_a, library

if TYPE_CHECKING:
    import tidy3d as td

OVERLAPS = ("GaussianOverlapMonitor", "AstigmaticGaussianOverlapMonitor", "ThinLensOverlapMonitor")
CLOUDS = ("PointCloudFieldMonitor", "DipoleEmissionMonitor")
MEDIA = ("MediumMonitor", "PointCloudPermittivityMonitor")

#: A box of points is divided while it holds more than this many cells for each of its points
CELLS_PER_POINT = 500


def is_derived(mon) -> bool:
    return is_a(mon, *OVERLAPS, *CLOUDS, *MEDIA)


def recorded(sim: td.Simulation, mon) -> list:
    """The monitors to run with in place of ``mon``."""
    lib = library(mon)
    if is_a(mon, *OVERLAPS):
        return [lib.FieldMonitor(center=mon.center, size=mon.size, freqs=mon.freqs, colocate=True,
                                 apodization=mon.apodization, name=mon.name + MODE_PLANE_SUFFIX)]
    if is_a(mon, *CLOUDS):
        at = points(mon)
        return [lib.FieldMonitor(center=0.5 * (low + high), size=high - low, freqs=mon.freqs,
                                 colocate=False, apodization=mon.apodization, name=name)
                for name, _, low, high in boxes(sim, mon.name, at)]
    return []


def points(mon) -> np.ndarray:
    """``(n, 3)`` the points of a cloud (um)."""
    at = mon.points
    return np.asarray(getattr(at, "values", at), dtype=np.float64).reshape(-1, 3)


def boxes(sim: td.Simulation, name: str, at: np.ndarray) -> list[tuple]:
    """The boxes that hold the points ``at``: ``(name, which points, lower corner, upper
    corner)`` of each. A box is divided across its longest side while it is mostly empty. Next to
    the end of a periodic axis it reaches from end to end, because the field on the other side of
    the end is that of the other end."""
    lines = [np.asarray(getattr(sim.grid.boundaries, a), dtype=np.float64) for a in "xyz"]
    out, todo = [], [np.arange(len(at))]
    while todo:
        which = todo.pop()
        low, high = at[which].min(axis=0), at[which].max(axis=0)
        first = [np.searchsorted(e, v, side="right") for e, v in zip(lines, low)]
        last = [np.searchsorted(e, v, side="right") for e, v in zip(lines, high)]
        cells = [int(b) - int(a) + 5 for a, b in zip(first, last)]
        if len(which) > 1 and np.prod(cells, dtype=float) > CELLS_PER_POINT * len(which):
            axis = int(np.argmax([c if h > lo else 0 for c, h, lo in zip(cells, high, low)]))
            if high[axis] > low[axis]:
                left = at[which, axis] <= 0.5 * (low[axis] + high[axis])
                todo += [which[~left], which[left]]
                continue
        for a, e in enumerate(lines):
            if _is_periodic(sim, a) and (low[a] < e[1] or high[a] > e[-2]):
                low[a], high[a] = e[0], e[-1]
        out.append((f"{name}__points_{len(out)}", which, low, high))
    return out


def _is_periodic(sim: td.Simulation, axis: int) -> bool:
    return is_a(getattr(sim.boundary_spec, "xyz"[axis]).plus, "Periodic", "BlochBoundary")
