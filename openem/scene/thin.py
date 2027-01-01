# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Layers that are thinner than the cells they lie in, which the grid holds with a wrong strength.

The permittivity and the conductivity at a place of the grid are means around it that give the middle of a
cell more weight than its ends. That suits a surface that passes through the cell. Of a layer ``t`` cells
thick, whose middle lies ``x`` cells from the nearest grid line across it, the grid holds (both measured)

- ``1.5 (1 - 4 x^2 - t^2 / 3)`` times the ``(eps - 1) d`` and the ``sigma d`` for a field along the layer, and
- ``12 x^2 + t^2`` times the ``(1 - 1/eps) d`` for a field across it,

as long as the layer does not reach the middle of the cell. Over all the places that a layer can have the mean
of both is 1, but not in any one of them: on a grid line, where a mesh generator puts a thin layer, a field
along it sees 1.5 times the layer and a field across it nothing. From ``t = 1`` on both are 1 everywhere."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from openem.scene.poles import is_pec_like

#: A layer this much thinner than its cell counts as thinner: lines are placed with rounding.
LESS = 0.99
#: So many parts of a group are looked at one by one; of a larger group only the whole.
PARTS = 200
#: So many layers are named in the log; of the others their number.
NAMED = 5


class Thin(NamedTuple):
    """A layer that the grid does not resolve: its structure, the axis across it, its thickness and the
    cell there in um."""
    index: int
    axis: int
    thickness: float
    cell: float


def _parts(geometry) -> list:
    """The parts of a group of geometries, or the geometry itself."""
    inner = getattr(geometry, "geometries", None)            # a group
    if inner is None or len(inner) > PARTS:
        return [geometry]
    return [p for g in inner for p in _parts(g)]


def _surface_only(medium) -> bool:
    """A conductor without a field inside, and a sheet, which fills the cells around it by itself."""
    kinds = {c.__name__ for c in type(medium).__mro__}
    return is_pec_like(medium) or bool(kinds & {"Medium2D", "PMCMedium"}) or (
        "LossyMetalMedium" in kinds and not getattr(medium, "penetrable", False))


def layers(sim, lines=None) -> list[Thin]:
    """The structures of ``sim`` with a part that is thinner than the cells across it, each of them once, by
    its thinnest part against the cell. A body that is not in line with the axes counts with its box.

    Args:
        sim: A simulation.
        lines: The grid lines along x, y and z in um; those of ``sim`` by default."""
    lines = [np.asarray(v, dtype=float) for v in (lines or [sim.grid.boundaries.to_dict[a] for a in "xyz"])]
    found, boxes = [], np.zeros((len(sim.structures), 2, 3))
    for index, s in enumerate(sim.structures):
        low, high = boxes[index] = s.geometry.bounds
        before = (np.minimum(boxes[:index, 1], high) > np.maximum(boxes[:index, 0], low)).all(axis=1)
        # what fills a place with the medium that is there already changes nothing
        nothing = s.medium == sim.medium and not before.any()
        if nothing or _surface_only(s.medium):
            continue
        worst = None
        for part in _parts(s.geometry):
            low, high = np.array(part.bounds, dtype=float)
            for axis, at in enumerate(lines):
                if len(at) < 3 or high[axis] <= max(low[axis], at[0]) or low[axis] >= at[-1]:
                    continue                                 # a flat domain, or nothing within it
                first = np.searchsorted(at, low[axis], side="right") - 1
                last = np.searchsorted(at, high[axis], side="left")
                cell = float(np.diff(at[max(first, 0):last + 1]).max())
                thick = float(high[axis] - low[axis])
                if thick < LESS * cell and (worst is None or thick / cell < worst.thickness / worst.cell):
                    worst = Thin(index, axis, thick, cell)
        if worst:
            found.append(worst)
    return found


def effect(sim) -> str:
    """What the grid makes of such a layer, by the averaging of ``sim``."""
    spec = getattr(sim, "subpixel", True)
    dielectric = spec if isinstance(spec, bool) else type(spec.dielectric).__name__
    if dielectric in (False, "Staircasing"):
        return "it fills whole cells or none at all"
    if dielectric == "VolumetricAveraging":
        return "by its place in the cell it counts 0 to 1.5 times for a field along it"
    return ("by its place in the cell its permittivity and conductivity count 0 to 1.5 times for a field "
            "along it and 0 to 3 times for one across it; on a grid line 1.5 times and not at all")


def say(sim) -> str:
    """A sentence for the log on the layers that the grid of ``sim`` does not resolve, empty without any."""
    found = layers(sim)
    if not found:
        return ""
    names = [f"{sim.structures[t.index].name or f'structure {t.index}'} ({t.thickness:.4g} um along "
             f"{'xyz'[t.axis]}, in cells of {t.cell:.4g} um)" for t in found[:NAMED]]
    more = f" and {len(found) - NAMED} more" if len(found) > NAMED else ""
    return (f"thinner than the cells across them: {', '.join(names)}{more}. The grid does not hold such a "
            f"layer with its own strength: {effect(sim)}. Give it cells no larger than its thickness, with a "
            "finer grid there, or make a resistive film a Medium2D")
