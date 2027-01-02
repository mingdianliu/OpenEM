# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Bodies that end or begin just before an absorbing layer.

From the second grid line before a layer on, every body has the cross-section that it has on that line
(:func:`openem.scene.geometry.clip_lines`). So a guide that is drawn up to the edge of the domain runs on
through the layer. But a body that ends within the last two cells runs on as well, and one that begins there
is not on the grid at all. Conductors without a field inside, lumped elements and ports stay as they are
drawn."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from openem.scene import geometry
from openem.scene.poles import is_pec_like
from openem.scene.thin import _parts, _surface_only

#: A body ends at the edge of the domain when it is no further from it than this part of a cell.
AT = 1e-3
#: So many bodies are named in the log; of the others their number.
NAMED = 5


class End(NamedTuple):
    """A body that the grid does not hold as it is drawn before a layer: its structure, the axis, the side
    (0 low, 1 high), the distance from its end to the layer in cells, how much room is missing in um for three
    of the largest cells along that axis, and whether it is gone there, or else continued."""
    index: int
    axis: int
    side: int
    cells: float
    room: float
    gone: bool


def _sheet(medium) -> bool:
    return type(medium).__name__ == "Medium2D" and not is_pec_like(medium.ss)


def near(sim) -> list[End]:
    """The bodies of ``sim`` that end or begin within two cells of an absorbing layer, once for each side."""
    out, clips = [], geometry.clip_lines(sim)
    if clips == ((None, None),) * 3:
        return out
    lines = [np.asarray(sim.grid.boundaries.to_dict[a], dtype=float) for a in "xyz"]
    boxes = np.array([s.geometry.bounds for s in sim.structures], dtype=float).reshape(-1, 2, 3)
    for index, s in enumerate(sim.structures):
        if _surface_only(s.medium) and not _sheet(s.medium):
            continue
        low, high = boxes[index]
        before = (np.minimum(boxes[:index, 1], high) >= np.maximum(boxes[:index, 0], low)).all(axis=1)
        if s.medium == sim.medium and not before.any():
            continue                                         # the medium that is there already
        for axis, side in np.ndindex(3, 2):
            line, other = clips[axis][side], clips[axis][1 - side]
            if line is None or not 0 < line < lines[axis].size - 1 or (
                    other is not None and (other - line) * (1 - 2 * side) <= 0):
                continue                                     # no layer, or no cell between the two lines
            at, sign = lines[axis], 2 * side - 1
            edge = line + 2 * sign                           # the first line of the layer
            second, first = sign * at[line], sign * at[edge]
            cell, next_cell, found = abs(at[edge] - at[edge - sign]), abs(at[edge - sign] - at[line]), None
            for part in _parts(s.geometry):
                b = np.array(part.bounds, dtype=float)[:, axis] * sign
                start, end = b.min(), b.max()
                gone = start > second
                if (start >= first - AT * cell) or (not gone and not second <= end < first - AT * cell):
                    continue
                free = max(0.0, first - end)
                cells = free / cell if free <= cell else 1 + (free - cell) / next_cell
                this = End(index, axis, side, cells, 3 * np.diff(at).max() - free, bool(gone))
                found = this if found is None or this.cells > found.cells else found
            if found:
                out.append(found)
    return out


def how(t: End, unit: str = "um", k: float = 1.0) -> str:
    """What happens to a body there and what helps, with lengths in ``unit`` of ``k`` um."""
    side = f"{('low', 'high')[t.side]} {'xyz'[t.axis]} side"
    far = f"{t.cells:.2g} cell" + ("" if f"{t.cells:.2g}" == "1" else "s")
    if t.gone:
        what = (f"it lies {far} from the absorbing layer on the {side} and is left out, "
                "because within two cells of a layer the grid has only what comes there from further inside")
        also = ""
    else:
        what = (f"it ends {far} before the absorbing layer on the {side} and is continued "
                "through the layer, as everything is that comes within two cells of one")
        also = ". If it is meant to go on, draw it up to the edge of the domain"
    return (f"{what}. Leave at least three cells of room behind it: move the edge of the domain out by "
            f"{t.room / k:.3g} {unit} or more{also}")


def say(sim) -> str:
    """Sentences for the log on those bodies, empty without any."""
    found = near(sim)
    more = f"; and {len(found) - NAMED} more" if len(found) > NAMED else ""
    return "; ".join(f"{sim.structures[t.index].name or f'structure {t.index}'}: {how(t)}"
                     for t in found[:NAMED]) + more


__all__ = ["End", "how", "near", "say"]
