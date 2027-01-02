# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Bodies that end or begin just before an absorbing layer.

From the second grid line before a layer on, every body has the cross-section that it has on that line
(:func:`openem.scene.geometry.clip_lines`). So a guide that is drawn up to the edge of the domain runs on
through the layer. But a body that ends within the last two cells runs on as well, and one that begins there
is not on the grid at all. Conductors without a field inside, lumped elements and ports stay as they are
drawn.

The lumped elements of a Tidy3D simulation come from its client. Where that averages the permittivity as well,
it treats them like the bodies, and one on the edge of the domain it leaves out in any case. OpenEM takes what
it gives, and says so."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from openem.scene import geometry, subpixel
from openem.scene.kinds import is_own
from openem.scene.poles import is_pec_like
from openem.scene.thin import _parts, _surface_only

#: A body ends at the edge of the domain when it is no further from it than this part of a cell.
AT = 1e-3
#: So many bodies are named in the log; of the others their number.
NAMED = 5


class End(NamedTuple):
    """A body that the grid does not hold as it is drawn before a layer: its place among the structures, or
    among the lumped elements, the axis, the side (0 low, 1 high), the distance from its end to the layer in
    cells, how much room is missing in um for three of the largest cells along that axis, and whether it is
    gone there, or else continued."""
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
    out, lines, layers = [], *_layers(sim)
    if not layers:
        return out
    boxes = np.array([s.geometry.bounds for s in sim.structures], dtype=float).reshape(-1, 2, 3)
    for index, s in enumerate(sim.structures):
        if _surface_only(s.medium) and not _sheet(s.medium):
            continue
        low, high = boxes[index]
        before = (np.minimum(boxes[:index, 1], high) >= np.maximum(boxes[:index, 0], low)).all(axis=1)
        if s.medium == sim.medium and not before.any():
            continue                                         # the medium that is there already
        for axis, side, line in layers:
            found = None
            for part in _parts(s.geometry):
                start, end, second, first, cell = _from_inside(part.bounds, lines[axis], axis, side, line)
                gone = start > second
                if (start >= first - AT * cell) or (not gone and not second <= end < first - AT * cell):
                    continue
                this = _end(index, lines[axis], axis, side, line, end, gone)
                found = this if found is None or this.cells > found.cells else found
            if found:
                out.append(found)
    return out


def elements(sim) -> list[End]:
    """The lumped elements of a Tidy3D simulation that its client does not put where they are drawn, once for
    each side with an absorbing layer."""
    out, found = [], getattr(sim, "lumped_elements", ())
    if is_own(sim) or not found:
        return out
    lines, layers = _layers(sim)
    averaged = bool(sim.subpixel) and subpixel.averaging() == "extras"
    for index, element in enumerate(found):
        for axis, side, line in layers:
            bounds = element.to_geometry().bounds
            start, end, second, first, cell = _from_inside(bounds, lines[axis], axis, side, line)
            if start >= first - AT * cell or (averaged and end >= second):
                out.append(_end(index, lines[axis], axis, side, line, end, start > second))
    return out


def runs_on(sim) -> dict:
    """``{(axis, side): position}`` for every absorbing layer: what lies there or beyond runs on through
    the layer."""
    lines, layers = _layers(sim)
    return {(axis, side): float(lines[axis][line]) for axis, side, line in layers}


def _layers(sim) -> tuple[list, list]:
    """``(lines, layers)``: the grid lines along x, y and z, and ``(axis, side, line)`` for every absorbing
    layer, with the second line before it."""
    lines = [np.asarray(sim.grid.boundaries.to_dict[a], dtype=float) for a in "xyz"]
    clips, out = geometry.clip_lines(sim), []
    for axis, side in np.ndindex(3, 2):
        line, other = clips[axis][side], clips[axis][1 - side]
        if line is not None and 0 < line < lines[axis].size - 1 and (
                other is None or (other - line) * (1 - 2 * side) > 0):
            out.append((axis, side, line))                   # with a cell between the two lines at least
    return lines, out


def _from_inside(bounds, at: np.ndarray, axis: int, side: int, line: int) -> tuple:
    """Positions along ``axis`` that grow towards the layer: where a body starts and ends, the second line
    before the layer and the first line of the layer; and the size of the last cell before it."""
    sign = 2 * side - 1
    b = np.array(bounds, dtype=float)[:, axis] * sign
    edge = line + 2 * sign
    return b.min(), b.max(), sign * at[line], sign * at[edge], abs(at[edge] - at[edge - sign])


def _end(index: int, at: np.ndarray, axis: int, side: int, line: int, end: float, gone: bool) -> End:
    """The :class:`End` of a body whose last position towards the layer is ``end``."""
    sign = 2 * side - 1
    edge = line + 2 * sign
    cell, next_cell = abs(at[edge] - at[edge - sign]), abs(at[edge - sign] - at[line])
    free = max(0.0, sign * at[edge] - end)
    cells = free / cell if free <= cell else 1 + (free - cell) / next_cell
    return End(index, axis, side, cells, 3 * np.diff(at).max() - free, bool(gone))


def _place(t: End) -> tuple[str, str]:
    """The distance to the layer and the side it is on, in words."""
    far = f"{t.cells:.2g} cell" + ("" if f"{t.cells:.2g}" == "1" else "s")
    return far, f"{('low', 'high')[t.side]} {'xyz'[t.axis]} side"


def how_element(t: End) -> str:
    """What the client of Tidy3D does with a lumped element there and what helps."""
    far, side = _place(t)
    what = "leaves it out" if t.gone else "continues it through the layer"
    return (f"it lies {far} from the absorbing layer on the {side}. Tidy3D's client {what}, and "
            "OpenEM takes the element as the client gives it. Leave at least three cells of room behind it: "
            f"move the edge of the domain out by {t.room:.3g} um or more")


def how(t: End, unit: str = "um", k: float = 1.0) -> str:
    """What happens to a body there and what helps, with lengths in ``unit`` of ``k`` um."""
    far, side = _place(t)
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
    """Sentences for the log on those bodies and elements, empty without any."""
    found = [f"{sim.structures[t.index].name or f'structure {t.index}'}: {how(t)}" for t in near(sim)]
    found = list(dict.fromkeys(found))                       # a film and its edges have one name
    found += [f"{sim.lumped_elements[t.index].name}: {how_element(t)}" for t in elements(sim)]
    more = f"; and {len(found) - NAMED} more" if len(found) > NAMED else ""
    return "; ".join(found[:NAMED]) + more


__all__ = ["End", "elements", "how", "how_element", "near", "runs_on", "say"]
