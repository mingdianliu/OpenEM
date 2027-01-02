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

from openem.raster import GOLDEN_3D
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
    """Sentences for the log on the layers that the grid of ``sim`` does not resolve and on the conductors
    that it does not hold, empty without any."""
    def names(found: list, each) -> str:
        more = f" and {len(found) - NAMED} more" if len(found) > NAMED else ""
        return ", ".join(f"{sim.structures[t.index].name or f'structure {t.index}'} ({each(t)})"
                         for t in found[:NAMED]) + more

    said = []
    if found := layers(sim):
        each = names(found, lambda t: f"{t.thickness:.4g} um along {'xyz'[t.axis]}, in cells of "
                                      f"{t.cell:.4g} um")
        said.append(
            f"thinner than the cells across them: {each}. The grid does not hold such a "
            f"layer with its own strength: {effect(sim)}. Give it cells no larger than its thickness, with a "
            "finer grid there, or make a resistive film a Medium2D")
    if found := lost(sim):
        said.append(f"conductors that carry no current on the grid: {names(found, nowhere)}. Put a line of "
                    "the grid into each, or what they join is not joined")
    if found := broken(sim):
        said.append(f"conductors that break up on the grid: {names(found, apart)}. No current passes there: "
                    "give them cells that are no larger than that")
    return ". ".join(said)


def nowhere(t: Lost, unit: str = "um", k: float = 1.0) -> str:
    """Why the grid does not hold a conductor, with its sizes in ``unit`` of ``k`` um."""
    edge = "no edge of the grid" + (f" along {' or '.join(t.along)}" if t.along else "") + " lies in it"
    return edge + (f": it is {t.thickness / k:.4g} {unit} thick" if t.thickness > 1e-3 else "") + (
        f" and lies between two lines {t.cell / k:.4g} {unit} apart" if t.across else "")


#: A wall is reported when this part of the places looked at lets the field through.
LEAKS = 0.05
#: So many places of a body are looked at, and so many points along lines through all bodies.
PLACES, POINTS = 150, 2e6
#: A place belongs to a wall when the body goes on around it for so many times its thickness, and so far on
#: either side of the place the thickness differs by less than the second number of it: the edge of a wedge is
#: no wall.
WIDE, PARALLEL = 1.5, 0.25
#: A wall is looked for along the grid with so many points in a cell, as a run of a conductor of up to so many
#: cells: a wall with a thickness of sqrt(3) cells is no longer than that along one of the axes.
FINE, RUN = 8, 3.0
#: The ends of a chord are followed up to this many cells.
REACH = 12.0


class Wall(NamedTuple):
    """A wall of a conductor that the field gets through on the grid: the structure it belongs to, its
    thickness in cells and the thickness it needs to be tight, both across the wall, its thickness in um, the
    largest cell in um with which it is tight, and the part of the places looked at that is open."""
    index: int
    cells: float
    need: float
    thickness: float
    step: float
    share: float


def _um(q: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Coordinates of the grid along one axis, in cells, as places in um; beyond its ends the cells go on."""
    inside = np.clip(q, 0, edges.size - 1)
    beyond = q - inside
    return (np.interp(inside, np.arange(edges.size), edges)
            + beyond * np.where(beyond > 0, edges[-1] - edges[-2], edges[1] - edges[0]))


def _lines_through(box: list, number: int, axis: int) -> np.ndarray:
    """``number`` lines along ``axis`` through a box of grid coordinates, as points ``(number, n, 3)``,
    spread evenly over the other two axes."""
    n = np.arange(1, number + 1)
    along = np.arange(box[axis][0] - 0.25, box[axis][1] + 0.25, 1.0 / FINE)
    out = np.empty((number, along.size, 3))
    out[..., axis] = along + (n[:, None] * 0.6180339887 % 1) / FINE
    for d, step in zip([d for d in range(3) if d != axis], (0.7548776662, 0.5698402910)):
        out[..., d] = (box[d][0] + (0.5 + n * step) % 1 * (box[d][1] - box[d][0]))[:, None]
    return out


def walls(sim) -> list[Wall]:
    """The conductors of ``sim`` with a wall that is too thin for its slant: the field gets through it.

    The grid closes a wall only where it has no face with a free edge on either side of it. An edge is asked
    at its middle, and across a wall with the unit normal ``n``, all in cells, the middles of two edges of a
    face are at most the largest of ``|nx|``, ``|ny|``, ``|nz|`` apart: from that thickness on it is tight,
    in steps and with the conformal treatment (:mod:`openem.scene.conformal`, "A thin wall"). Behind a thinner
    wall across a closed box there is a field, behind a thicker one exactly none (tests/test_thin_walls.py). A
    wall along the grid is closed by any grid line within it.

    A metal whose inside is solved lets nothing through at any thickness: its conductivity is spread over the
    cells beside it.

    The bodies are asked only whether they hold a point, the later one winning, so a wall may belong to one
    body or be what others, cut out of it, have left. What counts as a wall, its thickness and its slant come
    from the bodies and not from the grid (:data:`WIDE`), so that a coarse grid hides none of them."""
    from openem.scene import conformal, media
    from openem.scene.kinds import name_of

    edges = [np.asarray(sim.grid.boundaries.to_dict[a], dtype=float) for a in "xyz"]
    if min(len(e) for e in edges) < 3 or not any(is_pec_like(s.medium) for s in sim.structures):
        return []
    margins = media.surface_margins(sim)
    bodies = [s for s in sim.scene.sorted_structures if name_of(s.medium) != "Medium2D"]
    parts = conformal.conductors(sim, margins)
    place = {id(s): i for i, s in enumerate(sim.structures)}
    straight = np.array([name_of(s.geometry) == "Box" for s in bodies], dtype=bool)
    boxes = np.array([[p.low, p.high] for p in parts]).reshape(-1, 2, 3)
    touch = ((boxes[:, None, 0] <= boxes[None, :, 1]) & (boxes[None, :, 0] <= boxes[:, None, 1])).all(axis=2)
    asked = [j for j, s in enumerate(bodies) if is_pec_like(s.medium) and not straight[touch[j]].all()]
    found = []
    for j in asked:
        near = np.flatnonzero(touch[j])
        group, mine = [parts[i] for i in near], int(np.flatnonzero(near == j)[0])

        kinds = np.array([*(p.kind for p in group), 0])

        def held(x, y, z):
            return kinds[conformal._last_at(group, x, y, z)] > 0

        box = [np.interp(boxes[j, :, d], edges[d], np.arange(edges[d].size)) for d in range(3)]
        if min(b[1] - b[0] for b in box) <= 0:
            continue
        middles, runs = [], []
        for axis in range(3):
            length = (box[axis][1] - box[axis][0] + 0.5) * FINE
            number = int(np.clip(POINTS / len(asked) / 3 / length, 8, 128))
            q = _lines_through(box, number, axis)
            body = conformal._last_at(group, *(_um(q[..., d], e) for d, e in enumerate(edges)))
            change = np.diff((kinds[body] > 0).astype(np.int8), axis=1)
            for line in np.flatnonzero((change != 0).sum(axis=1) > 1):
                turns = np.flatnonzero(change[line])
                up = turns[change[line][turns] > 0]
                down = np.searchsorted(turns, up) + 1
                up = up[down < turns.size]
                down = turns[down[down < turns.size]]
                mid = (up + 1 + down) // 2
                ok = (down - up <= RUN * FINE) & (body[line, mid] == mine)
                middles += [0.5 * (q[line, a] + q[line, b + 1]) for a, b in zip(up[ok], down[ok])]
                runs += list((down - up)[ok] / FINE)
        if not middles:
            continue
        every = slice(None, None, -(-len(middles) // PLACES))
        found += _open(np.array(middles)[every], np.array(runs)[every], held, edges, place[id(bodies[j])])
    return found


def _ends(held, at: np.ndarray, way: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """How far it is from the places ``at``, in a conductor, to its end along ``way`` (both ``(n, 3)``); inf
    beyond :data:`REACH` times ``scale``."""
    steps = np.append(0.0, np.geomspace(0.01, REACH, 30)) * scale[:, None]
    inside = held(at[:, None] + steps[..., None] * way[:, None])
    inside[:, 0] = True
    first, row = np.argmin(inside, axis=1), np.arange(len(at))
    out = np.where(inside.all(axis=1), np.inf, 0.0)
    near, far = steps[row, np.maximum(first - 1, 0)], steps[row, first]
    for _ in range(8):
        mid = 0.5 * (near + far)
        on = held(at + mid[:, None] * way)
        near, far = np.where(on, mid, near), np.where(on, far, mid)
    return np.where(np.isinf(out), out, 0.5 * (near + far))


def _open(at: np.ndarray, run: np.ndarray, held, edges: list, index: int) -> list[Wall]:
    """What :func:`walls` says of one body, from places in the middle of what may be a wall and the length of
    the body there along one of the axes, both in cells. What a wall is, how thick and how it slants is asked
    of the bodies alone, in um; the grid is asked for the edges beside it."""
    cell = np.floor(at)
    size = np.stack([np.diff(e)[np.clip(cell[:, d].astype(int), 0, e.size - 2)] for d, e in enumerate(edges)],
                    axis=1)
    place = np.stack([_um(at[:, d], e) for d, e in enumerate(edges)], axis=1)
    run = run * size.max(axis=1)

    def bodies(q):
        return held(*(q[..., d] for d in range(3)))

    # the chords through each place along x, y and z
    unit = np.eye(3)
    chords = np.stack([sum(_ends(bodies, place, np.broadcast_to(u, at.shape), run) for u in (e, -e))
                       for e in unit], axis=1)
    length = 1 / np.sqrt((1 / chords**2).sum(axis=1))                # of a plane wall with these chords
    keep = np.isfinite(length) & (length > 0)
    if not keep.any():
        return []
    at, cell, size, place, chords, length = (v[keep] for v in (at, cell, size, place, chords, length))
    # the chords give the normal but for its signs: across the wall it is the shortest way out
    signs = np.array([(1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)])
    ways = (length[:, None] / chords)[None] * signs[:, None]
    out = np.stack([_ends(bodies, place, w, length) + _ends(bodies, place, -w, length) for w in ways])
    best, row = np.argmin(out, axis=0), np.arange(len(at))
    sign, normal, across = signs[best], ways[best, row], out[best, row]
    flat = np.abs(across - length) < PARALLEL * length

    # the body goes on all around, as thick on the one side as on the other
    side = np.cross(normal, unit[np.argmin(np.abs(normal), axis=1)])
    side /= np.linalg.norm(side, axis=1)[:, None]
    other = np.cross(normal, side)
    far = WIDE * length[:, None]
    for way in (side, other):
        one, two = (_ends(bodies, place + s * far * way, normal, length)
                    + _ends(bodies, place + s * far * way, -normal, length) for s in (-1, 1))
        with np.errstate(invalid="ignore"):                          # no end on either side: not a wall
            flat &= (np.abs(one - two) < PARALLEL * length) & (np.abs(one + two - 2 * across) < length)
    along = np.linspace(-1, 1, 21)[:, None] * (length[:, None] * normal)[:, None]
    for turn in (np.arange(4) + 0.5) * np.pi / 2:
        beside = place + far * (np.cos(turn) * side + np.sin(turn) * other)
        flat &= bodies(beside[:, None] + along).any(axis=1)
    if not flat.any():
        return []
    at, cell, size, chords, length, sign = (v[flat] for v in (at, cell, size, chords, length, sign))

    # the faces of the cell that the place is in, and the same wall in cells
    thick = 1 / np.sqrt(((size / chords)**2).sum(axis=1))
    normal = sign * thick[:, None] * size / chords
    through = np.zeros(len(at), dtype=bool)
    ring = np.array([(0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)])         # the middles of its edges
    small = 1e-6
    for d in range(3):
        for high in (0, 1):
            points = np.empty((len(at), 4, 3))
            points[..., d] = cell[:, d, None] + high
            for k, e in enumerate(((d + 1) % 3, (d + 2) % 3)):
                points[..., e] = cell[:, e, None] + ring[:, k]
            shifts = small * np.array(np.meshgrid(*[(-1, 1)] * 3)).reshape(3, -1).T
            free = ~np.any([held(*(_um(points[..., a] + shift[a], e) for a, e in enumerate(edges)))
                            for shift in shifts], axis=0)
            where = ((points - at[:, None]) * normal[:, None]).sum(axis=2)
            # beyond the rim of the wall nothing lies between an edge and its mirror image
            i, k = np.nonzero(free & ((free & (where > 0)).any(axis=1)
                                      & (free & (where < 0)).any(axis=1))[:, None])
            if i.size:
                turn = np.linspace(0, 2, int(np.clip(8 * np.abs(where[i, k]).max() / thick.min(), 20, 400)))
                line = points[i, k][:, None] - (turn * where[i, k][:, None])[..., None] * normal[i][:, None]
                free[i, k] = held(*(_um(line[..., a], e) for a, e in enumerate(edges))).any(axis=1)
            through |= (free & (where > 0)).any(axis=1) & (free & (where < 0)).any(axis=1)
    need, needed = (np.abs(v).max(axis=1) for v in (normal, length[:, None] / chords))
    need, needed = np.minimum(need, 1.0), np.minimum(needed, 1.0)
    through &= thick < need
    share = through.mean()
    if share < LEAKS:
        return []
    # a round wall has every slope: what it needs is asked where it needs most
    middle = float(np.median(length[through]))
    return [Wall(index, float(np.median(thick[through])), float(need.max()), middle,
                 middle / float(needed.max()), float(share))]


#: So many edges of the grid in the box of a body are asked before all of them, so many at once, and so many
#: points of the box where none is found.
SOME, CHUNK, LOOK = 2000, 400_000, 20_000
#: The square of this many places in a body are asked for its thickness, in three times as many directions,
#: and so many along its middle.
WAYS = 13


class Lost(NamedTuple):
    """A conductor that the grid does not hold."""
    index: int
    #: The axes along which it is a cell long or more and has no edge of the grid in it; none where it is
    #: shorter along all of them and has no edge at all.
    along: str
    #: The axes across which it lies between two planes of nodes.
    across: str
    #: Its thickness in um, and the cell along the one of these axes where that is largest against it, or 0.
    thickness: float
    cell: float
    #: What gives it edges: cells per axis ("min_cells"), or the largest cell per axis in um ("max_step");
    #: empty where neither does.
    cure: tuple


def lost(sim) -> list[Lost]:
    """The conductors of ``sim`` that are drawn, and that carry no current on the grid along an axis.

    On the grid a conductor is the edges whose middles are in it. A plate that is thinner than a cell and lies
    between two planes of nodes has the edges across it at most and none along it: what it joins is not
    joined. So has a strip that lies between two lines of nodes. The mesh generator puts a line into every
    body it is told of; a grid made by hand may not.

    A body shorter than a cell along every axis counts when no edge at all is in it. One that is hidden in
    other conductors does not count, nor does a layer on top of one: what it lies on carries the current."""
    from openem.scene import conformal, media
    from openem.scene.kinds import name_of

    edges = [np.asarray(sim.grid.boundaries.to_dict[a], dtype=float) for a in "xyz"]
    if min(len(e) for e in edges) < 3 or not any(is_pec_like(s.medium) for s in sim.structures):
        return []
    margins = media.surface_margins(sim)
    bodies = [s for s in sim.scene.sorted_structures if name_of(s.medium) != "Medium2D"]
    parts = conformal.conductors(sim, margins)
    place = {id(s): i for i, s in enumerate(sim.structures)}
    found = []
    for j, body in enumerate(bodies):
        if not is_pec_like(body.medium):
            continue
        low = [max(parts[j].low[d], e[0]) for d, e in enumerate(edges)]
        high = [min(parts[j].high[d], e[-1]) for d, e in enumerate(edges)]
        if any(h < v for v, h in zip(low, high)):
            continue                                                    # outside the domain
        cells = [np.interp([low[d], high[d]], e, np.arange(e.size)) for d, e in enumerate(edges)]
        long = [d for d in range(3) if cells[d][1] - cells[d][0] >= 1.0]
        empty = [d for d in long or range(3) if not _holds_edge(parts, j, edges, margins, d, low, high)]
        if not empty or (not long and len(empty) < 3):
            continue
        # where it shows, and whether another conductor is beside it
        size = np.array([parts[j].high[d] - parts[j].low[d] for d in range(3)], dtype=float)
        solid = [d for d in range(3) if size[d] > 5 * margins[d]]                      # not across a sheet
        # no lattice: a thin slanted body can pass between the points of one
        at = np.arange(1, LOOK + 1)[:, None] * GOLDEN_3D ** -np.arange(1.0, 4.0) % 1
        at = np.array(low) + at * (np.array(high) - low)
        at = at[np.asarray(parts[j].inside(*at.T), dtype=bool)]
        seen = at[conformal._last_at(parts, *at.T) == j]
        if len(at) and not len(seen):
            continue
        between = [d for d in range(3) if np.ceil(cells[d][0] - 1e-9) > np.floor(cells[d][1] + 1e-9)]
        covered = np.zeros(len(seen), dtype=bool)
        for d in between:
            for line in (np.floor(cells[d][0]), np.ceil(cells[d][1])):
                beside = seen.copy()
                beside[:, d] = edges[d][int(line)]
                covered |= conformal._kind_at(parts, *beside.T) != conformal.FREE
        if len(seen) and covered.mean() > 0.5:
            continue
        here = {d: float(np.diff(edges[d])[min(int(cells[d][0]), edges[d].size - 2)]) for d in range(3)}
        across = between or [d for d in range(3) if d not in empty] or [0, 1, 2]
        if all(cells[d][1] - cells[d][0] <= 2 for d in across) and _has_middle(parts[j], empty):
            thick = min((size[d] for d in across if d in solid), default=0.0)
            # two cells across it have a line in its middle
            cure = ("min_cells", tuple(2 * (d in across and d in solid) for d in range(3)))
        else:
            thick = _width(parts[j], seen, solid) if len(seen) else 0.0
            cure = ("max_step", tuple(thick / 2 if d in solid else here[d] for d in range(3)))
        if not any(cure[1]):
            cure = ()                                       # a flat body, or one so thin that no point met it
        d = min(between, key=lambda d: size[d] / here[d], default=None)
        found.append(Lost(place[id(body)], "".join("xyz"[a] for a in empty) if long else "",
                          "".join("xyz"[a] for a in between), float(thick),
                          0.0 if d is None else here[d], cure))
    return found


def _has_middle(part, axes: list) -> bool:
    """Whether a body holds the line through the middle of its box along each of ``axes``."""
    ends = np.array([part.low, part.high], dtype=float)
    for axis in axes:
        at = np.repeat(ends.mean(axis=0)[:, None], WAYS, axis=1)
        at[axis] = np.linspace(*ends[:, axis], WAYS + 2)[1:-1]
        if not np.asarray(part.inside(*at), dtype=bool).all():
            return False
    return True


def _width(part, at: np.ndarray, axes: list) -> float:
    """How thick a body is: of the places ``at`` in it the largest of their shortest chords, among some forty
    directions in the space of ``axes`` (all three, or the two in the plane of a sheet)."""
    def inside(q):
        flat = part.inside(*(q[..., d].ravel() for d in range(3)))
        return np.asarray(flat, dtype=bool).reshape(q.shape[:-1])

    at = at[:: max(1, len(at) // WAYS ** 2)]
    up = (np.arange(WAYS * 3) + 0.5) / (WAYS * 3)                     # even over half a sphere
    turn = np.pi * (1 + 5 ** 0.5) * np.arange(WAYS * 3)
    ways = np.stack([np.sqrt(1 - up ** 2) * np.cos(turn), np.sqrt(1 - up ** 2) * np.sin(turn), up], axis=1)
    ways *= np.isin(np.arange(3), axes)
    ways = [*(w / np.linalg.norm(w) for w in ways), *np.eye(3)[axes]]
    reach = np.full(len(at), np.linalg.norm(np.subtract(part.high, part.low)) / REACH)
    shortest = np.min([sum(_ends(inside, at, np.broadcast_to(s * w, at.shape), reach) for s in (-1, 1))
                       for w in ways], axis=0)
    return float(shortest.max())


def _holds_edge(parts: list, j: int, edges: list, margins, axis: int, low: list, high: list) -> bool:
    """Whether an edge of the grid along ``axis`` lies in the body ``j``, or in another conductor in it."""
    from openem.scene import conformal

    lines = [0.5 * (e[1:] + e[:-1]) if d == axis else e for d, e in enumerate(edges)]
    lines = [v[(v >= low[d] - margins[d]) & (v <= high[d] + margins[d])] for d, v in enumerate(lines)]
    shape = tuple(v.size for v in lines)
    number = int(np.prod(shape))
    if not number:
        return False
    signs = np.array(np.meshgrid(*[(-1, 1)] * 3)).reshape(3, -1).T * np.array(margins)

    def held(which) -> bool:
        at = [v[i] for v, i in zip(lines, np.unravel_index(which, shape))]
        for shift in signs:
            x = [v + s for v, s in zip(at, shift)]
            inside = np.flatnonzero(np.asarray(parts[j].inside(*x), dtype=bool))
            if inside.size and (conformal._kind_at(parts, *(v[inside] for v in x)) != conformal.FREE).any():
                return True
        return False

    if number > SOME and held(np.unique((np.arange(SOME) * 0.6180339887 % 1 * number).astype(np.int64))):
        return True
    return any(held(np.arange(first, min(first + CHUNK, number))) for first in range(0, number, CHUNK))


#: So much smaller than a round wire is thick are cells on which it cannot break. Around each place of its
#: middle line there is a node of a cubic grid within half a diagonal of the cell, and two such nodes that
#: follow each other are neighbours: both, and the edge between them, are in the wire if its radius is that.
WHOLE = 1 / np.sqrt(3.0)
#: What is further than this from the largest piece of a body, in cells, is not in that piece, and it counts
#: where it is longer than this: less is an edge of a body that runs out between the lines of the grid.
OFF, LONG = 1.75, 2.0
#: So many steps of half a cell are made from a body into the conductors that it touches, and so many places
#: of a body are looked at, from so many places on.
INTO, MOST, SEEDS = 5, 8_000, 30


class Broken(NamedTuple):
    """A conductor in one piece that is in several on the grid: its structure, a place where it is broken, its
    thickness around there, the largest cell there, and the largest ones per axis that keep it whole, in um
    (across a sheet that of now)."""
    index: int
    place: tuple
    thickness: float
    cell: float
    step: tuple


def apart(t: Broken, unit: str = "um", k: float = 1.0) -> str:
    """Where and why a conductor breaks up on the grid, with its sizes in ``unit`` of ``k`` um."""
    place = ", ".join(f"{v / k:.4g}" for v in t.place)
    return (f"broken near ({place}) {unit}, where it is {t.thickness / k:.3g} {unit} thick in cells of "
            f"{t.cell / k:.3g} {unit}; whole in cells of {WHOLE * t.thickness / k:.3g} {unit}")


#: What the last answer of :func:`broken` depends on, and the answer.
_LAST = (None, [])


def _given(sim) -> tuple:
    """What the answer of :func:`broken` depends on: the grid, and the shape and the medium of every
    structure, with the order in which one covers another. Shapes and media are constant, so they are told
    apart as objects; a simulation with other sources or monitors has the same ones."""
    place = {id(s): i for i, s in enumerate(sim.structures)}
    return ([np.asarray(sim.grid.boundaries.to_dict[a], dtype=float).tobytes() for a in "xyz"],
            [place[id(s)] for s in sim.scene.sorted_structures],
            [v for s in sim.structures for v in (s.geometry, s.medium)])


def broken(sim) -> list[Broken]:
    """:func:`_broken`, which is asked when a description is built and for every run of it: the answer for the
    last grid and structures is kept."""
    global _LAST
    if not any(is_pec_like(s.medium) for s in sim.structures):
        return []
    given, (last, found) = _given(sim), _LAST
    if last is None or given[:2] != last[:2] or len(given[2]) != len(last[2]) or any(
            a is not b for a, b in zip(given[2], last[2])):
        found = _broken(sim)
        _LAST = given, found
    return list(found)


def _broken(sim) -> list[Broken]:
    """The conductors of ``sim`` that are in one piece as they are drawn and not on the grid, or that do not
    reach there what they touch.

    On the grid a conductor is the edges whose middles are in it, and a current passes from one to the next
    at a common node. In a wire or a strip that slants through the grid and is not much thicker than a cell
    there are edges along every axis, but some of them have no neighbour.

    From places in the body one goes in steps of half a cell, never leaving the conductors, to all there are
    (:data:`MOST` at most). The body is broken when some of a part of it are far from the largest piece of
    edges there. So a few edges at its surface that stand alone do not count, nor does a body that is drawn
    in several parts."""
    from openem.scene import conformal, media
    from openem.scene.kinds import name_of

    edges = [np.asarray(sim.grid.boundaries.to_dict[a], dtype=float) for a in "xyz"]
    if min(len(e) for e in edges) < 3:
        return []
    margins = media.surface_margins(sim)
    bodies = [s for s in sim.scene.sorted_structures if name_of(s.medium) != "Medium2D"]
    parts = conformal.conductors(sim, margins)
    place = {id(s): i for i, s in enumerate(sim.structures)}
    boxes = np.array([[p.low, p.high] for p in parts]).reshape(-1, 2, 3)
    touch = ((boxes[:, None, 0] <= boxes[None, :, 1]) & (boxes[None, :, 0] <= boxes[:, None, 1])).all(axis=2)
    free = np.array([p.kind == conformal.FREE for p in parts], dtype=bool)
    ends, found = np.array([e.size - 1 for e in edges]), []
    for j, body in enumerate(bodies):
        # a whole box, round plate or ball has all of its edges beside each other
        cut = (touch[j] & free)[j + 1:].any()
        whole = name_of(body.geometry) in ("Box", "Cylinder", "Sphere") and not cut
        if whole or not is_pec_like(body.medium):
            continue
        group = [parts[i] for i in np.flatnonzero(touch[j])]
        kinds = np.array([*(p.kind for p in group), 0])

        def held(q):
            there = ((q >= 0) & (q <= ends)).all(axis=-1)         # a body may go on beyond the domain
            return there & (kinds[conformal._last_at(
                group, *(_um(q[..., d], e) for d, e in enumerate(edges)))] > 0)

        low, high = (np.array([np.clip(v[d], e[0], e[-1]) for d, e in enumerate(edges)])
                     for v in (parts[j].low, parts[j].high))
        at = np.arange(1, LOOK + 1)[:, None] * GOLDEN_3D ** -np.arange(1.0, 4.0) % 1
        at = low + at * (high - low)
        seeds = at[np.asarray(parts[j].inside(*at.T), dtype=bool)]
        seeds = np.stack([np.interp(seeds[:, d], e, np.arange(e.size)) for d, e in enumerate(edges)], axis=1)
        places, inner = _walk(seeds[held(seeds)][:SEEDS], held, lambda q: np.asarray(parts[j].inside(
            *(_um(q[..., d], e) for d, e in enumerate(edges))), dtype=bool))
        if not inner.any():
            continue
        middles, piece = _pieces(places, held, edges, margins)
        # as if it were one part, then the parts that it has, then with an eye for narrow gaps between them
        away = _away(places, np.zeros(len(places), dtype=int), inner, middles, piece)
        for points in (1, 7):
            if away is not None:
                away = _away(places, _joined(places, held, points), inner, middles, piece)
        if away is None:
            continue
        near = places[inner & (np.abs(places - away).max(axis=1) < 3)]
        near = near if len(near) else places[inner]
        size = [float(np.diff(e)[min(max(int(away[d]), 0), e.size - 2)]) for d, e in enumerate(edges)]
        solid = [d for d in range(3) if parts[j].high[d] - parts[j].low[d] > 5 * margins[d]]
        thick = _width(parts[j], np.stack([_um(near[:, d], e) for d, e in enumerate(edges)], axis=1), solid)
        found.append(Broken(place[id(body)], tuple(float(_um(away[d], e)) for d, e in enumerate(edges)),
                            thick, max(size[d] for d in solid),
                            tuple(thick * WHOLE if d in solid else size[d] for d in range(3))))
    return found


def _number(rows: np.ndarray) -> np.ndarray:
    """One number for each row of three whole ones, which may be negative; :func:`_rows` takes it back."""
    return ((rows[..., 0] + 2**20 << 42) + (rows[..., 1] + 2**20 << 21) + rows[..., 2] + 2**20).ravel()


def _rows(number: np.ndarray) -> np.ndarray:
    return np.stack([number >> 42, number >> 21 & 2**21 - 1, number & 2**21 - 1], axis=1) - 2**20


def _walk(seeds: np.ndarray, held, within) -> tuple[np.ndarray, np.ndarray]:
    """The places in conductors that steps of half a cell lead to from ``seeds``, in cells, at most
    :data:`INTO` steps outside of a body, and which of them are in it."""
    step = np.array(np.meshgrid(*[(-1, 0, 1)] * 3)).reshape(3, -1).T
    if not len(seeds):
        return seeds, np.zeros(0, dtype=bool)
    start = seeds[0]
    known = np.unique(_number(np.round(2 * (seeds - start)).astype(np.int64)[:, None] + step))
    at = start + 0.5 * _rows(known)
    known = known[held(at) & within(at)]
    depth, front = np.zeros(len(known), dtype=int), np.arange(len(known))
    while front.size and len(known) < MOST:
        new, back = np.unique(_number(_rows(known[front])[:, None] + step), return_inverse=True)
        out = np.full(len(new), INTO + 1)
        np.minimum.at(out, back.ravel(), np.repeat(depth[front] + 1, len(step)))
        fresh = ~np.isin(new, known)
        new, out = new[fresh], out[fresh]
        at = start + 0.5 * _rows(new)
        out[within(at)] = 0
        on = out <= INTO
        on[on] = held(at[on])
        front = len(known) + np.arange(np.count_nonzero(on))
        known, depth = np.concatenate([known, new[on]]), np.concatenate([depth, out[on]])
    return start + 0.5 * _rows(known), depth == 0


def _away(places: np.ndarray, part: np.ndarray, inner: np.ndarray, middles: np.ndarray, piece: np.ndarray):
    """Of the places in a part of a body that are off the largest piece of edges in that part the nearest one,
    or None. ``part`` and ``piece`` number the parts of the places and the pieces of the edges."""
    from scipy.spatial import cKDTree

    if not len(middles):
        return None
    beside = part[cKDTree(places).query(middles)[1]]
    both, count = np.unique(np.stack([beside, piece]), axis=1, return_counts=True)
    largest = np.full(part.max() + 1, -1)
    order = np.argsort(count)                                         # the largest of each part comes last
    largest[both[0][order]] = both[1][order]
    main = piece == largest[beside]
    # the number of the part as a fourth coordinate keeps the parts apart
    far = cKDTree(np.column_stack([middles[main], 1e6 * beside[main]])).query(
        np.column_stack([places, 1e6 * part]))[0]
    off = (far > OFF) & (largest[part] >= 0)
    for n in np.intersect1d(part[off], part[inner]):
        mine = off & (part == n)
        if np.linalg.norm(np.ptp(places[mine], axis=0)) > LONG:
            return places[mine][np.argmin(far[mine])]
    return None


def _joined(places: np.ndarray, held, points: int) -> np.ndarray:
    """For each of the places the number of the part that it is in: two next to each other are in one when
    ``points`` places between them are in conductors as well."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    one, two = cKDTree(places).query_pairs(0.9, output_type="ndarray").T
    way = (np.arange(1, points + 1) / (points + 1))[:, None]
    on = held(places[one][:, None] + way * (places[two] - places[one])[:, None]).all(axis=1)
    return connected_components(coo_matrix((np.ones(on.sum()), (one[on], two[on])), shape=(len(places),) * 2),
                                directed=False)[1]


def _pieces(places: np.ndarray, held, edges: list, margins) -> tuple[np.ndarray, np.ndarray]:
    """The middles of the edges of the grid in the conductors around ``places``, all in cells, and for each of
    them the number of the piece that it belongs to."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    near, signs = cKDTree(places), np.array(np.meshgrid(*[(-1, 1)] * 3)).reshape(3, -1).T
    around = np.array(np.meshgrid(*[(-1, 0, 1, 2)] * 3)).reshape(3, -1).T
    cells = _rows(np.unique(_number(np.floor(places).astype(np.int64))))
    nodes = _rows(np.unique(_number(cells[:, None] + around)))
    size = np.array([e.size for e in edges])
    ends, middles = [], []
    for d in range(3):
        one = nodes[((nodes >= 0) & (nodes < size - (np.arange(3) == d))).all(axis=1)]
        mid = one + 0.5 * (np.arange(3) == d)
        beside = near.query(mid, distance_upper_bound=1.0)[0] < 1.0
        one, mid = one[beside], mid[beside]
        cell = np.stack([np.diff(e)[np.clip(one[:, a], 0, e.size - 2)] for a, e in enumerate(edges)], axis=1)
        on = np.zeros(len(one), dtype=bool)
        for sign in signs:
            on[~on] = held(mid[~on] + sign * margins / cell[~on])
        ends.append(np.stack([np.ravel_multi_index((one[on] + far).T, size)
                              for far in (0, np.arange(3) == d)]))
        middles.append(mid[on])
    ends = np.concatenate(ends, axis=1)
    name, number = np.unique(ends, return_inverse=True)
    number = number.reshape(2, -1)
    _, piece = connected_components(coo_matrix((np.ones(number.shape[1]), number), shape=(name.size,) * 2),
                                    directed=False)
    return np.concatenate(middles), piece[number[0]]
