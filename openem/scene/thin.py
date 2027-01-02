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
        at = np.arange(1, LOOK + 1)[:, None] * 1.2207440846057596 ** -np.arange(1.0, 4.0) % 1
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
