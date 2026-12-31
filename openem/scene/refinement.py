# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""What the grid specification of a simulation asks of the mesh generator beyond its structures.

:func:`regions_asked` turns the boxes, points and layers of an :class:`openem.em.GridSpec`
(:mod:`openem.em.refinement`) into :class:`openem.mesh.Region` boxes.

The corners of a layer are looked for in the plane through its middle. The surfaces of all bodies
are cut with that plane into straight pieces; every end of a piece and every crossing of two is a
place where the edge may turn. Whether it does is read off a small circle around the place: the part
of it that lies in the metal (or in one dielectric) is half of the circle on a straight edge, nothing
or all of it off the edge, and the angle of the corner otherwise. That holds for bodies that overlap,
touch or cut into each other, and needs no union of polygons.
"""

from __future__ import annotations

import numpy as np

from openem.em.geometry import across
from openem.mesh import Region
from openem.scene.kinds import is_a, name_of
from openem.scene.poles import is_pec_like

#: Directions on the circle around a possible corner. They start off the axes and the diagonals.
AROUND = np.pi / 90 * (np.arange(180) + 0.37)
#: Radius of that circle, as a part of the shortest straight piece of an edge. It is far above the
#: distance between a round body and the edges it is drawn with, 0.2 % of such an edge.
CLOSE = 0.05
#: The angle between the edges that a round body is drawn with
ROUND_STEP = np.pi / 180
#: So many pieces of edges are crossed with the others at a time
BLOCK = 500
#: A body without an end is cut this many domains away from the middle of the simulation
FAR = 100.0


def regions_asked(sim, in_vacuum: float) -> tuple[list, float]:
    """The regions that ``sim.grid_spec`` and the lumped elements ask for beside those of the
    structures, where the largest cell in vacuum is ``in_vacuum`` (um), and the smallest distance of
    two lines that the corner finders ask for (infinity where none does)."""
    spec = sim.grid_spec
    out, closest = [], np.inf
    for layer in spec.layer_refinement_specs:
        regions, closer = _layer(sim, layer, in_vacuum)
        out += regions
        closest = min(closest, closer)
    boxes = [o for o in spec.override_structures if name_of(o) == "MeshOverrideStructure"]
    boxes += [o for element in sim.lumped_elements for o in element.to_mesh_overrides()]
    ranked = sorted(boxes, key=lambda o: o.priority)
    out += [r for o in ranked if not o.enforce for r in _box(sim, o)]
    out += [r for o in ranked if o.enforce for r in _box(sim, o)]
    for number, at in enumerate(spec.snapping_points):
        out += _planes(at, f"snapping_points[{number}]")
    for element in sim.lumped_elements:
        for at in element.to_snapping_points():
            out += _planes(at, element.name)
    return out, closest


def _planes(at, name: str) -> list:
    """A line through each coordinate of a point that is not None."""
    out = []
    for d, x in enumerate(at):
        if x is not None:
            lo, hi = [-np.inf] * 3, [np.inf] * 3
            lo[d] = hi[d] = x
            out.append(Region(lo, hi, snap=[k == d for k in range(3)], name=name))
    return out


def _within(sim, lo, hi, step, snap, only_inside: bool, **fields) -> list:
    """A region, unless it lies outside the domain and ``only_inside`` is set; without that it counts
    along the axes on which it overlaps the domain."""
    lo, hi, step, snap = list(lo), list(hi), list(step), list(snap)
    apart = [d for d in range(3) if hi[d] < sim.bounds[0][d] or lo[d] > sim.bounds[1][d]]
    if apart and only_inside:
        return []
    for d in apart:
        lo[d], hi[d], step[d], snap[d] = -np.inf, np.inf, np.inf, False
    return [Region(lo, hi, step=step, snap=snap, **fields)]


def _box(sim, box) -> list:
    """The region of a ``MeshOverrideStructure``."""
    lo, hi = box.geometry.bounds
    step = []
    for d in range(3):
        asked = [box.dl[d] or np.inf]
        if box.min_steps_per_size[d] and 0 < hi[d] - lo[d] < np.inf:
            asked.append((hi[d] - lo[d]) / box.min_steps_per_size[d])
        step.append(min(asked))
    hides = "all" if box.enforce else "covered" if box.shadow else ""
    return _within(sim, lo, hi, step, (True,) * 3, box.drop_outside_sim, hides=hides,
                   name="override structure")


# ------------------------------------------------------------------------------- layers


def _layer(sim, layer, in_vacuum: float) -> tuple[list, float]:
    """The regions of a ``LayerRefinementSpec``, and the closest that its lines may come."""
    n = layer.axis
    (low, high), out = (b[n] for b in layer.bounds), []

    def slab(a, b, step):
        lo, hi = [-np.inf] * 3, [np.inf] * 3
        lo[n], hi[n] = a, b
        steps = [step if d == n else np.inf for d in range(3)]
        out.append(Region(lo, hi, step=steps, snap=False, name="layer"))

    if layer.min_steps_along_axis and 0 < high - low < np.inf:
        slab(low, high, (high - low) / layer.min_steps_along_axis)
    if layer.bounds_refinement is not None:
        step = layer.bounds_refinement.step(in_vacuum)
        reach = layer.bounds_refinement.num_cells * step / 2
        for face in {low, high}:
            slab(face - reach, face + reach, step)
    faces = {"lower": [low], "upper": [high], "bounds": [low, high], "center": [layer.center_axis],
             None: []}[layer.bounds_snapping]
    for face in faces:
        if np.isfinite(face):
            out += _planes([face if d == n else None for d in range(3)], "layer")
    if layer.corner_finder is None:
        return out, np.inf
    regions, closest = _in_the_plane(sim, layer, in_vacuum)
    return out + regions, closest


def _in_the_plane(sim, layer, in_vacuum: float) -> tuple[list, float]:
    """What a layer asks for along the two axes of its plane."""
    finder, n = layer.corner_finder, layer.axis
    if finder.distance_threshold is not None or finder.corner_rounding_collapse_extent is not None:
        raise NotImplementedError(
            "CornerFinderSpec.distance_threshold and corner_rounding_collapse_extent are not "
            "available: draw the corners sharp, or put lines and cells where they are wanted with "
            "GridSpec.snapping_points and override_structures")
    p, q = across(n)
    structures = sim.scene.sorted_structures
    bodies = _Bodies(sim, structures, n, layer.center_axis)
    wanted = [i for i, s in enumerate(structures) if _counts(s.medium, finder.medium)]
    if not wanted:
        return [], np.inf
    only_inside = layer.refinement_inside_sim_only

    def box(a, b, step, name):
        lo, hi, steps = [-np.inf] * 3, [np.inf] * 3, [np.inf] * 3
        for k, d in enumerate((p, q)):
            lo[d], hi[d], steps[d] = a[k], b[k], step
        return _within(sim, lo, hi, steps, (False,) * 3, only_inside, name=name)

    out, closest = [], np.inf
    at_corners = layer.corner_refinement
    along_edges = layer.in_plane_edge_refinement
    if along_edges == "mirror_corner":
        along_edges = at_corners
    points, angles = bodies.corners(wanted, finder)
    low, high = (np.array([layer.bounds[k][d] for d in (p, q)]) for k in (0, 1))
    held = np.all((points >= low) & (points <= high), axis=1)
    for x in points[held]:
        inside = [sim.bounds[0][d] <= v <= sim.bounds[1][d] for d, v in zip((p, q), x)]
        if only_inside and not all(inside):
            continue
        if layer.corner_snapping:
            ends = dict(zip((p, q), (v if i else None for v, i in zip(x, inside))))
            out += _planes([ends.get(d) for d in range(3)], "corner")
        if at_corners is not None:
            step = at_corners.step(in_vacuum)
            reach = at_corners.num_cells * step / 2
            out += box(x - reach, x + reach, step, "corner")
    closest = min(closest, bodies.shortest_edge(points, angles, finder))
    for i in wanted:
        for pieces, a, b in bodies.parts[i]:
            a, b = np.maximum(a, low), np.minimum(b, high)
            if np.any(a > b):
                continue
            if layer.min_steps_per_geometry:
                for k, d in enumerate((p, q)):
                    if 0 < b[k] - a[k]:
                        lo, hi, steps = [-np.inf] * 3, [np.inf] * 3, [np.inf] * 3
                        lo[p], lo[q], hi[p], hi[q] = *a, *b
                        steps[d] = (b[k] - a[k]) / layer.min_steps_per_geometry
                        out += _within(sim, lo, hi, steps, (False,) * 3, only_inside, name="body")
            way = np.abs(pieces[:, 1] - pieces[:, 0])
            slanted = pieces[way.min(axis=1) > np.tan(finder.axis_aligned_angle_threshold)
                             * way.max(axis=1)]
            if along_edges is not None and len(slanted):
                step = along_edges.step(in_vacuum)
                reach = along_edges.num_cells * step
                ends = slanted.reshape(-1, 2)
                out += box(np.maximum(ends.min(axis=0), low) - reach,
                           np.minimum(ends.max(axis=0), high) + reach, step, "slanted edges")
    if layer.gap_meshing_iters:
        for k, d in enumerate((p, q)):
            for a, b in bodies.gaps(wanted, k, low, high):
                lo, hi, steps = [-np.inf] * 3, [np.inf] * 3, [np.inf] * 3
                lo[d], hi[d], steps[d] = a, b, (b - a) / 2
                out += _within(sim, lo, hi, steps, (False,) * 3, True, name="gap")
    return out, closest


def _counts(medium, kind: str) -> bool:
    """Whether a corner finder for ``kind`` looks at a medium."""
    metal = is_pec_like(medium) or is_a(medium, "LossyMetalMedium")
    return kind == "all" or metal == (kind == "metal")


# ------------------------------------------------------------------------------- the plane


class _Bodies:
    """The structures of a simulation in the plane across ``axis`` at ``height``: ``parts`` has for
    each structure its single shapes as ``(pieces, low, high)``, the straight pieces ``(m, 2, 2)`` of
    the edge in the plane and the corners of the box around them."""

    def __init__(self, sim, structures, axis: int, height: float):
        self.structures, self.axis, self.height = structures, axis, height
        middle = np.asarray(sim.center)
        reach = FAR * (np.asarray(sim.size) + max(sim.size))
        self.parts = []
        for s in structures:
            parts = []
            for shape in _shapes(s.geometry):
                pieces = _cut(_faces(shape, middle - reach, middle + reach), axis, height)
                if len(pieces):
                    ends = pieces.reshape(-1, 2)
                    parts.append((pieces, ends.min(axis=0), ends.max(axis=0)))
            self.parts.append(parts)

    def held_by(self, at: np.ndarray) -> np.ndarray:
        """The number of the structure that holds each point ``(..., 2)`` of the plane, -1 for
        none."""
        where = np.insert(at, self.axis, self.height, axis=-1)
        out = np.full(at.shape[:-1], -1)
        for i, s in enumerate(self.structures):
            if self.parts[i]:
                out[s.geometry.inside(*np.moveaxis(where, -1, 0))] = i
        return out

    def _groups(self, wanted: list) -> list:
        """The structures ``wanted`` that count as one body where they touch: all metals, and those
        of one other medium."""
        groups = {}
        for i in wanted:
            medium = self.structures[i].medium
            groups.setdefault("metal" if _counts(medium, "metal") else medium, []).append(i)
        return list(groups.values())

    def corners(self, wanted: list, finder) -> tuple[np.ndarray, np.ndarray]:
        """The corners ``(n, 2)`` of the bodies ``wanted``, and the angle of the body at each; nan
        where two corners touch."""
        every = np.concatenate([part[0] for parts in self.parts for part in parts]
                               or [np.empty((0, 2, 2))])
        if not len(every):
            return np.empty((0, 2)), np.empty(0)
        size = np.ptp(every.reshape(-1, 2), axis=0).max()
        lengths = np.hypot(*(every[:, 1] - every[:, 0]).T)
        radius = CLOSE * lengths[lengths > 1e-9 * size].min()
        places = np.concatenate([every.reshape(-1, 2)] + [
            _crossings(every[i:i + BLOCK], every[i:]) for i in range(0, len(every), BLOCK)])
        _, first = np.unique(np.round(places / (1e-3 * radius)), axis=0, return_index=True)
        places = places[np.sort(first)]
        ring = places[:, None] + radius * np.stack([np.cos(AROUND), np.sin(AROUND)], axis=-1)
        holder = self.held_by(ring)
        points, angles = [], []
        for group in self._groups(wanted):
            inside = np.isin(holder, group)
            turns = np.sum(inside != np.roll(inside, 1, axis=1), axis=1)
            angle = 2 * np.pi * inside.mean(axis=1)
            corner = (turns > 2) | ((turns == 2) & (np.abs(np.pi - angle) > finder.angle_threshold))
            points.append(places[corner])
            angles.append(np.where(turns > 2, np.nan, angle)[corner])
        return np.concatenate(points), np.concatenate(angles)

    def shortest_edge(self, points: np.ndarray, angles: np.ndarray, finder) -> float:
        """The least of the edges between two corners, each divided by the resolution that the finder
        has for its kind."""
        asked = {"convex": finder.convex_resolution, "concave": finder.concave_resolution,
                 "mixed": finder.mixed_resolution}
        out = [np.inf]
        if not any(asked.values()) or not len(points):
            return np.inf
        for parts in self.parts:
            for pieces, *_ in parts:
                near = [np.linalg.norm(points[None] - pieces[:, k, None], axis=-1) for k in (0, 1)]
                length = np.hypot(*(pieces[:, 1] - pieces[:, 0]).T)
                both = np.all([d.min(axis=1) <= 1e-6 * length for d in near], axis=0)
                a, b = (angles[d.argmin(axis=1)] < np.pi for d in near)
                for kind, chosen in (("convex", a & b), ("concave", ~a & ~b), ("mixed", a != b)):
                    if asked[kind] and np.any(both & chosen):
                        out.append(length[both & chosen].min() / asked[kind])
        return min(out)

    def gaps(self, wanted: list, k: int, low, high) -> list:
        """The openings ``(a, b)`` along the axis ``k`` of the plane (0 or 1) between two edges
        across it, one body ending at ``a`` and the next beginning at ``b``, within the box from
        ``low`` to ``high``."""
        every = np.concatenate([part[0] for i in wanted for part in self.parts[i]] or [np.empty((0, 2, 2))])
        upright = every[np.abs(every[:, 1, k] - every[:, 0, k])
                        <= 1e-9 * np.abs(every[:, 1, 1 - k] - every[:, 0, 1 - k])]
        if not len(upright):
            return []
        at = upright[:, 0, k]
        ends = np.sort(upright[:, :, 1 - k], axis=1)
        cuts = np.unique(np.clip(ends, low[1 - k], high[1 - k]))
        size = max(np.ptp(cuts), np.ptp(at))
        distances = np.diff(np.unique(at))
        near = CLOSE * min(distances[distances > 1e-9 * size], default=size)
        out = set()
        for middle in 0.5 * (cuts[1:] + cuts[:-1])[np.diff(cuts) > 1e-9 * size]:
            here = np.unique(at[(ends[:, 0] < middle) & (ends[:, 1] > middle)])
            sides = np.empty((here.size, 2, 2))
            sides[..., 1 - k] = middle
            sides[:, 0, k], sides[:, 1, k] = here - near, here + near
            below, above = np.isin(self.held_by(sides), wanted).T
            begins, stops = here[~below & above], here[below & ~above]
            for a in stops:
                after = begins[begins > a]
                if after.size and low[k] <= a and after[0] <= high[k]:
                    out.add((float(a), float(after[0])))
        return sorted(out)


def _shapes(geometry) -> list:
    """The single shapes of a group."""
    if is_a(geometry, "GeometryGroup"):
        return [one for part in geometry.geometries for one in _shapes(part)]
    if is_a(geometry, "GeometryArray"):
        return _shapes(geometry._geometry_group)
    return [geometry]


def _faces(shape, low, high) -> list:
    """The surface of a shape as flat polygons, arrays ``(count, corners, 3)``; round ones are drawn
    with edges. What has no end stops at ``low`` and ``high``."""
    if is_a(shape, "Transformed"):
        t = shape.transform
        return [f @ t[:3, :3].T + t[:3, 3] for f in _faces(shape.geometry, low, high)]
    if is_a(shape, "ClipOperation"):
        return [f for part in (shape.geometry_a, shape.geometry_b) for whole in _shapes(part)
                for f in _faces(whole, low, high)]
    if is_a(shape, "GeometryGroup", "GeometryArray"):
        return [f for part in _shapes(shape) for f in _faces(part, low, high)]
    if is_a(shape, "TriangleMesh"):
        return [shape.triangles]
    if is_a(shape, "Box"):
        a, b = (np.clip(ends, low, high) for ends in shape.bounds)
        base = np.array([(a[0], a[1]), (b[0], a[1]), (b[0], b[1]), (a[0], b[1])])
        return _prism(base, base, (a[2], b[2]), 2)
    if is_a(shape, "PolySlab"):
        return _prism(shape.base_polygon, shape.top_polygon,
                      np.clip(shape.slab_bounds, low[shape.axis], high[shape.axis]), shape.axis)
    if is_a(shape, "Cylinder"):
        n = shape.axis
        turn = np.arange(0, 2 * np.pi - 1e-9, ROUND_STEP)
        circle = np.stack([np.cos(turn), np.sin(turn)], axis=1)
        middle = np.array([shape.center[d] for d in across(n)])
        ends = np.clip([b[n] for b in shape.bounds], low[n], high[n])
        return _prism(*(middle + max(r, 0.0) * circle for r in (shape.radius_bottom, shape.radius_top)),
                      ends, n)
    if is_a(shape, "Sphere"):
        polar, turn = (np.arange(0, end + 1e-9, 4 * ROUND_STEP) for end in (np.pi, 2 * np.pi))
        rings = np.stack([np.sin(polar)[:, None] * np.cos(turn), np.sin(polar)[:, None] * np.sin(turn),
                          np.cos(polar)[:, None] * np.ones(turn.size)], axis=-1)
        at = np.asarray(shape.center) + shape.radius * rings
        return [np.stack([at[:-1, :-1], at[1:, :-1], at[1:, 1:], at[:-1, 1:]], axis=2).reshape(-1, 4, 3)]
    raise NotImplementedError(f"LayerRefinementSpec does not know the edges of a {name_of(shape)}: give "
                              "corner_finder=None and use GridSpec.override_structures")


def _prism(base: np.ndarray, top: np.ndarray, ends, axis: int) -> list:
    """The two ends and the walls of a body between a polygon at ``ends[0]`` along ``axis`` and one
    with as many corners at ``ends[1]``."""
    a, b = (np.insert(v, axis, end, axis=1) for v, end in zip((base, top), ends))
    walls = np.stack([a, np.roll(a, -1, axis=0), np.roll(b, -1, axis=0), b], axis=1)
    return [a[None], b[None], walls]


def _cut(faces: list, axis: int, height: float) -> np.ndarray:
    """The straight pieces ``(m, 2, 2)`` in which flat polygons meet the plane across ``axis`` at
    ``height``: the edges of a polygon that lies in it, and between the points where the edge of
    any other goes through it, the 1st and 2nd, the 3rd and 4th and so on along their line."""
    keep = list(across(axis))
    size = max(np.ptp(f.reshape(-1, 3), axis=0).max() for f in faces)
    out = []
    for f in faces:
        above = f[..., axis] - height
        flat = np.all(np.abs(above) <= 1e-9 * size, axis=1)
        for polygon in f[flat][..., keep]:
            out.append(np.stack([polygon, np.roll(polygon, -1, axis=0)], axis=1))
        up = above >= 0
        for polygon, h, u in zip(f[~flat], above[~flat], up[~flat]):
            i = np.flatnonzero(u != np.roll(u, -1))
            if not i.size:
                continue
            j = (i + 1) % len(polygon)
            t = (h[i] / (h[i] - h[j]))[:, None]
            points = (polygon[i] + t * (polygon[j] - polygon[i]))[:, keep]
            spread = np.ptp(points, axis=0)
            points = points[np.argsort(points[:, int(spread[1] > spread[0])])]
            out.append(points.reshape(-1, 2, 2))
    if not out:
        return np.empty((0, 2, 2))
    out = np.concatenate(out)
    return out[np.hypot(*(out[:, 1] - out[:, 0]).T) > 1e-9 * size]


def _crossings(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The points ``(n, 2)`` in which pieces of ``a`` cross pieces of ``b``."""
    along, other = (a[:, 1] - a[:, 0])[:, None], (b[:, 1] - b[:, 0])[None]
    apart = b[None, :, 0] - a[:, None, 0]

    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    turn = cross(along, other)
    with np.errstate(divide="ignore", invalid="ignore"):
        s, t = cross(apart, other) / turn, cross(apart, along) / turn
        first, second = np.nonzero((turn != 0) & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1))
    return a[first, 0] + s[first, second, None] * along[first, 0]
