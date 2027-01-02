# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Shapes: boxes, spheres, cylinders, polygon slabs, and what can be made out of them.

``bounds`` is the smallest box around a shape, ``((x, y, z), (x, y, z))`` in um. ``inside`` takes
arrays of points that broadcast against each other, ``inside_meshgrid`` three coordinate vectors;
a point on the surface is inside.
"""

from __future__ import annotations

import math
from functools import cached_property

import numpy as np

from openem.em.base import (Component, array, component, entry, extent, finite, instance,
                            not_negative, number, one_of, optional, point, several)
from openem.em.rotation import RotationAroundAxis

#: A point this close to the edge of a polygon, relative to the numbers involved, lies on it
ROUNDING = 1e-14
#: Largest angle that one edge of an arc spans: the edges stay within 4e-5 radii of the circle
ARC_STEP = math.pi / 180


def across(axis: int) -> tuple[int, int]:
    """The two axes other than ``axis``, in ascending order."""
    return tuple(a for a in range(3) if a != axis)


@component
class Geometry(Component):
    """Any shape."""

    @property
    def bounds(self) -> tuple:
        raise NotImplementedError

    def inside(self, x, y, z) -> np.ndarray:
        """Whether points lie in the shape."""
        raise NotImplementedError

    def inside_meshgrid(self, x, y, z) -> np.ndarray:
        """Whether the points of a grid lie in the shape, an array ``(len(x), len(y), len(z))``."""
        x, y, z = (np.asarray(v, dtype=np.float64).ravel() for v in (x, y, z))
        return np.broadcast_to(self.inside(x[:, None, None], y[None, :, None], z[None, None, :]),
                               (x.size, y.size, z.size))

    def translated(self, x: float, y: float, z: float) -> "Transformed":
        """The shape after a shift."""
        return Transformed(geometry=self, transform=Transformed.translation(x, y, z))

    def scaled(self, x: float = 1.0, y: float = 1.0, z: float = 1.0) -> "Transformed":
        """The shape after a stretch along the axes about the origin."""
        return Transformed(geometry=self, transform=Transformed.scaling(x, y, z))

    def rotated(self, angle: float, axis) -> "Transformed":
        """The shape after a turn about a coordinate axis (0, 1, 2) or a vector through the
        origin."""
        return Transformed(geometry=self, transform=Transformed.rotation(angle, axis))

    def reflected(self, normal) -> "Transformed":
        """The mirror image of the shape in the plane through the origin across ``normal``."""
        return Transformed(geometry=self, transform=Transformed.reflection(normal))

    def array(self, offsets=None, transforms=None) -> "GeometryArray":
        """Copies of the shape, see :class:`GeometryArray`."""
        return GeometryArray(geometry=self, offsets=offsets, transforms=transforms)


@component
class Box(Geometry):
    """A box; a size may be 0 (a plane, a line, a point) or :data:`openem.em.inf`."""

    center: tuple = entry(point, (0.0, 0.0, 0.0))
    size: tuple = entry(extent)

    @classmethod
    def from_bounds(cls, rmin, rmax, **kwargs) -> "Box":
        """The box between two opposite corners. An axis that runs from ``-inf`` to ``inf`` is
        centred on 0; one end alone cannot be infinite."""
        center, size = [], []
        for low, high in zip(rmin, rmax, strict=True):
            low, high = float(low), float(high)
            if math.isinf(low) and math.isinf(high) and low < high:
                center.append(0.0)
                size.append(math.inf)
                continue
            if math.isinf(low) or math.isinf(high):
                raise ValueError(f"a box cannot reach from {low} to {high}: give a finite "
                                 "position well outside the simulation instead of the infinite end")
            if high < low:
                raise ValueError(f"the upper corner {high} lies below the lower one {low}")
            center.append((low + high) / 2)
            size.append(high - low)
        return cls(center=tuple(center), size=tuple(size), **kwargs)

    @property
    def bounds(self) -> tuple:
        return (tuple(c - s / 2 for c, s in zip(self.center, self.size)),
                tuple(c + s / 2 for c, s in zip(self.center, self.size)))

    @property
    def zero_dims(self) -> list[int]:
        """The axes along which the box is flat."""
        return [a for a in range(3) if self.size[a] == 0]

    def inside(self, x, y, z) -> np.ndarray:
        out = True
        for r, c, s in zip((x, y, z), self.center, self.size):
            out = out & (np.abs(np.asarray(r, dtype=np.float64) - c) <= s / 2)
        return out

    @classmethod
    def surfaces(cls, size, center, **kwargs) -> list:
        """The six faces of a box as flat objects of this class, in the order x-, x+, y-, y+, z-,
        z+. A ``name`` gets the face as its ending, a ``normal_dir`` points out of the box, and
        the faces named in ``exclude_surfaces`` are left out."""
        if min(size) <= 0:
            raise ValueError("a box without a volume has no closed surface")
        leave_out = kwargs.pop("exclude_surfaces", None) or ()
        out = []
        for axis in range(3):
            for sign, side in ((-1, "-"), (1, "+")):
                face = "xyz"[axis] + side
                if face in leave_out:
                    continue
                own = dict(kwargs)
                if own.get("name") is not None:
                    own["name"] = f"{own['name']}_{face}"
                if "normal_dir" in own:
                    own["normal_dir"] = side
                c, s = list(center), list(size)
                c[axis], s[axis] = center[axis] + sign * size[axis] / 2, 0.0
                out.append(cls(center=tuple(c), size=tuple(s), **own))
        return out


def flat_axis(obj) -> int:
    """The axis along which a planar object has no size; ValueError when it is not a plane."""
    flat = obj.zero_dims
    if len(flat) != 1:
        raise ValueError(f"{type(obj).__name__} must be a plane, with exactly one size of 0, "
                         f"but has the size {obj.size}")
    return flat[0]


@component
class Sphere(Geometry):
    """A ball."""

    center: tuple = entry(point, (0.0, 0.0, 0.0))
    radius: float = entry(lambda v: finite(not_negative(v)))

    @property
    def bounds(self) -> tuple:
        return (tuple(c - self.radius for c in self.center),
                tuple(c + self.radius for c in self.center))

    def inside(self, x, y, z) -> np.ndarray:
        r2 = sum((np.asarray(r, dtype=np.float64) - c) ** 2
                 for r, c in zip((x, y, z), self.center))
        return r2 <= self.radius ** 2


#: Which height of a slanted shape its radius or its polygon describes
REFERENCE_PLANES = ("bottom", "middle", "top")


@component
class Cylinder(Geometry):
    """A round cylinder along a coordinate axis, or a cone with its tip cut off.

    ``sidewall_angle`` is the angle between the wall and the axis; when it is positive the radius
    shrinks towards the upper end. ``radius`` is that at the height ``reference_plane``.
    """

    center: tuple = entry(point, (0.0, 0.0, 0.0))
    radius: float = entry(lambda v: finite(not_negative(v)))
    length: float = entry(not_negative)
    axis: int = entry(one_of(0, 1, 2), 2)
    sidewall_angle: float = entry(finite, 0.0)
    reference_plane: str = entry(one_of(*REFERENCE_PLANES), "middle")

    def _check(self) -> None:
        _check_wall(self, self.length)

    def _radius(self, height):
        """Radius at a height above the middle."""
        slope = math.tan(self.sidewall_angle)
        at = {"bottom": -self.length / 2, "middle": 0.0, "top": self.length / 2}
        return self.radius + slope * (at[self.reference_plane] - height)

    @property
    def radius_top(self) -> float:
        """Radius at the upper end; negative when the cone ends below it."""
        return self._radius(self.length / 2) if self.sidewall_angle else self.radius

    @property
    def radius_bottom(self) -> float:
        """Radius at the lower end."""
        return self._radius(-self.length / 2) if self.sidewall_angle else self.radius

    @property
    def bounds(self) -> tuple:
        reach = [max(self.radius_top, self.radius_bottom)] * 3
        reach[self.axis] = self.length / 2
        return (tuple(c - d for c, d in zip(self.center, reach)),
                tuple(c + d for c, d in zip(self.center, reach)))

    def inside(self, x, y, z) -> np.ndarray:
        r = [np.asarray(v, dtype=np.float64) - c for v, c in zip((x, y, z), self.center)]
        p, q = across(self.axis)
        w = r[self.axis]
        radius = self._radius(w) if self.sidewall_angle else self.radius
        return ((np.abs(w) <= self.length / 2) & (radius >= 0)
                & (r[p] ** 2 + r[q] ** 2 <= radius ** 2))


def _check_wall(shape, length: float) -> None:
    if abs(shape.sidewall_angle) >= math.pi / 2:
        raise ValueError(f"{type(shape).__name__}.sidewall_angle must lie between -pi/2 and pi/2")
    if shape.sidewall_angle and math.isinf(length):
        raise ValueError(f"a {type(shape).__name__} with slanted walls needs a finite length")


@component
class PolySlab(Geometry):
    """A polygon extruded along a coordinate axis.

    ``vertices`` are the corners in the plane across ``axis``, ``(n, 2)`` along the two other axes
    in ascending order; the polygon is closed by itself and must not cross itself.
    ``slab_bounds`` are the two ends along ``axis``. ``dilation`` moves every edge outwards by that
    distance. With a positive ``sidewall_angle`` the cross-section shrinks towards the upper end:
    an edge moves inwards by the tangent of the angle per unit of height, and the polygon given is
    the one at ``reference_plane``.

    ``bulges`` bends edges into arcs of circles, one number per vertex for the edge that starts
    there: the tangent of a quarter of the angle of the arc, 0 for a straight edge and 1 for half a
    circle. It is positive when the arc lies to the right of the way from the vertex to the next
    one, which is outside a polygon whose vertices run counterclockwise. The arcs are drawn as
    edges of at most :data:`ARC_STEP` each.
    """

    vertices: np.ndarray = entry(array(2))
    slab_bounds: tuple = entry(several(number, 2))
    axis: int = entry(one_of(0, 1, 2), 2)
    sidewall_angle: float = entry(finite, 0.0)
    reference_plane: str = entry(one_of(*REFERENCE_PLANES), "middle")
    dilation: float = entry(finite, 0.0)
    bulges: tuple | None = entry(optional(several(finite)), None)

    def _check(self) -> None:
        if self.vertices.shape[1] != 2 or len(self.vertices) < 3:
            raise ValueError("PolySlab.vertices must be at least three points of two coordinates")
        if self.bulges is not None and len(self.bulges) != len(self.vertices):
            raise ValueError(f"PolySlab.bulges must have one entry for each of the "
                             f"{len(self.vertices)} vertices, not {len(self.bulges)}")
        if self.bulges is not None and any(self.bulges) and (self.dilation or self.sidewall_angle):
            raise NotImplementedError("PolySlab.bulges cannot be combined with a dilation or a "
                                      "sidewall_angle: draw the arcs as short edges")
        low, high = self.slab_bounds
        if not low <= high:
            raise ValueError(f"PolySlab.slab_bounds must go from the lower to the upper end, not "
                             f"from {low} to {high}")
        if math.isinf(low) != math.isinf(high):
            raise ValueError("PolySlab.slab_bounds cannot be infinite at one end only")
        _check_wall(self, self.length)
        outline = self._outline
        if _crosses_itself(outline):
            raise ValueError("PolySlab.vertices make a polygon that crosses itself: give its "
                             "parts as separate slabs")
        if len(outline) < 3 or _area(outline) <= ROUNDING * np.ptp(outline, axis=0).max() ** 2:
            raise ValueError("PolySlab.vertices enclose no area")
        for name in ("reference_polygon", "base_polygon", "top_polygon"):
            moved = getattr(self, name)
            edges = np.roll(outline, -1, axis=0) - outline
            if (not np.all(np.sum((np.roll(moved, -1, axis=0) - moved) * edges, axis=1) > 0)
                    or (moved is not outline and _crosses_itself(moved))):
                raise ValueError(
                    "PolySlab.dilation or its sidewall_angle moves the edges so far that some of "
                    f"them vanish or cross ({name}): make it smaller")

    @property
    def length(self) -> float:
        """Extent along the axis."""
        return self.slab_bounds[1] - self.slab_bounds[0]

    @cached_property
    def _outline(self) -> np.ndarray:
        """The vertices counterclockwise, with the arcs drawn as short edges and without points
        that repeat the one before."""
        v = self.vertices
        if self.bulges is not None and any(self.bulges):
            v = np.concatenate([_arc(a, b, bulge) for a, b, bulge
                                in zip(v, np.roll(v, -1, axis=0), self.bulges)])
        v = v[np.any(v != np.roll(v, 1, axis=0), axis=1)]
        return v if len(v) < 3 or _area(v) >= 0 else v[::-1]

    @cached_property
    def _corner_shift(self) -> np.ndarray:
        """How far each vertex moves when every edge moves outwards by 1: along ``n1 + n2``, the
        sum of the unit normals of the two edges that meet there, by ``1 / (1 + n1 . n2)``."""
        edges = np.roll(self._outline, -1, axis=0) - self._outline
        after = np.stack([edges[:, 1], -edges[:, 0]], axis=1) / np.hypot(*edges.T)[:, None]
        before = np.roll(after, 1, axis=0)
        return (before + after) / (1.0 + np.sum(before * after, axis=1))[:, None]

    def _growth(self, height):
        """How far the edges have moved outwards at positions along the axis."""
        if not self.sidewall_angle:
            return self.dilation
        low, high = self.slab_bounds
        at = {"bottom": low, "middle": (low + high) / 2, "top": high}[self.reference_plane]
        return self.dilation + math.tan(self.sidewall_angle) * (at - height)

    def _polygon(self, growth: float) -> np.ndarray:
        return self._outline + growth * self._corner_shift if growth else self._outline

    @cached_property
    def reference_polygon(self) -> np.ndarray:
        """The polygon at the reference plane, after the dilation, counterclockwise."""
        return self._polygon(self.dilation)

    @cached_property
    def base_polygon(self) -> np.ndarray:
        """The polygon at the lower end, vertex by vertex above that of ``reference_polygon``."""
        return self._polygon(self._growth(self.slab_bounds[0]))

    @cached_property
    def top_polygon(self) -> np.ndarray:
        """The polygon at the upper end."""
        return self._polygon(self._growth(self.slab_bounds[1]))

    @property
    def bounds(self) -> tuple:
        both = np.concatenate([self.base_polygon, self.top_polygon])
        return tuple(tuple(float(v) for v in np.insert(ends, self.axis, end))
                     for ends, end in zip((both.min(axis=0), both.max(axis=0)), self.slab_bounds))

    def inside(self, x, y, z) -> np.ndarray:
        r = [np.asarray(v, dtype=np.float64) for v in (x, y, z)]
        p, q = across(self.axis)
        w, (low, high) = r[self.axis], self.slab_bounds
        within = (np.ones(w.shape, dtype=bool) if math.isinf(high)
                  else np.abs(w - (low + high) / 2) <= (high - low) / 2)
        if not self.sidewall_angle:
            # a point outside the rectangle around the polygon needs no look at every edge
            a, b = np.broadcast_arrays(r[p], r[q])
            least, most = self.reference_polygon.min(axis=0), self.reference_polygon.max(axis=0)
            slack = 4 * ROUNDING * (np.abs(least) + np.abs(most) + most - least).sum()
            near = ((a >= least[0] - slack) & (a <= most[0] + slack)
                    & (b >= least[1] - slack) & (b <= most[1] + slack))
            if near.shape == within.shape:
                near &= within
            held = np.zeros(near.shape, dtype=bool)
            held[near] = _in_polygon(a[near], b[near], *self.reference_polygon.T)
            return within & held
        growth = self._growth(w)
        corners = [[v0 + growth * v1 for v0, v1 in zip(self._outline[:, d],
                                                       self._corner_shift[:, d])] for d in (0, 1)]
        return within & _in_polygon(r[p], r[q], *corners)


def _arc(start: np.ndarray, end: np.ndarray, bulge: float) -> np.ndarray:
    """Points of an arc from ``start`` to ``end``, without its end: the corners of edges that each
    span the same angle, a little below :data:`ARC_STEP`."""
    if not bulge or np.array_equal(start, end):
        return start[None]
    half = 2 * math.atan(bulge)                      # half of the angle of the arc
    count = math.ceil(2 * abs(half) / ARC_STEP - 1e-9) + 1
    chord = end - start
    # the centre lies to the left of the chord by cot(half) times half of its length
    center = (start + end) / 2 + np.array([-chord[1], chord[0]]) / (2 * math.tan(half))
    turn = 2 * half * np.arange(count) / count
    r = start - center
    return center + np.stack([np.cos(turn) * r[0] - np.sin(turn) * r[1],
                              np.sin(turn) * r[0] + np.cos(turn) * r[1]], axis=1)


def _area(v: np.ndarray) -> float:
    """Signed area of a polygon, positive when it runs counterclockwise."""
    v = v - v[0]
    after = np.roll(v, -1, axis=0)
    return 0.5 * float(np.sum(v[:, 0] * after[:, 1] - v[:, 1] * after[:, 0]))


def _crosses_itself(v: np.ndarray) -> bool:
    """Whether two edges of a polygon that do not follow each other have a point in common."""
    a, b = v, np.roll(v, -1, axis=0)
    n = len(v)

    def side(p, q, r):
        """Which side of the line from p to q the point r lies on."""
        return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1])
                       - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))

    for i in range(n - 2):
        # edge i against the later ones, but for its two neighbours
        j = np.arange(i + 2, n if i else n - 1)
        near = np.all((np.minimum(a[j], b[j]) <= np.maximum(a[i], b[i]))
                      & (np.maximum(a[j], b[j]) >= np.minimum(a[i], b[i])), axis=1)
        j = j[near]
        if np.any((side(a[i], b[i], a[j]) * side(a[i], b[i], b[j]) < 0)
                  & (side(a[j], b[j], a[i]) * side(a[j], b[j], b[i]) < 0)):
            return True
    return False


def _past_edge(p: np.ndarray, q: np.ndarray, p1, q1, p2, q2) -> tuple:
    """Whether a ray from each point along ``+p`` crosses an edge, and whether the point lies on it."""
    dp, dq = p2 - p1, q2 - q1
    # twice the area of the triangle between the edge and the point
    area = dp * (q - q1) - dq * (p - p1)
    crossed = ((q1 > q) != (q2 > q)) & ((area > 0) == (dq > 0))
    reach = np.abs(dp) + np.abs(dq)
    slack = ROUNDING * (reach + np.abs(p1) + np.abs(q1))
    touched = ((np.abs(area) <= slack * reach)
               & (p >= np.minimum(p1, p2) - slack) & (p <= np.maximum(p1, p2) + slack)
               & (q >= np.minimum(q1, q2) - slack) & (q <= np.maximum(q1, q2) + slack))
    return crossed, touched


def _in_polygon(p: np.ndarray, q: np.ndarray, corners_p, corners_q) -> np.ndarray:
    """Whether points lie in a polygon or on its edge: the edges that a ray along ``+p`` crosses
    are counted. The corners may themselves be arrays, one polygon per point."""
    if np.ndim(p) == np.ndim(q) == 1 and np.ndim(corners_p[0]) == 0:
        return _in_one_polygon(p, q, corners_p, corners_q)
    odd = np.zeros(np.broadcast(p, q, corners_p[0]).shape, dtype=bool)
    edge = np.zeros_like(odd)
    for i in range(len(corners_p)):
        crossed, touched = _past_edge(p, q, corners_p[i - 1], corners_q[i - 1], corners_p[i], corners_q[i])
        odd ^= crossed
        edge |= touched
    return odd | edge


def _in_one_polygon(p: np.ndarray, q: np.ndarray, corners_p, corners_q) -> np.ndarray:
    """The same for one polygon and points in a row: for few points all edges at once. Of many points only
    those between the two ends of an edge along q can lie on it or have it on their ray, so they are sorted
    by q and each edge looks at its own."""
    if p.size <= 2 * len(corners_p):
        ends = [np.asarray(c, dtype=np.float64)[:, None] for c in (corners_p, corners_q)]
        crossed, touched = _past_edge(p, q, *(np.roll(c, 1, axis=0) for c in ends), *ends)
        return (crossed.sum(axis=0) % 2 == 1) | touched.any(axis=0)
    order = np.argsort(q)
    p, q = p[order], q[order]
    odd, out = np.zeros(p.size, dtype=bool), np.empty(p.size, dtype=bool)
    edge = np.zeros_like(odd)
    for i in range(len(corners_p)):
        p1, q1, p2, q2 = corners_p[i - 1], corners_q[i - 1], corners_p[i], corners_q[i]
        slack = ROUNDING * (abs(p2 - p1) + abs(q2 - q1) + abs(p1) + abs(q1))
        a = np.searchsorted(q, min(q1, q2) - slack, "left")
        b = np.searchsorted(q, max(q1, q2) + slack, "right")
        if a < b:
            crossed, touched = _past_edge(p[a:b], q[a:b], p1, q1, p2, q2)
            odd[a:b] ^= crossed
            edge[a:b] |= touched
    out[order] = odd | edge
    return out


@component
class GeometryGroup(Geometry):
    """Several shapes taken as one."""

    geometries: tuple = entry(several(instance("Geometry"), least=1))

    @property
    def bounds(self) -> tuple:
        low, high = zip(*(g.bounds for g in self.geometries))
        return tuple(map(min, zip(*low))), tuple(map(max, zip(*high)))

    def inside(self, x, y, z) -> np.ndarray:
        out = self.geometries[0].inside(x, y, z)
        for g in self.geometries[1:]:
            out = out | g.inside(x, y, z)
        return out


@component
class ClipOperation(Geometry):
    """Two shapes combined: ``"union"``, ``"intersection"``, ``"difference"`` (the first without
    the second) or ``"symmetric_difference"`` (what lies in exactly one of them)."""

    operation: str = entry(one_of("union", "intersection", "difference", "symmetric_difference"))
    geometry_a: Geometry = entry(instance("Geometry"))
    geometry_b: Geometry = entry(instance("Geometry"))

    @property
    def bounds(self) -> tuple:
        (low_a, high_a), (low_b, high_b) = self.geometry_a.bounds, self.geometry_b.bounds
        if self.operation == "difference":
            return low_a, high_a
        if self.operation != "intersection":
            return tuple(map(min, low_a, low_b)), tuple(map(max, high_a, high_b))
        low, high = tuple(map(max, low_a, low_b)), tuple(map(min, high_a, high_b))
        if any(a > b for a, b in zip(low, high)):
            return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        return low, high

    def combine(self, in_a: np.ndarray, in_b: np.ndarray) -> np.ndarray:
        """Whether points lie in the result, from whether they lie in either shape."""
        if self.operation == "union":
            return in_a | in_b
        if self.operation == "intersection":
            return in_a & in_b
        return in_a & ~in_b if self.operation == "difference" else in_a ^ in_b

    def inside(self, x, y, z) -> np.ndarray:
        return self.combine(np.asarray(self.geometry_a.inside(x, y, z)),
                            np.asarray(self.geometry_b.inside(x, y, z)))


@component
class Transformed(Geometry):
    """A shape moved, turned or stretched by a 4 x 4 matrix that acts on ``(x, y, z, 1)``."""

    geometry: Geometry = entry(instance("Geometry"))
    transform: np.ndarray = entry(array(2), tuple(map(tuple, np.eye(4).tolist())))

    def _check(self) -> None:
        t = self.transform
        if t.shape != (4, 4) or np.any(t[3] != (0, 0, 0, 1)) or np.linalg.det(t) == 0:
            raise ValueError("Transformed.transform must be a 4 x 4 matrix that can be inverted, "
                             "with (0, 0, 0, 1) as its last row")

    @staticmethod
    def translation(x: float, y: float, z: float) -> np.ndarray:
        """The matrix of a shift."""
        out = np.eye(4)
        out[:3, 3] = x, y, z
        return out

    @staticmethod
    def scaling(x: float = 1.0, y: float = 1.0, z: float = 1.0) -> np.ndarray:
        """The matrix of a stretch along the axes about the origin."""
        return np.diag([x, y, z, 1.0])

    @staticmethod
    def rotation(angle: float, axis) -> np.ndarray:
        """The matrix of a turn about a coordinate axis (0, 1, 2) or a vector through the origin,
        by Rodrigues' formula; counterclockwise when seen against the axis."""
        out = np.eye(4)
        out[:3, :3] = RotationAroundAxis(axis=axis, angle=angle).matrix
        return out

    @staticmethod
    def identity() -> np.ndarray:
        """The matrix that changes nothing."""
        return np.eye(4)

    @staticmethod
    def reflection(normal) -> np.ndarray:
        """The matrix of a mirror in the plane through the origin across the vector ``normal``."""
        n = np.array(point(normal))
        if not n.any():
            raise ValueError("the normal of a mirror must not be a vector without a length")
        out = np.eye(4)
        out[:3, :3] -= 2 * np.outer(n, n) / (n @ n)
        return out

    @staticmethod
    def preserves_axis(transform, axis: int) -> bool:
        """Whether a matrix leaves the direction of a coordinate axis as it is, up to its sign."""
        moved = np.asarray(transform)[:3, axis]
        return bool(np.all(np.abs(np.delete(moved, axis)) <= 1e-12 * abs(moved[axis])))

    @cached_property
    def inverse(self) -> np.ndarray:
        """The matrix that takes a point back to the shape as it was."""
        return np.linalg.inv(self.transform)

    @property
    def bounds(self) -> tuple:
        ends = np.array(self.geometry.bounds)
        if not np.all(np.isfinite(ends)):
            raise ValueError("a shape of infinite extent cannot be transformed: give it a finite "
                             "size that reaches well outside the simulation")
        corners = np.array([[ends[i, 0], ends[j, 1], ends[k, 2], 1.0]
                            for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        moved = (corners @ self.transform.T)[:, :3]
        return tuple(map(float, moved.min(axis=0))), tuple(map(float, moved.max(axis=0)))

    def inside(self, x, y, z) -> np.ndarray:
        r = [np.asarray(v, dtype=np.float64) for v in (x, y, z)]
        back = self.inverse
        return self.geometry.inside(*(back[i, 0] * r[0] + back[i, 1] * r[1] + back[i, 2] * r[2]
                                      + back[i, 3] for i in range(3)))


@component
class GeometryArray(Geometry):
    """Copies of one shape: each is ``geometry`` after one of the ``transforms`` (4 x 4 matrices
    without a shift) and then moved by one of the ``offsets`` (um). Either list may be left out."""

    geometry: Geometry = entry(instance("Geometry"))
    offsets: tuple | None = entry(optional(several(point, least=1)), None)
    transforms: tuple | None = entry(optional(several(array(2), least=1)), None)

    def _check(self) -> None:
        if self.transforms is not None:
            if any(t.shape != (4, 4) or np.any(t[:3, 3]) for t in self.transforms):
                raise ValueError("GeometryArray.transforms must be 4 x 4 matrices without a shift: "
                                 "give it as offsets")
            if self.offsets is not None and len(self.offsets) != len(self.transforms):
                raise ValueError(f"GeometryArray has {len(self.offsets)} offsets for "
                                 f"{len(self.transforms)} transforms")

    @property
    def num_geometries(self) -> int:
        return len(self.offsets or self.transforms or (None,))

    @cached_property
    def _geometry_group(self) -> GeometryGroup:
        """The copies one by one."""
        return GeometryGroup(geometries=[
            Transformed(geometry=self.geometry, transform=Transformed.translation(*shift) @ turn)
            for shift, turn in zip(self.offsets or ((0.0,) * 3,) * self.num_geometries,
                                   self.transforms or (np.eye(4),) * self.num_geometries)])

    @property
    def bounds(self) -> tuple:
        return self._geometry_group.bounds

    def inside(self, x, y, z) -> np.ndarray:
        return self._geometry_group.inside(x, y, z)
