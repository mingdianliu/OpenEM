# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The structures of a simulation with symmetry planes, completed to both sides of every plane.

``symmetry`` says that the lower half of the domain is the mirror image of the upper one. The
reference solver takes only what lies on the upper side of a plane and never looks at the rest, so
a structure may be given there alone: a quarter of a lens, or half of a pixelated design. OpenEM
runs the whole domain, so such a structure is reflected here, and what is given on the lower side
only is left out. Structures that are symmetric already are not touched, not even in the last bit.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from openem.scene.geometry import surface_of
from openem.scene.kinds import library, name_of

#: Positions closer than this fraction of the domain are the same.
TOLERANCE = 1e-9

_DONE: OrderedDict = OrderedDict()      # id -> (the simulation, the completed one)
_KEEP = 8


def complete(sim):
    """``sim`` with structures that are symmetric about its symmetry planes, on the same grid;
    ``sim`` itself where they are already."""
    if not any(int(s) for s in sim.symmetry):
        return sim
    known = _DONE.get(id(sim))
    if known is not None and known[0] is sim:
        return known[1]
    structures = list(sim.structures)
    for d in range(3):
        if int(sim.symmetry[d]):
            plane = _Plane(d, float(sim.center[d]), TOLERANCE * _extent(sim))
            if plane.medium(sim.medium) is not sim.medium:
                raise NotImplementedError(
                    f"the background medium is not symmetric about the symmetry plane of the "
                    f"{'xyz'[d]} axis: give it as a structure, or take the symmetry out")
            structures = plane.both_sides(structures)
    out = sim
    if len(structures) != len(sim.structures) or any(
            a is not b for a, b in zip(structures, sim.structures)):
        out = sim.updated_copy(structures=structures,
                               grid_spec=library(sim).GridSpec.from_grid(sim.grid))
        for a in "xyz":
            if not np.array_equal(np.asarray(getattr(sim.grid.boundaries, a)),
                                  np.asarray(getattr(out.grid.boundaries, a))):
                raise AssertionError("completing the structures must not move the grid")
    for key, value in ((id(sim), (sim, out)), (id(out), (out, out))):
        _DONE[key] = value
        while len(_DONE) > _KEEP:
            _DONE.popitem(last=False)
    return out


def _extent(sim) -> float:
    return max(float(s) for s in sim.size) or 1.0


class _Plane:
    """The mirror at ``at`` on axis ``d``; ``tol`` is the length below which positions agree."""

    def __init__(self, d: int, at: float, tol: float):
        self.d, self.at, self.tol = d, at, tol

    # -- structures ---------------------------------------------------------------------------

    def both_sides(self, structures: list) -> list:
        if self._paired(structures):
            return structures
        out = []
        for st in structures:
            medium = self.medium(st.medium)
            if medium is st.medium:
                parts = self.parts(st.geometry)
                if len(parts) == 1 and parts[0] is st.geometry:
                    out.append(st)
                elif parts:
                    whole = parts[0] if len(parts) == 1 else library(st).GeometryGroup(geometries=parts)
                    out.append(st.updated_copy(geometry=whole))
                continue
            upper = self.upper(st.geometry)            # the medium differs from side to side
            if upper is not None:
                out.append(st.updated_copy(geometry=upper))
                out.append(st.updated_copy(geometry=self.image(upper), medium=medium))
        return out

    def _paired(self, structures: list) -> bool:
        """Whether every shape already has its image among the shapes of the same medium."""
        groups: dict = {}
        for st in structures:
            if self.medium(st.medium) is not st.medium:
                return False
            for g in _elements(st.geometry):
                if not self.same(g, self.image(g)):
                    key = _numbers(g)
                    if key is None:
                        return False
                    groups.setdefault((id(st.medium), key[0], key[1].size), []).append(
                        (key[1], _numbers(self.image(g))[1]))
        for pairs in groups.values():
            here, there = (np.array(v) for v in zip(*pairs))
            if any(np.abs(here - image).max(axis=1).min() > self.tol for image in there):
                return False
        return True

    # -- shapes -------------------------------------------------------------------------------

    def parts(self, g) -> list:
        """What the shape becomes: itself if it is symmetric, itself and its image if it lies on
        the upper side, nothing if it lies on the lower side, and otherwise its upper part and the
        image of that."""
        if name_of(g) == "GeometryGroup":
            old = list(g.geometries)
            new = [p for part in old for p in self.parts(part)]
            return [g] if len(new) == len(old) and all(a is b for a, b in zip(old, new)) else new
        if self.same(g, self.image(g)):
            return [g]
        upper = self.upper(g)
        if upper is None:
            return []
        if upper is not g and surface_of(g) is not None:
            return [library(g).TriangleMesh.from_triangles(self._closed(surface_of(g).triangles))]
        if name_of(g) == "Box" and upper is not g:
            half = upper.center[self.d] + upper.size[self.d] / 2 - self.at
            return [_box(g, self.d, self.at, 2 * half)]
        return [upper, self.image(upper)]

    def upper(self, g):
        """The part of the shape on the upper side; the shape itself when it lies there, None when
        nothing does."""
        lo, hi = (float(b[self.d]) for b in g.bounds)
        if lo >= self.at - self.tol:
            return g
        if hi <= self.at + self.tol:
            return None
        if name_of(g) == "GeometryGroup":
            parts = [p for p in map(self.upper, g.geometries) if p is not None]
            return library(g).GeometryGroup(geometries=parts)
        if name_of(g) == "Box":
            if np.isinf(hi):                           # infinite, so far beyond any domain
                hi = self.at + 1e6 * (1.0 + abs(self.at))
            return _box(g, self.d, 0.5 * (self.at + hi), hi - self.at)
        far = (hi if np.isfinite(hi) else self.at + 1e6 * (1.0 + abs(self.at))) - self.at + 1.0
        center, size = [0.0] * 3, [library(g).inf] * 3
        center[self.d], size[self.d] = self.at + 0.5 * far, far
        lib = library(g)
        return lib.ClipOperation(operation="intersection", geometry_a=g,
                                 geometry_b=lib.Box(center=tuple(center), size=tuple(size)))

    def _closed(self, triangles: np.ndarray) -> np.ndarray:
        """The upper part of a closed surface that the mirror cuts, and the image of it. The two meet in
        the mirror, so that together they are closed again."""
        t, d = np.array(triangles), self.d
        height = t[..., d] - self.at
        height[np.abs(height) <= self.tol] = 0.0
        t[..., d][height == 0.0] = self.at
        above = np.sum(height > 0, axis=1)
        whole = np.all(height >= 0, axis=1) & (above > 0)        # one that lies in the mirror is dropped

        def cut(rows, a, b):
            """Where the edge from corner ``a``, above, to corner ``b``, not above, meets the mirror."""
            r = np.arange(len(rows))
            p, q, h, g = t[rows][r, a], t[rows][r, b], height[rows][r, a], height[rows][r, b]
            at = p + (h / (h - g))[:, None] * (q - p)
            at[:, d] = self.at
            return np.where((g == 0.0)[:, None], q, at)

        one, two = (np.flatnonzero((above == n) & ~whole) for n in (1, 2))
        tip, low = np.argmax(height[one], axis=1), np.argmin(height[two], axis=1)
        p, a, b = t[one][np.arange(one.size), tip], cut(one, tip, (tip + 1) % 3), cut(one, tip, (tip + 2) % 3)
        q, r = (t[two][np.arange(two.size), (low + n) % 3] for n in (1, 2))
        c, e = cut(two, (low + 2) % 3, low), cut(two, (low + 1) % 3, low)
        half = np.concatenate([t[whole], np.stack([p, a, b], axis=1), np.stack([q, r, c], axis=1),
                               np.stack([q, c, e], axis=1)])
        image = half[:, ::-1].copy()
        image[..., d] = 2 * self.at - image[..., d]
        return np.concatenate([half, image])

    def image(self, g):
        """The mirror image of a shape."""
        kind, d = name_of(g), self.d
        if kind in ("Box", "Sphere", "Cylinder"):
            center = list(g.center)
            center[d] = 2 * self.at - center[d]
            turned = _upside_down(g) if kind == "Cylinder" and g.axis == d else {}
            return g.updated_copy(center=tuple(center), **turned)
        if kind == "PolySlab" and g.axis == d:
            lo, hi = g.slab_bounds
            return g.updated_copy(slab_bounds=(2 * self.at - hi, 2 * self.at - lo), **_upside_down(g))
        if kind == "PolySlab":
            vertices = np.array(g.vertices, dtype=np.float64)
            column = [a for a in range(3) if a != g.axis].index(d)
            vertices[:, column] = 2 * self.at - vertices[:, column]
            bulges = getattr(g, "bulges", None)        # arcs turn the other way in the image
            return g.updated_copy(vertices=vertices,
                                  **({} if bulges is None else {"bulges": -np.asarray(bulges)}))
        if kind == "GeometryGroup":
            return g.updated_copy(geometries=tuple(self.image(p) for p in g.geometries))
        if kind == "ClipOperation":
            return g.updated_copy(geometry_a=self.image(g.geometry_a),
                                  geometry_b=self.image(g.geometry_b))
        flip = np.eye(4)
        flip[d, d], flip[d, 3] = -1.0, 2 * self.at
        return library(g).Transformed(geometry=g, transform=flip)

    def same(self, a, b) -> bool:
        """Whether two shapes, one the image of the other, are the same shape."""
        kind = name_of(a)
        if kind != name_of(b):
            return False
        if kind == "GeometryGroup":
            left, right = [_numbers(g) for g in a.geometries], [_numbers(g) for g in b.geometries]
            if any(v is None for v in left + right):
                return all(self.same(p, q) for p, q in zip(a.geometries, b.geometries))
            return all(any(p[0] == q[0] and p[1].size == q[1].size
                           and np.abs(p[1] - q[1]).max() <= self.tol for q in right) for p in left)
        if kind == "ClipOperation":
            return self.same(a.geometry_a, b.geometry_a) and self.same(a.geometry_b, b.geometry_b)
        if kind == "PolySlab":
            return self._same_slab(a, b)
        p, q = _numbers(a), _numbers(b)
        return p is not None and p[0] == q[0] and np.abs(p[1] - q[1]).max() <= self.tol

    def _same_slab(self, a, b) -> bool:
        if (a.axis, a.reference_plane if a.sidewall_angle else "") != (
                b.axis, b.reference_plane if b.sidewall_angle else ""):
            return False
        if a.sidewall_angle != b.sidewall_angle or np.shape(a.vertices) != np.shape(b.vertices):
            return False
        if any(abs(u - v) > self.tol for u, v in zip(a.slab_bounds, b.slab_bounds) if u != v):
            return False
        if a.axis == self.d:
            return True
        if getattr(a, "bulges", None) is not None:
            return False
        # the same corners and the same middles of the edges, in whatever order they are given
        p, q = (np.asarray(g.vertices, dtype=np.float64) for g in (a, b))
        return _same_points(p, q, self.tol) and _same_points(
            0.5 * (p + np.roll(p, -1, axis=0)), 0.5 * (q + np.roll(q, -1, axis=0)), self.tol)

    # -- media --------------------------------------------------------------------------------

    def medium(self, medium):
        """The mirror image of a medium: the medium itself when it is symmetric."""
        if name_of(medium) == "FullyAnisotropicMedium":
            flip = np.eye(3)
            flip[self.d, self.d] = -1.0
            new = {k: flip @ np.asarray(getattr(medium, k), dtype=np.float64) @ flip
                   for k in ("permittivity", "conductivity")}
            if all(np.array_equal(v, np.asarray(getattr(medium, k))) for k, v in new.items()):
                return medium
            return medium.updated_copy(**new)
        if medium.is_spatially_uniform and getattr(medium, "modulation_spec", None) is None:
            return medium
        return self._image_of_data(medium)

    def _image_of_data(self, obj):
        """A model, tuple or data array with every data array in it reflected; the object itself
        when that changes nothing."""
        axis = "xyz"[self.d]
        if axis in getattr(obj, "dims", ()) and obj.sizes[axis] > 1:
            order = np.argsort(-obj[axis].values, kind="stable")
            back = obj.isel({axis: order})
            back = back.assign_coords({axis: 2 * self.at - back[axis].values})
            here, there = obj[axis].values, back[axis].values
            scale = np.abs(obj.values).max() or 1.0
            if (np.abs(here - there).max() <= self.tol
                    and np.abs(obj.values - back.values).max() <= 1e-6 * scale):
                return obj
            return back
        if hasattr(obj, "dims"):
            return obj
        if isinstance(obj, (tuple, list)):
            new = [self._image_of_data(v) for v in obj]
            return obj if all(a is b for a, b in zip(obj, new)) else type(obj)(new)
        if "Unstructured" in "".join(c.__name__ for c in type(obj).__mro__):
            raise NotImplementedError(
                "a medium given on an unstructured grid cannot be reflected at a symmetry plane: "
                "give the structure on both sides and take the symmetry out of the simulation")
        fields = getattr(type(obj), "model_fields", None) or getattr(obj, "__dataclass_fields__", {})
        new = {}
        for name in fields:
            if name in ("attrs", "type"):
                continue
            old = getattr(obj, name, None)
            image = self._image_of_data(old)
            if image is not old:
                new[name] = image
        return obj.updated_copy(**new) if new else obj


def _elements(g):
    """The shapes of a group, of groups in it as well; the shape itself if it is none."""
    if name_of(g) != "GeometryGroup":
        yield g
        return
    for part in g.geometries:
        yield from _elements(part)


def _numbers(g):
    """``(what cannot differ, the numbers)`` that describe a simple shape, or None."""
    kind = name_of(g)
    if kind == "Box":
        return kind, np.nan_to_num(np.array([*g.center, *g.size], dtype=np.float64))
    if kind == "Sphere":
        return kind, np.array([*g.center, g.radius], dtype=np.float64)
    if kind == "Cylinder":
        wall = (g.sidewall_angle, g.reference_plane) if g.sidewall_angle else ()
        return (kind, g.axis, *wall), np.nan_to_num(
            np.array([*g.center, g.radius, g.length], dtype=np.float64))
    if kind == "PolySlab" and getattr(g, "bulges", None) is None:
        # the corners and the middles of the edges, each in an order that depends on neither the
        # first corner nor the sense of rotation
        p = np.asarray(g.vertices, dtype=np.float64)
        wall = (float(g.sidewall_angle), g.reference_plane) if g.sidewall_angle else ()
        return (kind, g.axis, float(g.dilation), *wall), np.concatenate(
            [np.nan_to_num(np.array(g.slab_bounds, dtype=np.float64)), _sorted(p),
             _sorted(0.5 * (p + np.roll(p, -1, axis=0)))])
    return None


def _sorted(points: np.ndarray) -> np.ndarray:
    """The coordinates of points in the order of their positions, which rounding does not change."""
    step = 1e-7 * (np.abs(points).max() or 1.0)
    at = np.round(points / step + 0.123)
    return points[np.lexsort((at[:, 1], at[:, 0]))].reshape(-1)


def _same_points(p: np.ndarray, q: np.ndarray, tol: float) -> bool:
    return all(np.abs(q - point).max(axis=1).min() <= tol for point in p)


def _box(g, d: int, center: float, size: float):
    """The box ``g`` with another extent along axis ``d``."""
    c, s = list(g.center), list(g.size)
    c[d], s[d] = center, size
    return g.updated_copy(center=tuple(c), size=tuple(s))


def _upside_down(g) -> dict:
    """What changes in a shape with slanted walls when its axis is reversed."""
    if not g.sidewall_angle:
        return {}
    return {"sidewall_angle": -g.sidewall_angle,
            "reference_plane": {"bottom": "top", "top": "bottom", "middle": "middle"}[g.reference_plane]}
