# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Bodies given by a closed surface of triangles, as in an STL file."""

from __future__ import annotations

import pathlib
import struct
from functools import cached_property

import numpy as np

from openem.em.base import array, component, entry
from openem.em.geometry import Geometry, GeometryGroup

#: A point this close to the surface, relative to the size of the body, lies on it
ON_SURFACE = 1e-9
#: Pairs of a point and a triangle that are looked at together
CHUNK = 4_000_000


@component
class TriangleMesh(Geometry):
    """The body inside a closed surface of ``triangles``, ``(n, 3, 3)``: the three corners of each,
    in um. The surface has no holes, so that every edge belongs to two triangles (or to an even
    number of them).

    Several bodies may be drawn in one surface. What two of them share is inside when the corners of all
    triangles run the same way round as seen from outside, as an STL file has them; a cavity has them the
    other way round. Where they run either way, every crossing of the surface changes the side."""

    triangles: np.ndarray = entry(array(3))

    def _check(self) -> None:
        if self.triangles.shape[1:] != (3, 3) or len(self.triangles) < 4:
            raise ValueError("TriangleMesh.triangles must be at least four triangles of three "
                             "corners with three coordinates")
        _, corner = np.unique(self.triangles.reshape(-1, 3), axis=0, return_inverse=True)
        a = corner.reshape(-1, 3)
        edges = np.sort(np.stack([a, np.roll(a, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
        edges, count = np.unique(edges[edges[:, 0] != edges[:, 1]], axis=0, return_counts=True)
        if np.any(count % 2):
            raise ValueError(f"TriangleMesh: {int(np.sum(count % 2))} edges of the surface have no "
                             "triangle on one side, so it does not enclose a body: close its holes "
                             "first (corners that belong together must have equal coordinates)")

    @classmethod
    def from_triangles(cls, triangles, **fields) -> "TriangleMesh":
        """The body inside the triangles ``(n, 3, 3)``."""
        return cls(triangles=triangles, **fields)

    @classmethod
    def from_vertices_faces(cls, vertices, faces, **fields) -> "TriangleMesh":
        """The body inside the triangles whose corners are the ``vertices`` ``(m, 3)`` with the
        numbers ``faces`` ``(n, 3)``."""
        return cls(triangles=np.asarray(vertices, dtype=np.float64)[np.asarray(faces)], **fields)

    @classmethod
    def from_stl(cls, filename, scale: float = 1.0, origin=(0.0, 0.0, 0.0),
                 solid_index: int | None = None) -> "TriangleMesh | GeometryGroup":
        """The body in an STL file, whose lengths are in units of ``scale`` um, with its origin put
        at ``origin`` (um). A file with several solids gives a group of them, or the one with the
        number ``solid_index``."""
        solids = [cls(triangles=t * scale + np.asarray(origin, dtype=np.float64))
                  for t in _read_stl(pathlib.Path(filename).read_bytes())]
        if solid_index is not None:
            return solids[solid_index]
        return solids[0] if len(solids) == 1 else GeometryGroup(geometries=solids)

    def to_stl(self, filename, *, binary: bool = True) -> None:
        """Write the surface as an STL file, with the lengths in um."""
        corners, normals = self.triangles, self.normals
        # the corners run counterclockwise when seen from outside
        turned = np.einsum("ij,ij->i", self._across, normals) < 0
        corners = np.where(turned[:, None, None], corners[:, ::-1], corners)
        if binary:
            record = np.zeros(len(corners), dtype=_RECORD)
            record["normal"], record["corners"] = normals, corners
            data = bytes(80) + struct.pack("<I", len(corners)) + record.tobytes()
        else:
            facets = ("facet normal {!r} {!r} {!r}\nouter loop\n".format(*n)
                      + "".join("vertex {!r} {!r} {!r}\n".format(*v) for v in c)
                      + "endloop\nendfacet\n" for n, c in zip(normals.tolist(), corners.tolist()))
            data = ("solid body\n" + "".join(facets) + "endsolid body\n").encode()
        pathlib.Path(filename).write_bytes(data)

    @cached_property
    def bounds(self) -> tuple:
        corners = self.triangles.reshape(-1, 3)
        return tuple(corners.min(axis=0).tolist()), tuple(corners.max(axis=0).tolist())

    @cached_property
    def _across(self) -> np.ndarray:
        """A vector across every triangle, twice as long as its area."""
        a, b, c = np.moveaxis(self.triangles, 1, 0)
        return np.cross(b - a, c - a)

    @cached_property
    def normals(self) -> np.ndarray:
        """Unit vectors across the triangles, ``(n, 3)``, that point out of the body; 0 for a
        triangle without an area."""
        size = np.linalg.norm(self._across, axis=1, keepdims=True)
        out = np.divide(self._across, size, out=np.zeros_like(self._across), where=size > 0)
        beside = self.triangles.mean(axis=1) + 100 * self._near * out
        return np.where(self.inside(*beside.T)[:, None], -out, out)

    def section(self, axis: int, value: float) -> "TriangleMesh | None":
        """A body of finite length along ``axis``, about 0, whose cross-section is the one this body has
        at ``value``. None where it has none."""
        t, d = self.triangles, axis
        length = max(h - l for l, h in zip(*self.bounds))
        height = t[..., d] - value
        near_low = value - self.bounds[0][d] < self.bounds[1][d] - value
        above = height > 0 if near_low else height >= 0       # a corner in the plane is on one side of it
        cut = np.flatnonzero(above.any(axis=1) & ~above.all(axis=1))
        if not cut.size:
            return None
        t, height, above, rows = t[cut], height[cut], above[cut], np.arange(cut.size)
        ends = []
        for down in (False, True):                            # the edge that goes up, the one that goes down
            a = np.argmax((above == down) & (np.roll(above, -1, axis=1) != down), axis=1)
            high, low = (a, (a + 1) % 3) if down else ((a + 1) % 3, a)
            p, q, h, g = t[rows, high], t[rows, low], height[rows, high], height[rows, low]
            at = p + (h / (h - g))[:, None] * (q - p)
            at[:, d] = -length
            ends.append(at)
        p, q = ends
        step = np.zeros(3)
        step[d] = 2 * length
        # a wall on every piece of the outline; the lid is made of the strips between the pieces and one line
        # beside them, whose overlaps cancel in the count, and is closed by flat triangles along that line
        side = 1 if d != 1 else 2
        below, beyond = p.copy(), q.copy()
        below[:, side] = beyond[:, side] = min(p[:, side].min(), q[:, side].min())
        corner = np.broadcast_to(below[0], p.shape)
        lid = [(p, q, beyond), (p, beyond, below), (corner, below, beyond)]
        parts = [(p, q, q + step), (p, q + step, p + step), *([v + step for v in part] for part in lid),
                 *(part[::-1] for part in lid)]
        return TriangleMesh.from_triangles(np.concatenate([np.stack(part, axis=1) for part in parts]))

    # --- the inside: a ray along z from a point inside leaves the surface more often than it enters

    @cached_property
    def _turns(self) -> bool:
        """Whether the corners run the same way round everywhere: then each edge is run through as
        often in one direction as in the other."""
        _, corner = np.unique(self.triangles.reshape(-1, 3), axis=0, return_inverse=True)
        a = corner.reshape(-1, 3)
        b = np.roll(a, -1, axis=1)
        _, edge = np.unique(np.stack([np.minimum(a, b), np.maximum(a, b)], axis=2).reshape(-1, 2), axis=0,
                            return_inverse=True)
        return not np.any(np.bincount(edge.ravel(), weights=np.sign(b - a).ravel()))

    def _is_in(self, count: np.ndarray) -> np.ndarray:
        """Whether a point with this sum over the crossings above it (``_crossings``) is inside."""
        return count != 0 if self._turns else count % 2 == 1

    @property
    def _near(self) -> float:
        low, high = self.bounds
        return ON_SURFACE * max(h - l for l, h in zip(low, high))

    @cached_property
    def _edges(self) -> tuple:
        """What the crossings need of every triangle that does not stand upright: ``(corners, slope
        of p along each edge, the plane z = a + b p + c q, whether it leaves)``. An edge runs from the
        end with the lower ``q``, so that both of its triangles find a point on the same side of it."""
        flat = np.abs(self._across[:, 2]) > 1e-12 * np.linalg.norm(self._across, axis=1)
        t, across = self.triangles[flat], self._across[flat]
        start, end = t, np.roll(t, -1, axis=1)
        swap = (start[..., 1] > end[..., 1]) | ((start[..., 1] == end[..., 1])
                                                & (start[..., 0] > end[..., 0]))
        low, high = np.where(swap[..., None], end, start), np.where(swap[..., None], start, end)
        rise = high[..., 1] - low[..., 1]
        slope = np.divide(high[..., 0] - low[..., 0], rise, out=np.zeros_like(rise), where=rise > 0)
        b, c = -across[:, 0] / across[:, 2], -across[:, 1] / across[:, 2]
        a = t[:, 0, 2] - b * t[:, 0, 0] - c * t[:, 0, 1]
        leaves = np.sign(across[:, 2]) if self._turns else np.ones(len(t))
        return low[..., :2], high[..., 1], slope, np.stack([a, b, c], axis=1), leaves

    @cached_property
    def _bins(self) -> tuple:
        """The triangles by the squares of the x-y plane they reach into: ``(low corner, size of a
        square, squares per side, first entry of each square, triangles)``."""
        flat = np.abs(self._across[:, 2]) > 1e-12 * np.linalg.norm(self._across, axis=1)
        t = self.triangles[flat][..., :2]
        # squares smaller than a triangle, so that few triangles reach into each of them
        n = int(np.clip(3 * np.sqrt(len(t)), 1, 1000))
        corner = np.array(self.bounds[0][:2]) - 10 * self._near
        size = (np.array(self.bounds[1][:2]) + 10 * self._near - corner) / n
        starts, triangles = by_square(np.clip(((t.min(axis=1) - corner) / size).astype(int), 0, n - 1),
                                      np.clip(((t.max(axis=1) - corner) / size).astype(int), 0, n - 1), n)
        return corner, size, n, starts, triangles

    def _crossings(self, p: np.ndarray, q: np.ndarray):
        """Where the lines along z through the points ``(p, q)`` cross the surface: pieces of
        ``(number of the point, z, 1 where the line leaves a body and -1 where it enters)``, the last
        always 1 when the corners do not say which."""
        corner, size, n, starts, triangles = self._bins
        low, top, slope, plane, leaves = self._edges
        square = np.stack([(p - corner[0]) / size[0], (q - corner[1]) / size[1]])
        square = np.floor(square)
        near = np.flatnonzero(np.all((square >= 0) & (square < n), axis=0))
        at = (square[0, near] * n + square[1, near]).astype(int)
        many = starts[at + 1] - starts[at]
        ends = np.searchsorted(np.cumsum(many), np.arange(CHUNK, many.sum() + CHUNK, CHUNK))
        for part in np.split(np.arange(len(near)), np.unique(np.minimum(ends + 1, len(near)))):
            who, k = counted(many[part])
            point, t = near[part][who], triangles[starts[at[part][who]] + k]
            u, v = p[point][:, None], q[point][:, None]
            crossed = ((low[t, :, 1] <= v) & (v < top[t])
                       & (u < low[t, :, 0] + (v - low[t, :, 1]) * slope[t]))
            hit = np.sum(crossed, axis=1) % 2 == 1
            point, t = point[hit], t[hit]
            yield point, plane[t, 0] + plane[t, 1] * p[point] + plane[t, 2] * q[point], leaves[t]

    def _shifts(self):
        """Four small steps in the x-y plane: a point on the surface is inside after one of them.
        They are not along the lines that drawn bodies tend to have."""
        return [(a * self._near, 0.6180339 * b * self._near) for a in (-1, 1) for b in (-1, 1)]

    def inside(self, x, y, z) -> np.ndarray:
        x, y, z = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (x, y, z)))
        p, q, h = x.ravel(), y.ravel(), z.ravel()
        out = np.zeros(p.size, dtype=bool)
        for dp, dq in self._shifts():
            found = list(self._crossings(p + dp, q + dq))
            for up in (-self._near, self._near):
                count = np.zeros(p.size)
                for point, height, leaves in found:
                    above = height > h[point] + up
                    count += np.bincount(point[above], weights=leaves[above], minlength=p.size)
                out |= self._is_in(count)
        return out.reshape(x.shape)

    def encloses(self, x, y, z) -> np.ndarray:
        """``inside`` for a quarter of the work: a point closer to the surface than a billionth of the
        size of the body may count either way."""
        x, y, z = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (x, y, z)))
        h = z.ravel()
        count = np.zeros(h.size)
        dp, dq = self._shifts()[0]
        for point, height, leaves in self._crossings(x.ravel() + dp, y.ravel() + dq):
            above = height > h[point]
            count += np.bincount(point[above], weights=leaves[above], minlength=h.size)
        return self._is_in(count).reshape(x.shape)

    def inside_meshgrid(self, x, y, z, once: bool = False) -> np.ndarray:
        """``inside`` for the points of a grid; with ``once`` what ``encloses`` says of them."""
        x, y, z = (np.asarray(v, dtype=np.float64).ravel() for v in (x, y, z))
        order = np.argsort(z)
        p, q = (v.ravel() for v in np.meshgrid(x, y, indexing="ij"))
        out = np.zeros((p.size, z.size), dtype=bool)
        for dp, dq in self._shifts()[:1 if once else None]:
            found = list(self._crossings(p + dp, q + dq))
            for up in (0.0,) if once else (-self._near, self._near):
                # a crossing changes the side of every point of the line that lies below it
                count = np.zeros(p.size * (z.size + 1))
                for point, height, leaves in found:
                    below = np.searchsorted(z[order] + up, height, side="left")
                    count += np.bincount(point * (z.size + 1) + below, weights=leaves, minlength=count.size)
                above = np.cumsum(count.reshape(p.size, -1)[:, ::-1], axis=1)[:, ::-1]
                out[:, order] |= self._is_in(above[:, 1:])
        return out.reshape(x.size, y.size, z.size)


def by_square(first: np.ndarray, last: np.ndarray, n: int) -> tuple:
    """A list of the triangles that reach into each of ``n`` x ``n`` squares, where triangle ``t``
    reaches from the square ``first[t]`` to ``last[t]``: ``(first entry of each square, triangles)``."""
    count = last - first + 1
    which, k = counted(count.prod(axis=1))
    i, j = first[which, 0] + k // count[which, 1], first[which, 1] + k % count[which, 1]
    order = np.argsort(i * n + j, kind="stable")
    return np.searchsorted((i * n + j)[order], np.arange(n * n + 1)), which[order]


def counted(count: np.ndarray) -> tuple:
    """For numbers ``[2, 0, 3]`` the places ``[0, 0, 2, 2, 2]`` and the counters ``[0, 1, 0, 1,
    2]``."""
    place = np.repeat(np.arange(len(count)), count)
    return place, np.arange(len(place)) - np.repeat(np.cumsum(count) - count, count)


#: A triangle in a binary STL file
_RECORD = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("extra", "<u2")])


def _read_stl(data: bytes) -> list:
    """The triangles of every solid in an STL file, binary or text."""
    if len(data) >= 84 and len(data) == 84 + 50 * struct.unpack_from("<I", data, 80)[0]:
        return [np.frombuffer(data, _RECORD, offset=84)["corners"].astype(np.float64)]
    out: list = []
    for words in map(str.split, data.decode("utf-8", "replace").splitlines()):
        if words[:1] == ["solid"]:
            out.append([])
        elif words[:1] == ["vertex"] and len(words) == 4 and out:
            out[-1].append([float(w) for w in words[1:]])
    if not out or any(not solid or len(solid) % 3 for solid in out):
        raise ValueError("this is not an STL file: it is neither a binary one of the length it "
                         "states nor a text of solids made of triangles")
    return [np.array(solid).reshape(-1, 3, 3) for solid in out]
