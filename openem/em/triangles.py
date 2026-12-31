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
    number of them). Which way round the corners run does not matter."""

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

    # --- the inside: a ray along z from a point inside crosses the surface an odd number of times

    @property
    def _near(self) -> float:
        low, high = self.bounds
        return ON_SURFACE * max(h - l for l, h in zip(low, high))

    @cached_property
    def _edges(self) -> tuple:
        """What the crossings need of every triangle that does not stand upright: ``(corners, slope
        of p along each edge, the plane z = a + b p + c q)``. An edge runs from the end with the
        lower ``q``, so that both of its triangles find a point on the same side of it."""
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
        return low[..., :2], high[..., 1], slope, np.stack([a, b, c], axis=1)

    @cached_property
    def _bins(self) -> tuple:
        """The triangles by the squares of the x-y plane they reach into: ``(low corner, size of a
        square, squares per side, first entry of each square, triangles)``."""
        low, _, _, _ = self._edges
        flat = np.abs(self._across[:, 2]) > 1e-12 * np.linalg.norm(self._across, axis=1)
        t = self.triangles[flat][..., :2]
        # squares smaller than a triangle, so that few triangles reach into each of them
        n = int(np.clip(3 * np.sqrt(len(t)), 1, 1000))
        corner = np.array(self.bounds[0][:2]) - 10 * self._near
        size = (np.array(self.bounds[1][:2]) + 10 * self._near - corner) / n
        first = np.clip(((t.min(axis=1) - corner) / size).astype(int), 0, n - 1)
        count = np.clip(((t.max(axis=1) - corner) / size).astype(int), 0, n - 1) - first + 1
        which, k = _counted(count.prod(axis=1))
        i, j = first[which, 0] + k // count[which, 1], first[which, 1] + k % count[which, 1]
        order = np.argsort(i * n + j, kind="stable")
        starts = np.searchsorted((i * n + j)[order], np.arange(n * n + 1))
        return corner, size, n, starts, which[order]

    def _crossings(self, p: np.ndarray, q: np.ndarray):
        """Where the lines along z through the points ``(p, q)`` cross the surface: pieces of
        ``(number of the point, z)``."""
        corner, size, n, starts, triangles = self._bins
        low, top, slope, plane = self._edges
        square = np.stack([(p - corner[0]) / size[0], (q - corner[1]) / size[1]])
        square = np.floor(square)
        near = np.flatnonzero(np.all((square >= 0) & (square < n), axis=0))
        at = (square[0, near] * n + square[1, near]).astype(int)
        many = starts[at + 1] - starts[at]
        ends = np.searchsorted(np.cumsum(many), np.arange(CHUNK, many.sum() + CHUNK, CHUNK))
        for part in np.split(np.arange(len(near)), np.unique(np.minimum(ends + 1, len(near)))):
            who, k = _counted(many[part])
            point, t = near[part][who], triangles[starts[at[part][who]] + k]
            u, v = p[point][:, None], q[point][:, None]
            crossed = ((low[t, :, 1] <= v) & (v < top[t])
                       & (u < low[t, :, 0] + (v - low[t, :, 1]) * slope[t]))
            hit = np.sum(crossed, axis=1) % 2 == 1
            point, t = point[hit], t[hit]
            yield point, plane[t, 0] + plane[t, 1] * p[point] + plane[t, 2] * q[point]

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
                count = np.zeros(p.size, dtype=np.int64)
                for point, height in found:
                    count += np.bincount(point[height > h[point] + up], minlength=p.size)
                out |= count % 2 == 1
        return out.reshape(x.shape)

    def inside_meshgrid(self, x, y, z) -> np.ndarray:
        x, y, z = (np.asarray(v, dtype=np.float64).ravel() for v in (x, y, z))
        order = np.argsort(z)
        p, q = (v.ravel() for v in np.meshgrid(x, y, indexing="ij"))
        out = np.zeros((p.size, z.size), dtype=bool)
        for dp, dq in self._shifts():
            found = list(self._crossings(p + dp, q + dq))
            for up in (-self._near, self._near):
                # a crossing changes the side of every point of the line that lies below it
                count = np.zeros(p.size * (z.size + 1), dtype=np.int64)
                for point, height in found:
                    below = np.searchsorted(z[order] + up, height, side="left")
                    count += np.bincount(point * (z.size + 1) + below, minlength=count.size)
                above = np.cumsum(count.reshape(p.size, -1)[:, ::-1], axis=1)[:, ::-1]
                out[:, order] |= above[:, 1:] % 2 == 1
        return out.reshape(x.size, y.size, z.size)


def _counted(count: np.ndarray) -> tuple:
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
