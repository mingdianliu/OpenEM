# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The finished geometry of a COMSOL model from the mesh that COMSOL exports as a text file (``.mphtxt``).

Every user of COMSOL can write one: export the mesh with its domain, boundary, edge and vertex elements, the
geometric entity information and, if the model uses selections that its geometry made, the selections. The file
says which element belongs to which domain, face, edge and corner by COMSOL's own numbers, so nothing has to be
found by a rule, and reading it takes no Gmsh.

The corners of the elements lie on the surfaces of the geometry, and the elements between them are straight.
Circles, cylinders, cones and spheres are found again from those points, so that areas, volumes and the objects
made from them are exact, and where only triangles can show them these are made finer than the mesh. Any other
bent face stays as fine as the mesh; "Export as second-order elements" puts more points on it."""

from __future__ import annotations

import math
import os
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import KDTree

from .bodies import _groups
from .solids import Shape, SolidsError

#: Points count as being on a line, a plane, a circle, a cylinder or a sphere when they miss it by less than
#: this part of the size of the geometry.
NEAR = 1e-6
#: How far apart, in degrees, the points on a round face may be.
STEP = 5.0
#: The faces of each kind of domain element by its corners. Those of four are in the order of the format: the
#: third corner is next to the first, and the fourth is across.
SIDES = {
    "tet": ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)),
    "pyr": ((0, 1, 2, 3), (0, 1, 4), (0, 2, 4), (1, 3, 4), (2, 3, 4)),
    "prism": ((0, 1, 2), (3, 4, 5), (0, 1, 3, 4), (0, 2, 3, 5), (1, 2, 4, 5)),
    "hex": ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 4, 5), (2, 3, 6, 7), (0, 2, 4, 6), (1, 3, 5, 7)),
}
CORNERS = {"tet": 4, "pyr": 5, "prism": 6, "hex": 8}
#: Boundary elements as flat triangles, those of second order with the points between their corners.
TRIANGLES = {
    "tri": ((0, 1, 2),),
    "tri2": ((0, 3, 4), (3, 1, 5), (4, 5, 2), (3, 5, 4)),
    "quad": ((0, 1, 3), (0, 3, 2)),
    "quad2": tuple(t for a in (0, 1, 3, 4) for t in ((a, a + 1, a + 4), (a, a + 4, a + 3))),
}
#: The corners of ``quad2``, whose nine points run row by row in :data:`TRIANGLES`, in the order of the file:
#: first the four corners, then the points between them.
ROWS = (0, 4, 1, 5, 6, 7, 2, 8, 3)


@dataclass
class Mesh:
    """A mesh as it is in the file: ``elements[type] = (rows of points, number of the entity of each)``."""
    points: np.ndarray
    elements: dict = field(default_factory=dict)


@dataclass
class Group:
    """A selection in the file: entities of one dimension by their numbers there."""
    label: str
    dimension: int
    entities: list


class _Lines:
    """The file line by line. Whole lines of comment are left out; one behind a value stays with it."""

    def __init__(self, text: str):
        self.rows = [r for r in (line.strip() for line in text.splitlines()) if r and not r.startswith("#")]
        self.at = 0

    def next(self) -> str:
        if self.at >= len(self.rows):
            raise SolidsError("the mesh file ends too early")
        self.at += 1
        return self.rows[self.at - 1]

    def number(self) -> int:
        row = self.next()
        try:
            return int(row.split("#")[0])
        except ValueError:
            raise SolidsError(f"the mesh file has {row[:40]!r} where a whole number belongs") from None

    def text(self) -> str:
        count, _, rest = self.next().partition(" ")
        if not count.isdigit():
            raise SolidsError(f"the mesh file has {count[:40]!r} where the length of a text belongs")
        return rest[:int(count)]

    def table(self, rows: int, width: int, kind) -> np.ndarray:
        """``rows`` times ``width`` values, however they are spread over the lines."""
        got, have = [], 0
        while have < rows * width:
            first = self.next().split("#")[0].split()
            count = min(max((rows * width - have) // max(len(first), 1), 1), len(self.rows) - self.at + 1)
            more = self.rows[self.at:self.at + count - 1]
            self.at += count - 1
            try:
                part = np.array(" ".join([*first, *more]).split(), kind)
            except ValueError:
                raise SolidsError("the mesh file has something else where a table of numbers belongs") from None
            got.append(part)
            have += len(part)
        if have != rows * width:
            raise SolidsError("a table of the mesh file does not have the length that it states")
        return (np.concatenate(got) if got else np.zeros(0, kind)).reshape(rows, width)

    def seek(self, words: str) -> None:
        """Go on to the value with this remark, in a file that has remarks."""
        if "#" in self.rows[min(self.at, len(self.rows) - 1)]:
            while words not in self.rows[min(self.at, len(self.rows) - 1)]:
                self.next()


def read(path) -> tuple:
    """``(mesh, selections)`` of the first mesh in a file."""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = _Lines(f.read())
    name = os.path.basename(path)
    if lines.table(1, 2, int)[0].tolist() != [0, 1]:
        raise SolidsError(f"{name} is not a mesh that COMSOL exported as text")
    for _ in range(lines.number()):                          # the tags, and then the types
        lines.text()
    count = lines.number()
    for _ in range(count):
        lines.text()
    mesh, groups = None, []
    for _ in range(count):
        lines.table(1, 3, int)
        kind = lines.text()
        if kind == "Mesh" and mesh is None:
            mesh = _mesh(lines)
        elif kind == "Selection":
            lines.number()
            label, _, dimension = lines.text(), lines.text(), lines.number()
            groups.append(Group(label, dimension, lines.table(lines.number(), 1, int)[:, 0].tolist()))
        else:
            break
    if mesh is None:
        raise SolidsError(f"{name} holds no mesh. Export the mesh of the model, not its geometry, as .mphtxt")
    return mesh, groups


def _mesh(lines: _Lines) -> Mesh:
    version, across = lines.number(), lines.number()
    if version > 8:
        raise SolidsError(f"the mesh has version {version} of the format, and 8 is the last that is known: "
                          "export it to be compatible with version 4.4")
    if version > 4 and lines.number():
        lines.table(lines.number(), 1, int)                  # how many there are of each dimension
        if lines.number():
            lines.number()
        for dimension in range(across - 1, -1, -1):          # what is on the sides, and around what floats
            lines.table(lines.number(), 2 if dimension == across - 1 else 1, int)
    lines.seek("number of mesh")
    count = lines.number()
    if version <= 4:
        lowest = lines.number()
    points = lines.table(count, across, float)
    out = Mesh(points)
    for _ in range(lines.number()):
        name, width, rows = lines.text(), lines.number(), lines.number()
        elements = lines.table(rows, width, int) - (lowest if version <= 4 else 0)
        entities = lines.table(lines.number(), 1, int)[:, 0]
        if rows and len(entities) != rows:
            raise SolidsError("the mesh has no geometric entity information: tick it when exporting")
        if rows and not 0 <= elements.min() <= elements.max() < count:
            raise SolidsError("an element of the mesh file has a point that is not in it")
        out.elements[name] = elements, entities
    return out


# -- the geometry -------------------------------------------------------------------------------


@dataclass
class _Arc:
    """A circle in space: its middle, its radius and the direction across it."""
    center: np.ndarray
    radius: float
    normal: np.ndarray

    def same(self, other, near) -> bool:
        return (abs(self.radius - other.radius) < near and np.linalg.norm(self.center - other.center) < near
                and abs(abs(self.normal @ other.normal) - 1) < 1e-6)

    def onto(self, points) -> np.ndarray:
        out = points - self.center
        return self.center + self.radius * out / np.linalg.norm(out, axis=1)[:, None]

    def angle(self, p, q) -> np.ndarray:
        return _angle(p - self.center, q - self.center)


def _circle(points, near) -> _Arc | None:
    """The circle through points that do not lie on a line, when all are on it."""
    middle = points.mean(axis=0)
    _, sizes, ways = np.linalg.svd(points - middle, full_matrices=False)
    if len(points) < 3 or sizes[1] <= near or len(sizes) > 2 and np.abs((points - middle) @ ways[2]).max() > near:
        return None
    uv = (points - middle) @ ways[:2].T
    (x, y, c), *_ = np.linalg.lstsq(np.column_stack([2 * uv, np.ones(len(uv))]), (uv**2).sum(1), rcond=None)
    r = math.sqrt(max(c + x * x + y * y, 0.0))
    if np.abs(np.hypot(uv[:, 0] - x, uv[:, 1] - y) - r).max() > near:
        return None
    return _Arc(middle + x * ways[0] + y * ways[1], r, np.cross(ways[0], ways[1]))


@dataclass
class _Ball:
    """A sphere, or a part of it."""
    center: np.ndarray
    radius: float
    form = "Sphere"

    def onto(self, points) -> np.ndarray:
        out = points - self.center
        return self.center + self.radius * out / np.linalg.norm(out, axis=1)[:, None]

    def angle(self, p, q) -> np.ndarray:
        return _angle(p - self.center, q - self.center)

    def outward(self, points) -> np.ndarray:
        return points - self.center

    def size(self, a, b, c) -> tuple:
        """The area of the sphere above flat triangles, and the room between."""
        u, v, w = (q - self.center for q in (a, b, c))
        r = self.radius
        six = np.abs(np.einsum("ij,ij->i", u, np.cross(v, w)))
        seen = 2 * np.arctan2(six, r**3 + r * (np.einsum("ij,ij->i", u, v) + np.einsum("ij,ij->i", v, w)
                                               + np.einsum("ij,ij->i", u, w))).sum()
        return float(seen * r * r), float(seen * r**3 / 3 - six.sum() / 6)


@dataclass
class _Turned:
    """A cylinder or a cone, or a part of it: at the height h along ``way`` its radius is radius + slope h."""
    center: np.ndarray
    way: np.ndarray
    radius: float
    slope: float

    @property
    def form(self) -> str:
        return "Cone" if self.slope else "Cylinder"

    def _split(self, points) -> tuple:
        high = (points - self.center) @ self.way
        return high, points - self.center - np.outer(high, self.way)

    def onto(self, points) -> np.ndarray:
        high, out = self._split(points)
        far = np.maximum(np.linalg.norm(out, axis=1), 1e-300)
        return self.center + np.outer(high, self.way) + out * ((self.radius + self.slope * high) / far)[:, None]

    def angle(self, p, q) -> np.ndarray:
        return _angle(self._split(p)[1], self._split(q)[1])

    def outward(self, points) -> np.ndarray:
        return self._split(points)[1]

    def size(self, a, b, c) -> tuple:
        """The area of the face above flat triangles, and the room between, both seen from the axis."""
        high, out = zip(*(self._split(q) for q in (a, b, c)))
        r = np.array([np.linalg.norm(q, axis=1) for q in out])
        tip = r <= 1e-9 * r.max()
        x = out[0] + out[1] + out[2]                         # the turn is counted from the middle of each
        x /= np.linalg.norm(x, axis=1)[:, None]
        y = np.cross(self.way, x)
        turn = np.array([np.arctan2(np.einsum("ij,ij->i", q, y), np.einsum("ij,ij->i", q, x)) for q in out])
        turn[tip] = np.broadcast_to(np.where(tip, 0, turn).sum(0) / 2, turn.shape)[tip]
        flat = np.abs((turn[1] - turn[0]) * (high[2] - high[0]) - (turn[2] - turn[0]) * (high[1] - high[0])) / 2
        full = flat * (r[0]**2 + r[1]**2 + r[2]**2 + r[0] * r[1] + r[1] * r[2] + r[2] * r[0]) / 12
        below = np.abs(np.einsum("ij,ij->i", (out[0] + out[1] + out[2]) / 3, np.cross(b - a, c - a))) / 4
        return (float(math.hypot(1, self.slope) * (flat * r.mean(axis=0)).sum()),
                float(full.sum() - below.sum()))


def _angle(u, v) -> np.ndarray:
    """Between vectors, in radians; none where one of them is zero."""
    return np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), np.einsum("ij,ij->i", u, v))


def _sphere(points, near) -> _Ball | None:
    """The sphere through points, when there are enough of them and all are on it."""
    if len(points) < 6:
        return None
    middle = points.mean(axis=0)
    p = points - middle
    x, *_ = np.linalg.lstsq(np.column_stack([2 * p, np.ones(len(p))]), (p**2).sum(1), rcond=None)
    r = math.sqrt(max(x[3] + x[:3] @ x[:3], 0.0))
    if np.abs(np.linalg.norm(p - x[:3], axis=1) - r).max() > near:
        return None
    return _Ball(middle + x[:3], r)


def _turned(points, arcs, lines, near) -> _Turned | None:
    """The cylinder or the cone through points: around one of some circles, or along one of some lines."""
    for arc in arcs:
        high = (points - arc.center) @ arc.normal
        far = np.linalg.norm(points - arc.center - np.outer(high, arc.normal), axis=1)
        if np.ptp(high) <= near:
            continue
        slope, r = np.polyfit(high, far, 1)
        if np.abs(r + slope * high - far).max() <= near:
            return _Turned(arc.center, arc.normal, float(r), float(slope) if abs(slope) > 1e-6 else 0.0)
    for way in lines:
        flat = points - np.outer(points @ way, way)
        arc = _circle(flat, near)
        if arc and len(np.unique(np.round(flat / near), axis=0)) > 4:
            return _Turned(arc.center, way, arc.radius, 0.0)
    return None


def _chain(pairs, ends) -> list:
    """The points of an edge one after the other, from its pairs of neighbours. A closed one begins and ends at
    the same point, in a corner if it has one."""
    beside = {}
    for a, b in pairs:
        beside.setdefault(a, []).append(b)
        beside.setdefault(b, []).append(a)
    loose = sorted(p for p, q in beside.items() if len(q) == 1)
    if any(len(q) > 2 for q in beside.values()) or len(loose) not in (0, 2):
        raise SolidsError("an edge of the mesh is not one line")
    here = loose[0] if loose else next((p for p in beside if p in ends), min(beside))
    out, last = [here], None
    while len(out) <= len(pairs):
        here, last = next(p for p in beside[here] if p != last or len(beside[here]) == 1), here
        out.append(here)
    return out


def _round_path(arc: _Arc, points) -> tuple:
    """Points two degrees apart along the part of a circle that a chain of points covers, and its angle."""
    u = (points[0] - arc.center) / np.linalg.norm(points[0] - arc.center)
    v = np.cross(arc.normal, u)
    p = points - arc.center
    at = np.unwrap(np.arctan2(p @ v, p @ u))
    steps = max(2, math.ceil(abs(math.degrees(at[-1] - at[0])) / 2 - 1e-6))
    along = np.linspace(at[0], at[-1], steps + 1)[:, None]
    out = arc.center + arc.radius * (np.cos(along) * u + np.sin(along) * v)
    out[0], out[-1] = points[0], points[-1]
    return out, abs(at[-1] - at[0])


class Surfaces:
    """A mesh as a geometry: its :class:`~openem.migrate.solids.Shape` in ``shape``, the places in that by
    COMSOL's numbers in ``numbers``, and what :class:`~openem.migrate.solids.Solids` tells about one that it
    has drawn."""

    def __init__(self, mesh: Mesh):
        if mesh.points.shape[1] != 3:
            raise SolidsError("the mesh is not one of three dimensions")
        missing = [what for what, kinds in (
            ("vertex", ["vtx"]), ("edge", ["edg", "edg2"]), ("boundary", TRIANGLES),
            ("domain", [*SIDES, *(k + "2" for k in SIDES)]))
                   if not any(len(mesh.elements.get(k, ((),))[0]) for k in kinds)]
        if missing:
            raise SolidsError(f"the mesh has no {' and no '.join(missing)} elements: export it with all of them")
        self.points = mesh.points
        self.near = NEAR * float(np.ptp(mesh.points, axis=0).max())
        self.numbers, self.arcs = {}, []
        self.shape = Shape(np.zeros((0, 3)))
        self._corners(mesh)
        self._edges(mesh)
        self.out = {}                                        # (domain, face) -> its part of the volume
        self._faces(mesh)
        self._domains(mesh)

    def _places(self, dimension: int, entities, first: int) -> dict:
        """The places of the entities of one dimension by their numbers in the file."""
        have = sorted(set(entities.tolist()))
        out = {n: i for i, n in enumerate(have)}
        self.numbers[dimension] = [out.get(n) for n in range(first, max(have) + 1)]
        return out

    def _corners(self, mesh) -> None:
        rows, entities = mesh.elements["vtx"]
        place = self._places(0, entities, 0)
        self.corner = {int(p): place[n] for p, n in zip(rows[:, 0], entities.tolist())}
        self.shape.corners = np.empty((len(place), 3))
        for p, i in self.corner.items():
            self.shape.corners[i] = self.points[p]

    def _edges(self, mesh) -> None:
        pairs, of = [], []
        for kind, parts in (("edg", ((0, 1),)), ("edg2", ((0, 2), (2, 1)))):
            rows, entities = mesh.elements.get(kind, (np.zeros((0, 3), int), np.zeros(0, int)))
            for a, b in parts:
                pairs.append(rows[:, [a, b]])
                of.append(entities)
        pairs, of = np.concatenate(pairs), np.concatenate(of)
        place = self._places(1, of, 0)
        self.on_edge, chains, found = {}, [], []
        for n in place:
            mine = pairs[of == n].tolist()
            self.on_edge.update({(min(p), max(p)): place[n] for p in mine})
            chains.append(_chain(mine, self.corner))
            p = self.points[chains[-1]]
            way = p[-1] - p[0]
            long = np.linalg.norm(way)
            straight = long > self.near and np.linalg.norm(
                np.cross(p - p[0], way / long), axis=1).max() <= self.near
            found.append(None if straight else _circle(p, self.near) or False)
        for i, (chain, arc) in enumerate(zip(chains, found)):
            p = self.points[chain]
            # three points are on a circle whatever the edge is, and four often: others have to confirm it
            sure = arc and (len(set(chain)) > 4 or any(
                other and j != i and arc.same(other, 10 * self.near) for j, other in enumerate(found)))
            steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
            if arc is None:
                form, along, size = "Line", p[[0, -1]], float(steps.sum())
            elif sure:
                along, angle = _round_path(arc, p)
                form, size = "Circle", angle * arc.radius
            else:
                form, along, size = "Curve", p, float(steps.sum())
            self.arcs.append(arc if sure else None)
            middle = (p[1:] + p[:-1]) / 2
            self.shape.edges.append({
                "tag": i, "form": form, "points": along.tolist(), "measure": size,
                "corners": sorted({self.corner[c] for c in (chain[0], chain[-1]) if c in self.corner}),
                "center": (steps @ middle / steps.sum()).tolist(),
                "low": along.min(axis=0).tolist(), "high": along.max(axis=0).tolist()})

    def _faces(self, mesh) -> None:
        rows, parents, corners, of = [], [], [], []
        for kind, parts in TRIANGLES.items():
            elements, entities = mesh.elements.get(kind, (np.zeros((0, 9), int), np.zeros(0, int)))
            if not len(elements):
                continue
            first = sum(map(len, corners))
            corners.append(np.column_stack([elements[:, :3], elements[:, 3] if kind.startswith("quad") else
                                            np.full(len(elements), -1)]))
            if kind == "quad2":
                elements = elements[:, ROWS]
            for part in parts:
                rows.append(elements[:, part])
                parents.append(first + np.arange(len(elements)))
                of.append(entities)
        rows, parents, of = np.concatenate(rows), np.concatenate(parents), np.concatenate(of)
        self.boundary, place = np.concatenate(corners), self._places(2, of, 0)
        of = np.array([place[n] for n in of.tolist()])
        edges, bent = [], []
        for i in range(len(place)):
            mine = rows[of == i]
            count = Counter((min(r[u], r[v]), max(r[u], r[v])) for r in mine.tolist()
                            for u, v in ((0, 1), (1, 2), (0, 2)))
            rim = [pair for pair, n in count.items() if n == 1]
            if any(pair not in self.on_edge for pair in rim):
                raise SolidsError(f"face {i + 1} of the mesh has an outline that is on no edge of the mesh")
            edges.append(sorted({self.on_edge[pair] for pair in rim}))
            bent.append(self._found(self.points[np.unique(mine)], edges[-1]))
        rows, parents, of = self._finer(rows, parents, of, bent)
        for i in range(len(place)):
            self.shape.faces.append(self._face(i, rows[of == i], parents[of == i], edges[i], bent[i]))

    def _found(self, at, edges):
        """The sphere, cylinder or cone that a face is a part of; None when it is flat, False when it is
        something else."""
        if np.abs((at - at.mean(axis=0)) @ np.linalg.svd(
                at - at.mean(axis=0), full_matrices=False)[2][2]).max() <= self.near:
            return None
        lines = []
        for e in edges:
            if self.shape.edges[e]["form"] == "Line":
                a, b = np.array(self.shape.edges[e]["points"])
                lines.append((b - a) / np.linalg.norm(b - a))
        return _sphere(at, self.near) or _turned(
            at, [self.arcs[e] for e in edges if self.arcs[e] is not None], lines, self.near) or False

    def _finer(self, rows, parents, of, bent) -> tuple:
        """Cut the triangles until the points on every circle, sphere, cylinder and cone are close together. A
        side is cut by what it is a part of, whichever triangle asks, so that no gap opens between two."""
        for _ in range(12):
            sides = np.sort(np.concatenate([rows[:, [0, 1]], rows[:, [1, 2]], rows[:, [2, 0]]]), axis=1)
            pairs, first, place = np.unique(sides, axis=0, return_index=True, return_inverse=True)
            owner = np.array([self.on_edge.get(pair, -1) for pair in map(tuple, pairs.tolist())])
            inside = np.where(owner < 0, np.tile(of, 3)[first], -1)
            p, q = self.points[pairs[:, 0]], self.points[pairs[:, 1]]
            new = np.full(len(pairs), -1)
            fresh = []
            for which, all_of_them in ((owner, self.arcs), (inside, bent)):
                for n in np.unique(which[which >= 0]):
                    round_one = all_of_them[n]
                    if not round_one:
                        continue
                    mine = np.nonzero(which == n)[0]
                    mine = mine[round_one.angle(p[mine], q[mine]) > math.radians(STEP)]
                    new[mine] = len(self.points) + sum(map(len, fresh)) + np.arange(len(mine))
                    fresh.append(round_one.onto((p[mine] + q[mine]) / 2))
                    if which is owner:
                        for (a, b), m in zip(pairs[mine].tolist(), new[mine].tolist()):
                            self.on_edge[a, m] = self.on_edge[b, m] = int(n)
            if not any(map(len, fresh)):
                break
            self.points = np.concatenate([self.points, *fresh])
            rows, kept = _cut(rows, new[place.reshape(-1)].reshape(3, -1).T)
            parents, of = parents[kept], of[kept]
        return rows, parents, of

    def _face(self, i: int, rows, parents, edges, found) -> dict:
        p = self.points
        a, b, c = (p[rows[:, n]] for n in range(3))
        areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        row = {"tag": i, "edges": edges, "center": (areas @ ((a + b + c) / 3) / areas.sum()).tolist(),
               "corners": sorted({k for e in edges for k in self.shape.edges[e]["corners"]}),
               "triangles": np.stack([a, b, c], axis=1), "rows": rows, "parents": parents,
               "form": "Surface", "measure": float(areas.sum()),
               "beside": None}                               # the room to the true face, and that face
        if found is None:
            row.update(form="Plane", measure=float(areas.sum() + self._slivers(rows)))
        elif found:
            size, room = found.size(a, b, c)
            row.update(form=found.form, measure=size, beside=(room, found))
        at = np.concatenate([p[np.unique(rows)], *(np.array(self.shape.edges[e]["points"]) for e in edges)])
        row["low"], row["high"] = at.min(axis=0).tolist(), at.max(axis=0).tolist()
        return row

    def _slivers(self, rows) -> float:
        """What a flat face has between its triangles and the circles on its outline."""
        third, out = {}, 0.0
        for r in rows.tolist():
            for u, v, w in ((0, 1, 2), (1, 2, 0), (0, 2, 1)):
                third.setdefault((min(r[u], r[v]), max(r[u], r[v])), []).append(r[w])
        for pair, others in third.items():
            arc = self.arcs[self.on_edge[pair]] if len(others) == 1 else None
            if arc is None:
                continue
            a, b = self.points[list(pair)]
            half = min(np.linalg.norm(b - a) / (2 * arc.radius), 1.0)
            angle = 2 * math.asin(half)
            middle = (a + b) / 2
            inward = (self.points[others[0]] - middle) @ (arc.center - middle)
            out += math.copysign(arc.radius**2 / 2 * (angle - math.sin(angle)), inward)
        return out

    def _domains(self, mesh) -> None:
        sides, middles, of = [], [], []
        for kind, parts in SIDES.items():
            for name in (kind, kind + "2"):
                elements, entities = mesh.elements.get(name, (np.zeros((0, 27), int), np.zeros(0, int)))
                if not len(elements):
                    continue
                middle = self.points[elements[:, :CORNERS[kind]]].mean(axis=1)
                for part in parts:
                    sides.append(np.column_stack([elements[:, list(part)]] + [
                        np.full(len(elements), -1)] * (4 - len(part))))
                    middles.append(middle)
                    of.append(entities)
        sides, middles, of = np.concatenate(sides), np.concatenate(middles), np.concatenate(of)
        place = self._places(3, of, 1)
        mine, theirs = _key(self.boundary), _key(sides)
        order = np.argsort(theirs)
        low = np.searchsorted(theirs[order], mine, "left")
        high = np.searchsorted(theirs[order], mine, "right")
        found = [{} for _ in place]                          # domain -> face -> the sides it is on
        there = self.boundary >= 0
        faces = (self.points[np.where(there, self.boundary, 0)] * there[..., None]).sum(axis=1) / there.sum(
            axis=1)[:, None]
        corner = self.points[self.boundary[:, :3]]           # the finer triangles are turned like the elements
        normals = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        for k, row in enumerate(self.shape.faces):
            rows, parents, beside = row.pop("rows"), row.pop("parents"), row.pop("beside")
            a, b, c = (self.points[rows[:, n]] for n in range(3))
            volume = np.einsum("ij,ij->i", a, np.cross(b - a, c - a)) / 6
            for turn in (0, 1):
                there = low[parents] + turn < high[parents]
                at = order[(low[parents] + turn)[there]]
                mine = parents[there]
                away = np.sign(np.einsum("ij,ij->i", normals[mine], faces[mine] - middles[at]))
                for n in np.unique(of[at]).tolist():
                    key = place[n], k
                    self.out[key] = self.out.get(key, 0.0) + float((away * volume[there])[of[at] == n].sum())
            first = parents[0]                               # one element tells what is on its two sides
            for at in order[low[first]:min(high[first], low[first] + 2)]:
                i = place[int(of[at])]
                found[i][k] = found[i].get(k, 0) + 1
                if beside:                                   # the room belongs to the domain on the inner side
                    room, true = beside
                    over = normals[first] * (normals[first] @ true.outward(faces[first][None])[0])
                    self.out[i, k] += room if (middles[at] - faces[first]) @ over < 0 else -room
        for i, faces in enumerate(found):
            own = sorted(k for k, n in faces.items() if n == 1)
            corners = sorted({c for k in own for c in self.shape.faces[k]["corners"]})
            at = np.array([self.shape.faces[k][w] for k in own for w in ("low", "high")])
            self.shape.domains.append({
                "tag": i, "faces": own, "corners": corners, "measure": sum(self.out[i, k] for k in own),
                "low": at.min(axis=0).tolist(), "high": at.max(axis=0).tolist(),
                "center": ((at.min(axis=0) + at.max(axis=0)) / 2).tolist()})
            within = sorted(k for k, n in faces.items() if n > 1)
            if within:
                self.shape.domains[-1]["within"] = within

    # -- what the kernel tells about a geometry that it has drawn -----------------------------------

    def skin(self, shape: Shape, domains) -> None:
        """The triangles are there."""

    def holds(self, shape: Shape, face: int, point, near: float) -> bool:
        """Whether a point lies on a face, no farther from it than ``near``, or from a bent one no farther
        than its triangles are."""
        t = shape.faces[face]["triangles"]
        if shape.faces[face]["form"] != "Plane":
            long = np.linalg.norm(t - np.roll(t, 1, axis=1), axis=2).max()
            near = max(near, long / 8)
        return bool(_way(np.asarray(point, float), t).min() <= near)

    def apart(self, shape: Shape, faces, others) -> float:
        """The shortest way from some faces to others, from the corners, the middles of the sides and the
        middles of their triangles to the nearest triangles of every size."""
        def cut(which):
            return np.concatenate([shape.faces[k]["triangles"] for k in which])

        def least(marks, t) -> float:
            points = np.unique(np.concatenate([marks, (marks + np.roll(marks, 1, axis=1)) / 2, marks.mean(
                axis=1, keepdims=True)], axis=1).reshape(-1, 3), axis=0)
            size = np.ceil(np.log2(np.linalg.norm(t - np.roll(t, 1, axis=1), axis=2).max(axis=1)))
            best = math.inf
            for n in np.unique(size):
                mine = t[size == n]
                count = min(16, len(mine))
                _, at = KDTree(mine.mean(axis=1)).query(points, k=count)
                best = min(best, _way(np.repeat(points, count, axis=0), mine[np.ravel(at)]).min())
            return float(best)
        if not faces or not others:
            return math.inf
        a, b = cut(faces), cut(others)
        return min(least(a, b), least(b, a))

    def left_over(self, body, low, high) -> Shape:
        """What the box between two corners holds beside some domains. Every hollow in them is a cell of its
        own. The rest, around them, is one cell, whose object is the whole box under everything else."""
        shape = self.shape
        own = {i for _, i in body}
        low, high = np.array(low, float), np.array(high, float)
        skin = {}                                            # a face with one of the domains on one side only
        for k, sides in shape.sides().items():
            inside = [i for i in sides if i in own]
            if len(inside) == 1:
                skin[k] = self.out[inside[0], k]
        closed = [(sum(skin[k] for k in g), sorted(g))
                  for g in _groups({k: shape.faces[k]["edges"] for k in skin})]
        hollows = [[-v, faces] for v, faces in sorted(closed) if v < 0]
        around = []
        for v, faces in closed:
            if v < 0:
                continue
            start = shape.faces[faces[0]]["triangles"][0].mean(axis=0)
            holder = next((h for h in reversed(hollows) if h[0] > v and self._within(start, h[1])), None)
            if holder:                                       # a body that stands free in a hollow
                holder[0] -= v
                holder[1] = holder[1] + faces
            else:
                around += faces
        outside = []
        for k in around:
            f = shape.faces[k]
            level = np.ptp([f["low"], f["high"]], axis=0) <= self.near
            at = np.array(f["low"])
            if not np.any(level & (np.minimum(np.abs(at - low), np.abs(at - high)) <= self.near)):
                outside.append(k)
        cells = [(v, faces, {}) for v, faces in hollows]
        if outside:
            size = float(np.prod(high - low) - sum(shape.domains[i]["measure"] for i in own)
                         - sum(v for v, _ in hollows))
            cells.append((size, outside, {
                "low": low.tolist(), "high": high.tolist(), "center": ((low + high) / 2).tolist(),
                "object": {"shape": "box", "center": ((low + high) / 2).tolist(), "size": (high - low).tolist()},
                "covers": [*sorted(own), *range(len(shape.domains), len(shape.domains) + len(hollows))]}))
        used = sorted(k for _, faces, _ in cells for k in faces)
        place = {k: n for n, k in enumerate(used)}
        out = Shape(shape.corners.copy(), [dict(e) for e in shape.edges], [dict(shape.faces[k]) for k in used])
        for size, faces, more in cells:
            least = np.min([shape.faces[k]["low"] for k in faces], axis=0)
            most = np.max([shape.faces[k]["high"] for k in faces], axis=0)
            out.domains.append({
                "tag": None, "faces": sorted(place[k] for k in faces), "measure": size, "low": least.tolist(),
                "high": most.tolist(), "center": ((least + most) / 2).tolist(),
                "corners": sorted({c for k in faces for c in shape.faces[k]["corners"]}), **more})
        return out if cells else Shape(np.zeros((0, 3)))

    def _within(self, point, faces) -> bool:
        """Whether a point lies inside a closed surface: a line from it crosses that an odd number of times."""
        t = np.concatenate([self.shape.faces[k]["triangles"] for k in faces])
        way = np.array([0.57735, 0.21132, 0.78868])          # along nothing that is drawn
        u, v, d = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0], point - t[:, 0]
        across = np.cross(way, v)
        size = np.einsum("ij,ij->i", u, across)
        size = np.where(size == 0, 1e-300, size)
        a, other = np.einsum("ij,ij->i", d, across) / size, np.cross(d, u)
        b, far = other @ way / size, np.einsum("ij,ij->i", v, other) / size
        return bool(np.count_nonzero((a >= 0) & (b >= 0) & (a + b <= 1) & (far > 0)) % 2)


def _cut(rows, new) -> tuple:
    """Triangles of which some sides are cut, ``new[i, k]`` being the point in the middle of side ``k`` of
    triangle ``i``, or -1, and the triangle that each of them came from."""
    count = (new >= 0).sum(axis=1)
    turn = np.where(count == 1, (new >= 0).argmax(axis=1), np.where(count == 2, (new < 0).argmax(axis=1) + 1, 0))
    at = (np.arange(3) + turn[:, None]) % 3                  # one cut side comes first, one whole side last
    (a, b, c), (x, y, z) = np.take_along_axis(rows, at, 1).T, np.take_along_axis(new, at, 1).T
    parts = {0: ((a, b, c),), 1: ((a, x, c), (x, b, c)), 2: ((x, b, y), (a, x, y), (a, y, c)),
             3: ((a, x, z), (x, b, y), (z, y, c), (x, y, z))}
    out, of = [], []
    for n, made in parts.items():
        mine = np.nonzero(count == n)[0]
        for part in made:
            out.append(np.stack(part, axis=1)[mine])
            of.append(mine)
    return np.concatenate(out), np.concatenate(of)


def _key(rows) -> np.ndarray:
    """Three or four points as one number, whatever their order."""
    return (np.sort(rows, axis=1) + 2).astype(np.uint64) @ np.array(
        [0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93], np.uint64)


def _way(points, triangles) -> np.ndarray:
    """The distance of each point from the triangle in the same place."""
    def dot(p, q):
        return np.einsum("ij,ij->i", p, q)
    a = triangles[:, 0]
    u, v, d = triangles[:, 1] - a, triangles[:, 2] - a, points - a
    uu, uv, vv, du, dv = dot(u, u), dot(u, v), dot(v, v), dot(d, u), dot(d, v)
    size = np.maximum(uu * vv - uv * uv, 1e-300)
    s, t = (vv * du - uv * dv) / size, (uu * dv - uv * du) / size
    out = np.where((s >= 0) & (t >= 0) & (s + t <= 1), np.linalg.norm(
        d - s[:, None] * u - t[:, None] * v, axis=1), math.inf)
    for start, way in ((0, 1), (1, 2), (2, 0)):              # and from its three sides
        e, along = points - triangles[:, start], triangles[:, way] - triangles[:, start]
        part = np.clip(dot(e, along) / np.maximum(dot(along, along), 1e-300), 0, 1)
        out = np.minimum(out, np.linalg.norm(e - part[:, None] * along, axis=1))
    return out
