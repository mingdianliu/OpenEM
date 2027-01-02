# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Geometry files of COMSOL, binary (``.mphbin``) or text (``.mphtxt``), as they are in the file.

COMSOL's reference manual describes the format in its chapter on file formats, and both forms hold the same
records: a version, tags, types, and objects that begin with the name of their class. :func:`read` returns the
objects that are geometries. Such an object lists its corners, its edges with the curves that they are pieces
of, and in three dimensions its faces with their surfaces and with the number of the domain on either side.
The place of each in its list is its number in COMSOL.

The curves and the surfaces are splines, or become ones here: :class:`Curve` and :class:`Surface` hold their
control points as ``(w x, w y, [w z,] w)``. :mod:`openem.migrate.boundaries` makes bodies of them.

The file is data: each length in it is checked against what is left of the file before anything is read.
"""

from __future__ import annotations

import math
import os
import re
import struct
from dataclasses import dataclass, field, replace

import numpy as np

from .solids import SolidsError

#: The newest version of each class that is known here. The manual of COMSOL 6.4 describes these, and the one
#: of 5.4 those before them, in which a curve or a surface also has a second version, a transformation and the
#: weights of its control points whether it is rational or not.
KNOWN = {"Geom2": 2, "Geom3": 3, "BezierCurve": 1, "BSplineCurve": 2, "Ellipse": 1, "Straight": 1,
         "PolChain": 1, "MeshCurve": 1, "BezierSurf": 1, "BezierTri": 1, "BSplineSurf": 2}
#: The versions in which a saved model (``.mph``) of COMSOL 6.3 and later holds its geometry. No manual has
#: them. In the files at hand they are the newest that are described, with a number more before the tables
#: and, in three dimensions, a yes or no. Three classes of curves are in such files only, and so are the parts
#: that count as one or not at all after the program's virtual operations.
STORED = {"Geom2": (5,), "Geom3": (7, 8), "ParamCurve": (2,), "IsectCurve": (2,),
          "IsectParamCurve": (1,), "Geom3Virtual": (5,), "VirtualTopo": (7,)}


class Held(str):
    """The name of a geometry file that is not on the disk, such as one inside another file, with its bytes as
    ``data``. It goes wherever the path of such a file does."""

    def __new__(cls, name: str, data: bytes):
        out = super().__new__(cls, name)
        out.data = data
        return out

    def __getnewargs__(self) -> tuple:
        return str(self), self.data


@dataclass
class Curve:
    """A spline of a degree over its knots, with its control points in homogeneous coordinates."""
    degree: int
    knots: np.ndarray
    points: np.ndarray
    traces: tuple = ()                                      # where two surfaces meet: the same in either

    def at(self, t) -> np.ndarray:
        """The points at these parameters, ``(n, d)``."""
        row, _ = self._rows(t)
        return row[:, :-1] / row[:, -1:]

    def _rows(self, t) -> tuple:
        """The sums over the control points, and their derivatives."""
        which, value, slope = _splines_at(self.knots, self.degree, t)
        return tuple(np.einsum("nk,nkd->nd", b, self.points[which]) for b in (value, slope))

    def slope(self, t) -> np.ndarray:
        """The derivatives at these parameters."""
        row, turn = self._rows(t)
        return (turn[:, :-1] - row[:, :-1] / row[:, -1:] * turn[:, -1:]) / row[:, -1:]

    def breaks(self, a: float, b: float) -> np.ndarray:
        """The parameters between which the curve is smooth, from ``a`` up to ``b``."""
        inner = np.unique(self.knots)
        return np.array([a, *inner[(inner > a) & (inner < b)], b])


@dataclass
class Line:
    """A straight line without an end: the point at the parameter ``t`` is ``root + t * step``."""
    root: np.ndarray
    step: np.ndarray

    def at(self, t) -> np.ndarray:
        return self.root + np.atleast_1d(t)[:, None] * self.step

    def slope(self, t) -> np.ndarray:
        return np.tile(self.step, (len(np.atleast_1d(t)), 1))

    def breaks(self, a: float, b: float) -> np.ndarray:
        return np.array([a, b])


@dataclass
class Arc:
    """An ellipse: the point at the angle ``t`` is ``center + major cos(t) + minor sin(t)``."""
    center: np.ndarray
    major: np.ndarray
    minor: np.ndarray
    offset: float = 0.0

    def at(self, t) -> np.ndarray:
        t = np.atleast_1d(t)[:, None] - self.offset
        return self.center + np.cos(t) * self.major + np.sin(t) * self.minor

    def slope(self, t) -> np.ndarray:
        t = np.atleast_1d(t)[:, None] - self.offset
        return np.cos(t) * self.minor - np.sin(t) * self.major

    def breaks(self, a: float, b: float) -> np.ndarray:
        return np.linspace(a, b, max(2, math.ceil(4 * (b - a) / math.pi) + 1))


@dataclass
class Surface:
    """A spline surface: ``points[j][i]`` belongs to the knots ``i`` of the first and ``j`` of the second
    parameter."""
    degree: tuple
    knots: tuple
    points: np.ndarray

    def _rows(self, s, t) -> tuple:
        """The sums over the control points, and their derivatives with the two parameters."""
        i, a, a1 = _splines_at(self.knots[0], self.degree[0], s)
        j, b, b1 = _splines_at(self.knots[1], self.degree[1], t)
        near = self.points[j[:, :, None], i[:, None, :]]
        return tuple(np.einsum("ni,nik->nk", x, np.einsum("nj,njik->nik", y, near))
                     for x, y in ((a, b), (a1, b), (a, b1)))

    def at(self, s, t) -> np.ndarray:
        row, _, _ = self._rows(s, t)
        return row[:, :-1] / row[:, -1:]

    def frame(self, s, t) -> tuple:
        """The points and the vectors ``dP/ds x dP/dt`` there."""
        row, along, across = self._rows(s, t)
        p, w = row[:, :-1] / row[:, -1:], row[:, -1:]
        return p, np.cross(*((d[:, :-1] - p * d[:, -1:]) / w for d in (along, across)))

    def cuts(self) -> tuple:
        """The values of each parameter between which the surface is smooth."""
        return tuple(np.unique(u) for u in self.knots)


@dataclass
class Triangle:
    """The plane through three points: ``p0 + s (p1 - p0) + t (p2 - p0)``."""
    corners: np.ndarray

    def at(self, s, t) -> np.ndarray:
        p = self.corners
        return p[0] + np.atleast_1d(s)[:, None] * (p[1] - p[0]) + np.atleast_1d(t)[:, None] * (p[2] - p[0])

    def frame(self, s, t) -> tuple:
        p = self.corners
        return self.at(s, t), np.tile(np.cross(p[1] - p[0], p[2] - p[0]), (len(np.atleast_1d(s)), 1))

    def cuts(self) -> tuple:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0])


@dataclass
class Geometry:
    """One object of a file. Numbers in it count from 0, -1 is none, but for the domains, where 0 is outside.

    ``edges``: start and end corner, the parameters there, the number of the curve and whether the edge runs
    against it; in two dimensions also the domains on its left and on its right. ``faces``: the domains above
    and below, and the surface. ``rims``: for every time that an edge bounds a face, the edge, the faces on
    its left and right, its curve in the surface with the parameters there, and the surface. ``back``: the
    edge runs against its curve, or the face looks against its surface.

    ``merged``: for a dimension in which several of these parts count as one, or some not at all, the parts
    behind every number of COMSOL's."""
    dimension: int
    kind: int                                               # 0 points, 1 curves, 2 sheets, 3 bodies, -1 mixed
    corners: np.ndarray
    edges: dict
    faces: dict = field(default_factory=dict)
    rims: dict = field(default_factory=dict)
    curves: list = field(default_factory=list)
    surfaces: list = field(default_factory=list)
    flat_curves: list = field(default_factory=list)
    places: tuple = ()                                      # where corners lie in the surfaces, and which
    merged: dict = field(default_factory=dict)              # dimension -> [(part, ...), ...]

    @property
    def domains(self) -> int:
        """How many domains it has."""
        sides = self.faces["domains"] if self.dimension == 3 else self.edges["domains"]
        return max(int(sides.max(initial=0)), 0)


def _splines_at(knots, degree: int, t) -> tuple:
    """Of the B-splines of a degree over these knots, those that are not zero at each ``t``: their places,
    their values and their derivatives, each ``(len(t), degree + 1)``."""
    u, n = np.asarray(knots, float), len(knots) - degree - 1
    t = np.clip(np.atleast_1d(np.asarray(t, float)), u[degree], u[n])
    last = np.clip(np.searchsorted(u, t, side="right") - 1, degree, n - 1)
    value, slope, t = np.ones((len(t), 1)), None, t[:, None]
    for p in range(1, degree + 1):
        low, high = (u[last[:, None] + k + np.arange(p)] for k in (1 - p, 1))
        part = np.divide(value, high - low, out=np.zeros_like(value), where=high > low)
        value = np.pad((high - t) * part, ((0, 0), (0, 1))) + np.pad((t - low) * part, ((0, 0), (1, 0)))
        slope = p * (np.pad(part, ((0, 0), (1, 0))) - np.pad(part, ((0, 0), (0, 1))))
    return last[:, None] + np.arange(-degree, 1), value, slope


def _finite(values: np.ndarray) -> np.ndarray:
    if not np.isfinite(values).all():
        raise SolidsError("the geometry file has a number that is not finite")
    return values


class _Binary:
    """The values of a binary file, one after another. A yes or no takes one byte."""

    def __init__(self, data: bytes):
        self.data, self.place = data, 0

    def _take(self, size: int) -> bytes:
        if size < 0 or self.place + size > len(self.data):
            raise SolidsError("the geometry file ends too early, or states a length that it does not have")
        self.place += size
        return self.data[self.place - size:self.place]

    def number(self) -> int:
        return struct.unpack("<i", self._take(4))[0]

    def flag(self) -> bool:
        return self._take(1) != b"\0"

    def text(self) -> str:
        """Its length, and then a whole number for each letter."""
        letters = np.frombuffer(self._take(4 * self.number()), "<i4")
        return "".join(chr(c) if 31 < c < 127 else "?" for c in letters)

    def reals(self, *shape) -> np.ndarray:
        if min(shape) < 0:
            raise SolidsError("the geometry file states a length below zero")
        return _finite(np.frombuffer(self._take(8 * math.prod(shape)), "<f8").reshape(shape))

    def table(self, count: int, form: str) -> list:
        """The columns of ``count`` rows, each a whole number (``i``) or another one (``d``)."""
        kind = np.dtype([(str(k), {"i": "<i4", "d": "<f8"}[c]) for k, c in enumerate(form)])
        rows = np.frombuffer(self._take(kind.itemsize * count), kind)
        return [rows[name].copy() for name in kind.names]


class _Text:
    """The values of a text file, one after another. What follows a ``#`` on its line is a remark."""

    def __init__(self, data: str):
        self.lines, self.line, self.left = data.splitlines(), 0, []

    def _next(self, kind):
        while not self.left:
            if self.line >= len(self.lines):
                raise SolidsError("the geometry file ends too early")
            self.left = self.lines[self.line].split("#")[0].split()[::-1]
            self.line += 1
        word = self.left.pop()
        try:
            return kind(word)
        except ValueError:
            raise SolidsError(f"the geometry file has {word[:40]!r} where a number belongs") from None

    def number(self) -> int:
        return self._next(int)

    def flag(self) -> bool:
        return self._next(int) != 0

    def text(self) -> str:
        """Its length and the letters behind it on the same line."""
        count = self.number()
        self.left = []
        return self.lines[self.line - 1].strip().partition(" ")[2][:count]

    def reals(self, *shape) -> np.ndarray:
        if min(shape) < 0:
            raise SolidsError("the geometry file states a length below zero")
        return _finite(np.array([self._next(float) for _ in range(math.prod(shape))], float).reshape(shape))

    def table(self, count: int, form: str) -> list:
        rows = [[self._next(int if c == "i" else float) for c in form] for _ in range(count)]
        return [np.array([row[k] for row in rows], int if c == "i" else float) for k, c in enumerate(form)]


def _opened(path) -> tuple:
    """What reads a file, behind its head, and how many objects are in it."""
    if isinstance(path, Held):
        data = path.data
    else:
        with open(path, "rb") as f:
            data = f.read()
    binary = str(path).lower().endswith(".mphbin")
    source = _Binary(data) if binary else _Text(data.decode("utf-8", errors="replace"))
    if [source.number(), source.number()] != [0, 1]:
        raise SolidsError(f"{os.path.basename(path)} is not a file in COMSOL's own format")
    for _ in range(2):                                       # the tags, and then the types
        count = source.number()
        for _ in range(count):
            source.text()
    return source, count


def _kind(source) -> str:
    for _ in range(3):
        source.number()
    return source.text()


def holds_one(path) -> bool:
    """Whether a file begins with a geometry, and not with a mesh."""
    try:
        source, count = _opened(path)
        return count > 0 and _kind(source) in _OBJECTS
    except (SolidsError, OSError):
        return False


def read(path) -> list:
    """The geometries in a file, in the order of the file: a :class:`Geometry` for each."""
    name = os.path.basename(path)
    source, count = _opened(path)
    found = []
    for _ in range(count):
        kind = _kind(source)
        if kind not in _OBJECTS:
            what = "a mesh" if kind == "Mesh" else f"an object of the class {kind[:40]}"
            raise SolidsError(f"{name} holds {what}, and geometries of two or three dimensions are read")
        if found and found[-1][1]:
            raise SolidsError(f"{name} has attributes between its geometries, whose form is not documented")
        found.append((_OBJECTS[kind](source, _version(source, kind)), source.number()))
    if not found:
        raise SolidsError(f"{name} holds no geometry")
    return [geometry for geometry, _ in found]


def _version(source, kind: str) -> int:
    version = source.number()
    if not 0 <= version <= KNOWN.get(kind, -1) and version not in STORED.get(kind, ()):
        raise SolidsError(f"the geometry file has the version {version} of {kind}, which is not known")
    return version


def _head(source, name: str, version: int) -> int:
    """What stands before the tables of a geometry: its kind, and things that are not needed here."""
    kind, _, _ = source.number(), version > 1 and source.flag(), source.reals(2)
    if version in STORED[name]:
        source.number()
        if name == "Geom3":
            source.flag()
    return kind


def _geom2(source, version: int) -> Geometry:
    kind = _head(source, "Geom2", version)
    x, y, _, _ = source.table(source.number(), "ddid")
    a, b, s, t, left, right, curve, _ = source.table(source.number(), "iiddiiid")
    edges = _ends(a, b, s, t, curve) | {"domains": _two(left, right)}
    out = Geometry(2, kind, np.column_stack((x, y)), edges,
                   curves=[_shape(source) for _ in range(source.number())])
    return _checked(out)


def _geom3(source, version: int) -> Geometry:
    kind = _head(source, "Geom3", version)
    x, y, z, _, _ = source.table(source.number(), "dddid")
    corner, s0, t0, _, _, _ = source.table(source.number(), "iddiid")
    a, b, s, t, _, curve, _ = source.table(source.number(), "iiddiid")
    edge, c, d, u, v, left, right, flat, surface, _ = source.table(source.number(), "iiiddiiiid")
    up, down, under, _ = source.table(source.number(), "iiid")
    if version > 2:
        curves = [_shape(source) for _ in range(source.number())]
        surfaces = [_shape(source) for _ in range(source.number())]
    else:                                                    # both are in one list
        curves = surfaces = [_shape(source) for _ in range(source.number())]
    out = Geometry(
        3, kind, np.column_stack((x, y, z)), _ends(a, b, s, t, curve),
        {"domains": _two(up, down), "surface": np.abs(under) - 1, "back": under < 0},
        {"edge": edge - 1, "faces": _two(left, right) - 1, "surface": surface - 1} | _ends(c, d, u, v, flat),
        curves, surfaces, [_trace(_shape(source), curves) for _ in range(source.number())])
    out.places = np.column_stack((s0, t0)), corner - 1
    return _checked(out)


def _trace(curve, curves: list):
    """A curve in the parameters of a surface, looked up where :func:`_one_of_both` gives its place."""
    if not isinstance(curve, tuple):
        return curve
    first, place = curve
    if not 0 < place <= len(curves) or not getattr(curves[place - 1], "traces", ()):
        raise SolidsError("the geometry file points to a part of the geometry that is not in it")
    return curves[place - 1].traces[0 if first else 1]


def _two(a, b) -> np.ndarray:
    return np.column_stack((a, b)).astype(int)


def _ends(a, b, s, t, curve) -> dict:
    """The columns that an edge has in every table. The sign of the curve is the direction of the edge."""
    return {"ends": _two(a, b) - 1, "at": np.column_stack((s, t)),
            "curve": np.abs(curve) - 1, "back": curve < 0}


def _virtual(source, version: int) -> Geometry:
    """A geometry after virtual operations, such as edges that are ignored: the one before them, and then the
    parts that have a number since."""
    source.number(), source.flag(), source.reals(2), source.number()
    _expect(source, "Geom3")
    g = _geom3(source, _version(source, "Geom3"))
    for _ in range(source.number()):                         # from which step each part comes
        _expect(source, "AssocHistoryAttrib", 0, 2, 1)
        _expect(source, "VectorInt")
        source.table(source.number(), "i")
    _expect(source, 0, "VirtualTopo")
    _version(source, "VirtualTopo")
    g.merged[0] = _parts(source, len(g.corners))
    _expect(source, 0)
    g.merged[1] = _parts(source, len(g.edges["curve"]))
    _expect(source, 0)
    faces = _parts(source, len(g.faces["surface"]), signed=True)
    g.merged[2] = [tuple(k for k, _ in parts) for parts in faces]
    sides = np.column_stack(source.table(source.number(), "ii"))
    g.merged[3] = _domains_of(g, faces, sides)
    _expect(source, 0, 0, 0, 4, *(len(g.merged[d]) for d in range(4)))
    return g


def _expect(source, *values) -> None:
    for v in values:
        found = source.text() if isinstance(v, str) else source.number()
        if found != v:
            raise SolidsError("the geometry file has parts that count as one in a form that is not known: "
                              f"{str(found)[:40]} where {v} belongs")


def _parts(source, count: int, signed: bool = False) -> list:
    """For every number the parts that it stands for, out of ``count``: ``Real 3`` is one, and ``Comp 2 Real 3
    1 Real 5 -1`` are two with their directions, which go with them if ``signed``. Those that are ignored,
    ``Igno Real 4``, stand behind the others and have no number."""
    out, left_out = [], []
    for _ in range(source.number()):
        words = source.text()
        form = re.fullmatch(r"(?:Igno )?Real \d+ |Comp (\d+) (?:Real \d+ -?1 )+", words)
        found = [(int(k), int(way or 1)) for k, way in re.findall(r"Real (\d+)(?: (-?1))?", words)]
        ignored = words.startswith("Igno")
        if not form or form[1] and int(form[1]) != len(found) or left_out and not ignored:
            raise SolidsError(f"the geometry file has {words[:60]!r} where parts that count as one belong")
        (left_out if ignored else out).append(found)
    if sorted(k for parts in out + left_out for k, _ in parts) != list(range(count)):
        raise SolidsError("the geometry file has parts that count as one and are not those of its geometry")
    return [tuple(parts if signed else (k for k, _ in parts)) for parts in out]


def _domains_of(g: Geometry, faces: list, sides) -> list:
    """The domains behind every number, from the ``sides`` of the faces: the numbers above and below each of
    them. Two domains with an ignored face between them are one."""
    number, above_below = {0: 0}, np.maximum(g.faces["domains"], 0)
    wrong = SolidsError("the geometry file has domains whose numbers do not belong to those of its faces")
    if len(sides) != len(faces):
        raise wrong
    for parts, pair in zip(faces, sides.tolist()):
        for k, way in parts:
            for d, n in zip(above_below[k][::way].tolist(), pair):
                if number.setdefault(d, n) != n:
                    raise wrong
    kept = {k for parts in faces for k, _ in parts}
    ignored = [pair for k, pair in enumerate(above_below.tolist()) if k not in kept]
    for _ in ignored:                                        # on to domains that only ignored faces bound
        for a, b in ignored:
            for d, other in ((a, b), (b, a)):
                if other in number:
                    number.setdefault(d, number[other])
    if sorted(number) != list(range(g.domains + 1)) or any(number[a] != number[b] for a, b in ignored):
        raise wrong
    return [tuple(d for d in sorted(number) if number[d] == n) for n in range(1, max(number.values()) + 1)]


_OBJECTS = {"Geom2": _geom2, "Geom3": _geom3, "Geom3Virtual": _virtual}


def _checked(g: Geometry) -> Geometry:
    """Every number in the tables is one of the list that it points into."""
    _finite(g.corners)
    _finite(g.edges["at"][g.edges["curve"] >= 0])
    _finite(g.rims.get("at", g.corners))

    def inside(table, count, least=0) -> None:
        if len(table) and not least <= np.min(table) <= np.max(table) < count:
            raise SolidsError("the geometry file points to a part of the geometry that is not in it")

    inside(g.edges["ends"], len(g.corners))
    inside(g.edges["curve"], len(g.curves), -1 if g.dimension == 3 else 0)
    if g.dimension == 3:
        beside = np.isin(np.arange(len(g.edges["curve"])), g.rims["edge"])
        if (g.edges["curve"][~beside] < 0).any():
            raise SolidsError("the geometry file has an edge without a curve")
        inside(g.faces["surface"], len(g.surfaces))
        inside(g.rims["edge"], len(g.edges["curve"]), -1)
        inside(g.rims["faces"], len(g.faces["surface"]), -1)
        inside(g.rims["curve"], len(g.flat_curves))
        inside(g.rims["surface"], len(g.surfaces))
        inside(g.rims["ends"], len(g.places[0]))
    return g


# -- curves and surfaces --------------------------------------------------------------------------

def _shape(source):
    """The next curve or surface."""
    kind = source.text()
    if kind not in _SHAPES:
        raise SolidsError(f"the geometry file has a curve or a surface of the class {kind[:40]}, "
                          "which is not read")
    return _SHAPES[kind](source, _version(source, kind))


def _space(source, dimension: int | None = None) -> int:
    """The head of a curve or a surface before COMSOL 6: a version, its dimension, and a transformation."""
    source.number()
    across = source.number()
    source.number(), source.number()
    if not source.flag():
        raise SolidsError("the geometry file has a curve or a surface with a transformation, "
                          "which is not read")
    if across not in (2, 3) or dimension not in (None, across):
        raise SolidsError("the geometry file has a curve or a surface in a space of the wrong dimension")
    return across


def _across(source) -> int:
    across = source.number()
    if across not in (2, 3):
        raise SolidsError("the geometry file has a curve or a surface in a space of the wrong dimension")
    return across


def _weighted(points, rational: bool, apart: bool = False) -> np.ndarray:
    """Control points in homogeneous coordinates. Before COMSOL 6 the weight stands ``apart``: the coordinates
    in front of it are those of the point itself."""
    if not rational:
        return np.concatenate((points, np.ones((*points.shape[:-1], 1))), axis=-1)
    if not apart:
        return points
    return np.concatenate((points[..., :-1] * points[..., -1:], points[..., -1:]), axis=-1)


def _ends_only(degree: int) -> np.ndarray:
    """The knots of a spline of one piece from 0 to 1."""
    return np.repeat([0.0, 1.0], degree + 1)


def _bezier_curve(source, version: int) -> Curve:
    if version == 0:
        across = _space(source)
        degree, _, count = source.number(), source.number(), source.number()
        points = _weighted(source.reals(count, across + 1), True, True)
    else:
        across, rational, degree = _across(source), source.flag(), source.number()
        points = _weighted(source.reals(degree + 1, across + rational), rational)
    return _spline(degree, _ends_only(degree), points)


def _spline(degree: int, knots, points) -> Curve:
    if len(points) != len(knots) - degree - 1:
        raise SolidsError("the geometry file has a spline whose knots and control points "
                          "do not belong together")
    _clamped(degree, knots)
    return Curve(degree, knots, points)


def _clamped(degree: int, knots) -> None:
    """A spline begins in its first control point and ends in its last, as its knots at the ends say."""
    if not 1 <= degree <= 25 or len(knots) < 2 * degree + 2 or (np.diff(knots) < 0).any() \
            or knots[0] != knots[degree] or knots[-1] != knots[-degree - 1] or knots[0] == knots[-1]:
        raise SolidsError("the geometry file has a spline with knots that are not read")


def _splines(source, version: int, count: int) -> tuple:
    """The degrees, the knots and the control points of a spline curve (``count`` 1) or surface (2) of a
    version before 2. Version 1 also says of each parameter whether the spline is periodic in it, which is not
    in the manual: the files that have a closed curve show it. Their knots are complete all the same."""
    across = _space(source, 3 if count == 2 else None)
    if source.number() != count:
        raise SolidsError("the geometry file has a curve where a surface belongs, or the other way round")
    degrees, rational = [source.number() for _ in range(count)], source.flag()
    if version == 1:
        for _ in range(count if source.number() == count else 0):
            source.number()
    if source.number() != count:
        raise SolidsError("the geometry file has a spline whose tables do not belong together")
    knots = [source.reals(source.number()) for _ in range(count)]
    *shape, width = source.number(), source.number(), source.number()
    if width != across:
        raise SolidsError("the geometry file has a spline whose tables do not belong together")
    return degrees, knots, _weighted(source.reals(*shape, width + rational), rational, True)


def _spline_curve(source, version: int) -> Curve:
    if version < 2:
        (degree,), (knots,), points = _splines(source, version, 1)
        return _spline(degree, knots, points.reshape(-1, points.shape[-1]))
    across, rational, _, degree = _across(source), source.flag(), source.flag(), source.number()
    knots = source.reals(source.number())
    return _spline(degree, knots,
                   _weighted(source.reals(len(knots) - degree - 1, across + rational), rational))


def _bezier_surface(source, version: int) -> Surface:
    if version == 0:
        _space(source, 3)
        p, q, count = source.number(), source.number(), source.number()
        points = _weighted(source.reals(count, 4), True, True)
    else:
        rational, p, q = source.flag(), source.number(), source.number()
        points = _weighted(source.reals((q + 1) * (p + 1), 3 + rational), rational)
    return _patch((p, q), (_ends_only(p), _ends_only(q)), points)


def _patch(degree, knots, points) -> Surface:
    n = [len(u) - p - 1 for u, p in zip(knots, degree)]
    for p, u in zip(degree, knots):
        _clamped(p, u)
    if points.shape != (n[0] * n[1], 4):
        raise SolidsError("the geometry file has a surface whose knots and control points "
                          "do not belong together")
    return Surface(tuple(degree), tuple(knots), points.reshape(n[1], n[0], 4))


def _spline_surface(source, version: int) -> Surface:
    if version < 2:
        degrees, knots, points = _splines(source, version, 2)
        return _patch(degrees, knots, points.transpose(1, 0, 2).reshape(-1, 4))
    rational, *degrees = source.flag(), source.number(), source.number()
    source.flag(), source.flag()                             # whether it is periodic
    knots = [source.reals(source.number()) for _ in range(2)]
    n = [len(u) - p - 1 for u, p in zip(knots, degrees)]
    return _patch(degrees, knots, _weighted(source.reals(n[0] * n[1], 3 + rational), rational))


def _triangle(source, version: int) -> Triangle:
    if version == 0:
        _space(source, 3)
        if [source.number() for _ in range(3)] != [0, 1, 3]:
            raise SolidsError("the geometry file has a bent triangle, which is not read")
        return Triangle(source.reals(3, 4)[:, :3])
    return Triangle(source.reals(3, 3))


def _straight(source, version: int) -> Line:
    across = _space(source) if version == 0 else _across(source)
    root, direction, scale = source.reals(across), source.reals(across), source.reals(1)
    return Line(root, direction * scale)


def _ellipse(source, version: int) -> Arc:
    across = _space(source) if version == 0 else _across(source)
    if version and across == 3:
        source.number(), source.number()
        if not source.flag():
            raise SolidsError("the geometry file has an ellipse with a transformation, which is not read")
    center = source.reals(across)
    if across == 2:
        turn = -1.0 if source.flag() else 1.0
        major = source.reals(2)
        minor = turn * np.array([-major[1], major[0]])
    else:
        normal, major = source.reals(3), source.reals(3)
        minor = np.cross(normal, major)
    ratio, offset = source.reals(2)
    if version == 0 and source.flag():
        raise SolidsError("the geometry file has an ellipse without a width")
    return Arc(center, major, ratio * minor, float(offset))


def _chain(source, version: int) -> Curve:
    """A chain of straight pieces, all as long in the parameter."""
    if version == 0:
        _space(source, 2)
        source.number()
    count = source.number()
    points = source.reals(count, 2)
    if count < 2:
        raise SolidsError("the geometry file has a chain of less than two points")
    return _spline(1, np.concatenate(([0.0], np.linspace(0, 1, count), [1.0])), _weighted(points, False))


def _through_points(source, version: int) -> Curve:
    """A curve through given points: the points with their parameters, and then the spline itself. Before
    COMSOL 6 a transformation stands before them under the same version, and its first number is zero."""
    across, count = _across(source), source.number()
    if version != 1 or count < 2:
        raise SolidsError("the geometry file has a curve through points in an older form, which is not read")
    source.reals(count, across + 1)
    return _a_curve(source)


def _a_curve(source) -> Curve:
    out = _shape(source)
    if not isinstance(out, Curve):
        raise SolidsError("the geometry file has a surface where a curve belongs")
    return out


def _worked_out(source) -> Curve:
    """A spline that COMSOL has worked out for a curve that is given in another way, and how close it is."""
    out = _a_curve(source)
    source.reals(1)
    return out


def _on_a_surface(source, version: int) -> Curve:
    """A curve in space seen in the parameters of a surface: the places of both, and two more numbers."""
    for _ in range(4):
        source.number()
    return _worked_out(source)


def _where_two_meet(source, version: int) -> Curve:
    """The curve in which two surfaces meet: their places, and splines in the parameters of either and in
    space."""
    source.number(), source.number()
    traces = _worked_out(source), _worked_out(source)
    out = replace(_worked_out(source), traces=traces)
    source.number(), source.flag(), source.number(), source.flag()
    return out


def _one_of_both(source, version: int) -> tuple:
    """Such a curve in the parameters of one of its surfaces: whether that is the first, and its place."""
    return source.flag(), source.number()


_SHAPES = {"ParamCurve": _on_a_surface, "IsectCurve": _where_two_meet,
           "IsectParamCurve": _one_of_both,
           "BezierCurve": _bezier_curve, "BSplineCurve": _spline_curve, "Straight": _straight,
           "Ellipse": _ellipse, "PolChain": _chain, "MeshCurve": _through_points,
           "BezierSurf": _bezier_surface, "BSplineSurf": _spline_surface, "BezierTri": _triangle}
