# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The geometry sequence of a COMSOL model carried out with :mod:`openem.migrate.solids`.

:func:`build` takes the features of a geometry in their order (blocks, work planes, booleans, copies, parts,
...) and ends with the union that COMSOL forms of everything: each object is cut against all others, and what
comes out are the domains, faces, edges and corners that the rest of the model names by number.

The numbers. COMSOL's manuals do not say how it counts. The rule used here was found by comparing models with
their geometry, one level at a time: corners are counted by x, then y, then z; edges by the numbers of their
corners, like words in a dictionary; faces in the same way by the numbers of their edges, and domains by those
of their faces (:func:`numbered`).
"""

from __future__ import annotations

import math
import os
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from . import mesh_file
from .expressions import ExpressionError, Names
from .solids import Shape, Solids, SolidsError
from .tree import Node

#: How the name of a file with finished bodies ends.
FILES = (".step", ".stp")
#: How the name of a mesh ends that COMSOL exported as text.
MESH = ".mphtxt"
#: The name that stands for the whole finished geometry among the ``shapes`` that a user brings.
WHOLE = "geometry"
#: Corners closer together than this part of the size of a shape count as having the same coordinate.
SAME = 1e-6


class GeometryError(ValueError):
    """A feature that cannot be carried out here. The message names it."""


def numbered(shape: Shape, dimension: int) -> list:
    """The places in ``shape.of(dimension)`` in the order of COMSOL's numbers: entry 0 is number 1."""
    rank = corner_ranks(shape)
    order = list(np.argsort(rank))
    for dim, below in ((1, "corners"), (2, "edges"), (3, "faces"))[:dimension]:
        rows = shape.of(dim)
        keys = [
            (sorted(int(rank[c]) for c in row[below]), [round(v, 9) for v in row["center"]]) for row in rows
        ]
        order = sorted(range(len(rows)), key=keys.__getitem__)
        rank = np.empty(len(rows), int)
        rank[order] = np.arange(len(rows))
    return order


def listed(shape: Shape, text: str) -> dict:
    """The same for faces and domains, from a list that ``comsol_numbers.java`` wrote in COMSOL: each line has
    the dimension, the number, the box and the size of one. A number that fits more than one place is left
    ``None``."""
    size = float(np.ptp(shape.corners, axis=0).max()) if len(shape.corners) else 1.0
    lines = {2: {}, 3: {}}
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            dim, number, *values = line.split()
            box, measure = np.array(values[:6], float).reshape(3, 2).T, float(values[6])
            lines[int(dim)][int(number)] = box, measure
        except (ValueError, KeyError, IndexError):
            raise GeometryError(
                f"line {n} of the list of numbers is not one of a face or a domain: {line[:60]!r}"
            ) from None
    out = {}
    for dim, rows in lines.items():
        have = shape.of(dim)
        if sorted(rows) != list(range(1, len(have) + 1)):
            raise GeometryError(
                f"the list of numbers has {len(rows)} {'faces' if dim == 2 else 'domains'}, and the "
                f"geometry that OpenEM built from the file has {len(have)}"
            )
        out[dim] = []
        for number in range(1, len(have) + 1):
            box, measure = rows[number]
            fits = [i for i, row in enumerate(have) if abs(row["measure"] - measure) <= 1e-3 * measure
                    and np.abs(np.array([row["low"], row["high"]]) - box).max() <= 1e-3 * size]
            if not fits:
                raise GeometryError(
                    f"{'face' if dim == 2 else 'domain'} {number} of the list of numbers, around "
                    f"{np.round(box.mean(0), 6).tolist()}, is not in the geometry that OpenEM built"
                )
            out[dim].append(fits[0] if len(fits) == 1 else None)
    return out


def corner_ranks(shape: Shape) -> np.ndarray:
    """The place of each corner when they are sorted by x, then y, then z."""
    p = shape.corners
    if not len(p):
        return np.zeros(0, int)
    near = SAME * max(float((p.max(axis=0) - p.min(axis=0)).max()), 1e-300)
    steps = np.empty_like(p, dtype=int)
    for k in range(3):                                       # coordinates that are equal but for rounding
        order = np.argsort(p[:, k])
        steps[order, k] = np.concatenate([[0], np.cumsum(np.diff(p[order, k]) > near)])
    order = np.lexsort((steps[:, 2], steps[:, 1], steps[:, 0]))
    rank = np.empty(len(p), int)
    rank[order] = np.arange(len(p))
    return rank


@dataclass
class Built:
    """A finished geometry."""
    shape: Shape
    unit: str
    numbers: dict                                            # dimension -> places in the shape by number - 1
    objects: dict = field(default_factory=dict)              # object -> places of its domains (or faces)
    tags: dict = field(default_factory=dict)                 # feature -> its objects
    groups: dict = field(default_factory=dict)               # cumulative selection -> objects
    frames: dict = field(default_factory=dict)               # work plane -> (origin, x, z)
    notes: list = field(default_factory=list)
    steps: list = field(default_factory=list)                # (feature, objects it made)
    labels: dict = field(default_factory=dict)               # (label of a selection, dimension) -> places
    told: bool = False                                       # whether the numbers are COMSOL's own


@contextmanager
def building(geom: Node, model: Node, names: Names, shapes=None, folder=None):
    """Carry out a geometry sequence of three dimensions: ``(built, solids)``, with the solids still at
    hand. ``shapes``: files with what a feature leaves, or with the whole finished geometry, as
    :func:`openem.migrate.read` takes them. ``folder``: where the project lies, and perhaps the files that it
    imports."""
    unit = (geom.called("lengthUnit") or ["m"])[0]
    whole = (shapes or {}).get(WHOLE, "")
    if str(whole).lower().endswith(MESH):
        yield _from_mesh(whole, unit)
        return
    try:
        scale = {"m": 1e3, "cm": 10.0, "km": 1e6, "dm": 100.0}.get(unit, 1.0)
        with Solids(scale) as solids:
            g = _Sequence(solids, geom, model, names.within(unit, "deg"), unit)
            g.brought, g.folder = dict(shapes or {}), folder
            unknown = sorted(set(g.brought) - {WHOLE, *geom.all("feature")})
            if unknown:
                raise GeometryError(f"a file was given for {unknown[0]!r}, which is not among the features of "
                                    f"the geometry: {', '.join(geom.all('feature'))}")
            if WHOLE in g.brought:
                g.read_whole(g.brought[WHOLE])
            else:
                g.carry_out()
            yield g.finished(), solids
    except (SolidsError, ExpressionError) as e:
        raise GeometryError(str(e)) from None


def _from_mesh(path, unit: str) -> tuple:
    """The finished geometry from the mesh that COMSOL exported, and what answers questions about it."""
    try:
        mesh, groups = mesh_file.read(path)
        solids = mesh_file.Surfaces(mesh)
    except SolidsError as e:
        raise GeometryError(str(e)) from None
    labels = {}
    for g in groups:
        order = solids.numbers.get(g.dimension, [])
        first = 1 if g.dimension == 3 else 0
        labels[g.label, g.dimension] = {order[n - first] for n in g.entities if n - first < len(order)} - {None}
    return Built(solids.shape, unit, solids.numbers, labels=labels, told=True, notes=[
        f"the geometry and the numbers of its parts are those of the mesh in {os.path.basename(path)}, whose "
        f"lengths are taken to be in {unit}. Bent surfaces that are neither round nor spherical are as fine as "
        "the mesh"]), solids


def build(geom: Node, model: Node, names: Names, shapes=None) -> Built:
    """A geometry sequence of three dimensions, carried out."""
    with building(geom, model, names, shapes) as (built, _):
        return built


class _Sequence:
    """The features of one geometry, or of the plane of one work plane, and the objects they leave."""

    def __init__(self, solids, node, model, names, unit, plane=False):
        self.s, self.node, self.model, self.names = solids, node, model, names
        self.unit, self.plane = unit, plane
        self.objects, self.tags, self.groups, self.frames = {}, {}, {}, {}
        self.notes, self.steps = [], []
        self.brought, self.folder = {}, None                 # files of the user, for features by their tag

    # -- values -------------------------------------------------------------------------------

    def length(self, text) -> float:
        return self.names(text).to(self.unit)

    def lengths(self, texts) -> list:
        """The lengths of a list, or of a text that lists them."""
        if isinstance(texts, (list, tuple)):
            return [self.length(t) for t in texts]
        return [v.to(self.unit) for v in self.names.list(texts)]

    def angles(self, text) -> list:
        return [v.to("deg") for v in self.names.list(text)]

    def number(self, text) -> float:
        return self.names(text).to("1")

    def vector(self, f: Node, name, default) -> list:
        v = f.get(name, default)
        if name == "pos" and "pos" not in f.settings:        # also written one by one
            v = [f.get(k, d) for k, d in zip("xyz", default)]
        out = self.lengths(v)
        return out + [0.0] * (len(default) - len(out))

    def axis(self, f: Node) -> tuple:
        """``(x, z)``: where the x axis and the axis of a round or turned body point. The body is tilted away
        from z and then turned around z, like the angles of a sphere."""
        kind = f.get("axistype", "z")
        if kind in ("x", "y", "z"):
            z = np.eye(3)["xyz".index(kind)]
        else:
            z = np.array([self.names(v).number for v in f.get("ax3", f.get("axis", [0, 0, 1]))], float)
            if not np.linalg.norm(z):
                raise GeometryError(f"{f.name}: an axis of length zero")
            z /= np.linalg.norm(z)
        flat = math.hypot(z[0], z[1])
        c, d = (z[0] / flat, z[1] / flat) if flat > 1e-12 else (1.0, 0.0)
        return (z[2] * c, z[2] * d, -flat), tuple(z)

    # -- objects ------------------------------------------------------------------------------

    def chosen(self, f: Node, name="input") -> list:
        """The names of the objects that a feature works on."""
        sel = f.selections.get(name)
        if sel is None:
            return []
        if sel.named:
            return [o for o in self.groups.get(sel.named, self.tags.get(sel.named, [])) if o in self.objects]
        out = []
        for item in sel.items:
            if item in self.objects:
                out.append(item)
            elif item in self.tags:
                out += [o for o in self.tags[item] if o in self.objects]
            elif isinstance(item, str) and any(o.startswith(item + "(") for o in self.objects):
                out += [o for o in self.objects if o.startswith(item + "(")]
            elif isinstance(item, str) and item.split(".")[0] in self.tags and "." in item:
                raise GeometryError(
                    f"{f.name} works on {item!r}, a part of a united work plane, which is not supported"
                )
            elif isinstance(item, str):
                raise GeometryError(f"{f.name} works on {item!r}, which is not there")
        return list(dict.fromkeys(out))

    def taken(self, names) -> list:
        """The bodies of these objects, which are used up by it."""
        return [d for n in names for d in self.objects.pop(n)]

    def entities(self, f: Node, name: str, dimension: int) -> list:
        """``[(object, tag)]``: numbered parts of objects, as in ``set("blk1", 4, 5)``."""
        sel, out, obj = f.selections.get(name), [], None
        for item in (sel.items if sel else ()):
            if isinstance(item, str) and not item.isdigit():
                obj = item if item in self.objects else next(iter(self.tags.get(item, [item])))
                if obj not in self.objects:
                    raise GeometryError(f"{f.name} works on {item!r}, which is not there")
                continue
            shape = self.s.shape(self.objects[obj])
            order = self._own_numbers(obj, shape, dimension) or numbered(shape, dimension)
            if not 1 <= int(item) <= len(order):
                raise GeometryError(f"{f.name}: {obj} has no part {item} of dimension {dimension}")
            if order[int(item) - 1] is None:
                raise GeometryError(
                    f"{f.name}: which face of the block {obj} has the number {item} is not known"
                )
            out.append((obj, int(item), shape, order[int(item) - 1]))
        return out

    def _own_numbers(self, obj, shape, dimension) -> list | None:
        """A block and a rectangle, as long as nothing was done to them, count in their own way: the corners
        of a rectangle run around it, and the faces of a block are its bottom, x-, y-, and its top."""
        f = next((f for f, names in self.steps if names == [obj] and obj == f.tag), None)
        if f is None or f.get("layer") or f.get("rot") or f.get("axistype", "z") != "z":
            return None
        rows = shape.of(dimension) if dimension else shape.corners
        if f.type in ("Rectangle", "Square") and dimension == 0 and len(rows) == 4:
            middle = rows.mean(axis=0)
            return sorted(
                range(4), key=lambda i: (math.atan2(*(rows[i] - middle)[1::-1]) + math.pi) % (2 * math.pi)
            )
        if f.type == "Block" and dimension == 2 and len(rows) == 6:
            at = np.array([r["center"] for r in rows])
            order = [
                int(i) for i in (at[:, 2].argmin(), at[:, 0].argmin(), at[:, 1].argmin(), at[:, 2].argmax())
            ]
            return order + [None, None]
        return None

    def make(self, f: Node, bodies, dotted=False) -> None:
        """What a feature leaves: one object named after it, or several with their numbers."""
        bodies = [b for b in bodies if b[1]]
        names = []
        for label, body in bodies:
            name = f.tag if not label else f"{f.tag}.{label}" if dotted else f"{f.tag}({label})"
            self.objects[name] = body
            names.append(name)
        self.tags[f.tag] = names
        self.steps.append((f, names))
        group = f.get("contributeto")
        if group and group != "none":
            self.groups.setdefault(group, []).extend(names)

    # -- the sequence -------------------------------------------------------------------------

    def carry_out(self) -> None:
        skipping = []
        for f in self.node.all("feature").values():
            if f.type in ("If", "ElseIf", "Else", "EndIf"):
                if f.type == "If":
                    skipping.append(not self.number(f.get("condition", "0")))
                elif f.type == "EndIf" and skipping:
                    skipping.pop()
                elif skipping:
                    skipping[-1] = (
                        not skipping[-1] or f.type == "ElseIf" and not self.number(f.get("condition", "0"))
                    )
                continue
            if (
                not f.active
                or any(skipping)
                or f.type.endswith(("Selection", "Measurement"))
                or f.type == "Finalize"
            ):
                continue
            action = self.from_file if f.tag in self.brought else getattr(self, "do_" + f.type, None)
            if action is None:
                raise GeometryError(f"the geometry feature {f.name} of the type {f.type} is not supported"
                                    + self._way_out(f))
            try:
                action(f)
            except (ExpressionError, SolidsError, GeometryError) as e:
                raise GeometryError(
                    str(e) if str(e).startswith(f.name) else f"{f.name}, {f.type}: {e}"
                ) from None
            except KeyError as e:
                raise GeometryError(f"{f.name}, {f.type}: {e} is missing") from None
            except Exception as e:                           # Gmsh raises Exception itself
                if type(e) is not Exception:
                    raise
                raise GeometryError(f"{f.name}, {f.type}: {e}") from None

    def finished(self) -> Built:
        fin = self.node.all("feature").get("fin")
        if fin is not None and fin.get("action", "union") != "union":
            raise GeometryError("the geometry ends as an assembly of separate parts, which is not supported: "
                                "form a union")
        s, all_ = self.s, [(n, d) for n, body in self.objects.items() for d in body]
        if not all_:
            other = self.node.called("insertFile")
            raise GeometryError(f"it comes from another model, {other[0]!r}, which is not in this file. Export "
                                "the finished geometry from COMSOL as a STEP file and give it with --geometry FILE"
                                if other else "the geometry is empty")
        body, owners = [d for _, d in all_], {}
        if len(body) > 1:
            out, maps = s.occ.fragment(body[:1], body[1:])
            for (name, _), made in zip(all_, maps):
                owners.setdefault(name, []).extend(made)
            body = s._own(out)
        else:
            owners = {all_[0][0]: body}
        shape = s.shape(body)
        index = {(dim, row["tag"]): i for dim in (1, 2, 3) for i, row in enumerate(shape.of(dim))}
        objects = {n: sorted({(d[0], index[d]) for d in made if d in index}) for n, made in owners.items()}
        return Built(
            shape,
            self.unit,
            {d: numbered(shape, d) for d in range(4)},
            objects,
            self.tags,
            self.groups,
            self.frames,
            self.notes,
            self.steps,
        )

    # -- bodies -------------------------------------------------------------------------------

    def _layers(self, f: Node, sides: dict) -> dict:
        """Thicknesses of the layers from the outside in, for each side that has them."""
        rows = f.get("layer", [])
        thick = [self.length(t) for t in (rows if isinstance(rows, list) else [rows])]
        return {side: thick for side, default in sides.items() if thick and f.get("layer" + side, default)}

    def _corner(self, f, size, n) -> np.ndarray:
        pos = np.array(self.vector(f, "pos", [0] * n))
        return pos - np.array(size) / 2 if f.get("base", "corner") == "center" else pos

    def do_Block(self, f):
        size = self.vector(f, "size", [1, 1, 1])
        if "size" not in f.settings:
            size = [self.length(f.get(k, 1)) for k in ("lx", "ly", "lz")]
        low = np.zeros(3) - (np.array(size) / 2 if f.get("base", "corner") == "center" else 0)
        cuts = self._layers(f, {"left": False, "right": False, "front": False, "back": False, "bottom": True,
                                "top": False})
        lines = [self._cuts(low[k], size[k], cuts.get(a, []), cuts.get(b, []))
                 for k, (a, b) in enumerate((("left", "right"), ("front", "back"), ("bottom", "top")))]
        body = [d for x in zip(lines[0], lines[0][1:]) for y in zip(lines[1], lines[1][1:])
                for z in zip(lines[2], lines[2][1:])
                for d in self.s.box((x[0], y[0], z[0]), (x[1] - x[0], y[1] - y[0], z[1] - z[0]))]
        self.make(f, [("", self._set_down(f, self.s.fragment(body)))])

    @staticmethod
    def _cuts(low, size, first, last) -> list:
        at = [low, *(low + np.cumsum(first)), *(low + size - np.cumsum(last))[::-1], low + size]
        if any(b - a <= 0 for a, b in zip(at, at[1:])):
            raise GeometryError("the layers are thicker than the body")
        return [float(v) for v in at]

    def _set_down(self, f, body) -> list:
        """A body drawn around the origin: turned around its own axis, then put on its axis and position."""
        turn = self.angles(f.get("rot", 0))[0]
        if turn:
            self.s.rotated(body, (0, 0, 0), (0, 0, 1), turn)
        x, z = self.axis(f)
        return self.s.placed(body, self.vector(f, "pos", [0, 0, 0]), x, z)

    def do_Cylinder(self, f):
        r, h = self.length(f.get("r", 1)), self.length(f.get("h", 1))
        cuts = self._layers(f, {"side": True, "bottom": False, "top": False})
        self.make(
            f,
            [
                (
                    "",
                    self._set_down(
                        f,
                        self.s.cone(
                            r, r, h, cuts.get("side", ()), cuts.get("bottom", ()), cuts.get("top", ())
                        ),
                    ),
                )
            ],
        )

    def do_Cone(self, f):
        r, h = self.length(f.get("r", 1)), self.length(f.get("h", 1))
        how = f.get("specifytop", "angle")
        top = (self.length(f.get("rtop", 0)) if how == "radius" else r * self.number(f.get("rat", 0.5))
               if how == "ratio" else r - h * math.tan(math.radians(self.angles(f.get("ang", "26.565"))[0])))
        self.make(f, [("", self._set_down(f, self.s.cone(r, max(top, 0.0), h)))])

    def do_Sphere(self, f):
        if f.get("definedby", "") == "bounding" or "margin" in f.settings:
            raise GeometryError(
                "a sphere that is defined by what it encloses is not supported: give its radius"
            )
        self.make(f, [("", self._set_down(f, self.s.sphere(self.length(f.get("r", 1)), self._layers(
            f, {"": True}).get("", ()))))])

    def do_Ellipsoid(self, f):
        axes = self.lengths(f.get("semiaxes", [1, 1, 1]))
        big = max(axes)
        self.make(
            f,
            [("", self._set_down(f, self.s.scaled(self.s.sphere(big), (0, 0, 0), [a / big for a in axes])))],
        )

    def do_Torus(self, f):
        self.make(f, [("", self._set_down(f, self.s.torus(self.length(f.get("rmaj", 1)), self.length(
            f.get("rmin", 0.5)), self.angles(f.get("angle", 360))[0])))])

    def do_Pyramid(self, f):
        a, b, h = (self.length(f.get(k, 1)) for k in "abh")
        rat = self.number(f.get("rat", 0.5))
        if rat > 0:
            low, high = (self.s.rectangle((-a * k / 2, -b * k / 2), (a * k, b * k)) for k in (1, rat))
            body = self.s.loft(low[0], self.s.moved(high, (0, 0, h))[0])
        else:
            base = [(-a / 2, -b / 2, 0), (a / 2, -b / 2, 0), (a / 2, b / 2, 0), (-a / 2, b / 2, 0)]
            body = self._hull([base] + [[p, q, (0, 0, h)] for p, q in zip(base, base[1:] + base[:1])])
        self.make(f, [("", self._set_down(f, body))])

    def _hull(self, faces) -> list:
        """The solid between flat faces that close."""
        skin = self.s.fragment([d for points in faces for d in self.s.polygon(points)])
        return self.s.closed(skin)

    def do_Point(self, f):
        p = f.get("p", [0, 0, 0][: 2 if self.plane else 3])
        rows = [self.lengths(v) for v in p]
        bodies = [self.s.point([r[i] for r in rows]) for i in range(len(rows[0]))]
        self.make(f, [(str(i + 1) if len(bodies) > 1 else "", b) for i, b in enumerate(bodies)])

    def do_LineSegment(self, f):
        ends = []
        for k in ("1", "2"):
            if f.get("specify" + k, "vertex") == "coord":
                ends.append(self.lengths(f.get("coord" + k, [0, 0, 0])))
            else:
                obj, _, shape, place = self.entities(f, "vertex" + k, 0)[0]
                ends.append(shape.corners[place].tolist())
        self.make(f, [("", self.s.line(*ends))])

    def do_Polygon(self, f):
        if f.get("source", "table") == "table":
            points = [self.lengths(row) for row in f.get("table", [])]
        else:
            points = list(zip(*(self.lengths(f.get(k, "0")) for k in ("xyz" if not self.plane else "xy"))))
        if len(points) < 2:
            raise GeometryError("a polygon with fewer than two points")
        kind = f.get("type", "solid" if self.plane else "open") if len(points) > 2 else "open"
        size = max(math.dist(p, points[0]) for p in points)
        same = math.dist(points[0], points[-1]) < 1e-9 * size
        if kind == "solid":
            body = self.s.polygon(points[:-1] if same else points)
        else:
            body = self.s.polyline(points[:-1] if same else points, closed=same or kind == "closed")
        self.make(f, [("", body)])

    def do_Rectangle(self, f, size=None):
        size = size or self.vector(f, "size", [1, 1])
        if "size" not in f.settings:
            size = [self.length(f.get("lx", 1)), self.length(f.get("ly", 1))]
        low = -np.array(size) / 2 if f.get("base", "corner") == "center" else np.zeros(2)
        cuts = self._layers(f, {"left": False, "right": False, "bottom": True, "top": False})
        xs = self._cuts(low[0], size[0], cuts.get("left", []), cuts.get("right", []))
        ys = self._cuts(low[1], size[1], cuts.get("bottom", []), cuts.get("top", []))
        body = [d for x in zip(xs, xs[1:]) for y in zip(ys, ys[1:])
                for d in self.s.rectangle((x[0], y[0]), (x[1] - x[0], y[1] - y[0]))]
        self._flat(f, self.s.fragment(body))

    def do_Square(self, f):
        side = self.length(f.get("size", 1))
        f.settings["size"] = f.settings.get("size", 1)
        self.do_Rectangle(f, [side, side])

    def _flat(self, f, body) -> None:
        """A figure of the plane: turned around its base point, moved, and left as its rim if it is a
        curve."""
        turn = self.angles(f.get("rot", 0))[0]
        if turn:
            self.s.rotated(body, (0, 0, 0), (0, 0, 1), turn)
        self.s.moved(body, [*self.vector(f, "pos", [0, 0]), 0.0])
        if f.get("type", "solid") == "curve":
            body = self.s.parts(body, 1)
        self.make(f, [("", body)])

    def do_Circle(self, f):
        self._round(f, self.length(f.get("r", 1)), None)

    def do_Ellipse(self, f):
        self._round(f, *self.lengths(f.get("semiaxes", [1, 1])))

    def _round(self, f, a, b):
        angle = self.angles(f.get("angle", 360))[0]
        rows = self._layers(f, {"": True}).get("", [])
        if rows and (angle != 360 or b is not None):
            raise GeometryError("layers in a part of a circle or in an ellipse are not supported")
        rim = self.s.arcs((0, 0), a, b, 0.0, angle)
        if angle != 360:
            ends = [
                (a * math.cos(math.radians(t)), (b or a) * math.sin(math.radians(t))) for t in (0.0, angle)
            ]
            rim += self.s.line((0, 0), ends[0]) + self.s.line((0, 0), ends[1])
        body = self.s.filled(rim)
        for t in rows:                                       # a ring of four quarters
            r, a = a, a - t
            inner = self.s.filled(self.s.arcs((0, 0), a))
            spokes = [d for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1)) for d in self.s.line((a * c, a * s),
                                                                                         (r * c, r * s))]
            body = [d for d in self.s.fragment(body + inner + spokes) if d[0] == 2]
        self._flat(f, body)

    def do_ParametricCurve(self, f):
        name = f.get("parname", "s")
        low, high = self.number(f.get("parmin", 0)), self.number(f.get("parmax", 1))
        texts = f.get("coord", ["s", "0"])
        points = []
        for t in np.linspace(low, high, 201):
            inner = self.names.within(**{name: repr(float(t))})
            points.append([inner(x).to(self.unit) for x in texts])
        body = self.s.spline(points)
        if self.plane:
            self._flat(f, body)
        else:
            self.make(f, [("", self._set_down(f, body))])

    def do_QuadraticBezier(self, f):
        rows = [self.lengths(r) for r in f.get("p", [["0"] * 3] * 2)]
        weights = [self.number(w) for w in f.get("w", ["1", "1/sqrt(2)", "1"])]
        p = np.array(rows).T
        t = np.linspace(0, 1, 101)[:, None]
        b = np.hstack([(1 - t)**2, 2 * t * (1 - t), t**2]) * weights
        self.make(f, [("", self.s.spline((b @ p / b.sum(axis=1, keepdims=True)).tolist()))])

    # -- work planes and what is made of them -------------------------------------------------

    def do_WorkPlane(self, f):
        origin, x, z = self._frame(f)
        plane = f.all("plane").get("")
        inner = _Sequence(self.s, plane or Node("plane"), self.model, self.names, self.unit, plane=True)
        inner.carry_out()
        self.frames[f.tag] = (origin, x, z)
        for group, names in inner.groups.items():
            self.groups.setdefault(group, []).extend([f.tag] if names else [])
        body = [d for b in inner.objects.values() for d in b]
        if not body:
            self.tags[f.tag] = []
            return
        if f.get("unite", True):
            bodies = [("", self.s.placed(self.s.fragment(body), origin, x, z))]
        else:
            bodies = [(n, self.s.placed(b, origin, x, z)) for n, b in inner.objects.items()]
        self.make(f, bodies, dotted=True)

    def _frame(self, f) -> tuple:
        kind = f.get("planetype", "quick")
        if kind == "quick":
            name = f.get("quickplane", "xy")
            unit = {a: np.eye(3)[i] for i, a in enumerate("xyz")}
            x, y = unit[name[0]], unit[name[1]]
            z = np.cross(x, y)
            normal = next(a for a in "xyz" if a not in name)
            at = self._offset(f, normal)
            return at * unit[normal], x, z
        if kind == "faceparallel":
            obj, _, shape, place = self.entities(f, "face", 2)[0]
            face = shape.faces[place]
            z = self._outward(obj, face)
            if np.max(np.abs(z)) < 1 - 1e-9:
                raise GeometryError(
                    "a work plane on a face that does not lie along the axes is not supported"
                )
            x = np.eye(3)[(int(np.argmax(np.abs(z))) + 1) % 3]   # found from the files: the next axis in turn
            turn = math.radians(self.angles(f.get("rot", 0))[0])
            x = math.cos(turn) * x + math.sin(turn) * np.cross(z, x)
            return np.array(face["center"]) + self.length(f.get("offset", 0)) * z, x, z
        if kind == "coordinates":
            p = np.array([self.lengths(r) for r in f.get("genpoints", [[0, 0, 0], [1, 0, 0], [0, 1, 0]])])
            x, y = p[1] - p[0], p[2] - p[0]
            return p[0], x, np.cross(x, y)
        if kind == "normalvector":
            z = np.array([self.number(v) for v in f.get("normalvector", [0, 0, 1])])
            x = np.cross((0, 0, 1), z) if np.linalg.norm(z[:2]) else np.array([1.0, 0, 0])
            return np.array(self.lengths(f.get("normalcoord", [0, 0, 0]))), x, z
        raise GeometryError(f"a work plane of the type {kind!r} is not supported")

    def _offset(self, f, normal) -> float:
        if f.get("quickoffsettype", "distance") == "vertex":
            obj, _, shape, place = self.entities(f, "offsetvertex", 0)[0]
            return float(shape.corners[place]["xyz".index(normal)])
        return self.length(f.get("quick" + normal, 0))

    def _outward(self, obj, face) -> np.ndarray:
        """The normal of a flat face, out of the body it bounds."""
        m = self.s.gmsh.model
        (low, high) = m.getParametrizationBounds(2, face["tag"])
        n = np.array(m.getNormal(face["tag"], [(a + b) / 2 for a, b in zip(low, high)]))
        solids = [d for d in self.objects[obj] if d[0] == 3]
        size = max(b - a for a, b in zip(face["low"], face["high"]))
        probe = (np.array(face["center"]) + 1e-4 * size * n) * self.s.scale
        return -n if any(m.isInside(3, t, list(probe)) for _, t in solids) else n

    def _last_plane(self, f) -> list:
        """What a feature works on that names nothing: the work plane it is set to, or the one before it."""
        planes = [f.get("workplane")] if f.get("workplane") else list(self.frames)[::-1]
        for tag in planes:
            names = [n for n in self.tags.get(tag, []) if n in self.objects]
            if names:
                return names
        raise GeometryError("there is no work plane with something in it to work on")

    def do_Extrude(self, f):
        names = self.chosen(f)
        if f.selections.get("inputface") and f.selections["inputface"].items:
            raise GeometryError("an extrusion of the faces of a solid is not supported")
        names = names or self._last_plane(f)
        for k, plain in (("scale", 1.0), ("displ", 0.0), ("twist", 0.0)):
            rows = f.get(k, [])
            flat = (
                [v for r in rows for v in (r if isinstance(r, list) else [r])]
                if isinstance(rows, list)
                else [rows]
            )
            if any(abs(self.names(v).number - plain) > 1e-12 for v in flat):
                raise GeometryError(f"an extrusion with a {k} of its own is not supported")
        ends = self.lengths(f.get("distance", [1]))
        sign = -1.0 if f.get("reverse", False) else 1.0
        if max(ends) < 0:                                    # down from the plane
            sign, ends = -sign, [-v for v in ends]
        normal = self.frames.get(f.get("workplane") or names[0].split("(")[0], (None, None, (0, 0, 1)))[2]
        z = sign * np.asarray(normal, float) / np.linalg.norm(normal)
        outs = []
        for name in names:
            body = self.objects[name] if f.get("inputhandling") == "keep" else self.objects.pop(name)
            steps, at, made = sorted(ends), 0.0, []
            if steps[0] < 0:
                raise GeometryError("an extrusion to both sides of its plane is not supported")
            for end in steps:
                part = self.s.moved(self.s.copied(body), at * z)
                made += self.s.extruded(part, (end - at) * z)
                at = end
            if f.get("inputhandling") != "keep":
                self.s.remove(body)
            outs.append(self.s.fragment(made))
        self.make(f, [(str(i + 1) if len(outs) > 1 else "", b) for i, b in enumerate(outs)])

    def do_Revolve(self, f):
        names = self.chosen(f) or self._last_plane(f)
        origin, x, z = (
            np.asarray(v, float) for v in self.frames[f.get("workplane") or names[0].split("(")[0]]
        )
        x, z = x / np.linalg.norm(x), z / np.linalg.norm(z)
        y = np.cross(z, x)
        point, along = self.lengths(f.get("pos", [0, 0])), [self.number(v) for v in f.get("axis", [0, 1])]
        start, end = 0.0, 360.0
        if f.get("angtype", "full") == "specang":
            start, end = self.angles(f.get("angle1", 0))[0], self.angles(f.get("angle2", 360))[0]
        p, a = origin + point[0] * x + point[1] * y, along[0] * x + along[1] * y
        body = self.taken(names)
        if start:
            self.s.rotated(body, p, a, start)
        self.make(f, [("", self.s.revolved(body, p, a, end - start))])

    def do_Loft(self, f):
        names = self.chosen(f, "profile")
        faces = [d for n in names for d in self.objects.get(n, []) if d[0] == 2]
        if len(faces) != 2:
            raise GeometryError("a loft is supported between two flat faces that are objects of their own")
        self.taken(names)
        self.make(f, [("", self.s.loft(*faces))])

    def do_Sweep(self, f):
        raise GeometryError("a sweep along a curve is not supported" + self._way_out(f))

    def do_Helix(self, f):
        raise GeometryError("a helix is not supported" + self._way_out(f))

    # -- bodies from files --------------------------------------------------------------------

    def _way_out(self, f) -> str:
        """What the user can do about a feature of the main sequence that is not carried out here."""
        if self.plane or self.node.all("feature").get(f.tag) is not f or self.folder is None:
            return ""
        return (f". Export what it leaves from COMSOL as a STEP file and give it with --shape {f.tag}=FILE, or "
                "the whole finished geometry, as a STEP file or as the exported mesh, with --geometry FILE")

    def _read(self, path) -> list:
        return self.s.read(path, self.length("1[mm]"))

    def read_whole(self, path) -> None:
        """The finished geometry from a file, in place of the whole sequence."""
        self.objects = {WHOLE: self._read(path)}
        self.notes.append(
            f"the geometry is the finished one from {os.path.basename(path)}. Selections that the features of the "
            "geometry made are not known in it, those by number, by a box or by other selections are")

    def from_file(self, f) -> None:
        """What a feature leaves, from the file that the user brought for it. The objects that it works on
        are used up, unless it keeps them."""
        names = [i for sel in f.selections.values() for i in sel.items if isinstance(i, str)]
        used = {o for i in names for o in ([i] if i in self.objects else self.tags.get(i.split(".")[0], []))}
        if f.get("inputhandling") != "keep" and not any(f.get(k, False) is True for k in (
                "keep", "keepinput", "keepadd")):
            for name in sorted(used & set(self.objects)):
                self.s.remove(self.objects.pop(name))
        self._import(f, self.brought[f.tag])

    def _import(self, f, path) -> None:
        bodies = self._read(path)
        self.make(f, [(str(i + 1) if len(bodies) > 1 else "", [b]) for i, b in enumerate(bodies)])
        self.notes.append(f"geometry {f.name}: what it leaves is from {os.path.basename(path)}")

    def do_Import(self, f):
        """A file that lies beside the project, under the name that it has there: the one that COMSOL read, or
        the same body exported as a STEP file."""
        name = f.get("filename", "")
        plain = os.path.splitext(str(name).replace("\\", "/").rsplit("/", 1)[-1])
        ends = [plain[1]] if plain[1].lower() in FILES else []
        for end in [*ends, *FILES] if plain[0] and self.folder is not None else ():
            path = os.path.join(self.folder, plain[0] + end)
            if os.path.isfile(path):
                return self._import(f, path)
        raise GeometryError(f"its geometry comes from the file {name!r}, which is not beside the project as a "
                            "STEP file" + self._way_out(f))

    do_Import3D = do_Import

    def do_PartInstance(self, f):
        part = self.model.all("geom").get(f.get("part", ""))
        if part is None:
            raise GeometryError(f"the part {f.get('part')!r} comes from a library that is not in this file"
                                + self._way_out(f))
        if part.called("load") or part.called("insertFile"):
            raise GeometryError(f"the part {part.name} comes from a library that is not in this file"
                                + self._way_out(f))
        given = {
            k: v
            for n in ("inputParam", "localParam")
            for r in part.all(n).values()
            for k, v in r.settings.items()
        }
        rows = f.get("inputexpr", {})
        inner = self.names.within(**given)
        for k, v in (rows.items() if isinstance(rows, dict) else ()):
            inner.set(k, self.names(v))
        unit = (part.called("lengthUnit") or [self.unit])[0]
        if unit != self.unit:
            raise GeometryError(f"the part {part.name} is drawn in {unit}, the model in {self.unit}")
        seq = _Sequence(self.s, part, self.model, inner, self.unit, plane=self.plane)
        seq.carry_out()
        bodies = list(seq.objects.values())
        for b in bodies:
            if self.plane:
                self.s.rotated(b, (0, 0, 0), (0, 0, 1), self.angles(f.get("rot", 0))[0])
                self.s.moved(b, [*self.vector(f, "displ", [0, 0]), 0.0])
            else:
                self._in_place(f, seq, b)
        for group, names in seq.groups.items():
            keep = f.get("selcontributetodom", {}) or {}
            if isinstance(keep, dict) and keep.get(f"{group}.dom"):
                self.groups.setdefault(keep[f"{group}.dom"], []).append(f.tag)
        self.make(f, [(str(i + 1) if len(bodies) > 1 else "", b) for i, b in enumerate(bodies)])

    def _in_place(self, f, part, body) -> None:
        """A part set down: its work plane on one of ours, then turned and moved."""
        if f.get("workplane") and f.get("workplane") in self.frames or f.get("workplanepart"):
            identity = (np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 0, 1.0]))
            a, b = (
                part.frames.get(f.get("workplanepart", ""), identity),
                self.frames.get(f.get("workplane", ""), identity),
            )
            m = [
                np.column_stack(
                    [u[1] / np.linalg.norm(u[1]), np.cross(u[2], u[1]), u[2] / np.linalg.norm(u[2])]
                )
                for u in ([np.asarray(v, float) for v in w] for w in (a, b))
            ]
            self.s.moved(body, -np.asarray(a[0], float))
            turn = m[1] @ m[0].T
            turn_x, turn_z = turn @ (1, 0, 0), turn @ (0, 0, 1)
            self.s.placed(body, b[0], turn_x, turn_z)
        angle = self.angles(f.get("rot", 0))[0]
        if angle:
            self.s.rotated(body, (0, 0, 0), self.axis(f)[1], angle)
        self.s.moved(body, self.vector(f, "displ", [0, 0, 0]))

    # -- booleans -----------------------------------------------------------------------------

    def do_Union(self, f):
        names = self.chosen(f)
        body = self.taken(names) if not f.get("keep", False) else [d for n in names for d in self.s.copied(
            self.objects[n])]
        if f.get("intbnd", True):
            self.make(f, [("", self.s.fragment(body))])
        else:
            self.make(f, [("", self.s.joined(body))])

    def do_Difference(self, f):
        first, second = self.chosen(f), self.chosen(f, "input2")
        body = [d for n in first for d in self.s.copied(self.objects[n])] if f.get("keepadd", f.get(
            "keep", False)) else self.taken(first)
        if len(body) > 1:
            body = self.s.fragment(body) if f.get("intbnd", True) else self.s.joined(body)
        keep = f.get("keepsubtract", f.get("keep", False))
        tool = [d for n in second for d in self.s.copied(self.objects[n])] if keep else self.taken(second)
        out = self.s.cut(body, tool)
        if not f.get("intbnd", True) and len(out) > 1:
            out = self.s.joined(out)
        self.make(f, [("", out)])

    def do_Intersection(self, f):
        names = self.chosen(f)
        bodies = [
            self.s.copied(self.objects[n]) if f.get("keep", False) else self.objects.pop(n) for n in names
        ]
        self.make(f, [("", self.s.common(bodies))])

    def do_Partition(self, f):
        names, tools = self.chosen(f), self.chosen(f, "tool")
        body = self.taken(names)
        if f.get("partitionwith", "objects") == "workplane":
            origin, x, z = self.frames[f.get("workplane")]
            size = 4 * max(1.0, float(np.abs(self.s.shape(body).corners).max()))
            tool = self.s.placed(self.s.rectangle((-size, -size), (2 * size, 2 * size)), origin, x, z)
        else:
            tool = [d for n in tools for d in self.s.copied(self.objects[n])] if f.get(
                "keeptool", False) else self.taken(tools)
        _, maps = self.s.occ.fragment(body, tool)
        self.make(f, [("", self.s._own([d for made in maps[:len(body)] for d in made]))])

    def do_ConvertToSolid(self, f):
        names = self.chosen(f)
        body = self.taken(names)
        if all(d[0] == 1 for d in body):
            self.make(f, [("", self.s.filled(self.s.fragment(body)))])
        else:
            raise GeometryError("only closed curves are made solid")

    def do_Delete(self, f):
        sel = f.selections.get("input")
        dim = sel.dimension if sel else None
        if sel and not any(isinstance(i, int) for i in sel.items):
            for name in self.chosen(f):
                self.s.remove(self.objects.pop(name))
            return
        rows = self.entities(f, "input", 3 if dim is None else dim)
        for obj in dict.fromkeys(r[0] for r in rows):
            gone = {
                shape.of(3 if dim is None else dim)[place]["tag"] for o, _, shape, place in rows if o == obj
            }
            d = 3 if dim is None else dim
            left = [e for e in self.objects[obj] if not (e[0] == d and e[1] in gone)]
            if len(left) == len(self.objects[obj]):          # faces of a solid: the faces that remain
                left = [e for e in self.s.parts(self.objects[obj], d) if e[1] not in gone]
            self.tags[f.tag] = self.tags.get(f.tag, []) + [obj]
            self.objects.pop(obj)
            self.make(f, [("", left)])

    def _corners_cut(self, f, arc: bool):
        size = self.length(f.get("radius" if arc else "dist", 0.1))
        rows = self.entities(f, "pointinsketch" if f.selections.get("pointinsketch") else "point", 0)
        for obj in dict.fromkeys(r[0] for r in rows):
            body = self.objects.pop(obj)
            for _, _, shape, place in (r for r in rows if r[0] == obj):
                p = shape.corners[place]
                ends = [shape.corners[next(c for c in e["corners"] if c != place)] for e in shape.edges
                        if place in e["corners"] and e["form"] == "Line" and len(e["corners"]) == 2]
                if len(ends) != 2:
                    raise GeometryError("only corners between two straight edges can be cut")
                u, v = ((e - p) / np.linalg.norm(e - p) for e in ends)
                if arc:
                    raise GeometryError("rounded corners are not supported")
                corner = self.s.polygon([p[:2], (p + size * u)[:2], (p + size * v)[:2]])
                body = self.s.cut(body, corner)
            self.make(f, [("", body)])

    def do_Chamfer(self, f):
        self._corners_cut(f, arc=False)

    def do_Fillet(self, f):
        self._corners_cut(f, arc=True)

    # -- copies -------------------------------------------------------------------------------

    def _moved(self, f, places, keep):
        """Objects at new places: each place is a function that moves a body."""
        names = self.chosen(f)
        if not names:
            raise GeometryError("there is nothing to move or copy")
        bodies = [self.objects[n] if keep or len(places) > 1 else self.objects.pop(n) for n in names]
        out = []
        for body in bodies:
            for place in places:
                mine = self.s.copied(body) if keep or len(places) > 1 else body
                out.append(place(mine))
        if not keep and len(places) > 1:
            for n in names:
                self.s.remove(self.objects.pop(n))
        self.make(f, [(str(i + 1) if len(out) > 1 else "", b) for i, b in enumerate(out)])

    def _steps(self, f) -> list:
        rows = [self.lengths(f.get(k, 0)) for k in ("displx", "disply", "displz")[:2 if self.plane else 3]]
        if f.get("specify", "displ") == "pos":
            raise GeometryError("a move given by two corners is not supported")
        n = max(map(len, rows))
        rows = [r * n if len(r) == 1 else r for r in rows] + ([[0.0] * n] if self.plane else [])
        return list(zip(*rows))

    def do_Move(self, f):
        self._moved(f, [lambda b, v=v: self.s.moved(b, v) for v in self._steps(f)], f.get("keep", False))

    def do_Copy(self, f):
        self._moved(f, [lambda b, v=v: self.s.moved(b, v) for v in self._steps(f)], f.get("keep", True))

    def do_Rotate(self, f):
        point = [*self.vector(f, "pos", [0, 0] if self.plane else [0, 0, 0]), 0.0][:3]
        axis = (0, 0, 1) if self.plane else self.axis(f)[1]
        self._moved(
            f,
            [lambda b, a=a: self.s.rotated(b, point, axis, a) for a in self.angles(f.get("rot", 0))],
            f.get("keep", False),
        )

    def do_Mirror(self, f):
        point = [*self.vector(f, "pos", [0, 0] if self.plane else [0, 0, 0]), 0.0][:3]
        normal = [self.number(v) for v in f.get("axis", [1, 0] if self.plane else [0, 0, 1])]
        self._moved(f, [lambda b: self.s.mirrored(b, point, [*normal, 0.0][:3])], f.get("keep", False))

    def do_Scale(self, f):
        point = [*self.vector(f, "pos", [0, 0] if self.plane else [0, 0, 0]), 0.0][:3]
        if f.get("type", "isotropic") == "anisotropic":
            by = [[*[self.number(v) for v in f.get("anisotropic", [1, 1, 1])], 1.0][:3]]
        else:
            by = [[v.to("1")] * 3 for v in self.names.list(f.get("isotropic", f.get("factor", 1)))]
        self._moved(f, [lambda b, k=k: self.s.scaled(b, point, k) for k in by], f.get("keep", False))

    def do_Array(self, f):
        step = self.lengths(f.get("displ", [0, 0, 0]))
        if f.get("type", "rectangular") == "linear":
            n = [round(self.number(f.get("linearsize", 1)))]
            places = [(str(i + 1), [i * v for v in step]) for i in range(n[0])]
        else:
            n = [round(self.number(v)) for v in f.get("fullsize", [1, 1, 1])]
            n += [1] * (3 - len(n))
            places = [(",".join(str(v + 1) for v in (i, j, k)[:2 if self.plane else 3]),
                       [i * step[0], j * step[1], k * (step + [0.0])[2]])
                      for i in range(n[0]) for j in range(n[1]) for k in range(n[2])]
        names, out = self.chosen(f), []
        for m, name in enumerate(names):
            body = self.objects.pop(name)
            for label, by in places:
                out.append(
                    (
                        label if len(names) == 1 else f"{m + 1},{label}",
                        self.s.moved(self.s.copied(body), [*by, 0.0][:3]),
                    )
                )
            self.s.remove(body)
        self.make(f, out if len(out) > 1 else [("", out[0][1])])
