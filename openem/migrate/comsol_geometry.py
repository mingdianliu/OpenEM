# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The geometry sequence of a COMSOL model carried out with :mod:`openem.migrate.solids`.

:func:`build` takes the features of a geometry in their order (blocks, work planes, booleans, copies, parts,
...) and ends with the union that COMSOL forms of everything: each object is cut against all others, and what
comes out are the domains, faces, edges and corners that the rest of the model names by number.

The numbers. COMSOL's manuals do not say how it counts. The rule used here was found by comparing models with
their geometry, one level at a time: corners are counted by x, then y, then z; edges by the numbers of their
corners, like words in a dictionary; faces in the same way by the numbers of their edges, and domains by those
of their faces (:func:`numbered`). In a drawing of two dimensions the straight edges come first and the bent
ones after them.

A geometry of two dimensions is built and numbered in its plane and then lifted into space (:func:`lifted`):
turned around its axis, or drawn along z. ``Built.plane`` has the plane and what became of each of its parts.
"""

from __future__ import annotations

import dataclasses
import math
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import make_interp_spline

from . import boundaries, geometry_file, mesh_file, saved
from .expressions import ExpressionError, Names
from .solids import Shape, Solids, SolidsError
from .tree import Node

#: How the name of a file with finished bodies ends.
FILES = (".step", ".stp")
#: And how the name of one in COMSOL's own format, binary or as text. The text may also be that of a mesh.
OWN = (".mphbin", ".mphtxt")
#: The name that stands for the whole finished geometry among the ``shapes`` that a user brings.
WHOLE = "geometry"
#: What helps where the geometry in a saved model is not that of its parameters.
BUILD_ALL = "Build All in COMSOL and save the model again"
#: Corners closer together than this part of the size of a shape count as having the same coordinate.
SAME = 1e-6
#: The first direction of a work plane on the face of a body, by the axis that the face looks along and whether
#: that is towards its high end. It looks away from the body, so the second direction follows. These are the
#: first directions of the planes that a block has in a geometry file. The published models show three of them
#: too: on a front side the second port has to meet its line, on a left side the feed of a patch has to lead to
#: its port, and on a top side the pulse that a step in a line sends back has to come at the time of the page.
#: There the drawing stands on its head.
ON_A_FACE = {(0, False): (0, 1, 0), (0, True): (0, -1, 0), (1, False): (0, 0, 1), (1, True): (0, 0, -1),
             (2, False): (1, 0, 0), (2, True): (-1, 0, 0)}


class GeometryError(ValueError):
    """A feature that cannot be carried out here. The message names it."""


def numbered(shape: Shape, dimension: int) -> list:
    """The places in ``shape.of(dimension)`` in the order of COMSOL's numbers: entry 0 is number 1."""
    rank = corner_ranks(shape)
    order = list(np.argsort(rank))
    for dim, below in ((1, "corners"), (2, "edges"), (3, "faces"))[:dimension]:
        rows = shape.of(dim)
        bent = [dim == 1 and not shape.domains and row["form"] != "Line" for row in rows]
        keys = [
            (late, sorted(int(rank[c]) for c in row[below]), [round(v, 9) for v in row["center"]])
            for late, row in zip(bent, rows)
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
    #: dimension -> places in the shape by number - 1. None is a part whose place is not known, and a tuple
    #: has several parts that count as one in COMSOL
    numbers: dict
    objects: dict = field(default_factory=dict)              # object -> places of its domains (or faces)
    used: dict = field(default_factory=dict)                 # the same for objects that later steps used up
    tags: dict = field(default_factory=dict)                 # feature -> its objects
    groups: dict = field(default_factory=dict)               # cumulative selection -> objects
    frames: dict = field(default_factory=dict)               # work plane -> (origin, x, z)
    notes: list = field(default_factory=list)
    steps: list = field(default_factory=list)                # (feature, objects it made)
    labels: dict = field(default_factory=dict)               # (label of a selection, dimension) -> places
    told: bool = False                                       # whether the numbers are COMSOL's own
    redrawn: bool = False                                    # drawn anew in place of the one in the file
    plane: Plane | None = None                               # where the geometry was drawn in two dimensions


@dataclass
class Plane:
    """The drawing of a lifted geometry. ``up[2]`` lists the faces that each of its edges became and
    ``up[3]`` the domains that each of its faces became; an edge on the axis became none. ``caps`` are the
    faces that no edge made: the two ends of a plane model along z."""
    built: Built
    up: dict
    caps: list

    def down(self, dimension: int, which) -> set:
        """The edges or faces of the drawing that these faces or domains came from."""
        return {i for i, made in enumerate(self.up[dimension]) if not set(made).isdisjoint(which)}


@contextmanager
def building(geom: Node, model: Node, names: Names, shapes=None, folder=None, depth: float = 1.0):
    """Carry out a geometry sequence: ``(built, solids)``, with the solids still at hand. ``shapes``: files
    with what a feature leaves, or with the whole finished geometry, as :func:`openem.migrate.read` takes
    them. ``folder``: where the project lies, and perhaps the files that it imports. ``depth``: the length
    along z that one of two dimensions gets, where it has no axis.

    A model may hold its finished geometry (``finished``). It is taken if COMSOL built it for the parameters
    that the model has. If not, the geometry is drawn again from its steps, and only if the two checks of
    :mod:`openem.migrate.saved` hold. Where the file has no finished geometry, only the second check can be
    made."""
    unit, shapes = (geom.called("lengthUnit") or ["m"])[0], dict(shapes or {})
    held, last = (None, True) if WHOLE in shapes else geom.called("finished") or (None, True)
    changed = saved.otherwise(geom, names.within(unit, "deg"), unit) if WHOLE not in shapes else []
    edited = [f.tag for f in saved.steps(geom) if f.tag != "fin" and (f.called("built") or [False])[-1]]
    if not changed and (held is None or last or not edited):
        whole = shapes if held is None else {**shapes, WHOLE: held}
        with _carried_out(geom, model, names, whole, folder, depth) as (built, solids):
            if not last:
                built.notes.append("COMSOL has built every step of the geometry with these parameters, but not "
                                   "the whole again: it is the one from before. To be sure, build all in "
                                   "COMSOL and save the model again")
            yield built, solids
        return
    why = f"{saved.OLDER}: {saved.in_words(changed)}" if changed else (
        f"COMSOL has not built the geometry in the file again after the last change in {', '.join(edited)}")
    help_ = BUILD_ALL
    try:
        if held is not None:
            with _carried_out(geom, model, names, {**shapes, WHOLE: held}, folder, depth) as (built, _):
                older = built
        before, values = saved.as_it_was(geom, model, names, unit)
        with _carried_out(before, model, values, shapes, folder, depth) as (built, _):
            then = built
    except GeometryError as e:
        raise GeometryError(f"{why}. {help_}. Its steps could not be carried out here: {e}") from None
    if held is not None and (odd := saved.same_shape(then, older)):
        raise GeometryError(f"{why}. {help_}. The steps, carried out here with the numbers that it was built "
                            f"with, do not give the geometry in the file: {odd}")
    with _carried_out(geom, model, names, shapes, folder, depth) as (built, solids):
        if not saved.counted_alike(then, built):
            raise GeometryError(f"{why}. {help_}. With the parameters of the model its parts are counted in "
                                "another way, and the selections in the file go by the old numbers")
        built.redrawn = True
        same = "every part has the same number" if held is None else (
            "the same steps give the geometry in the file, and every part has the number that it has there")
        built.notes.append(f"{why}. The geometry was drawn again from its steps, with these parameters. With "
                           f"the old numbers {same}")
        yield built, solids


@contextmanager
def _carried_out(geom: Node, model: Node, names: Names, shapes: dict, folder, depth: float):
    """The steps of a geometry, or the file in ``shapes`` that has all of it, as :func:`building` gives it."""
    unit = (geom.called("lengthUnit") or ["m"])[0]
    whole = shapes.get(WHOLE, "")
    if str(whole).lower().endswith(".mphtxt") and not geometry_file.holds_one(whole):
        if geom.dimension == 2:
            raise GeometryError("the mesh of a geometry goes with one of three dimensions")
        yield _from_mesh(whole, unit)
        return
    try:
        with Solids(_scale(geom, unit, shapes, folder)) as solids:
            g = _Sequence(solids, geom, model, names.within(unit, "deg"), unit, plane=geom.dimension == 2)
            g.brought, g.folder = shapes, folder
            unknown = sorted(set(g.brought) - {WHOLE, *geom.all("feature")})
            if unknown:
                raise GeometryError(f"a file was given for {unknown[0]!r}, which is not among the features of "
                                    f"the geometry: {', '.join(geom.all('feature'))}")
            if WHOLE in g.brought:
                g.read_whole(g.brought[WHOLE])
            else:
                g.carry_out()
            built = g.finished()
            if g.plane:
                built = lifted(built, solids, None if axisymmetric(geom) else depth)
            yield built, solids
    except (SolidsError, ExpressionError) as e:
        raise GeometryError(str(e)) from None


def _scale(geom: Node, unit: str, shapes: dict, folder) -> float:
    """How many lengths of the kernel one unit of the geometry is. The kernel joins what is 1e-7 apart, and a
    file in COMSOL's own format has curves and surfaces that meet to some 1e-9 of its size: the largest one is
    then between 30 and 300 long."""
    steps = list(geom.all("feature").values())
    steps += [f for w in steps if w.active for p in w.all("plane").values() for f in p.all("feature").values()]
    files = [_beside(f, folder) for f in steps
             if f.active and f.type.startswith("Import") and f.tag not in shapes]
    corners = [g.corners for path in (*files, *shapes.values()) if str(path).lower().endswith(OWN)
               for g in geometry_file.read(path) if len(g.corners)]
    size = max((float(np.ptp(c, axis=0).max()) for c in corners), default=0.0)
    if size > 0:
        return 10.0 ** round(math.log10(100 / size))
    return {"m": 1e3, "cm": 10.0, "km": 1e6, "dm": 100.0}.get(unit, 1.0)


def _beside(f: Node, folder) -> str | None:
    """The file of an import that lies beside the project, under the name that it has there: the one that
    COMSOL read, or the same body as a STEP file."""
    plain, end = os.path.splitext(str(f.get("filename", "")).replace("\\", "/").rsplit("/", 1)[-1])
    ends = [*([end] if end.lower() in (*FILES, *OWN) else []), *FILES]
    for end in ends if plain and folder is not None else ():
        path = os.path.join(folder, plain + end)
        if os.path.isfile(path):
            return path
    return None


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


def build(geom: Node, model: Node, names: Names, shapes=None, depth: float = 1.0) -> Built:
    """A geometry sequence, carried out."""
    with building(geom, model, names, shapes, depth=depth) as (built, _):
        return built


def axisymmetric(geom: Node) -> bool:
    return bool((geom.called("axisymmetric") or [False])[0])


def lifted(flat: Built, s: Solids, depth: float | None) -> Built:
    """A drawing in the plane as a geometry of three dimensions: drawn along z over ``depth``, or turned
    around z when that is None. Then the first coordinate is the distance from the axis and the second the
    height. Faces become domains and edges faces, those that only float in a domain as well."""
    turned = depth is None
    shape = flat.shape
    if not shape.faces:
        raise GeometryError("the geometry has no domain")
    near = SAME * float(np.ptp(shape.corners, axis=0).max())
    if turned and shape.corners[:, 0].min() < -near:
        raise GeometryError("a part of the axisymmetric geometry lies on the other side of its axis")
    parts, bodies, owner = [], [], []
    for dim in (2, 1):
        for i, row in enumerate(shape.of(dim)):
            if turned and dim == 1 and np.abs(np.array(row["points"])[:, 0]).max() <= near:
                continue                                     # on the axis
            parts.append((dim, i))
            body = s.copied([(dim, row["tag"])])
            if turned:
                s.rotated(body, (0, 0, 0), (1, 0, 0), 90)
                made = s.turned(body, whole=dim == 2)
            else:
                made = s.extruded(body, (0, 0, depth))
            bodies += made
            owner += [len(parts) - 1] * len(made)
    out, maps = s.occ.fragment(bodies[:1], bodies[1:]) if len(bodies) > 1 else (bodies, [bodies])
    solid = s.shape(s._own(out))
    place = {(dim, row["tag"]): i for dim in (2, 3) for i, row in enumerate(solid.of(dim))}
    up = {2: [[] for _ in shape.edges], 3: [[] for _ in shape.faces]}
    for which, made in zip(owner, maps):
        dim, i = parts[which]
        up[dim + 1][i] = sorted({*up[dim + 1][i], *(place[d] for d in made if d in place)})
    made = {k for rows in up[2] for k in rows}
    caps = [k for k in solid.sides() if k not in made]
    if turned and caps:
        raise GeometryError("a part of the drawing was lost on its way around the axis")
    objects, used = ({name: sorted({(d + 1, j) for d, i in rows if d for j in up[d + 1][i]})
                      for name, rows in parts.items()} for parts in (flat.objects, flat.used))
    return Built(
        solid, flat.unit, {d: numbered(solid, d) for d in range(4)}, objects, used, flat.tags, flat.groups,
        flat.frames, flat.notes, flat.steps, told=flat.told, plane=Plane(flat, up, caps))


def _meets_itself(points) -> bool:
    """Whether the closed line through these points of a plane crosses or touches itself."""
    a = np.array(points, float)
    b, n = np.roll(a, -1, axis=0), len(a)
    near = 1e-9 * np.ptp(a, axis=0).max()

    def side(p, q, r):
        """On which side of the line from p to q the point r is; 0 on it."""
        (ux, uy), (vx, vy) = q - p, r - p
        out = ux * vy - uy * vx
        return 0 if abs(out) <= near * math.hypot(ux, uy) else math.copysign(1, out)

    for i in range(n):
        for j in range(i + 2, n if i else n - 1):
            apart = (np.maximum(a[i], b[i]) < np.minimum(a[j], b[j]) - near) | (
                np.maximum(a[j], b[j]) < np.minimum(a[i], b[i]) - near)
            if not apart.any() and side(a[i], b[i], a[j]) * side(a[i], b[i], b[j]) <= 0 and side(
                    a[j], b[j], a[i]) * side(a[j], b[j], b[i]) <= 0:
                return True
    return False


class _Sequence:
    """The features of one geometry, or of the plane of one work plane, and the objects they leave."""

    def __init__(self, solids, node, model, names, unit, plane=False, above=None):
        self.s, self.node, self.model, self.names = solids, node, model, names
        self.unit, self.plane = unit, plane
        self.objects, self.tags, self.groups, self.frames = {}, {}, {}, {}
        self.notes, self.steps = [], []
        #: object that a step used up -> (a copy of it, None where the step only moved or trimmed it, or an
        #: empty list where no selection can name it, the objects it went into)
        self.used = {}
        #: the sequence that this one is carried out for, and its feature: a work plane, or a part set down
        self.above = above
        #: files of the user for features by their tag, and where the project lies
        self.brought, self.folder = {}, above[0].folder if above else None
        self.whole = None                                    # the one object of a file with all of it
        self.lost = set()                                    # dimensions whose numbers are not known any more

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
            elif isinstance(item, str) and item.endswith("(1)") and item[:-3] in self.objects:
                out.append(item[:-3])                        # the only one that a step left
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

    def taken(self, names, f: Node | None = None) -> list:
        """The bodies of these objects, which are used up by a step. With ``f``, the step, those that a
        selection may name leave a copy, which shows later what became of them; the others stay on the way to
        what became of an object that they were made of."""
        for n in names if f else ():
            maker = self.node.all("feature").get(n.split("(")[0].split(".")[0])
            named = maker and (maker.get("selresult") or maker.get("contributeto", "none") != "none"
                               or maker.get("selcontributetodom"))
            self.used[n] = self.s.copied(self.objects[n]) if named else [], [f.tag]
        return [d for n in names for d in self.objects.pop(n)]

    def _along(self, names, places) -> None:
        """The copies of the objects that ``names`` were made of go to the same new places."""
        def holds(name) -> bool:
            return name in names or any(map(holds, self.used.get(name, (None, ()))[1]))

        for old, (copy, heirs) in self.used.items():
            if copy and holds(old):
                self.used[old] = [d for place in places for d in place(self.s.copied(copy))], heirs
                self.s.remove(copy)

    def _became(self, name: str, objects: dict, shape: Shape) -> list:
        """Where an object that was used up is in the finished geometry: the domains that it has a part of."""
        if name in objects:
            return objects[name]
        copy, heirs = self.used.get(name, (None, ()))
        found = sorted({p for h in heirs for p in self._became(h, objects, shape)})
        if not copy:
            return found
        top = max(d for d, _ in copy)
        out = []
        for d, i in found:
            if d == top:
                row = shape.of(d)[i]
                both = self.s.common([self.s.copied([(d, row["tag"])]), self.s.copied(copy)])
                if sum(self.s.occ.getMass(*b) for b in both if b[0] == d) > 1e-9 * row["measure"]:
                    out.append((d, i))
                self.s.remove(both)
        return out

    def entities(self, f: Node, name: str, dimension: int) -> list:
        """``[(object, tag)]``: numbered parts of objects, as in ``set("blk1", 4, 5)``."""
        sel, out, obj = f.selections.get(name), [], None
        for item in (sel.items if sel else ()):
            if isinstance(item, str) and not item.isdigit():
                item = item[:-3] if item.endswith("(1)") and item[:-3] in self.objects else item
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
                    f"{f.name}: which part of {obj} has the number {item} is not known"
                )
            out.append((obj, int(item), shape, order[int(item) - 1]))
        return out

    def _own_numbers(self, obj, shape, dimension) -> list | None:
        """A block and a rectangle, as long as nothing was done to them, count in their own way: the corners
        of a rectangle run around it, and the faces of a block are its bottom, x-, y-, its top, x+ and y+."""
        f = next((f for f, names in self.steps if names == [obj] and obj == f.tag), None)
        if f is not None and f.type == "Circle" and self.angles(f.get("angle", 360))[0] != 360:
            # the parts of a sector count as it was drawn, before it was turned to its place
            turn, at = math.radians(self.angles(f.get("rot", 0))[0]), [*self.vector(f, "pos", [0, 0]), 0.0]
            c, d = math.cos(turn), math.sin(turn)
            back = np.array([[c, -d, 0], [d, c, 0], [0, 0, 1]])
            return numbered(dataclasses.replace(
                shape, corners=(shape.corners - at) @ back, edges=[
                    {**row, "center": ((np.array(row["center"]) - at) @ back).tolist()} for row in shape.edges
                ]), dimension)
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
            low, high = at.argmin(axis=0), at.argmax(axis=0)
            return [int(i) for i in (low[2], low[0], low[1], high[2], high[0], high[1])]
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
                                "the finished geometry from COMSOL (.mphbin) and give it with --geometry FILE"
                                if other else "the geometry is empty")
        body, owners = [d for _, d in all_], {}
        if len(body) > 1 and self.whole is None:
            out, maps = s.occ.fragment(body[:1], body[1:])
            for (name, _), made in zip(all_, maps):
                owners.setdefault(name, []).extend(made)
            body = s._own(out)
        else:
            owners = {all_[0][0]: body}
        shape = s.shape(body)
        index = {(dim, row["tag"]): i for dim in (1, 2, 3) for i, row in enumerate(shape.of(dim))}
        objects = {n: sorted({(d[0], index[d]) for d in made if d in index}) for n, made in owners.items()}
        used = {n: self._became(n, objects, shape) for n, (copy, _) in self.used.items() if copy != []}
        for copy, _ in self.used.values():
            s.remove(copy or [])
        numbers = {d: numbered(shape, d) for d in range(4)}
        if self.whole is not None:                           # the order in the file is the one of the numbers
            top = 2 if self.plane else 3
            numbers[top] = [index[d] for body in self.whole.domains for d in body]
            if not self.plane:
                numbers[2] = [index[d] for d in self.whole.faces]
            for d, parts in self.whole.merged.items():
                first = 1 if d == 3 else 0                   # domains count from 1 in the file
                numbers[d] = [tuple(numbers[d][k - first] for k in each) for each in parts]
                numbers[d] = [each if len(each) > 1 else each[0] for each in numbers[d]]
        numbers |= {d: [None] * len(numbers[d]) for d in self.lost}
        return Built(
            shape,
            self.unit,
            numbers,
            objects,
            used,
            self.tags,
            self.groups,
            self.frames,
            self.notes,
            self.steps,
            told=self.whole is not None,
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
            if f.get("centerdef", "auto") != "manual":
                raise GeometryError("a sphere around other objects is supported where its centre is given")
            radius = self.length(f.get("margin", 0)) + self.s.reach(
                [d for n in self.chosen(f) for d in self.objects[n]], self.vector(f, "pos", [0, 0, 0]))
        else:
            radius = self.length(f.get("r", 1))
        self.make(f, [("", self._set_down(f, self.s.sphere(radius, self._layers(f, {"": True}).get("", ()))))])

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
        size = max((math.dist(p, points[0]) for p in points), default=0.0)
        points = [p for n, p in enumerate(points) if not n or math.dist(p, points[n - 1]) > 1e-9 * size]
        if len(points) < 2:
            raise GeometryError("a polygon with fewer than two points")
        kind = f.get("type", "solid" if self.plane else "open") if len(points) > 2 else "open"
        same = math.dist(points[0], points[-1]) < 1e-9 * size
        if kind == "solid" and self.plane and _meets_itself(points[:-1] if same else points):
            body = self.s.enclosed(self.s.polyline(points[:-1] if same else points, closed=True))
        elif kind == "solid":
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
            face, body = body, self.s.parts(body, 1)
            self.s.occ.remove(face)                          # else its edges could not be moved
        self.make(f, [("", body)])

    def do_Circle(self, f):
        self._round(f, self.length(f.get("r", 1)), None)

    def do_Ellipse(self, f):
        self._round(f, *self.lengths(f.get("semiaxes", [1, 1])))

    def _round(self, f, a, b):
        angle = self.angles(f.get("angle", 360))[0]
        rows = self._layers(f, {"": True}).get("", [])
        if rows and b is not None:
            raise GeometryError("layers in an ellipse are not supported")

        def at(r, t):
            return r * math.cos(math.radians(t)), (b or r) * math.sin(math.radians(t))

        def filled(r):
            rim = self.s.arcs((0, 0), r, b, 0.0, angle)
            if angle != 360:
                rim += self.s.line((0, 0), at(r, 0.0)) + self.s.line((0, 0), at(r, angle))
            return self.s.filled(rim)

        body = filled(a)
        for t in rows:                                       # a ring, cut at every quarter
            r, a = a, a - t
            spokes = [d for turn in (0, 90, 180, 270) if turn < angle
                      for d in self.s.line(at(a, turn), at(r, turn))]
            body = [d for d in self.s.fragment(body + filled(a) + spokes) if d[0] == 2]
        self._flat(f, body)

    def do_CircularArc(self, f):
        """An arc in a plane, given by its two ends and the angle at which the first one is seen from the
        centre. It runs against the clock unless the feature says otherwise."""
        if (kind := f.get("specify", "")) != "endsangle1":
            raise GeometryError(f"an arc given as {kind or 'the default'!r} is not supported, only one given "
                                "by its ends and the angle of the first")
        first, last = (np.array(self.vector(f, k, [0, 0])) for k in ("point1", "point2"))
        start = self.angles(f.get("angle1", 0))[0]
        out = np.array([math.cos(math.radians(start)), math.sin(math.radians(start))])
        across = float((last - first) @ out)
        radius = -float((last - first) @ (last - first)) / (2 * across) if across else math.inf
        if not 0 < radius < math.inf:
            raise GeometryError(f"no circle has these two ends and its first one at {start:g} degrees")
        center = first - radius * out
        end = math.degrees(math.atan2(*(last - center)[::-1]))
        turn = (start - end if f.get("clockwise", False) else end - start) % 360
        if f.get("clockwise", False):
            start = end
        body = self.s.arcs((0, 0), radius, None, start, turn)
        self.make(f, [("", self.s.moved(body, [*center, 0.0]))])

    def do_ParametricCurve(self, f):
        name = f.get("parname", "s")
        ends = [self.names(f.get(k, v)) for k, v in (("parmin", 0), ("parmax", 1))]
        if self.unit == "m":                                 # a length counts as a number in this unit
            low, high = (v.to("m") for v in ends)
        else:
            low, high = (v.to("1") for v in ends)
        texts = f.get("coord", ["s", "0"])

        def at(times) -> np.ndarray:
            inside = [self.names.within(**{name: repr(float(t))}) for t in times]
            return np.array([[inner(x).to(self.unit) for x in texts] for inner in inside])

        t = np.linspace(low, high, 201)
        points = at(t)
        while True:                                          # until it is as close between the points
            between = (t[1:] + t[:-1]) / 2
            more = at(between)
            off = np.abs(make_interp_spline(t, points, k=3)(between) - more).max()
            if off <= 1e-6 * np.ptp(points, axis=0).max() or len(t) > 3000:
                break
            t = np.insert(t, np.arange(1, len(t)), between)
            points = np.insert(points, np.arange(1, len(points)), more, axis=0)
        body = self.s.through(t, points)
        if self.plane:
            self._flat(f, body)
        else:
            self.make(f, [("", self._set_down(f, body))])

    def do_QuadraticBezier(self, f):
        rows = [self.lengths(r) for r in f.get("p", [["0"] * 3, ["0"] * 3])]
        weights = [self.number(w) for w in f.get("w", ["1", "1/sqrt(2)", "1"])]
        self.make(f, [("", self.s.conic(np.array(rows).T.tolist(), weights))])

    # -- work planes and what is made of them -------------------------------------------------

    def do_WorkPlane(self, f):
        origin, x, z = self._frame(f)
        plane = f.all("plane").get("")
        inner = _Sequence(self.s, plane or Node("plane"), self.model, self.names, self.unit, plane=True,
                          above=(self, f))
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
            axis = int(np.argmax(np.abs(z)))
            x = np.array(ON_A_FACE[axis, bool(z[axis] > 0)], float)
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
        ends = [f.selections.get(k) for k in ("startprofile", "endprofile")]
        if all(s is not None and any(isinstance(i, int) for i in s.items) for s in ends):
            return self._loft_on(f)
        names = self.chosen(f, "profile")
        faces = [d for n in names for d in self.objects.get(n, []) if d[0] == 2]
        if len(faces) != 2:
            raise GeometryError("a loft is supported between two flat faces")
        self.taken(names)
        self.make(f, [("", self.s.loft(*faces))])

    def _loft_on(self, f):
        """A loft between faces of objects, which become one with it."""
        rows = [self.entities(f, k, 2) for k in ("startprofile", "endprofile")]
        if [len(r) for r in rows] != [1, 1]:
            raise GeometryError("a loft is supported from one face to one other")
        between = self.s.loft(*(self.s.copied([(2, shape.of(2)[place]["tag"])])[0]
                                for ((_, _, shape, place),) in rows))
        if not f.get("unite", True):
            return self.make(f, [("", between)])
        self.make(f, [("", self.s.fragment(between + self.taken({r[0][0]: 0 for r in rows}, f)))])

    def do_Sweep(self, f):
        raise GeometryError("a sweep along a curve is not supported" + self._way_out(f))

    def do_Helix(self, f):
        if self.length(f.get("radialpitch", 0)):
            raise GeometryError("a helix that grows wider with every turn is not supported" + self._way_out(f))
        # Ends parallel to the axis are round: an arc of the same wire goes on from them without a step, as the
        # numbers of the faces in the example "Axial Mode Helical Antenna" show
        ends = f.get("endcaps", "parallelaxis")
        if ends not in ("parallelaxis", "perpspine"):
            raise GeometryError("a helix with ends across its axis is not supported" + self._way_out(f))
        self.make(f, [("", self._set_down(f, self.s.helix(
            self.length(f.get("rmaj", 1)), self.length(f.get("rmin", 0.1)), self.length(f.get("axialpitch", 0.3)),
            self.number(f.get("turns", 3)), f.get("chirality", "right") == "left", ends == "perpspine")))])

    # -- bodies from files --------------------------------------------------------------------

    def _way_out(self, f) -> str:
        """What the user can do about a feature that is not carried out here: bring what it leaves, or what the
        feature of the main sequence leaves that it belongs to."""
        if self.above:
            sequence, whole = self.above
            return sequence._way_out(whole)
        if self.node.all("feature").get(f.tag) is not f or self.folder is None:
            return ""
        return (". In COMSOL, export the entire finalized geometry as a COMSOL file (.mphbin) and give it "
                "with --geometry FILE, or what this feature leaves, as such a file "
                + ("" if self.plane else "or as a STEP file, ") + f"with --shape {f.tag}=FILE")

    def _read(self, path) -> list:
        """The objects in a file, each a list of bodies. A file in COMSOL's own format says nothing of its
        unit: it is the one of the geometry that takes it in."""
        if str(path).lower().endswith(OWN):
            return [[d for body in made.domains + made.sheets + made.loose for d in body]
                    for made in self._from_comsol(path)]
        if self.plane:
            raise GeometryError("a STEP file goes with a geometry of three dimensions")
        return [[d] for d in self.s.read(path, self.length("1[mm]"))]

    def _from_comsol(self, path) -> list:
        """The objects in a file of COMSOL's own format."""
        out, name, here = [], os.path.basename(path), 2 if self.plane else 3
        for geometry in geometry_file.read(path):
            if geometry.dimension != here:
                raise GeometryError(f"{name} holds a geometry of {geometry.dimension} dimensions, and it goes "
                                    f"into one of {here}")
            out.append(boundaries.bodies(self.s, geometry))
            self.notes += [f"{name}: {note}" for note in out[-1].notes]
        return out

    def read_whole(self, path) -> None:
        """The finished geometry from a file, in place of the whole sequence. In COMSOL's own format it is one
        object, and has the numbers of its domains and faces."""
        made = self._from_comsol(path) if str(path).lower().endswith(OWN) else []
        if len(made) == 1 and not made[0].loose:
            made, = made
            self.objects, self.whole = {WHOLE: [d for body in made.domains + made.sheets for d in body]}, made
        else:
            self.objects = {WHOLE: [d for body in self._read(path) for d in body]}
        self.notes.append(
            "the geometry is the finished one that COMSOL saved with the model, and its parts have the numbers "
            "that they have there" if isinstance(path, geometry_file.Held) else
            f"the geometry is the finished one from {os.path.basename(path)}. Selections that the features of the "
            "geometry made are not known in it, those by number, by a box or by other selections are")

    def from_file(self, f) -> None:
        """What a feature leaves, from the file that the user brought for it. The objects that it works on
        are used up, unless it keeps them."""
        names = [i for sel in f.selections.values() for i in sel.items if isinstance(i, str)]
        used = {o for i in names for o in ([i] if i in self.objects else self.tags.get(i.split(".")[0], []))}
        if f.get("inputhandling") != "keep" and not any(f.get(k, False) is True for k in (
                "keep", "keepinput", "keepadd")):
            self.s.remove(self.taken(sorted(used & set(self.objects)), f))
        self._import(f, self.brought[f.tag])

    def _import(self, f, path) -> None:
        bodies = self._read(path)
        self.make(f, [(str(i + 1) if len(bodies) > 1 else "", b) for i, b in enumerate(bodies)])
        self.notes.append(f"geometry {f.name}: what it leaves is from {os.path.basename(path)}")

    def do_Import(self, f):
        path, name = _beside(f, self.folder), f.get("filename", "")
        if path is not None:
            return self._import(f, path)
        raise GeometryError(
            f"its geometry comes from the file {name!r}, which is not beside the project"
            + ("" if str(name).lower().endswith((*FILES, *OWN)) else " as a STEP file") + self._way_out(f))

    do_Import3D = do_Import

    def do_ParameterCheck(self, f):
        """It changes nothing, and stops the building where its condition holds."""
        try:
            wrong = self.names(f.get("condition", "0")).number
        except ExpressionError:                              # of text, or of what only COMSOL knows
            return
        if wrong:
            raise GeometryError(f"what it checks for holds: {f.get('condition')}")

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
        seq = _Sequence(self.s, part, self.model, inner.within(unit, "deg"), unit, plane=self.plane,
                        above=(self, f))
        seq.carry_out()
        bodies, size = list(seq.objects.values()), self.names(f"1[{unit}]").to(self.unit)
        if unit != self.unit:
            seq.frames = {k: (np.asarray(at, float) * size, x, z) for k, (at, x, z) in seq.frames.items()}
        for b in bodies:
            if unit != self.unit:
                self.s.scaled(b, (0, 0, 0), (size, size, size))
            if self.plane:
                self.s.rotated(b, (0, 0, 0), (0, 0, 1), self.angles(f.get("rot", 0))[0])
                self.s.moved(b, [*self.vector(f, "displ", [0, 0]), 0.0])
            else:
                self._in_place(f, seq, b)
        for group, names in seq.groups.items():
            keep = f.get("selcontributetodom", {}) or {}
            for name, to in keep.items() if isinstance(keep, dict) else ():
                if to and re.fullmatch(rf"(pi\d+_)?{re.escape(group)}\.dom", name):      # with the instance or not
                    self.groups.setdefault(to, []).append(f.tag)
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
        body = self.taken(names, f) if not f.get("keep", False) else [
            d for n in names for d in self.s.copied(self.objects[n])]
        if f.get("intbnd", True):
            self.make(f, [("", self.s.fragment(body))])
        else:
            self.make(f, [("", self.s.joined(body))])

    def do_Difference(self, f):
        first, second = self.chosen(f), self.chosen(f, "input2")
        body = [d for n in first for d in self.s.copied(self.objects[n])] if f.get("keepadd", f.get(
            "keep", False)) else self.taken(first, f)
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
            self.s.copied(self.objects[n]) if f.get("keep", False) else self.taken([n], f) for n in names
        ]
        self.make(f, [("", self.s.common(bodies))])

    def do_Compose(self, f):
        """Objects put together by a formula: ``+`` unites, ``-`` cuts away and ``*``, which goes first, takes
        what is common."""
        names, text = self.chosen(f), f.get("formula", "")
        if not names:
            raise GeometryError("there is nothing to put together")
        known = "|".join(re.escape(n) for n in sorted(self.objects, key=len, reverse=True))
        words = re.findall(rf"{known}|[-+*()]|[^-+*()\s]+", text)
        for w in words:
            if w not in names and w not in "-+*()":
                raise GeometryError(f"its formula {text!r} names {w!r}, which is not among its objects")
        words.append("")
        whole = f.get("intbnd", True)

        def one() -> list:
            word = words.pop(0)
            if word == "(":
                body = many()
                if words.pop(0) != ")":
                    raise GeometryError(f"a bracket of its formula {text!r} does not close")
                return body
            if word not in names:
                raise GeometryError(f"cannot read its formula {text!r}")
            return self.s.copied(self.objects[word])

        def product() -> list:
            body = one()
            while words[0] == "*":
                words.pop(0)
                body = self.s.common([body, one()])
            return body

        def many() -> list:
            body = product()
            while words[0] and words[0] in "+-":
                if words.pop(0) == "-":
                    body = self.s.cut(body, product())
                else:
                    body += product()
                    body = self.s.fragment(body) if whole else self.s.joined(body)
            return body

        body = many()
        if words != [""]:
            raise GeometryError(f"cannot read its formula {text!r}")
        if not f.get("keep", False):
            self.s.remove(self.taken(names, f))
        self.make(f, [("", body if whole or len(body) < 2 else self.s.joined(body))])

    def do_Partition(self, f):
        names, tools = self.chosen(f), self.chosen(f, "tool")
        body = self.taken(names, f)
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
        if self.plane:
            return self.make(f, [("", self.s.enclosed(body))])
        if any(d[0] != 1 for d in body):
            raise GeometryError("outside a work plane only closed curves are made solid")
        self.make(f, [("", self.s.filled(self.s.fragment(body)))])

    def do_Delete(self, f):
        sel, top = f.selections.get("input"), 2 if self.plane else 3
        if sel and not any(isinstance(i, int) for i in sel.items):
            for name in self.chosen(f):
                self.s.remove(self.objects.pop(name))
            return
        d = sel.dimension if sel and sel.dimension is not None else top - 1
        rows = self.entities(f, "input", d)
        for obj in dict.fromkeys(r[0] for r in rows):
            gone = {(d, shape.of(d)[place]["tag"]) for o, _, shape, place in rows if o == obj}
            self.tags[f.tag] = self.tags.get(f.tag, []) + [obj]
            self.used[obj] = None, [f.tag]
            self.make(f, [("", self._without(self.objects.pop(obj), gone, top))])

    def _without(self, body, gone, top) -> list:
        """A body without some of its parts. A domain goes with a face that closes it, and its other faces
        stay; two domains become one when the face between them goes."""
        for part in gone:
            beside = [d for d in body if d[0] == top and part in self.s.parts([d], part[0])]
            if part[0] == top or not beside:
                body = [d for d in body if d != part]
            elif len(beside) == 1:
                body = [d for d in body if d != beside[0]] + self.s.parts(beside, part[0])
                body = [d for d in body if d not in gone]
            else:
                common = set.intersection(*(set(self.s.parts([d], part[0])) for d in beside))
                if not common <= gone:
                    raise GeometryError(
                        "a face between two domains is deleted and another one is not, which is not supported"
                    )
                body = [d for d in body if d not in beside] + self.s.joined(beside)
        return self.s._own(body)

    def _corners_cut(self, f, arc: bool):
        size = self.length(f.get("radius" if arc else "dist", 0.1))
        rows = self.entities(f, "pointinsketch" if f.selections.get("pointinsketch") else "point", 0)
        for obj in dict.fromkeys(r[0] for r in rows):
            body = self.objects.pop(obj)
            self.used[obj] = None, [f.tag]
            for _, _, shape, place in (r for r in rows if r[0] == obj):
                p = shape.corners[place]
                ends = [shape.corners[next(c for c in e["corners"] if c != place)] for e in shape.edges
                        if place in e["corners"] and e["form"] == "Line" and len(e["corners"]) == 2]
                if len(ends) != 2:
                    raise GeometryError("only corners between two straight edges can be cut")
                u, v = ((e - p) / np.linalg.norm(e - p) for e in ends)
                body = self.s.corner(body, p, u, v, size, arc)
            self.make(f, [("", body)])

    def do_IgnoreVertices(self, f):
        """Corners that COMSOL's mesh need not have, on edges that go on behind them. The geometry stays as it
        is, and so do the numbers of its faces and domains; those of the edges and corners change."""
        self.lost |= {0, 1}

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
        if not keep:
            self._along(names, places)
        for i, n in enumerate(() if keep else names):
            self.used[n] = None, self.tags[f.tag][i * len(places):(i + 1) * len(places)]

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
        self._along(names, [lambda b, by=by: self.s.moved(b, [*by, 0.0][:3]) for _, by in places])
        for i, n in enumerate(names):
            self.used[n] = None, self.tags[f.tag][i * len(places):(i + 1) * len(places)]
