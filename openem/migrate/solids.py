# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Solids, sheets and curves for projects of other programs, built with Gmsh's geometry kernel.

:class:`Solids` draws and combines bodies; a body is a list of Gmsh's ``(dimension, tag)`` pairs. Round bodies
are made of quarters, so that a cylinder has four faces around it and a sphere eight, as in the programs whose
projects are read here: the faces can then be named one by one. :meth:`Solids.shape` takes the result down as
plain numbers (:class:`Shape`): corners, edges, faces and domains, and what touches what.

Gmsh (https://gmsh.info, ``pip install gmsh``) is needed only here.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import make_interp_spline


class SolidsError(ValueError):
    """A body that the kernel cannot build."""


def _gmsh():
    try:
        import gmsh
    except (ImportError, OSError) as e:
        raise ImportError("finding the faces and domains of a project takes Gmsh (pip install gmsh); for a COMSOL "
                          f"model its mesh, exported as text (.mphtxt), does instead ({e})") from None
    return gmsh


@dataclass
class Shape:
    """Corners, edges, faces and domains. ``edges[i]``, ``faces[i]`` and ``domains[i]`` are dictionaries with
    ``tag``, ``corners`` (places in ``corners``), ``center``, ``measure`` (length, area or volume), ``low``,
    ``high`` and, for edges and faces, ``form`` (``"Line"``, ``"Plane"``, ...); a face also has its ``edges``,
    a domain its ``faces`` and, where sheets float in it, those as ``within``. An edge has ``points`` along
    it, two degrees apart where it bends; a face has ``triangles`` once :meth:`Solids.skin` was asked for
    them, an array of their corners."""
    corners: np.ndarray
    edges: list = field(default_factory=list)
    faces: list = field(default_factory=list)
    domains: list = field(default_factory=list)

    def of(self, dimension: int) -> list:
        return (None, self.edges, self.faces, self.domains)[dimension]

    def sides(self) -> dict:
        """The domains on the two sides of each face: one for a face at the outside, the same one twice for a
        sheet that floats in it. A face in no domain is not listed."""
        out = {}
        for i, row in enumerate(self.domains):
            for k in row["faces"]:
                out.setdefault(k, []).append(i)
            for k in row.get("within", ()):
                out[k] = [i, i]
        return out


class Solids:
    """A Gmsh session: ``with Solids() as s: s.box(...)``."""

    def __init__(self, scale: float = 1.0):
        self.scale = scale                                   # drawing units per unit of the caller

    def __enter__(self) -> Solids:
        gmsh = self.gmsh = _gmsh()
        self.ours = not gmsh.isInitialized()
        if self.ours:
            gmsh.initialize([], readConfigFiles=False, interruptible=False)
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Geometry.OCCUnionUnify", 0)   # faces that lie in one plane stay apart
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        gmsh.model.add("migrate")
        self.occ = gmsh.model.occ
        return self

    def __exit__(self, *_):
        self.gmsh.model.remove()
        if self.ours:
            self.gmsh.finalize()

    # -- drawing ------------------------------------------------------------------------------

    def _pt(self, p):
        return self.occ.addPoint(*(self.scale * float(v) for v in (*p, 0.0)[:3]))

    def line(self, a, b) -> list:
        return [(1, self.occ.addLine(self._pt(a), self._pt(b)))]

    def point(self, p) -> list:
        return [(0, self._pt(p))]

    def polyline(self, points, closed=False) -> list:
        ids = [self._pt(p) for p in points]
        pairs = list(zip(ids, ids[1:] + (ids[:1] if closed else [])))
        return [(1, self.occ.addLine(a, b)) for a, b in pairs]

    def spline(self, points, knots=(), times=()) -> list:
        """A curve of the third order that these points control. ``times``: how often each knot counts."""
        return [(1, self.occ.addBSpline([self._pt(p) for p in points], knots=list(map(float, knots)),
                                        multiplicities=list(map(int, times))))]

    def through(self, t, points) -> list:
        """The curve of the third order that is at these points for the parameters ``t``."""
        fit = make_interp_spline(t, points, k=3)
        return self.spline(fit.c, *np.unique(fit.t, return_counts=True))

    def conic(self, points, weights) -> list:
        """A curve of the second order with weights, such as a part of a circle: it runs from the first of
        its three points to the last and leans towards the one in the middle."""
        return [(1, self.occ.addBSpline([self._pt(p) for p in points], degree=2, weights=list(weights),
                                        knots=[0.0, 1.0], multiplicities=[3, 3]))]

    def bezier(self, points) -> list:
        return [(1, self.occ.addBezier([self._pt(p) for p in points]))]

    def polygon(self, points) -> list:
        """A flat face inside a closed line through these points."""
        points = [tuple(map(float, p)) for p in points]
        far = max(math.dist(p, points[0]) for p in points) or 1.0
        kept = [p for i, p in enumerate(points) if math.dist(p, points[i - 1]) > 1e-12 * far]
        return self.filled(self.polyline(kept, closed=True))

    def rectangle(self, low, size) -> list:
        (x, y), (w, h) = low, size
        return self.polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])

    def arcs(self, center, a, b=None, start=0.0, angle=360.0) -> list:
        """An arc of a circle or an ellipse in the plane z = 0, with a corner at every quarter."""
        b = a if b is None else b
        cuts = [start] + [start + 90.0 * k for k in range(1, 5) if 90.0 * k < angle - 1e-9]
        full = abs(angle - 360.0) < 1e-9
        if not full:
            cuts.append(start + angle)
        ends = [
            self._pt((center[0] + a * math.cos(math.radians(t)), center[1] + b * math.sin(math.radians(t))))
            for t in cuts
        ]
        if full:
            ends.append(ends[0])
        mid = self._pt(center)
        out = []
        for k, (p, q) in enumerate(zip(ends, ends[1:])):
            if a == b:
                out.append((1, self.occ.addCircleArc(p, mid, q)))
            else:
                major = self._pt((center[0] + (a if a > b else 0), center[1] + (0 if a > b else b)))
                out.append((1, self.occ.addEllipseArc(p, mid, major, q)))
        return out

    def filled(self, curves) -> list:
        """The flat face inside curves that close."""
        loops = self._loops([t for _, t in curves])
        return [(2, self.occ.addPlaneSurface(loops))]

    def _loops(self, tags) -> list:
        """Closed loops through these curves, the largest first."""
        return [self.occ.addCurveLoop(chain) for chain in self._chains(tags)]

    def _chains(self, tags) -> list:
        """These curves in the order in which they close to loops, the largest loop first."""
        self.occ.synchronize()
        ends = {t: [abs(p) for _, p in self.gmsh.model.getBoundary([(1, t)], oriented=False)] for t in tags}
        place = {}
        for pts in ends.values():                            # corners at one place count as one
            for p in pts:
                place[p] = tuple(
                    np.round(np.array(self.gmsh.model.getValue(0, p, [])) / 1e-7).astype(np.int64)
                )
        left, loops = list(tags), []
        while left:
            chain = [left.pop(0)]
            points = ends[chain[0]]
            first, at = place[points[0]], place[points[-1]]
            while at != first:
                nxt = next((t for t in left if at in (place[ends[t][0]], place[ends[t][-1]])), None)
                if nxt is None:
                    raise SolidsError("these curves do not close")
                left.remove(nxt)
                chain.append(nxt)
                a, b = place[ends[nxt][0]], place[ends[nxt][-1]]
                at = b if a == at else a
            loops.append(chain)
        sizes = []
        for chain in loops:
            box = np.array([self.gmsh.model.getBoundingBox(1, t) for t in chain])
            sizes.append(np.prod(np.sort(box[:, 3:].max(axis=0) - box[:, :3].min(axis=0))[1:]))
        order = np.argsort(sizes)[::-1]
        return [loops[i] for i in order]

    def box(self, low, size) -> list:
        return [(3, self.occ.addBox(*(self.scale * float(v) for v in (*low, *size))))]

    def turned(self, profiles, whole=True) -> list:
        """Flat faces (or edges) in the plane y = 0, x >= 0, turned around the z axis in four quarters; with
        ``whole`` the quarters of each face become one body."""
        out = []
        for part in profiles:
            made = []
            for k in range(4):
                copy = self.occ.copy([part])
                self.occ.rotate(copy, 0, 0, 0, 0, 0, 1, k * math.pi / 2)
                made += [d for d in self.occ.revolve(copy, 0, 0, 0, 0, 0, 1, math.pi / 2)
                         if d[0] == part[0] + 1]
                self.occ.remove(copy, recursive=True)
            self.occ.remove([part], recursive=True)
            out += self.fuse(made[:1], made[1:]) if whole else made
        return out

    def _meridian(self, points, arcs=()) -> tuple:
        """A face in the plane y = 0 from its (radius, height) corners; side i is an arc around
        ``arcs[i]``."""
        ids = [self._pt((r, 0.0, z)) for r, z in points]
        sides = []
        for i, a in enumerate(ids):
            b = ids[(i + 1) % len(ids)]
            mid = dict(arcs).get(i)
            sides.append(self.occ.addLine(a, b) if mid is None
                         else self.occ.addCircleArc(a, self._pt((mid[0], 0.0, mid[1])), b))
        return 2, self.occ.addPlaneSurface([self.occ.addCurveLoop(sides)])

    def sphere(self, radius, layers=()) -> list:
        """A ball around the origin. ``layers``: thicknesses from the outside in; each is cut into eight."""
        out, r = [], radius
        for t in layers:
            inner = r - t
            if not 0 < inner < r:
                raise SolidsError("the layers of a sphere are thicker than its radius")
            out += self.turned(
                [
                    self._meridian([(inner, 0), (r, 0), (0, r), (0, inner)], {1: (0, 0), 3: (0, 0)}),
                    self._meridian([(inner, 0), (0, -inner), (0, -r), (r, 0)], {0: (0, 0), 2: (0, 0)}),
                ],
                whole=False,
            )
            r = inner
        core = self.turned([self._meridian([(0, -r), (r, 0), (0, r)], {0: (0, 0), 1: (0, 0)})])
        return self.fragment(core + out)

    def cone(self, bottom, top, height, layers=(), below=(), above=()) -> list:
        """A cylinder or a cone on the plane z = 0 around the z axis, with layers around its side and layers
        at its bottom and top, both given from the outside in."""
        if layers and bottom != top:
            raise SolidsError("layers around a cone")
        rs = [bottom]
        for t in layers:
            rs.append(rs[-1] - t)
        zs = sorted({0.0, *np.cumsum(below), height, *(height - np.cumsum(above))})
        if min(rs) < 0 or any(b - a <= 0 for a, b in zip(zs, zs[1:])):
            raise SolidsError("the layers of a cylinder are thicker than the cylinder")
        if bottom != top:
            if len(zs) > 2:
                raise SolidsError("layers in a cone")
            return self._cone(bottom, top, height)
        out = []
        for lo, hi in zip(zs, zs[1:]):
            flat = self.filled(self.arcs((0, 0), rs[-1]))
            for r1, r0 in zip(rs, rs[1:]):                   # a ring of four quarters
                for k in range(4):
                    a, b = math.radians(90 * k), math.radians(90 * (k + 1))
                    flat += self.filled(
                        self.arcs((0, 0), r0, start=90.0 * k, angle=90.0) + self.arcs(
                            (0, 0), r1, start=90.0 * k, angle=90.0)
                        + [d for t in (a, b) for d in self.line((r0 * math.cos(t), r0 * math.sin(t)),
                                                                (r1 * math.cos(t), r1 * math.sin(t)))])
            out += [
                d for face in flat for d in self.extruded(self.moved([face], (0, 0, lo)), (0, 0, hi - lo))
            ]
        return self.fragment(out)

    def _cone(self, bottom, top, height) -> list:
        """A cone with four faces around it and undivided ends."""
        corners = [(0.0, 0.0), (bottom, 0.0), (top, height), (0.0, height)]
        quarters = self.turned([self._meridian([p for i, p in enumerate(corners) if p not in corners[:i]])])
        skin = [d for d in self.parts(quarters, 2) if self.gmsh.model.getType(*d) == "Cone"]
        skin = self.copied(skin)
        self.remove(quarters)
        for r, z in ((bottom, 0.0), (top, height)):
            if r:
                skin += self.moved(self.filled(self.arcs((0, 0), r)), (0, 0, z))
        return self.closed(skin)

    def closed(self, skin) -> list:
        """The solid inside faces that close."""
        return [(3, self.occ.addVolume([self.occ.addSurfaceLoop([t for _, t in skin], sewing=True)]))]

    def torus(self, major, minor, angle=360.0) -> list:
        """A ring around the z axis, from the x axis on over this angle."""
        ring = self.arcs((0, 0), minor)
        self.occ.rotate(ring, 0, 0, 0, 1, 0, 0, math.pi / 2)
        self.occ.translate(ring, self.scale * major, 0, 0)
        face = self.filled(ring)
        if abs(angle - 360.0) < 1e-9:
            return self.turned(face)
        return self.revolved(face, (0, 0, 0), (0, 0, 1), angle)

    def revolved(self, faces, point, axis, angle) -> list:
        """Faces turned around an axis, in steps of a quarter at most."""
        faces = self._without_marks(faces, np.array(point, float), np.array(axis, float))
        full, made = abs(abs(angle) - 360.0) < 1e-9, []
        steps = max(1, math.ceil(abs(angle) / 90.0 - 1e-9))
        p = [self.scale * v for v in point]
        for face in faces:
            out = []
            for k in range(steps):
                copy = self.occ.copy([face])
                self.occ.rotate(copy, *p, *axis, math.radians(k * angle / steps))
                out += [
                    d
                    for d in self.occ.revolve(copy, *p, *axis, math.radians(angle / steps))
                    if d[0] == face[0] + 1
                ]
                self.occ.remove(copy, recursive=True)
            made += self.fuse(out[:1], out[1:]) if len(out) > 1 or full else out
        self.occ.remove(faces, recursive=True)
        return self.fragment(made)

    def _without_marks(self, faces, point, axis) -> list:
        """Faces without the points and curves drawn inside them, where a face touches the axis around which it
        is to be turned: those cannot be turned with it."""
        self.occ.synchronize()
        m, out = self.gmsh.model, []
        for d in faces:
            rim = m.getBoundary([d], oriented=False) if d[0] == 2 else []
            ends = np.array([m.getValue(0, t, []) for _, t in m.getBoundary(rim, False, False)]).reshape(-1, 3)
            far = np.linalg.norm(np.cross(ends / self.scale - point, axis), axis=1) / np.linalg.norm(axis)
            if d[0] == 2 and m.mesh.getEmbedded(*d) and far.min() < 1e-9 * max(far.max(), 1e-300):
                d, old = self.filled(self.copied(rim))[0], d
                self.occ.remove([old], recursive=True)
            out.append(d)
        return out

    def extruded(self, body, vector) -> list:
        """Every part of a body drawn along a vector: curves become faces, faces solids."""
        made = []
        for part in body:
            made += [
                d for d in self.occ.extrude([part], *(self.scale * v for v in vector)) if d[0] == part[0] + 1
            ][:1]
        self.occ.remove(body, recursive=True)
        return self.fragment(made) if len(made) > 1 else made

    def loft(self, first, second) -> list:
        """A solid between two flat faces with equally many corners, with straight sides. The corners belong
        together that leave the shortest way between them."""
        from scipy.spatial.distance import cdist
        rims, wires = [self._around(d) for d in (first, second)], []
        n = len(rims[0][0])
        if len(rims[1][0]) != n:
            raise SolidsError(f"a loft from a face with {n} corners to one with {len(rims[1][0])}")
        orders = [np.roll(np.arange(n)[::way], k) for way in ((1, -1) if n > 2 else (1,)) for k in range(n)]
        far = [float(np.sum((rims[0][0] - rims[1][0][o]) ** 2)) for o in orders]
        best = int(np.argmin(far))
        if sum(v < far[best] * (1 + 1e-6) + 1e-12 for v in far) > 1:
            raise SolidsError("a loft between two faces where it is not clear which corners belong together")
        ends = rims[0][0], rims[1][0][orders[best]]
        for (_, curves, straight), corners in zip(rims, ends):
            if straight:                                     # drawn again, both from the first pair on
                p = [self.occ.addPoint(*(c * self.scale)) for c in corners]
                curves = [self.occ.addLine(a, b) for a, b in zip(p, p[1:] + p[:1])]
            wires.append(self.occ.addCurveLoop(curves))
        made = [d for d in self.occ.addThruSections(wires, makeSolid=True, makeRuled=True) if d[0] == 3]
        self.occ.synchronize()
        # of the edges that lead from one face to the other, each has to join one of the pairs
        for e in self.parts(made, 1):
            p = [np.array(self.gmsh.model.getValue(*d, [])) / self.scale
                 for d in self.gmsh.model.getBoundary([e], oriented=True)]
            near = [cdist(p, e).argmin(axis=1) for e in ends] if len(p) == 2 else []
            on = [cdist(p, e).min(axis=1) < 1e-6 * (1 + np.abs(e).max()) for e in ends]
            if near and on[0][0] != on[0][1] and not (on[0][0] and near[0][0] == near[1][1]
                                                      or on[0][1] and near[0][1] == near[1][0]):
                raise SolidsError("a loft between these two faces came out twisted")
        self.occ.remove([first, second], recursive=True)
        return made

    def _around(self, face) -> tuple:
        """The corners of a flat face in the order in which they lie around it, its curves, and whether all
        of these are straight."""
        self.occ.synchronize()
        m = self.gmsh.model
        chains = self._chains([abs(t) for _, t in m.getBoundary([face], oriented=False)])
        if len(chains) != 1:
            raise SolidsError("a loft between faces with holes")
        ends = [[np.array(m.getValue(*d, [])) / self.scale for d in m.getBoundary([(1, t)], oriented=True)]
                for t in chains[0]]
        if len(ends) == 1:
            return np.array([e[0] for e in ends]), chains[0], False
        corners = []
        for here, after in zip(ends, ends[1:] + ends[:1]):   # where a curve meets the next one
            corners.append(next(p for p in here if any(np.allclose(p, q, atol=1e-9) for q in after)
                                and not (corners and np.allclose(p, corners[-1], atol=1e-9))))
        return np.array(corners), chains[0], all(m.getType(1, t) == "Line" for t in chains[0])

    def helix(self, radius, wire, pitch, turns, left=False, across=False) -> list:
        """What a disc leaves on a screw line around the z axis, from (``radius``, 0, 0) up. The disc lies in a
        plane with the axis, or ``across`` the line."""
        way = np.array([0.0, -1.0 if left else 1.0, pitch / (2 * math.pi * radius) if across else 0.0])
        rim = self.placed(self.arcs((0, 0), wire, wire), (radius, 0, 0), (1, 0, 0), way / np.linalg.norm(way))
        cuts, steps = [], max(2, math.ceil(24 * turns))
        turn = 2 * math.pi * turns * (-1 if left else 1)
        for k in range(steps + 1):
            here = self.rotated(self.copied(rim), (0, 0, 0), (0, 0, 1), math.degrees(turn * k / steps))
            cuts.append(self.occ.addCurveLoop([t for _, t in self.moved(here, (0, 0, pitch * turns * k / steps))]))
        made = self.occ.addThruSections(cuts, makeSolid=True)
        self.occ.remove(rim, recursive=True)
        return [d for d in made if d[0] == 3]

    def reach(self, body, point) -> float:
        """How far the surface of a body is from a point at most, from places all over its parts."""
        self.occ.synchronize()
        m, far = self.gmsh.model, 0.0
        for d in [*body, *m.getBoundary(body, False, False), *m.getBoundary(body, False, False, True)]:
            if d[0] == 3:
                continue
            at = np.zeros(0)
            if d[0]:
                low, high = m.getParametrizationBounds(*d)
                at = np.stack(np.meshgrid(*(np.linspace(a, b, 33) for a, b in zip(low, high))), axis=-1).ravel()
            places = np.array(m.getValue(*d, at)).reshape(-1, 3) / self.scale
            far = max(far, float(np.linalg.norm(places - np.asarray(point, float), axis=1).max()))
        return far

    def enclosed(self, body) -> list:
        """The flat faces in the plane z = 0 that curves enclose, alone or with each other and with the rims of
        faces; these faces are among them."""
        self.occ.synchronize()
        box = np.array([self.gmsh.model.getBoundingBox(*d) for d in body]) / self.scale
        low, high = box[:, :2].min(axis=0), box[:, 3:5].max(axis=0)
        wide = (high - low).max()
        around = self.rectangle(low - wide, high - low + 2 * wide)
        _, maps = self.occ.fragment(around, body)
        self.occ.synchronize()
        size = [np.subtract(*np.split(np.array(self.gmsh.model.getBoundingBox(*d)), 2)[::-1]).max()
                for d in maps[0]]
        outside = int(np.argmax(size))
        inner = [d for i, d in enumerate(maps[0]) if i != outside]
        if not inner:
            raise SolidsError("these curves do not close")
        self.occ.remove([d for m in maps for d in m if d not in inner], recursive=True)
        return inner

    def read(self, path, millimetre: float) -> list:
        """The bodies of a STEP file, whatever its unit: ``millimetre`` is one in the unit of the caller. Sheets,
        curves and points that bound no body stay as they are."""
        if not os.path.isfile(path):
            raise SolidsError(f"there is no file {path}")
        if not str(path).lower().endswith((".step", ".stp")):
            raise SolidsError(f"{os.path.basename(path)}: bodies are read from STEP files (.step, .stp), and "
                              "those of a COMSOL model also from COMSOL's own (.mphbin, .mphtxt)")
        # a scale of its own after reading would turn every plane and cylinder into a surface of splines
        self.gmsh.option.setNumber("Geometry.OCCScaling", self.scale * millimetre)
        try:
            made = self._own(self.occ.importShapes(str(path), highestDimOnly=False))
        except Exception as e:                               # Gmsh raises Exception itself
            raise SolidsError(f"{path} cannot be read: {e}") from None
        if not made:
            raise SolidsError(f"{path} has no body in it")
        return made

    # -- moving -------------------------------------------------------------------------------

    def copied(self, body) -> list:
        return self.occ.copy(body)

    def moved(self, body, by) -> list:
        self.occ.translate(body, *(self.scale * float(v) for v in by))
        return body

    def rotated(self, body, point, axis, degrees) -> list:
        self.occ.rotate(
            body, *(self.scale * float(v) for v in point), *map(float, axis), math.radians(degrees)
        )
        return body

    def mirrored(self, body, point, normal) -> list:
        n = np.asarray(normal, float)
        self.occ.mirror(body, *map(float, n), -self.scale * float(n @ np.asarray(point, float)))
        return body

    def scaled(self, body, point, factors) -> list:
        self.occ.dilate(body, *(self.scale * float(v) for v in point), *map(float, factors))
        return body

    def placed(self, body, origin, x, z) -> list:
        """A body drawn around the origin, set down so that its x axis and z axis point along these."""
        x, z = np.asarray(x, float), np.asarray(z, float)
        z = z / np.linalg.norm(z)
        x = x - (x @ z) * z
        x = x / np.linalg.norm(x)
        m = np.column_stack([x, np.cross(z, x), z])
        angle = math.acos(np.clip((np.trace(m) - 1) / 2, -1, 1))
        if angle > 1e-12:
            if math.pi - angle < 1e-6:                       # half a turn: the axis is the eigenvector of one
                w, v = np.linalg.eigh((m + m.T) / 2)
                axis = v[:, np.argmax(w)]
            else:
                axis = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
            self.occ.rotate(body, 0, 0, 0, *axis, angle)
        return self.moved(body, origin)

    # -- combining ----------------------------------------------------------------------------

    def fragment(self, body) -> list:
        """Bodies cut against each other, so that neighbours share their faces; nothing counts twice."""
        if len(body) < 2:
            return list(body)
        # Parts of the highest dimension first: what lies on them is then theirs.
        body = sorted(set(body), key=lambda d: -d[0])
        out, _ = self.occ.fragment(body[:1], body[1:])
        return self._own(out)

    def _own(self, body) -> list:
        """Without the faces, edges and corners that only bound something else in the list."""
        self.occ.synchronize()
        top = max((d for d, _ in body), default=0)
        keep, bound = [], set()
        for dim in range(top, -1, -1):
            here = [d for d in dict.fromkeys(body) if d[0] == dim and d not in bound]
            keep += here
            inner = here
            while inner and inner[0][0] > 0:
                inner = list(dict.fromkeys((a, abs(b)) for a, b in self.gmsh.model.getBoundary(
                    inner, combined=False, oriented=False)))
                bound |= set(inner)
        return keep

    def fuse(self, first, second) -> list:
        """One body out of many. Their common faces go; the edges on the outside stay."""
        if not second:
            return list(first)
        out, _ = self.occ.fuse(first, second)
        return out

    def joined(self, body) -> list:
        """Everything in a body as one, without the faces inside it, and for sheets without the edges
        inside."""
        solids, faces = [d for d in body if d[0] == 3], [d for d in body if d[0] == 2]
        rest = [d for d in body if d[0] < 2]
        if solids:
            return self.fuse(solids[:1], solids[1:]) + faces + rest
        faces = self.fragment(faces)
        self.occ.synchronize()
        of = {
            d: {abs(t) for _, t in self.gmsh.model.getBoundary([d], combined=False, oriented=False)}
            for d in faces
        }
        out = []
        while of:                                            # one group of faces that share edges at a time
            group = [of.popitem()]
            edges = set(group[0][1])
            while near := [d for d, e in of.items() if e & edges]:
                for d in near:
                    group.append((d, of.pop(d)))
                    edges |= group[-1][1]
            if len(group) == 1:
                out.append(group[0][0])
                continue
            count = {}
            for _, e in group:
                for t in e:
                    count[t] = count.get(t, 0) + 1
            rim = self.occ.copy([(1, t) for t, n in count.items() if n == 1])
            self.occ.remove([d for d, _ in group], recursive=True)
            out += self.filled(rim)
        return out + rest

    def cut(self, body, tool, keep_tool=False) -> list:
        """A body without what the tool covers."""
        out = []
        if min((d for d, _ in tool), default=0) >= max((d for d, _ in body), default=0):
            # the sheets in a solid are cut with it
            out, _ = self.occ.cut(body, tool, removeObject=True, removeTool=False)
        else:
            for dim in sorted({d for d, _ in body}, reverse=True):
                part = [d for d in body if d[0] == dim]
                made, _ = self.occ.cut(part, tool, removeObject=True, removeTool=False)
                out += made
        if not keep_tool:
            self.occ.remove(tool, recursive=True)
        return out

    def corner(self, body, at, u, v, size, arc) -> list:
        """A flat body with its corner between the directions ``u`` and ``v`` cut off at this distance, or
        rounded with this radius. A corner that points into the body is filled."""
        half = math.acos(float(np.clip(np.dot(u, v), -1, 1))) / 2
        reach = size / math.tan(half) if arc else size
        a, b = at + reach * u, at + reach * v
        rim = self.line(at, a) + self.line(at, b)
        if arc:
            middle = at + size / math.sin(half) * (u + v) / np.linalg.norm(u + v)
            rim.append((1, self.occ.addCircleArc(self._pt(a), self._pt(middle), self._pt(b))))
        else:
            rim += self.line(a, b)
        piece = self.filled(rim)
        before = sum(self.occ.getMass(*d) for d in body)
        less = self.cut(self.copied(body), piece, keep_tool=True)
        if sum(self.occ.getMass(*d) for d in less) < before * (1 - 1e-12):
            self.remove(body + piece)
            return less
        self.remove(less)
        return self.joined(body + piece)

    def common(self, bodies) -> list:
        """What all bodies have in common."""
        out = bodies[0]
        for other in bodies[1:]:
            out, _ = self.occ.intersect(out, other)
        return out

    def remove(self, body) -> None:
        self.occ.remove(body, recursive=True)

    def parts(self, body, dimension) -> list:
        """The corners, edges, faces or solids of a body."""
        self.occ.synchronize()
        now = list(body)
        found = [d for d in now if d[0] == dimension]
        while now:
            now = [d for d in now if d[0] > dimension]
            now = list(dict.fromkeys((a, abs(b)) for a, b in self.gmsh.model.getBoundary(
                now, combined=False, oriented=False))) if now else []
            found += [d for d in now if d[0] == dimension]
        return list(dict.fromkeys(found))

    # -- looking ------------------------------------------------------------------------------

    def _form(self, d) -> str:
        """What an edge or a face is. A mirrored or stretched body comes back from the kernel as splines, so
        those are measured: one that is flat is a ``Plane``, one that is straight a ``Line``."""
        m = self.gmsh.model
        form = m.getType(*d)
        if form in ("Plane", "Line"):
            return form
        low, high = m.getParametrizationBounds(*d)
        steps = [np.linspace(a, b, 5) for a, b in zip(low, high)]
        at = np.stack(np.meshgrid(*steps, indexing="ij"), axis=-1).reshape(-1)
        points = np.array(m.getValue(*d, at)).reshape(-1, 3)
        points -= points.mean(axis=0)
        sizes = np.linalg.svd(points, compute_uv=False)
        if sizes[d[0]] <= 1e-7 * sizes[0]:
            return {1: "Line", 2: "Plane"}[d[0]]
        return form

    def _along(self, d, form) -> list:
        """Points on an edge from end to end: two on a straight one, one for every two degrees of bending."""
        m = self.gmsh.model
        (low,), (high,) = m.getParametrizationBounds(*d)

        def at(n):
            return np.array(m.getValue(*d, np.linspace(low, high, n))).reshape(-1, 3) / self.scale

        if form == "Line":
            return at(2).tolist()
        fine = np.diff(at(181), axis=0)
        fine /= np.linalg.norm(fine, axis=1)[:, None]
        bend = np.degrees(np.arccos(np.clip((fine[1:] * fine[:-1]).sum(axis=1), -1, 1))).sum()
        return at(max(3, math.ceil(bend / 2 - 1e-6) + 1)).tolist()

    def holds(self, shape: Shape, face: int, point, near: float) -> bool:
        """Whether a point lies on a face, no farther from it than ``near``."""
        m, tag = self.gmsh.model, shape.faces[face]["tag"]
        p = np.asarray(point, float) * self.scale
        found, uv = m.getClosestPoint(2, tag, p.tolist())
        return bool(np.linalg.norm(np.array(found) - p) <= near * self.scale and m.isInside(2, tag, uv, True))

    def apart(self, shape: Shape, faces, others) -> float:
        """The shortest way from some faces to others."""
        return min((self.occ.getDistance(2, shape.faces[a]["tag"], 2, shape.faces[b]["tag"])[0] / self.scale
                    for a in faces for b in others), default=math.inf)

    def skin(self, shape: Shape, domains) -> None:
        """Give the faces around these domains their ``triangles``: three points each. Neighbouring faces
        share the points on their common edge, so that the skin of a domain is closed."""
        m = self.gmsh.model
        faces = {k for i in domains for k in (*shape.domains[i]["faces"], *shape.domains[i].get("within", ()))
                 if "triangles" not in shape.faces[k]}
        if not faces:
            return
        m.setVisibility(m.getEntities(), 0)
        m.setVisibility([(2, shape.faces[k]["tag"]) for k in faces], 1, recursive=True)
        m.mesh.clear()
        for name, value in (("Mesh.MeshOnlyVisible", 1), ("Mesh.MeshSizeFromCurvature", 48),
                            ("Mesh.MeshSizeExtendFromBoundary", 1)):
            self.gmsh.option.setNumber(name, value)
        try:
            m.mesh.generate(2)
        except Exception as e:                               # the kernel raises a plain Exception
            raise SolidsError(f"the surface of a body could not be divided into triangles: {e}") from None
        tags, points, _ = m.mesh.getNodes()
        points = np.round(points.reshape(-1, 3) / self.scale, 12)
        order = np.argsort(tags)
        for k in faces:
            _, nodes = m.mesh.getElementsByType(2, shape.faces[k]["tag"])
            shape.faces[k]["triangles"] = points[order[np.searchsorted(tags, nodes, sorter=order)]].reshape(-1, 3, 3)

    def left_over(self, body, low, high) -> Shape:
        """What the box between two corners holds beside a body, as bodies of their own."""
        low, high = self.scale * np.array(low, float), self.scale * np.array(high, float)
        # a side that only touches a ball can defeat the kernel
        for more in (0.0, 0.01 * (high - low)):
            try:
                box = [(3, self.occ.addBox(*(low - more), *(high - low + 2 * more)))]
                rest, _ = self.occ.cut(box, self.copied(body))
            except Exception as e:                           # the kernel raises a plain Exception
                failed = e
                continue
            rest = [d for d in rest if d[0] == 3]
            return self.shape(rest) if rest else Shape(np.zeros((0, 3)))
        raise SolidsError(f"the space beside the bodies could not be worked out: {failed}")

    def shape(self, body) -> Shape:
        """Everything about a body in numbers, in the unit of the caller."""
        self.occ.synchronize()
        m, s = self.gmsh.model, self.scale
        tags = {d: self.parts(body, d) for d in range(4)}
        place = {t: i for i, (_, t) in enumerate(tags[0])}
        out = Shape(np.array([m.getValue(0, t, []) for _, t in tags[0]]).reshape(-1, 3) / s)
        index = {}
        for dim in (1, 2, 3):
            for d in tags[dim]:
                if dim == 1 and m.getType(*d) == "Unknown":  # the edge without length at the pole of a sphere
                    continue
                bounds = [abs(t) for _, t in m.getBoundary([d], combined=False, oriented=False)]
                row = {
                    "tag": d[1],
                    "center": (np.array(self.occ.getCenterOfMass(*d)) / s).tolist(),
                    "measure": self.occ.getMass(*d) / s**dim,
                }
                if dim < 3:
                    row["form"] = self._form(d)
                if dim == 1:
                    row["corners"] = sorted({place[t] for t in bounds if t in place})
                    row["points"] = self._along(d, row["form"])
                else:
                    below = sorted({index[dim - 1, t] for t in bounds if (dim - 1, t) in index})
                    row["edges" if dim == 2 else "faces"] = below
                    row["corners"] = sorted({c for i in below for c in out.of(dim - 1)[i]["corners"]})
                row["low"], row["high"] = self._box(d, row, out)
                index[d] = len(out.of(dim))
                out.of(dim).append(row)
        bounding = {k for row in out.domains for k in row["faces"]}
        for k, row in enumerate(out.faces):
            if k not in bounding and out.domains:
                p = self._on(row["tag"])
                for own in out.domains:
                    if m.isInside(3, own["tag"], p):
                        own.setdefault("within", []).append(k)
                        break
        return out

    def _box(self, d, row, shape) -> tuple:
        """The corners of the box around an edge, a face or a domain. The kernel's own box of a face made of
        splines holds the whole surface that the face was cut from, and that of a torus is 8 % too wide, so
        such faces are measured."""
        m, s = self.gmsh.model, self.scale
        around = [shape.of(d[0] - 1)[i] for i in row.get("edges", row.get("faces", ()))]
        if d[0] == 1 and row["form"] == "Line":
            at = np.array(row["points"])
        elif d[0] == 1 or not around or (
                d[0] == 2 and not m.getType(*d).startswith(("BSpline", "Bezier", "Tor"))):
            at = np.array(m.getBoundingBox(*d)).reshape(2, 3) / s
        else:
            at = np.array([p for r in around for p in (r["low"], r["high"])])
            if d[0] == 2 and row["form"] != "Plane":
                low, high = m.getParametrizationBounds(*d)
                u, v = (np.linspace(a, b, 33) for a, b in zip(low, high))
                uv = np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1).reshape(-1, 2)
                uv = [p for p in uv.tolist() if m.isInside(2, d[1], p, True)]
                at = np.concatenate([at, np.array(m.getValue(*d, sum(uv, []))).reshape(-1, 3) / s])
        return at.min(axis=0).tolist(), at.max(axis=0).tolist()

    def _on(self, face: int) -> list:
        """A point on a face, away from its edges."""
        m = self.gmsh.model
        low, high = (np.array(v) for v in m.getParametrizationBounds(2, face))
        for u in (0.5, 0.25, 0.75, 0.125, 0.375, 0.625, 0.875):
            for v in (0.5, 0.25, 0.75, 0.125, 0.375, 0.625, 0.875):
                uv = (low + (high - low) * [u, v]).tolist()
                if m.isInside(2, face, uv, True):
                    return m.getValue(2, face, uv).tolist()
        raise SolidsError(f"no point was found on a face around {m.occ.getCenterOfMass(2, face)}")
