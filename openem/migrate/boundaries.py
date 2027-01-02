# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Bodies from the faces, edges and corners of a geometry file (:mod:`openem.migrate.geometry_file`).

What the manual of the format leaves open, the files answer, each of them in the same way for all its faces:

- a face lies on the left of its edges in the plane of the parameters of its surface;
- its first domain is on the side of ``dP/ds x dP/dt``, and on the other side where it looks ``back``;
- where a surface ends in a point, the edge without length there is left out, so that the curves around a
  face have a gap in the plane of the parameters.

:func:`outlines` chains the edges of each face, :func:`measures` integrates its area and the volumes of the
domains over them (Green's theorem), and :func:`bodies` has the kernel make one solid for every domain. Each
solid has to have the volume that the file gives it; the numbers of the domains and of the faces stay those of
the file.
"""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import make_interp_spline

from .geometry_file import Arc, Curve, Geometry, Line, Triangle
from .solids import Solids, SolidsError

#: Points that miss a line or a plane by less than this part of their extent are on it.
FLAT = 1e-9
#: How far the volume of a solid and the area of a face may be from those that the file gives. The edges that
#: two bent surfaces have in common are only near to both of them in the file, which a narrow face shows most.
NEAR = 1e-2


@dataclass
class Bodies:
    """What a geometry became: for every domain its solid (or its face, in two dimensions), the faces that
    bound no domain or have the same one on both sides, and the edges and corners that bound nothing.
    ``faces``: every face, in the order of the file. ``notes``: what is not quite as in the file. ``merged``:
    the parts that count as one in COMSOL, as :class:`openem.migrate.geometry_file.Geometry` has them."""
    domains: list
    sheets: list
    loose: list
    faces: list
    notes: list
    merged: dict = field(default_factory=dict)


# -- the edges around a face ----------------------------------------------------------------------

def outlines(g: Geometry) -> list:
    """For every face, or for every domain in two dimensions, its closed chains of edges, the face on their
    left: lists of ``(row, forward)`` with the rows of ``g.rims`` or ``g.edges``."""
    table, sides = (g.edges, g.edges["domains"] - 1) if g.dimension == 2 else (g.rims, g.rims["faces"])
    curves = g.curves if g.dimension == 2 else g.flat_curves
    count = g.domains if g.dimension == 2 else len(g.faces["surface"])
    around = [[] for _ in range(count)]
    for row, (left, right) in enumerate(sides):
        if left != right:                                    # an edge within a face does not bound it
            for side, forward in ((left, True), (right, False)):
                if side >= 0:
                    around[side].append((row, forward))

    def ends(step) -> tuple:
        a, b = table["ends"][step[0]]
        return (a, b) if step[1] else (b, a)

    def way(step, leaving: bool) -> float:
        """The direction, as an angle, in which an edge leaves its first corner or reaches its last one."""
        t0, t1 = table["at"][step[0]][:: 1 if step[1] else -1]
        t = np.array([t0, t0 + 1e-3 * (t1 - t0)] if leaving else [t1 - 1e-3 * (t1 - t0), t1])
        d = np.diff(curves[table["curve"][step[0]]].at(t), axis=0)[0]
        return math.atan2(d[1], d[0])

    def chained(steps) -> list:
        left, out = list(steps), []
        while left:
            chain = [left.pop(0)]
            while ends(chain[-1])[1] != ends(chain[0])[0]:
                next_ = [s for s in left if ends(s)[0] == ends(chain[-1])[1]]
                if not next_:
                    raise SolidsError("the edges around a face of the geometry file are not closed")
                if len(next_) > 1:                           # the face touches itself: along its own side
                    back = way(chain[-1], False) + math.pi
                    next_.sort(key=lambda s: (back - way(s, True)) % (2 * math.pi) or 2 * math.pi)
                left.remove(next_[0])
                chain.append(next_[0])
            out.append(chain)
        return out

    return [chained(steps) for steps in around]


# -- areas and volumes ----------------------------------------------------------------------------

def measures(g: Geometry, chains=None) -> tuple:
    """``(areas, flux)`` from the file alone. ``flux`` holds the integrals of the normal (three columns) and
    of ``P`` times the normal over every face. In two dimensions the areas are those of the domains."""
    chains = outlines(g) if chains is None else chains
    if g.dimension == 2:
        return np.array([_within(g.curves, g.edges, c, None) for c in chains]), np.zeros((0, 4))
    rows = np.array([_within(g.flat_curves, g.rims, chain, g.surfaces[g.faces["surface"][k]])
                     for k, chain in enumerate(chains)]).reshape(-1, 5)
    return rows[:, 0], np.where(g.faces["back"], -1.0, 1.0)[:, None] * rows[:, 1:]


def volumes(g: Geometry, flux) -> np.ndarray:
    """The volume of every domain: a third of the flux of ``P`` out of it. A face has the domain below it
    behind its normal. ``P`` is taken from the middle of the domain, where the faces that are not quite closed
    in the file count least."""
    out = np.zeros(g.domains)
    for number in range(1, g.domains + 1):
        above, below = (g.faces["domains"] == number).T
        skin = np.nonzero(above ^ below)[0]
        corners = np.unique(g.edges["ends"][g.rims["edge"][np.isin(g.rims["faces"], skin).any(axis=1)]])
        normal, through = np.split(np.where(below[skin], 1.0, -1.0) @ flux[skin], [3])
        out[number - 1] = (through[0] - g.corners[corners].mean(axis=0) @ normal) / 3
    return out


def _within(curves, table, chains, surface):
    """The area of the part of a surface within closed chains, and the integrals of its normal and of ``P``
    times the normal; without a surface, the area in the plane. The integral of f ds dt is that of F dt along
    the chains, with F the integral of f over s."""
    x, w = np.polynomial.legendre.leggauss(6)
    x, w = (x + 1) / 2, w / 2
    kinks = None if surface is None else surface.cuts()
    at, weight = [], []
    for chain in chains:
        pieces = []
        for row, forward in chain:
            a, b = table["at"][row][:: 1 if forward else -1]
            curve = curves[table["curve"][row]]
            cuts = _crossings(curve, curve.breaks(min(a, b), max(a, b)), kinks)
            pieces.append((curve, cuts if b > a else cuts[::-1]))
        for (curve, cuts), (after, first) in zip(pieces, pieces[1:] + pieces[:1]):
            p, q = curve.at(cuts[-1])[0], after.at(first[0])[0]
            jump = Line(p, q - p)                            # along an edge without length, if there is one
            for c, ends in ((curve, cuts), (jump, _crossings(jump, np.array([0.0, 1.0]), kinks))):
                t = (ends[:-1, None] + np.diff(ends)[:, None] * x).ravel()
                at.append(c.at(t))
                weight.append(c.slope(t)[:, 1] * (np.diff(ends)[:, None] * w).ravel())
    at, weight = np.concatenate(at), np.concatenate(weight)
    if surface is None:
        return float((at[:, 0] * weight).sum())
    at, weight = at[weight != 0], weight[weight != 0]
    low = kinks[0][:-1]                                      # the pieces of s from the first knot to the edge
    high = np.minimum(np.append(kinks[0][1:-1], np.inf), at[:, :1])
    row, piece = np.nonzero((high > low) | ((high < low) & (np.arange(len(low)) == 0)))
    low, high = low[piece], high[row, piece]
    s = (low[:, None] + (high - low)[:, None] * x).ravel()
    amount = ((high - low)[:, None] * w * weight[row, None]).ravel()
    p, normal = surface.frame(s, np.repeat(at[row, 1], len(x)))
    return [amount @ np.linalg.norm(normal, axis=1), *(amount @ normal), amount @ (p * normal).sum(axis=1)]


def _crossings(curve, cuts, kinks) -> np.ndarray:
    """The ends of the pieces of a curve in the plane of the parameters, and where it crosses a knot of the
    surface, at which the surface is less smooth."""
    if kinks is None or max(len(k) for k in kinks) <= 2:
        return cuts
    t = np.unique(np.concatenate([np.linspace(a, b, 17) for a, b in zip(cuts, cuts[1:])]))
    p, found = curve.at(t), [cuts]
    for value, knots in zip(p.T, kinks):
        side = value[:, None] > knots[None, 1:-1]
        i, k = np.nonzero(side[1:] != side[:-1])
        part = (knots[k + 1] - value[i]) / (value[i + 1] - value[i])
        found.append(t[i] + part * (t[i + 1] - t[i]))
    return np.unique(np.concatenate(found))


# -- the same as a STEP file ----------------------------------------------------------------------

class _Step:
    """The lines of a STEP file (ISO 10303-21), each a part that later ones name."""

    def __init__(self, scale: float):
        self.rows, self.scale = [], scale

    def add(self, text: str) -> str:
        self.rows.append(f"#{len(self.rows) + 1}={text};")
        return f"#{len(self.rows)}"

    def point(self, p) -> str:
        return self.add(f"CARTESIAN_POINT('',{_numbers(self.scale * np.asarray(p, float))})")

    def direction(self, v) -> str:
        return self.add(f"DIRECTION('',{_numbers(np.asarray(v) / np.linalg.norm(v))})")

    def place(self, origin, z, x) -> str:
        axes = f"{self.direction(z)},{self.direction(x)}"
        return self.add(f"AXIS2_PLACEMENT_3D('',{self.point(origin)},{axes})")

    def curve(self, c) -> str:
        """A curve in space, from end to end."""
        if isinstance(c, Arc):
            a, b = np.linalg.norm(c.major), np.linalg.norm(c.minor)
            at = self.place(c.center, np.cross(c.major, c.minor), c.major)
            if abs(a - b) <= FLAT * a:
                return self.add(f"CIRCLE('',{at},{_number(self.scale * a)})")
            if a > b:
                return self.add(f"ELLIPSE('',{at},{_number(self.scale * a)},{_number(self.scale * b)})")
            at = self.place(c.center, np.cross(c.major, c.minor), c.minor)
            return self.add(f"ELLIPSE('',{at},{_number(self.scale * b)},{_number(self.scale * a)})")
        p = c.points[:, :3] / c.points[:, 3:]
        if _extent(p)[1] <= FLAT:
            way = self.add(f"VECTOR('',{self.direction(p[-1] - p[0])},1.)")
            return self.add(f"LINE('',{self.point(p[0])},{way})")
        times, knots = _knots(c.knots)
        body = f"{c.degree},({','.join(self.point(q) for q in p)}),.UNSPECIFIED.,.F.,.F."
        ends = f"{times},{knots},.UNSPECIFIED."
        if np.ptp(c.points[:, 3]) <= FLAT * c.points[:, 3].max():
            return self.add(f"B_SPLINE_CURVE_WITH_KNOTS('',{body},{ends})")
        return self.add(
            f"(BOUNDED_CURVE()B_SPLINE_CURVE({body})B_SPLINE_CURVE_WITH_KNOTS({ends})CURVE()"
            f"GEOMETRIC_REPRESENTATION_ITEM()RATIONAL_B_SPLINE_CURVE({_numbers(c.points[:, 3])})"
            "REPRESENTATION_ITEM(''))")

    def surface(self, s) -> str:
        """A surface whose normal is ``dP/ds x dP/dt``."""
        p = s.corners if isinstance(s, Triangle) else (s.points[..., :3] / s.points[..., 3:])
        flat = p.reshape(-1, 3)
        if isinstance(s, Triangle) or _extent(flat)[2] <= FLAT:
            _, normal = s.frame(0.5, 0.5) if isinstance(s, Triangle) else s.frame(
                *([(u[0] + u[-1]) / 2] for u in s.knots))
            far = flat[np.argmax(np.linalg.norm(flat - flat[0], axis=1))] - flat[0]
            return self.add(f"PLANE('',{self.place(flat[0], normal[0], far)})")
        rows = [[self.point(q) for q in row] for row in p.transpose(1, 0, 2)]
        grid = ",".join(f"({','.join(row)})" for row in rows)
        (m, u), (n, v) = (_knots(k) for k in s.knots)
        body = f"{s.degree[0]},{s.degree[1]},({grid}),.UNSPECIFIED.,.F.,.F.,.F."
        ends = f"{m},{n},{u},{v},.UNSPECIFIED."
        weights = s.points[..., 3].T
        if np.ptp(weights) <= FLAT * weights.max():
            return self.add(f"B_SPLINE_SURFACE_WITH_KNOTS('',{body},{ends})")
        return self.add(
            f"(BOUNDED_SURFACE()B_SPLINE_SURFACE({body})B_SPLINE_SURFACE_WITH_KNOTS({ends})"
            f"GEOMETRIC_REPRESENTATION_ITEM()RATIONAL_B_SPLINE_SURFACE(({','.join(map(_numbers, weights))}))"
            "REPRESENTATION_ITEM('')SURFACE())")

    def text(self, shells) -> str:
        """The whole file, with one sheet for each of these shells."""
        unit = self.add("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))")
        angle = self.add("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
        solid = self.add("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())")
        near = self.add("UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-7),"
                        f"{unit},'distance_accuracy_value','')")
        space = self.add(
            f"(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT(({near}))"
            f"GLOBAL_UNIT_ASSIGNED_CONTEXT(({unit},{angle},{solid}))REPRESENTATION_CONTEXT('',''))")
        whole = self.add(f"SHELL_BASED_SURFACE_MODEL('',({','.join(shells)}))")
        shape = self.add(f"MANIFOLD_SURFACE_SHAPE_REPRESENTATION('',({whole}),{space})")
        used = self.add("APPLICATION_CONTEXT('mechanical design')")
        context = self.add(f"PRODUCT_CONTEXT('',{used},'mechanical')")
        product = self.add(f"PRODUCT('geometry','','',({context}))")
        form = self.add(f"PRODUCT_DEFINITION_FORMATION('','',{product})")
        view = self.add(f"PRODUCT_DEFINITION_CONTEXT('part definition',{used},'design')")
        made = self.add(f"PRODUCT_DEFINITION('design','',{form},{view})")
        about = self.add(f"PRODUCT_DEFINITION_SHAPE('','',{made})")
        self.add(f"SHAPE_DEFINITION_REPRESENTATION({about},{shape})")
        return "\n".join([
            "ISO-10303-21;", "HEADER;", "FILE_DESCRIPTION((''),'2;1');",
            "FILE_NAME('','',(''),(''),'','','');", "FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));", "ENDSEC;", "DATA;",
            *self.rows, "ENDSEC;", "END-ISO-10303-21;", ""])


def _number(v: float) -> str:
    """A number as STEP writes it, always with a point."""
    whole, _, power = repr(float(v)).upper().partition("E")
    return (whole if "." in whole else whole + ".") + (f"E{power}" if power else "")


def _numbers(values) -> str:
    return f"({','.join(map(_number, values))})"


def _knots(knots) -> tuple:
    """How often each knot stands in a list, and the different ones."""
    each, times = np.unique(knots, return_counts=True)
    return f"({','.join(map(str, times))})", _numbers(each)


def _extent(points) -> np.ndarray:
    """How far points reach out in their own three main directions, against the first."""
    sizes = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    sizes = np.pad(sizes, (0, 3 - len(sizes)))
    return sizes / sizes[0] if sizes[0] > 0 else sizes


def _piece(curve, a: float, b: float):
    """The part of a curve between two of its parameters, as a curve of its own. A knot that is put in as
    often as the degree parts a spline without changing it."""
    if isinstance(curve, Arc):
        return curve
    a, b = min(a, b), max(a, b)
    if isinstance(curve, Line):
        return Curve(1, np.array([a, a, b, b]), np.column_stack((curve.at([a, b]), np.ones(2))))
    p, u, q = curve.degree, list(curve.knots), curve.points
    for t in (a, b):
        while u.count(t) < p and u[p] < t < u[-p - 1]:
            k = int(np.searchsorted(u, t, side="right")) - 1
            part = np.array([1.0 if i <= k - p else 0.0 if i > k else (t - u[i]) / (u[i + p] - u[i])
                             for i in range(len(q) + 1)])[:, None]
            q = part * np.vstack((q, q[-1:])) + (1 - part) * np.vstack((q[:1], q))
            u.insert(k + 1, t)
    first = u.index(a) - 1 if a > u[0] else 0                # the control point in which the piece begins
    knots = np.array([a] * (p + 1) + [t for t in u if a < t < b] + [b] * (p + 1))
    return Curve(p, knots, q[first:first + len(knots) - p - 1])


def _edge_curve(g: Geometry, edge: int, rows) -> tuple:
    """``(curve, whether the edge runs along it)``: the piece of its curve that an edge is, in space. An edge
    that came from two surfaces may have no curve of its own, and is then read off one of the surfaces beside
    it."""
    a, b = g.edges["at"][edge]
    which = g.edges["curve"][edge]
    if which >= 0:
        curve = _piece(g.curves[which], a, b)
        return (_in_space(curve) if g.dimension == 2 else curve), bool(b > a)
    row = rows[edge][0]
    flat, (a, b) = g.flat_curves[g.rims["curve"][row]], g.rims["at"][row]
    t, p = _along(flat, a, b)
    p = g.surfaces[g.rims["surface"][row]].at(*p.T)
    if _extent(p)[1] <= FLAT:
        return _piece(Line(p[0], p[-1] - p[0]), 0.0, 1.0), bool(b > a)
    fit = make_interp_spline(t, p, k=3)
    return Curve(3, fit.t, np.column_stack((fit.c, np.ones(len(fit.c))))), bool(b > a)


def _along(curve, a: float, b: float) -> tuple:
    """Parameters between two of a curve, close enough to draw it through them, and the points there."""
    cuts = curve.breaks(min(a, b), max(a, b))
    many = max(2, 33 // len(cuts) + 2)
    t = np.unique(np.concatenate([np.linspace(u, v, many) for u, v in zip(cuts, cuts[1:])]))
    return t, curve.at(t)


def _in_space(c):
    """A curve of the plane as one in space, at the height 0."""
    if isinstance(c, Arc):
        return Arc(*(np.append(v, 0.0) for v in (c.center, c.major, c.minor)), c.offset)
    return Curve(c.degree, c.knots, np.insert(c.points, 2, 0.0, axis=1))


def step(g: Geometry, scale: float, chains) -> str:
    """A STEP file with one sheet for every face, in the order of the file, or for every domain in two
    dimensions. Neighbours share their edges. ``scale``: millimetres for each unit of the geometry."""
    out = _Step(scale)
    flat = g.dimension == 2
    corners = [out.add(f"VERTEX_POINT('',{out.point(np.append(p, 0.0)[:3])})") for p in g.corners]
    table, curves = (g.edges, g.curves) if flat else (g.rims, g.flat_curves)
    rows, edges, shells = {}, {}, []
    for row, edge in enumerate(() if flat else g.rims["edge"]):
        rows.setdefault(int(edge), []).append(row)

    def edge_of(row: int) -> str:
        edge = row if flat else int(g.rims["edge"][row])
        if edge >= 0 and edge not in edges:
            curve, along = _edge_curve(g, edge, rows)
            a, b = (corners[k] for k in g.edges["ends"][edge])
            edges[edge] = out.add(f"EDGE_CURVE('',{a},{b},{out.curve(curve)},.{'FT'[along]}.)")
        return edges.get(edge, "")                           # none for an edge without length

    plane = Triangle(np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]))
    for k, chain in enumerate(chains):
        size = [_within(curves, table, [c], None) for c in chain]
        bounds = []
        for i, steps in enumerate(chain):
            named = [(edge_of(row), forward) for row, forward in steps]
            turns = [out.add(f"ORIENTED_EDGE('',*,*,{edge},.{'FT'[forward]}.)")
                     for edge, forward in named if edge]
            if turns:
                loop = out.add(f"EDGE_LOOP('',({','.join(turns)}))")
                kind = "FACE_OUTER_BOUND" if i == int(np.argmax(size)) else "FACE_BOUND"
                bounds.append(out.add(f"{kind}('',{loop},.T.)"))
        surface = out.surface(plane if flat else g.surfaces[g.faces["surface"][k]])
        face = out.add(f"ADVANCED_FACE('',({','.join(bounds)}),{surface},.T.)")
        shells.append(out.add(f"OPEN_SHELL('',({face}))"))
    return out.text(shells)


# -- solids ---------------------------------------------------------------------------------------

def bodies(s: Solids, g: Geometry) -> Bodies:
    """A geometry of a file, in the unit of the caller of ``s``, as bodies of the kernel."""
    chains = outlines(g)
    areas, flux = measures(g, chains)
    if not chains:
        raise SolidsError("the geometry file has no face in it")
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "faces.step")
        with open(path, "w", encoding="ascii") as f:
            f.write(step(g, s.scale, chains))
        faces = s.read(path, 1 / s.scale)
    if len(faces) != len(chains) or any(d != 2 for d, _ in faces):
        raise SolidsError(f"the kernel made {len(faces)} faces of the {len(chains)} in the geometry file")
    got = np.array([s.occ.getMass(*d) for d in faces]) / s.scale**2
    off = np.abs(got - areas)
    worst, notes = int(np.argmax(off)), []
    if off[worst] > NEAR * (areas[worst] + 0.1 * areas.sum()):
        raise SolidsError(f"face {worst + 1} of the geometry file came out with the area {got[worst]:.6g} "
                          f"instead of {areas[worst]:.6g}")
    if (off > NEAR * areas).any():
        worst = int(np.argmax(off / areas))
        notes.append(f"{int((off > NEAR * areas).sum())} of its {len(areas)} faces, all small ones, are not "
                     f"closed in the file and came out {off[worst] / areas[worst]:.1%} larger or smaller at "
                     "most")
    if g.dimension == 2:
        return Bodies([[d] for d in faces], [], _loose(s, g, chains), [], notes)
    sides = np.maximum(g.faces["domains"], 0)
    solids = []
    for number, volume in enumerate(volumes(g, flux), 1):
        skin = [k for k in range(len(faces)) if (sides[k] == number).sum() == 1]
        shells = _joined(g, skin)
        if len(shells) > 1:                                  # first the outer one, then those around holes
            out = np.where(sides[:, 1] == number, 1, -1) * flux[:, 3]
            shells.sort(key=lambda shell: -out[shell].sum())
        made = s.occ.addVolume([s.occ.addSurfaceLoop([faces[k][1] for k in shell]) for shell in shells])
        got = s.occ.getMass(3, made) / s.scale**3
        if abs(got - volume) > NEAR * volume:
            raise SolidsError(f"domain {number} of the geometry file came out with the volume {got:.6g} "
                              f"instead of {volume:.6g}")
        solids.append([(3, made)])
    sheets = [[faces[k]] for k in range(len(faces)) if sides[k, 0] == sides[k, 1]]
    return Bodies(solids, sheets, _loose(s, g, chains), faces, notes, g.merged)


def _loose(s: Solids, g: Geometry, chains) -> list:
    """The edges that bound no face, and the corners that end no edge."""
    bound = {row for chain in chains for steps in chain for row, _ in steps}
    if g.dimension == 3:
        bound = set(g.rims["edge"].tolist())
    out = []
    for edge in sorted(set(range(len(g.edges["ends"]))) - bound):
        t, p = _along(g.curves[g.edges["curve"][edge]], *g.edges["at"][edge])
        if _extent(p)[1] <= FLAT:
            out.append(s.line(p[0], p[-1]))
        else:
            out.append(s.through(t, p))
    ends = set(g.edges["ends"].ravel().tolist())
    return out + [s.point(p) for k, p in enumerate(g.corners) if k not in ends]


def _joined(g: Geometry, faces) -> list:
    """These faces in groups that hang together over their edges."""
    of = {k: k for k in faces}

    def root(k):
        while of[k] != k:
            k = of[k]
        return k

    first = {}
    for edge, sides in zip(g.rims["edge"].tolist(), g.rims["faces"].tolist()):
        for k in sides:
            if k in of and edge >= 0:
                of[root(k)] = root(first.setdefault(edge, k))
    out = {}
    for k in faces:
        out.setdefault(root(k), []).append(k)
    return list(out.values())
