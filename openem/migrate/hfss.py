# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""HFSS designs, as the records of :mod:`openem.migrate.hfss_design`, as OpenEM descriptions.

:class:`_Drawing` carries out the steps of the drawing with Gmsh. :class:`_Model` cuts the bodies against each
other and says what each piece is made of and what lies on each face, by the rules of HFSS:

- space that no body fills is a perfect conductor, and so is the outside of the model;
- of two bodies one of which lies in the other, the inner one counts. Bodies that overlap in part are an
  error, unless the design has its "material override" on: then the metal counts;
- of two conditions on a face the later one counts;
- a material with a conductivity above 1e5 S/m has no field inside, only the loss of its surface.

What follows from there, boxes and plates, conductors without a thickness, the sides of the domain and a first
mesh, is the same for every program and comes from :mod:`openem.migrate.comsol`."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import numpy as np

from . import MOST_WORK, bodies, comsol
from .expressions import ExpressionError, Names
from .hfss_design import Design, Place, Step
from .report import NotSupported, Report
from .solids import Solids, SolidsError

#: Materials that a design may name without saying their properties. Those of other names have to be given.
LIBRARY = {
    "copper": {"conductivity": 5.8e7},
    "silver": {"conductivity": 6.1e7},
    "gold": {"conductivity": 4.1e7},
    "aluminum": {"conductivity": 3.8e7},
    "fr4_epoxy": {"permittivity": 4.4, "loss_tangent": 0.02},
    "rogers rt/duroid 5880 (tm)": {"permittivity": 2.2, "loss_tangent": 0.0009},
    "silicon": {"permittivity": 11.9},
}
#: The materials that are empty space here. That of the air in HFSS's library is 1.0006.
EMPTY = ("vacuum", "air")
#: The units that a description can have, by their names in HFSS.
UNITS = {"nm": "nm", "um": "um", "mm": "mm", "cm": "cm", "meter": "m", "m": "m", "mil": "mil", "in": "in"}
#: An impedance on the outside becomes a wall of a film of this thickness in metres, far below any skin depth.
FILM = 1e-9
#: An eigenmode solution says its lowest frequency only: the band goes up to this times it.
ABOVE = 1.5
#: Where points on a face with a number are taken, along its sides: some may lie where a part was cut out.
SPREAD = np.linspace(0.04, 0.96, 8)


class HfssError(ValueError):
    """A design that says something impossible, or too little."""


def convert(design: Design, report: Report | None = None, setup: int = 1, partial: bool = False, band=None,
            materials=None, work: float = MOST_WORK) -> tuple:
    """``(description, report)`` of a design. ``setup`` counts its solution setups from 1; ``band`` is ``(low,
    high)`` or ``(low, high, points)`` in Hz, in place of its own frequencies; ``materials``: properties by
    name, in the words of a description, for materials that the design only names; ``work`` as in
    :func:`openem.migrate.read`."""
    report = report or Report()
    out = _Model(design, report, setup, band, materials, work).description()
    if report.missing and not partial:
        raise NotSupported(report)
    return out, report


class _Values:
    """The variables of a design, and lengths and other values that may use them."""

    def __init__(self, design: Design):
        self.unit = UNITS.get(design.unit)
        if self.unit is None:
            raise HfssError(f"the design is drawn in {design.unit!r}; a description can have "
                            f"{', '.join(dict.fromkeys(UNITS.values()))}")
        self.names = Names({k: _joined(v) for k, v in design.variables.items()}, attached=True)

    def __call__(self, text, unit: str) -> float:
        """A value in a unit; a number without one is in that unit already."""
        return float(self.names(_joined(text)).to(unit))

    def length(self, text) -> float:
        return self(text, self.unit)

    def point(self, texts) -> np.ndarray:
        if len(texts) != 3:
            raise ExpressionError(f"{texts!r} is no point in space")
        return np.array([self.length(t) for t in texts])


def _example(out: dict) -> str:
    """What makes a description without a port run: a plane wave on a model that is open on all sides, and
    otherwise a wave port across the low end of its longest axis."""
    sides, size = out["boundaries"], out["domain"]["size"]
    if all(s == "pml" for pair in sides.values() for s in pair):
        return ('for a plane wave on it, "sources": [{"type": "plane_wave", "axis": "z", "direction": "-", '
                '"polarization": "x", "box": "auto"}]')
    n = int(np.argmax(size))
    center, across = list(out["domain"]["center"]), list(size)
    center[n], across[n] = center[n] - size[n] / 2, 0.0
    port = {"name": "1", "type": "wave", "center": center, "size": across, "direction": "+"}
    ends = {**sides, "xyz"[n]: ["pml", sides["xyz"[n]][1]]}
    return f'for a wave port at one end, "ports": [{json.dumps(port)}], "boundaries": {json.dumps(ends)}'


def _joined(text):
    """``"3 mm"`` as ``"3mm"``."""
    return re.sub(r"(?<=[\d.])\s+(?=[A-Za-z])", "", text) if isinstance(text, str) else text


class _Drawing:
    """The bodies of a design by name, after the steps of its drawing."""

    def __init__(self, solids: Solids, values: _Values, report: Report):
        self.s, self.values, self.report = solids, values, report
        self.bodies: dict = {}
        self.upper: dict = {}                                # the normals of sheets whose upper side is known
        self.faces: dict = {}                            # body -> number of a face -> (normal, points on it)

    def draw(self, steps: list) -> dict:
        # a region goes around everything else, whenever it was made
        for step in sorted(steps, key=lambda s: s.kind == "region"):
            try:
                getattr(self, "do_" + step.kind)(step, **step.args)
                self.faces.setdefault(step.body, {}).update({
                    n: (None, np.array([at], float)) for n, at in step.faces.items()
                    if isinstance(at, tuple)})
            except (ExpressionError, SolidsError) as e:
                self.report.refused(step.told, str(e))
            except Exception as e:                           # the kernel raises a plain Exception
                if type(e) is not Exception:
                    raise
                self.report.refused(step.told, f"the kernel cannot draw it: {e}")
        return self.bodies

    def take(self, name: str, keep: bool = False) -> list:
        """A body, which is used up by it unless it is to be kept."""
        if name not in self.bodies:
            raise SolidsError(f"there is no body {name!r} at this point")
        return self.s.copied(self.bodies[name]) if keep else self.bodies.pop(name)

    def _upright(self, step: Step, body: list, origin, axis: str, **faces) -> None:
        """Set down what was drawn around the z axis. ``faces``: the normal and points on each face."""
        x, z = np.zeros(3), np.zeros(3)
        z["xyz".index(axis)], x[("xyz".index(axis) + 1) % 3] = 1, 1
        origin = self.values.point(origin)
        self.bodies[step.body] = self.s.placed(body, origin, x, z)
        self._number(step, faces)
        self._carry(step.body, np.column_stack([x, np.cross(z, x), z]), origin)

    def _number(self, step: Step, faces: dict) -> None:
        self.faces[step.body] = {n: faces[name] for n, name in step.faces.items() if name in faces}

    def _carry(self, body: str, turn, shift) -> None:
        """Take the points on its faces along with a body: ``turn @ p + shift``."""
        self.faces[body] = {n: (None if normal is None else turn @ normal, points @ turn.T + shift)
                            for n, (normal, points) in self.faces.get(body, {}).items()}

    def do_box(self, step, origin, size):
        low, size = self.values.point(origin), self.values.point(size)
        if not np.all(size):
            raise SolidsError("a box without a thickness")
        self.bodies[step.body] = self.s.box(np.minimum(low, low + size), np.abs(size))
        sides = {}
        for n, c in enumerate("xyz" if np.all(size > 0) else ""):    # in which order others come is not known
            for end in (0, 1):
                at = np.insert(_grid(SPREAD, SPREAD), n, end, axis=1)
                sides[c + "-+"[end]] = np.eye(3)[n], low + at * size
        self._number(step, sides)

    def do_cylinder(self, step, origin, axis, radius, height):
        h, r = self.values.length(height), self.values.length(radius)
        angle, along = _grid(2 * np.pi * SPREAD, SPREAD).T
        up = np.array([0.0, 0, 1])
        around = np.column_stack([r * np.cos(angle), r * np.sin(angle), h * along])
        flat = np.column_stack([r * along * np.cos(angle), r * along * np.sin(angle), 0 * along])
        self._upright(step, self.s.moved(self.s.cone(r, r, abs(h)), (0, 0, min(h, 0.0))), origin, axis, **(
            {"round": (None, around), "start": (up, flat), "end": (up, flat + h * up)} if h > 0 else {}))

    def do_cone(self, step, origin, axis, bottom, top, height):
        h, r, t = (self.values.length(v) for v in (height, bottom, top))
        body = self.s.cone(r, t, h) if h > 0 else self.s.moved(self.s.cone(t, r, -h), (0, 0, h))
        self._upright(step, body, origin, axis)

    def do_sphere(self, step, origin, radius):
        self._upright(step, self.s.sphere(self.values.length(radius)), origin, "z")

    def do_torus(self, step, origin, axis, major, minor):
        self._upright(step, self.s.torus(self.values.length(major), self.values.length(minor)), origin, axis)

    def do_rectangle(self, step, origin, axis, size):
        u, v = (self.values.length(t) for t in size)
        if not u or not v:
            raise SolidsError("a rectangle without an area")
        at = np.column_stack([_grid(SPREAD, SPREAD) * (u, v), np.zeros(len(SPREAD) ** 2)])
        self._upright(step, self.s.rectangle((min(u, 0), min(v, 0)), (abs(u), abs(v))), origin, axis,
                      sheet=(np.array([0.0, 0, 1]), at))
        if u > 0 and v > 0:
            self.upper[step.body] = np.eye(3)["xyz".index(axis)]

    def do_circle(self, step, origin, axis, radius):
        r, (angle, far) = self.values.length(radius), _grid(2 * np.pi * SPREAD, SPREAD).T
        at = r * np.column_stack([far * np.cos(angle), far * np.sin(angle), 0 * far])
        self._upright(step, self.s.filled(self.s.arcs((0, 0), r)), origin, axis,
                      sheet=(np.array([0.0, 0, 1]), at))
        self.upper[step.body] = np.eye(3)["xyz".index(axis)]

    def do_polygon(self, step, points):
        self.bodies[step.body] = self.s.polygon([self.values.point(p) for p in points])

    def do_line(self, step, points):
        self.bodies[step.body] = self.s.polyline([self.values.point(p) for p in points])

    def do_strip(self, step, points, width, height, across=None):
        """The line widened in its plane, with a corner where its sides meet, and drawn along ``across``."""
        at = np.array([self.values.point(p) for p in points])
        at = at[[True, *(np.abs(np.diff(at, axis=0)).max(axis=1) > 0)]]
        w, h = self.values.length(width), self.values.length(height)
        ways = np.diff(at, axis=0)
        long = np.linalg.norm(ways, axis=1)
        if len(at) < 2:
            raise SolidsError("a line without a length")
        ways /= long[:, None]
        if across is None:
            turns = np.cross(ways[:-1], ways[1:]).reshape(-1, 3)
            size = np.linalg.norm(turns, axis=1)
            if len(size) and size.max() > 1e-9:
                normal = np.abs(turns[size.argmax()] / size.max())
            elif np.ptp(at[:, 2]) <= 1e-9 * np.ptp(at, axis=0).max():
                normal = np.eye(3)[2]
                self.report.changed(step.told, "its line is straight, and the file does not say which way "
                                    "its cross-section is turned: its height is taken along z")
            else:
                raise SolidsError("its line is straight, and the file does not say which way its "
                                  "cross-section is turned")
        else:
            normal = np.eye(3)["xyz".index(across)]
        if np.abs(ways @ normal).max() > 1e-6:
            raise SolidsError("its line does not lie in one plane")
        sides = np.cross(normal, ways)
        mid = np.array([sides[0], *(a + b for a, b in zip(sides, sides[1:])), sides[-1]])
        # the corner lies where the two sides meet
        mid /= np.maximum((mid * np.array([sides[0], *sides])).sum(axis=1), 0.1)[:, None]
        outline = np.concatenate([at + 0.5 * w * mid, (at - 0.5 * w * mid)[::-1]])
        self.bodies[step.body] = self.s.extruded(self.s.polygon(outline - 0.5 * h * normal), h * normal)

    def do_region(self, step, pads, percent):
        rows = [self.s.shape(b) for b in self.bodies.values() if max(d for d, _ in b) > 1]
        if not rows:
            raise SolidsError("there is nothing that it could go around")
        points = np.concatenate([[r[end] for r in s.faces for end in ("low", "high")] for s in rows])
        low, high = points.min(axis=0), points.max(axis=0)
        room = [float(self.values.names(p).number) / 100 * (high - low)[n // 2] if percent
                else self.values.length(p) for n, p in enumerate(pads)]
        low, high = low - room[1::2], high + room[::2]
        self.bodies[step.body] = self.s.box(low, high - low)

    def do_copy(self, step, of):
        self.bodies[step.body] = self.take(of, keep=True)
        known = self.faces.get(of, {})
        self.faces[step.body] = {n: known[old] for n, old in step.faces.items() if old in known}
        if of in self.upper:
            self.upper[step.body] = self.upper[of]

    def do_move(self, step, by):
        body = self.take(step.body)
        self.bodies[step.body] = self.s.moved(body, self.values.point(by))
        self._carry(step.body, np.eye(3), self.values.point(by))

    def do_turn(self, step, axis, angle):
        way = np.eye(3)["xyz".index(axis)]
        body = self.take(step.body)
        self.upper.pop(step.body, None)
        angle = self.values(angle, "deg")
        self.bodies[step.body] = self.s.rotated(body, (0, 0, 0), way, angle)
        c, s, cross = np.cos(np.radians(angle)), np.sin(np.radians(angle)), np.cross(way, -np.eye(3))
        self._carry(step.body, c * np.eye(3) + s * cross + (1 - c) * np.outer(way, way), np.zeros(3))

    def do_mirror(self, step, at, normal):
        body = self.take(step.body)
        self.upper.pop(step.body, None)
        at, way = self.values.point(at), self.values.point(normal)
        self.bodies[step.body] = self.s.mirrored(body, at, way)
        way = way / np.linalg.norm(way)
        self._carry(step.body, np.eye(3) - 2 * np.outer(way, way), 2 * (at @ way) * way)

    def do_extrude(self, step, by):
        self.faces.pop(step.body, None)
        self.bodies[step.body] = self.s.extruded(self.take(step.body), self.values.point(by))

    def do_sweep(self, step, along):
        """Draw a sheet along a straight line, from the end at which it lies to the other one."""
        line = np.array([self.values.point(p) for p in along])
        way = line[-1] - line[0]
        long = np.linalg.norm(way)
        if not long or np.linalg.norm(np.cross(line - line[0], way / long), axis=1).max() > 1e-6 * long:
            raise SolidsError("it is swept along a line that is not straight")
        sheet = self.s.shape(self.bodies.get(step.body, []))
        at = [(bodies.points_of(sheet, f["edges"]) - line[0]) @ way / long**2 for f in sheet.faces]
        ends = {end for end in (0, 1) if at and max(np.abs(t - end).max() for t in at) < 1e-6}
        if not ends:
            raise SolidsError("the sheet does not lie across an end of the line along which it is swept")
        self.do_extrude(step, [float(v) for v in (way if 0 in ends else -way)])

    def do_thicken(self, step, by, both):
        if both:
            raise SolidsError("a sheet that grows on both sides: whether its thickness counts for one side "
                              "or for both is not known here")
        if step.body not in self.upper:
            raise SolidsError("the file does not say which side of the sheet is the upper one")
        normal = self.upper.pop(step.body)
        self.faces.pop(step.body, None)
        self.bodies[step.body] = self.s.extruded(self.take(step.body), self.values.length(by) * normal)

    def do_unite(self, step, others, keep):
        body = self.take(step.body)
        more = [d for n in others for d in self.take(n, keep)]
        for n in others:
            self.faces.setdefault(step.body, {}).update(self.faces.get(n, {}))
        self.bodies[step.body] = self.s.joined(body + more) if body[0][0] == 2 else self.s.fuse(body, more)

    def do_subtract(self, step, others, keep):
        body = self.take(step.body)
        self.bodies[step.body] = self.s.cut(body, [d for n in others for d in self.take(n, keep)])

    def do_intersect(self, step, others, keep):
        self.bodies[step.body] = self.s.common([self.take(step.body), *(self.take(n, keep) for n in others)])


def _grid(a, b) -> np.ndarray:
    return np.stack(np.meshgrid(a, b), axis=-1).reshape(-1, 2)


class _Model(comsol._Model):
    """One design on its way to a description."""

    def __init__(self, design: Design, report: Report, setup: int, band, materials, work: float = MOST_WORK):
        self.design, self.report, self.given, self.numbers = design, report, band, None
        self.setup, self.work = setup, work
        self.values = _Values(design)
        self.names, self.unit = self.values.names, self.values.unit
        self.known = {**LIBRARY, **{k.lower(): v for k, v in design.materials.items()},
                      **{k.lower(): v for k, v in (materials or {}).items()}}
        self.model = SimpleNamespace(label=design.name or "from HFSS")
        self.chosen = SimpleNamespace(by_number=False)
        self.on, self.objects, self.materials, self.ports, self.elements = {}, [], {}, [], []
        self.monitors, self.finer, self.across, self.sources, self.longer = [], {}, {}, [], {}
        self.layers, self.metal, self.medium, self.fed, self.driven = set(), {}, {}, [], []
        self.rings = design.solution == "eigenmode"

    def description(self) -> dict:
        try:
            self.band = self._band(self.setup)
            self.middle = (self.band["min"] + self.band["max"]) / 2 * 1e9
            with Solids() as self.solids:
                drawing = _Drawing(self.solids, self.values, self.report)
                self._cut(drawing.draw(self.design.steps))
                self.numbered = drawing.faces
                self._domains()
                self._faces()
                self._space()
                self._sides()
                self._write()
                out = self._whole()
                if not out["objects"]:                       # empty: a description names one body at least
                    out["objects"] = [{"name": "space", "shape": "box", **out["domain"],
                                       "material": out.get("background", "air")}]
                if not self.rings and not self.fed:
                    self.report.remark("nothing drives the design, which has no port. Draw one in HFSS, or add "
                                       f"to the description, {_example(out)}")
                return out
        except (HfssError, ExpressionError, SolidsError, comsol.ComsolError) as e:
            if not self.report.missing:
                raise HfssError(str(e)) from None
            self.report.refused("the rest was not read", str(e))
            raise NotSupported(self.report) from None

    # -- solutions ----------------------------------------------------------------------------

    def _modes_meant(self, out: dict) -> None:
        """A design numbers the modes of its ports, and no study looks for them."""

    def _band(self, setup: int) -> dict:
        """The frequencies of a setup in GHz: from the lowest to the highest one of its sweeps."""
        rows = self.design.setups
        for n, s in enumerate(rows, 1):
            if n != setup or self.given:
                self.report.left_out(f"setup {s.name}", "the frequencies were given by hand" if self.given
                                     else f"the one counted {setup} was asked for")
        if self.given:
            low, high, points = (*self.given, 101)[:3]
        elif not 0 < setup <= len(rows):
            raise HfssError(f"the design has {len(rows)} solution setups: give the band, as --band 1 10 for 1 to "
                            "10 GHz, or band=(1e9, 10e9)")
        else:
            low, high, points = self._swept(rows[setup - 1])
        if not 0 < low <= high:
            raise HfssError(f"the band from {low:g} Hz to {high:g} Hz is not one")
        return {"min": comsol._round(low / 1e9), "max": comsol._round(high / 1e9),
                "points": int(points) if high > low else 1}

    def _swept(self, s) -> tuple:
        what = f"setup {s.name}"
        if self.rings:
            if s.frequency is None:
                raise HfssError(f"{what}: the file does not say its lowest frequency: give the band (band=, "
                                "or --band)")
            low = self.values(s.frequency, "GHz") * 1e9
            self.report.changed(
                what, f"HFSS gives the {s.modes or 1} lowest modes above {s.frequency}, and OpenEM all that "
                f"rings from {low / 1e9:.4g} to {ABOVE * low / 1e9:.4g} GHz. Name the band (band=, or "
                "--band) where that is not far enough")
            return low, ABOVE * low, 101
        if not s.sweeps:
            if s.frequency is None:
                raise HfssError(f"{what} says no frequency: give the band (band=, or --band)")
            self.report.converted(what, f"without a sweep: at {s.frequency} only")
            at = self.values(s.frequency, "GHz") * 1e9
            return at, at, 1
        ends, points = [], 2
        for first, last, count, step in s.sweeps:
            a, b = (self.values(t, "GHz") * 1e9 for t in (first, last))
            ends += [a, b]
            if step is not None:
                count = round((b - a) / (self.values(step, "GHz") * 1e9)) + 1
            if a <= 0 < b and s.lowest is not None:
                self.report.changed(what, f"its sweep begins at {first}: HFSS solves from {s.lowest} on and "
                                    "continues its curves to there, and OpenEM begins with what is solved")
                ends[-2] = self.values(s.lowest, "GHz") * 1e9
            points = max(points, int(count or 101))
        self.report.converted(what, f"{min(ends) / 1e9:g} to {max(ends) / 1e9:g} GHz")
        return min(ends), max(ends), points

    # -- bodies -------------------------------------------------------------------------------

    def _cut(self, drawn: dict) -> None:
        """Cut the bodies against each other: ``parts[name]`` are the places of a body's pieces in ``shape``,
        ``(dimension, place)``."""
        solid = {n: [d for d in b if d[0] > 1] for n, b in drawn.items()}
        rows = [(n, d) for n, b in solid.items() for d in b]
        if not any(d[0] == 3 for _, d in rows):
            raise HfssError("the design has no solid body")
        rows.sort(key=lambda r: -r[1][0])
        tags = [d for _, d in rows]
        out, maps = self.solids.occ.fragment(tags[:1], tags[1:]) if len(tags) > 1 else (tags, [tags])
        shape = self.shape = self.solids.shape(self.solids._own(out))
        index = {(dim, r["tag"]): i for dim in (2, 3) for i, r in enumerate(shape.of(dim))}
        self.parts = {n: set() for n in solid}
        for (name, _), made in zip(rows, maps):
            self.parts[name] |= {(d[0], index[d]) for d in made if d in index}
        low, high = bodies.extent(shape, 3, range(len(shape.domains)))
        self.near = bodies.SAME * float((high - low).max())
        self.beside = shape.sides()

    def _domains(self) -> None:
        """What each piece is made of."""
        inside = {n: {i for d, i in p if d == 3} for n, p in self.parts.items()}
        inside = {n: p for n, p in inside.items() if p}
        made = {n: self._made_of(n) for n in inside}
        self.owner, clash = {}, {}
        for i in range(len(self.shape.domains)):
            mine = sorted((n for n, p in inside.items() if i in p), key=lambda n: len(inside[n]))
            first = mine[0]
            other = [n for n in mine[1:] if made[n] != made[first] and (
                not inside[first] <= inside[n] or inside[first] == inside[n])]
            if other:
                metals = [n for n in mine if self._metal(made[n])]
                if self.design.metal_wins and len({made[n] for n in metals}) == 1:
                    first = metals[0]
                else:
                    clash.setdefault((first, other[0]), []).append(i)
            self.owner[i] = first
            (self.metal if self._metal(made[first]) else self.medium)[i] = made[first]
        for (a, b), where in clash.items():
            self.report.refused(f"bodies {a} and {b}", "they overlap in part, which HFSS takes for an error; "
                                + self._told(3, where))
        for n in inside:
            self.report.converted(f"body {n}", f"{made[n]}; {self._told(3, inside[n])}")

    def _made_of(self, body: str) -> str:
        """Put the material of a body into the description and give its name there."""
        called = str(self.design.made_of.get(body) or "vacuum").strip()
        name, what = called.lower(), f"material {called}"
        if name in ("pec", "perfect conductor"):
            return "pec"
        if name in EMPTY:
            return "air"
        if name in self.materials:
            return name
        if name not in self.known:
            self.report.refused(what, f"of body {body}: the file does not say its properties: give them "
                                "(materials=, or --material NAME=PERMITTIVITY,LOSS_TANGENT)")
            return "air"
        try:
            p = {k: self.values(v, {"conductivity": "S/m"}.get(k, "1")) for k, v in self.known[name].items()}
        except ExpressionError as e:
            self.report.refused(what, str(e))
            return "air"
        metal = p.get("conductivity", 0.0) >= comsol.METAL
        if abs(p.pop("permeability", 1.0) - 1) > (0.01 if metal else 1e-6):
            self.report.refused(what, "a magnetic material")
        if metal:
            p = {"conductivity": p["conductivity"]}
        elif p.get("conductivity") and p.get("loss_tangent"):
            self.report.refused(what, "a loss tangent and a conductivity at once")
            p.pop("loss_tangent")
        self.materials[name] = {"permittivity": 1.0, **p} if not metal else p
        self.materials[name] = {k: v for k, v in self.materials[name].items() if v or k == "permittivity"}
        self.report.converted(what, ", ".join(f"{k.replace('_', ' ')} {v:g}" for k, v in p.items())
                              + ("" if name in {k.lower() for k in self.design.materials} else
                                 ": not in the file, which only names it"))
        return name

    # -- faces --------------------------------------------------------------------------------

    def _skin_of(self, body: str) -> set:
        """The faces around a body, or those of a sheet."""
        count = {}
        for d, i in self.parts.get(body, ()):
            for k in self.shape.domains[i]["faces"] if d == 3 else [i]:
                count[k] = count.get(k, 0) + 1
        return {k for k, n in count.items() if n == 1}

    def _at(self, place: Place) -> set:
        """The faces of a place. A face of the design can be several here, where others cut it: those in one
        plane, or the curved ones that hang together."""
        if place.body not in self.parts:
            raise HfssError(f"there is no body {place.body!r}")
        skin = self._skin_of(place.body)
        if place.face is not None:
            return self._numbered(place, skin)
        if place.at is None and place.side is None:
            return skin
        if place.side is not None:
            axis, side = "xyz".index(place.side[0]), place.side[1] == "+"
            end = bodies.extent(self.shape, 2, skin)[side][axis]
            found = {k for k in skin if all(abs(at[axis] - end) <= self.near
                                            for at in bodies.extent(self.shape, 2, [k]))}
            if len(bodies.clusters(self.shape, found)) != 1:
                raise HfssError(f"body {place.body} has not one flat face at its end {place.side}")
            return found
        p = self.values.point(place.at)
        on = [k for k in skin if self.solids.holds(self.shape, k, p, self.near)]
        if not on:
            raise HfssError(f"no face of body {place.body} holds the point {comsol._short(p)}")
        flat = self.shape.faces[on[0]]["form"] == "Plane"
        like = {k for k in skin if (self.shape.faces[k]["form"] == "Plane") == flat
                and (not flat or self._coplanar(k, on[0]))}
        found = next(c for c in bodies.clusters(self.shape, like) if on[0] in c)
        if not found.issuperset(on):
            raise HfssError(f"the point {comsol._short(p)} lies on an edge of body {place.body}")
        return found

    def _numbered(self, place: Place, skin: set) -> set:
        """What is left of a face that has a number, with what has grown onto it in the same plane."""
        told = f"the face {place.face} of body {place.body}"
        if place.face not in self.numbered.get(place.body, {}):
            raise HfssError(f"the file does not say where {told} lies")
        normal, points = self.numbered[place.body][place.face]
        if len(points) == 1:
            return self._at(Place(place.body, at=tuple(map(float, points[0]))))
        like = {k for k in skin if (self.shape.faces[k]["form"] == "Plane") == (normal is not None) and (
            normal is None or np.abs((bodies.points_of(self.shape, self.shape.faces[k]["edges"]) - points[0])
                                     @ normal).max() <= self.near)}
        on = {k for k in like if any(self.solids.holds(self.shape, k, p, self.near) for p in points)}
        if normal is None and on:
            return on
        found = [c for c in bodies.clusters(self.shape, like) if on & set(c)]
        if len(found) != 1:
            raise HfssError(f"{told} is " + ("in several pieces" if found else "gone"))
        return set(found[0])

    def _coplanar(self, a: int, b: int) -> bool:
        points = [bodies.points_of(self.shape, self.shape.faces[k]["edges"]) for k in (a, b)]
        middle = points[1].mean(axis=0)
        normal = np.linalg.svd(points[1] - middle, full_matrices=False)[2][2]
        return float(np.abs((points[0] - middle) @ normal).max()) <= self.near

    def _faces(self) -> None:
        for k, d in self.beside.items():
            if len([i for i in d if i not in self.metal]) == 1 and len(d) == 1:
                self.on[k] = ("pec", None)                   # the outside of the model
        for c in self.design.conditions:
            what = f"{c.kind} {c.name}".strip()
            try:
                faces = set().union(*(self._at(p) for p in c.places))
                getattr(self, "_on_" + c.kind.replace(" ", "_"))(c, what, faces)
            except (HfssError, ExpressionError) as e:
                self.report.refused(what, str(e))
        lone = [n for n, p in self.parts.items() if p and not any(d == 3 for d, _ in p)
                and not any(k in self.on for _, k in p)]
        for n in lone:
            self.report.left_out(f"sheet {n}", "nothing lies on it, so it has no effect")

    def _put(self, c, what, faces, kind, name=None) -> None:
        self.on.update(dict.fromkeys(faces, (kind, name)))
        self.report.converted(what, self._told(2, faces))

    def _outer(self, faces) -> set:
        return {k for k in faces if len(self.beside.get(k, ())) == 1}

    def _on_perfect_e(self, c, what, faces):
        self._put(c, what, faces, "pec")

    def _on_perfect_h(self, c, what, faces):
        """At the outside a magnetic wall. Within the model it takes away what was on the face before."""
        inner = faces - self._outer(faces)
        if any(k not in self.on for k in inner):
            raise HfssError("a magnetic wall within the model")
        for k in inner:
            del self.on[k]
        self._put(c, what, faces - inner, "pmc")

    def _on_radiation(self, c, what, faces):
        outer = self._outer(faces)
        if not outer:
            raise HfssError("its faces are not at the outside of the model")
        self.on.update(dict.fromkeys(outer, ("open", None)))
        self.report.changed(what, f"OpenEM's absorber begins there; {self._told(2, outer)}")

    def _lay(self, c, what, faces, name, p, kind="metal") -> None:
        """A conductor with a loss, or a resistive film, of these properties on faces."""
        if any(i in self.metal for k in faces for i in self.beside.get(k, ())):
            raise HfssError("it lies on the surface of a body of metal: give that body its material")
        name = name.lower()
        while self.materials.get(name, p) != p:
            name += f" ({c.name})"
        self.materials[name] = p
        self._put(c, what, faces, kind, name)

    def _on_finite_conductivity(self, c, what, faces):
        name = str(c.args.get("material") or c.name)
        sigma = c.args.get("conductivity", self.known.get(name.lower(), {}).get("conductivity"))
        if sigma is None:
            raise HfssError(f"the file does not say the conductivity of {name!r}")
        p = {"conductivity": self.values(sigma, "S/m")}
        if p["conductivity"] < comsol.METAL:
            raise HfssError("its faces are not made of a metal")
        if c.args.get("thickness") is not None:
            p["thickness"] = self.values.length(c.args["thickness"])
        self._lay(c, what, faces, name, p)

    def _on_impedance(self, c, what, faces):
        r, x = (self.values(c.args.get(k, 0), "ohm") for k in ("resistance", "reactance"))
        if x or r <= 0:
            raise HfssError("an impedance that is not a resistance")
        # within the model it lets a part of the field through, and at the outside there is nothing behind it
        outer = self._outer(faces)
        if faces - outer:
            self._lay(c, what, faces - outer, c.name, {"sheet_resistance": r}, "film")
        if outer:
            film = FILM / self.names(f"1{self.unit}").to("m")
            self._lay(c, what, outer, c.name,
                      {"conductivity": comsol._round(1 / (r * FILM), 9), "thickness": film})

    def _conductors(self) -> tuple:
        walls, flat = super()._conductors()
        films = {}
        for k, (kind, name) in self.on.items():
            if kind == "film" and k in self.cells.near:
                low, high = bodies.extent(self.shape, 2, [k])
                axis = bodies.flat_axis(low, high, self.near)
                at = None if axis is None else next((g[2] for g in films if g[:2] == (name, axis) and abs(
                    g[2] - low[axis]) <= self.near), float(low[axis]))
                films.setdefault((name, axis, at), set()).add(k)
        for (name, axis, _), faces in films.items():
            if axis is None:
                self.report.refused(f"impedance {name}", "a resistive film that is curved or slanted; "
                                    + self._told(2, faces))
                continue
            flat += [{"name": "film", **o, "material": name}
                     for o in bodies.sheets(self.shape, faces, axis, self.near)]
        return walls, flat

    def _fed(self, kind):
        def put(c, what, faces):
            self.on.update(dict.fromkeys(faces, (kind, c)))
            self.fed.append((c, what, faces))
        return put

    _on_rlc = property(lambda self: self._fed("element"))
    _on_lumped_port = property(lambda self: self._fed("port"))
    _on_wave_port = property(lambda self: self._fed("wave"))

    def _sides(self) -> None:
        # a port in an open side: the rest of that side is open as well, and so is every side with a port
        ends = [bodies.extent(self.shape, 2, faces) for c, _, faces in self.fed if c.kind == "wave port"]
        for k in [k for k, (kind, _) in self.on.items() if kind == "open"]:
            low, high = bodies.extent(self.shape, 2, [k])
            if any(max(abs(low[a] - b[0][a]), abs(high[a] - b[1][a])) <= self.near and b[1][a] - b[0][a]
                   <= self.near for b in ends for a in range(3)):
                self.on[k] = ("", None)
        super()._sides()

    def _light(self) -> None:
        """No light falls on it."""

    def _from_outside(self) -> None:
        """Nor any other wave."""

    def _gaps(self, todo: dict) -> list:
        """A port of HFSS is a flat sheet and goes around nothing."""
        return []

    def _called(self, i: int) -> str:
        return self.owner.get(i) or self.kind[i]

    def _told(self, dimension: int, which) -> str:
        """The middle and the size of what was found."""
        if not which:
            return "nothing"
        low, high = bodies.extent(self.shape, dimension, which)
        return f"middle {comsol._short((low + high) / 2)} size {comsol._short(high - low)}"

    # -- ports --------------------------------------------------------------------------------

    def _feeds(self) -> None:
        for c, what, faces in self.fed:
            try:
                if c.kind == "wave port":
                    self.ports += self._guide(c, faces)
                else:
                    p = self._gap(c, faces)
                    (self.ports if c.kind == "lumped port" else self.elements).append(p)
            except (comsol._Refused, HfssError, ExpressionError) as e:
                self.report.refused(what, f"{e}; {self._told(2, faces)}")
                continue
            if faces:
                self.report.converted(what, self._told(2, faces))
            else:
                self.report.changed(what, "a wire between two points has no thickness of its own and is as "
                                    "thin as the cells: the finer they are, the larger its inductance")
        self.driven = [p["name"] for p in self.ports]        # HFSS gives the whole matrix

    def _gap(self, c, faces) -> dict:
        """A lumped port or element: a rectangle between two conductors, or a wire where it has no face."""
        axis, low, high, turn = self._between(faces) if faces else self._wire(c.args["line"])
        out = {"name": c.name, "center": comsol._clean((low + high) / 2), "size": comsol._clean(high - low),
               "voltage_axis": "xyz"[axis]}
        line = c.args.get("line")
        if line is not None and not isinstance(line, str):
            way = self.values.point(line[1]) - self.values.point(line[0])
            if np.abs(np.delete(way, axis)).max() > 1e-6 * np.abs(way).max():
                raise HfssError(f"its line runs along {comsol._short(way)}, and its conductors lie along "
                                f"{'xyz'[axis]}")
            if way[axis] < 0 and c.kind == "lumped port":
                self.report.remark(f"the voltage of port {c.name} counts along -{'xyz'[axis]} in the design "
                                   f"and along +{'xyz'[axis]} here, which turns the sign of the S-parameters "
                                   "between it and the other ports")
        elif line is not None and line != "xyz"[axis]:
            raise HfssError(f"its line runs along {line}, and its conductors lie along {'xyz'[axis]}")
        if c.kind == "lumped port":
            return {**out, "impedance": self.values(c.args.get("impedance", 50), "ohm"),
                    **({"turn": turn} if turn else {})}
        if turn:
            raise HfssError("it does not lie across x, y or z")
        given = {k: self.values(c.args[k], u) for k, u in (("resistance", "ohm"), ("inductance", "H"),
                                                           ("capacitance", "F")) if c.args.get(k)}
        if not given:
            raise HfssError("it has no resistance, inductance or capacitance")
        return {**out, **given, **({"connection": "parallel"} if len(given) > 1 and c.args.get(
            "parallel", True) else {})}

    def _wire(self, line) -> tuple:
        ends = np.array([self.values.point(p) for p in line])
        low, high = ends.min(axis=0), ends.max(axis=0)
        long = np.flatnonzero(high - low > self.near)
        if len(long) != 1:
            raise HfssError("a wire that runs along no axis")
        led = {k for k, (kind, _) in self.on.items() if kind in ("pec", "metal")} | {
            k for k, d in self.beside.items() if any(i in self.metal for i in d)}
        for p in ends:
            if not any(self.solids.holds(self.shape, k, p, self.near) for k in led):
                raise HfssError(f"its end at {comsol._short(p)} lies on no conductor")
        return int(long[0]), low, high, 0

    def _guide(self, c, faces) -> list:
        """A wave port at the end of the model, one for each of its modes."""
        axis, low, high = self._flat(faces)
        side = next((s for s, at in ((0, self.low), (1, self.high))
                     if abs(low[axis] - at[axis]) <= self.near), None)
        if side is None:
            raise HfssError("a port inside the model, and a wave port has to lie at its end")
        modes, to = int(c.args.get("modes", 1)), self.values(c.args.get("impedance", 50), "ohm")
        ends = [self.values.point(p) for p in c.args.get("line") or () if not isinstance(c.args["line"], str)]
        if any(np.any(p < low - self.near) or np.any(p > high + self.near) for p in ends):
            raise HfssError("its line does not lie on it")
        if c.args.get("shift"):
            self.report.changed(f"wave port {c.name}", "HFSS refers its S-parameters to a plane that lies "
                                f"{c.args['shift']} within the model, and OpenEM to the port: their phases "
                                "differ")
        if names := c.args.get("terminals"):
            self.report.changed(f"wave port {c.name}", f"HFSS gives S-parameters between its terminals "
                                f"{', '.join(names)}, at {to:g} ohm each, and OpenEM those between the modes "
                                "of the port")
        elif c.args.get("renormalize"):
            self.report.changed(f"wave port {c.name}", f"HFSS refers its S-parameters to {to:g} ohm, and "
                                "OpenEM to the mode of the port itself: compare with \"Do Not Renormalize\"")
        out = {"type": "wave", "center": comsol._clean((low + high) / 2), "size": comsol._clean(high - low),
               "direction": "+-"[side], "impedance": to}
        return [{"name": c.name if modes == 1 else f"{c.name}:{m + 1}", **out, **({"mode": m} if m else {})}
                for m in range(modes)]
