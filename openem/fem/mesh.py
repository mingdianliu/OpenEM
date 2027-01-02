# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A mesh of tetrahedra for the objects of a simulation, made with Gmsh.

:func:`make` draws every structure as a solid or a surface, cuts all of them against each other and
against the domain, so that the elements of two neighbours share their faces, and decides for each
piece which structure holds there: the last one in ``sim.scene.sorted_structures``, as on the grid.

* Metals with a volume are left out of the mesh. Their surface is a conducting wall, perfect or with
  the surface impedance of the metal.
* Metals without a thickness are faces inside the mesh. Where such a sheet has an impedance, the
  mesh is opened along it, so that the currents on its two sides are independent of each other.
* An absorbing side gets a shell of perfectly matched layers outside the domain, as thick as half a
  wavelength. What meets the side of the domain goes on through the shell.
* With a symmetry only the upper half is meshed.
* What lies behind a wave port, over the size of the port and to the end of the domain, is left out: the
  port stands for it. Where the guide ends inside the domain, at a closed port, only a plate is.

The size of the elements follows the wavelength in each medium. Towards the sharp edges of metals
it shrinks to a part of the distance to the nearest other conductor or edge, and round surfaces get
a number of elements per turn.

Gmsh (https://gmsh.info, ``pip install gmsh``) is needed only here.
"""

from __future__ import annotations

import math
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace

import numpy as np

from openem.em.boundary import (AbsorbingEdge, ABCBoundary, BlochBoundary, PECBoundary, Periodic,
                                PMCBoundary)
from openem.em.constants import C_0
from openem.em.geometry import (Box, ClipOperation, Cylinder, GeometryArray, GeometryGroup, PolySlab, Sphere,
                                Transformed)
from openem.em.lumped import CoaxialLumpedResistor, LumpedElement
from openem.em.medium import LossyMetalMedium, PECMedium, PMCMedium
from openem.em.sheet import PEC2D, Medium2D
from openem.em.source import TFSF, PlaneWave
from openem.em.triangles import TriangleMesh
from openem.fem import extrude
from openem.fem.element import EDGES, rule, shape
from openem.fem.space import with_middles
from openem.ports import LumpedPort
from openem.scene import waves
from openem.scene.media import in_conductor, pec_point_sample_sim
from openem.waveports import WavePort

#: Elements per wavelength in a medium, by the order of the elements
PER_WAVELENGTH = {1: 15.0, 2: 6.0, 3: 3.0}
#: Elements across the distance from a sharp edge of a metal to what is next to it, at the edge
AT_EDGES = 2.0
#: The angle of a full turn that the field must have at an edge of a metal to count as sharp: above half,
#: and above what the field has at the edges of the flat pieces that stand for a round surface. At 210 degrees
#: it grows with the distance to the power -1/7, which needs no smaller elements
OPEN = math.radians(210)
#: Elements per full turn of a round surface
PER_TURN = 12
#: Points in each shape of a body at which the finished mesh is looked up, and how far they stay from its
#: surface, in the unit of the mesh: ten times the tolerance of the kernel
PROBES, AWAY = 100, 1e-6
#: A curved triangle whose corners and middles of sides lie on a round face leaves it by no more than the
#: first of these times s^3 / l^2, and by the second on average; s is how far the middles are off their
#: chords, l the lowest height of the triangle. The worst of 20 000 triangles on a rod, 1.0 and 0.5, and on a
#: ball, 4.3 and 2.1, with sides up to the radius
OFF_ROUND = 4.3, 2.1
#: How fast the elements grow away from an edge: length per length
GROWTH = 0.8
#: The matched layers: their thickness in wavelengths, and the least number of elements through them by
#: the order of the elements
SHELL, THROUGH = 0.5, {1: 4, 2: 4, 3: 2}
#: Least number of elements from one periodic side to the other: with fewer than three, two elements
#: could have the same corners once the sides are one
PER_PERIOD = 4
#: Tetrahedra of the mesh on which :func:`count` counts those of larger ones
COUNTED = 1e5
#: Threads that Gmsh takes for the curves and the surfaces: their number does not change the mesh
THREADS = 8
#: Held by whoever uses Gmsh
_GMSH = threading.RLock()
#: The largest extent of the domain in the unit of the mesh, and the size of what is rounded away
EXTENT, ROUNDING = 10.0, 1e-9
#: How thick a domain without extent along an axis is drawn, in the same unit, and how thick each layer of its
#: elements is then made, by the shortest edge in the plane. That does not change how far the fields are off
THICK, LAYER = 1.0, 1.0
#: How many times as many elements a wavelength gets where the domain is a line: what is read at a point there
#: has all the error of the field at it, which a plane takes the mean of
ON_A_LINE = 4
#: The part of a port that has to lie between two conductors, and of each of its ends along them. What is left
#: is room for corners that reach into a round conductor or past it
SEATED = 0.95
#: A cone that runs past its tip by less than this part of its largest radius ends there
TIP = 1e-5
#: The thickness of the plate on which a guide ends inside the domain, as a part of the shorter side of its
#: port
PLATE = 0.05
#: No element at such a tip is smaller than the smallest one elsewhere by more than this
AT_TIPS = 16
#: How many more times a mesh is made, with half the size where elements are folded over
AGAIN = 3
#: Gmsh's numbers of the two kinds of elements, (tetrahedra, triangles), by their order
KINDS = {1: (4, 2), 2: (11, 9)}


def library():
    """The module ``gmsh``, or an ImportError that says how to get it."""
    try:
        import gmsh
    except (ImportError, OSError) as err:
        raise ImportError("a mesh of tetrahedra needs Gmsh, which could not be loaded "
                          f"({err}): install it with  pip install gmsh") from err
    return gmsh


@dataclass
class Mesh:
    """Tetrahedra and triangles with what they belong to.

    Attributes:
        unit: um per unit of length of the mesh.
        centre: Point of the simulation (um) at the origin of the mesh.
        nodes: ``(n, 3)`` in the unit of the mesh.
        cells: Elements, ``(n, 10)`` nodes each: four corners and the middles of the edges, in the
            order of Gmsh.
        bodies: The number of each element's entry in ``volumes``.
        triangles: ``(n, 6)`` nodes of triangles on walls, sheets and ports.
        sides: The number of each triangle's entry in ``faces``.
        volumes: ``(medium, whether it is a matched layer)``.
        faces: What a face is: ``"pec"`` for perfect conductors, ``"wall"`` for the electric walls
            of the domain, ``"pmc"`` for magnetic ones of both kinds, ``"behind"`` for the wall behind the
            matched layers, ``("metal", medium)``, ``("film", medium)``, ``("port", name)``, ``("guide",
            name)`` for a wave port, ``("element", name)`` for a lumped element, or ``("periodic", axis)``.
        low, high, depth: The corners of the domain without the matched layers, and their
            thickness (0 for none), in the unit of the mesh.
        planes: Per axis, what stands at the centre plane when half of the domain is meshed
            (1 for a magnetic and -1 for an electric wall) and 0 otherwise.
        flat: The axes along which the simulation has no extent and the fields do not change: the mesh has one
            layer of elements there, or three between periodic sides.
        same: For every node its own number, or that of the node at the same place on the lower one of two
            periodic sides.
    """

    unit: float
    centre: np.ndarray
    nodes: np.ndarray
    cells: np.ndarray
    bodies: np.ndarray
    triangles: np.ndarray
    sides: np.ndarray
    volumes: list
    faces: list
    low: np.ndarray
    high: np.ndarray
    depth: float
    planes: tuple = (0, 0, 0)
    flat: tuple = ()
    same: np.ndarray | None = None
    shifted: np.ndarray | None = None

    def edge_lengths(self) -> tuple[float, float]:
        """The shortest and the longest edge in um."""
        lengths = _lengths(self.nodes, self.cells, self.flat)
        return float(lengths.min() * self.unit), float(lengths.max() * self.unit)

    def thickness(self) -> float:
        """What the power through the mesh has to be divided by, in um along every axis without extent, to be
        that per um."""
        return float(np.prod([(self.high - self.low)[a] * self.unit for a in self.flat]))

    def side(self, *kinds) -> np.ndarray:
        """The triangles whose entry in ``faces`` is one of these."""
        return self.triangles[np.isin(self.sides, [n for n, k in enumerate(self.faces) if k in kinds])]

    def inward(self, points) -> np.ndarray:
        """Points of the simulation (um) in the unit of the mesh."""
        return (np.asarray(points, dtype=np.float64) - self.centre) / self.unit


@dataclass(frozen=True)
class EndedPort(WavePort):
    """A wave port whose guide goes no further, as that of a closed one, for any of its modes."""


@dataclass(frozen=True)
class CoaxialPort:
    """A port on the ring between the two conductors of a coaxial line, for :func:`openem.fem.run`: a
    voltage source in series with ``impedance`` (ohm), spread over the ring as the current of the
    line is. At the end of a line whose own impedance it has, it takes up what arrives. The voltage is
    that of the inner conductor against the outer one. Lengths are in um.

    The ring lies across ``normal_axis`` (0, 1 or 2), inside the domain or on a side of it.
    """

    name: str
    center: tuple
    inner_diameter: float
    outer_diameter: float
    normal_axis: int
    impedance: float = 50.0

    def __post_init__(self) -> None:
        if not 0 < self.inner_diameter < self.outer_diameter:
            raise ValueError(f"port {self.name!r}: the diameters must be positive, the outer one larger")
        if self.normal_axis not in (0, 1, 2) or not self.impedance > 0:
            raise ValueError(f"port {self.name!r} needs a normal_axis of 0, 1 or 2 and a positive impedance")

    @property
    def geometry(self) -> ClipOperation:
        """The ring."""
        return CoaxialLumpedResistor(
            name=self.name, resistance=self.impedance, center=self.center, normal_axis=self.normal_axis,
            inner_diameter=self.inner_diameter, outer_diameter=self.outer_diameter).geometry


# --- media and sides -----------------------------------------------------------------------------

def kind(medium) -> str:
    """What becomes of a medium: ``"pec"``, ``"pmc"``, ``"metal"`` (a wall with an impedance), ``"film"`` (a
    conductivity of a surface) or ``"solid"``, which is meshed."""
    if isinstance(medium, PECMedium) or medium == PEC2D:
        return "pec"
    if isinstance(medium, PMCMedium):
        return "pmc"
    if isinstance(medium, LossyMetalMedium) and not medium.penetrable:
        return "metal"
    if isinstance(medium, Medium2D):
        return "film"
    return "solid"


def _lengths(nodes: np.ndarray, cells: np.ndarray, flat: tuple) -> np.ndarray:
    """The lengths of the edges of tetrahedra, without those along the axes ``flat``."""
    corner = np.delete(nodes, flat, axis=1)[cells[:, :4]]
    lengths = np.linalg.norm(corner[:, [0, 0, 0, 1, 1, 2]] - corner[:, [1, 2, 3, 2, 3, 3]], axis=2)
    return lengths[lengths > 0]


def without_extent(sim) -> tuple:
    """The axes along which a simulation has no extent: nothing changes along them."""
    return tuple(a for a in range(3) if sim.size[a] == 0)


def _usual(sim, order: int) -> float:
    """Elements per wavelength if nothing else is asked for."""
    return PER_WAVELENGTH[order] * (ON_A_LINE if len(without_extent(sim)) == 2 else 1)


def _along_flat(sim, axis: int) -> str:
    """What the two sides across an axis without extent are. A field along the axis is that between two
    electric walls, one across it that between two magnetic ones. Where both are there, or may be, as with
    the modes of a guide, they are periodic."""
    if sim.symmetry[axis]:
        raise NotImplementedError(f"the simulation has no extent along {'xyz'[axis]} and a symmetry there: "
                                  "openem.fem takes the direction of the field from the source, so leave the "
                                  "symmetry at 0")
    walls = [type(edge) for edge in sim.boundary_spec.to_list[axis]]
    for wall, name in ((PECBoundary, "pec"), (PMCBoundary, "pmc")):
        if walls == [wall, wall]:
            return name
    if not sim.sources or not all(isinstance(s, (PlaneWave, TFSF)) for s in sim.sources):
        return "periodic"
    for medium in sim.scene.mediums:
        if kind(medium) == "solid" and any(
                abs(complex(medium.eps_comp(a, b, sim.sources[0].source_time.freq0))) > 1e-12
                for a in range(3) for b in range(3) if (a == axis) != (b == axis)):
            return "periodic"
    shares = np.abs([waves.polarization(s)[axis] for s in sim.sources])
    return "pec" if np.all(shares > 1 - 1e-9) else "pmc" if np.all(shares < 1e-9) else "periodic"


def _sides(sim) -> list:
    """``[[minus, plus], ...]`` with ``"shell"``, ``"pec"``, ``"pmc"`` or ``"periodic"`` for each side."""
    out = []
    for a, edges in enumerate(sim.boundary_spec.to_list):
        if sim.size[a] == 0:
            out.append([_along_flat(sim, a)] * 2)
            continue
        axis, row = "xyz"[a], []
        for edge in edges:
            if isinstance(edge, (AbsorbingEdge, ABCBoundary)):
                row.append("shell")
            elif isinstance(edge, PECBoundary):
                row.append("pec")
            elif isinstance(edge, PMCBoundary):
                row.append("pmc")
            elif isinstance(edge, (Periodic, BlochBoundary)):
                row.append("periodic")
            else:
                raise NotImplementedError(
                    f"the {axis} axis has a {type(edge).__name__}: openem.fem takes absorbing and periodic "
                    "sides, and electric and magnetic walls; solve the others with openem.run")
        out.append(row)
    return out


def conducts(what) -> bool:
    """Whether a face, as in :attr:`Mesh.faces`, is the surface of a conductor."""
    return what in ("pec", "wall") or what[0] == "metal"


class Frame:
    """The domain in the unit of the mesh, whose origin is the centre of the domain.

    ``low`` and ``high`` are the corners of the domain (of its upper half along an axis with a
    symmetry), ``outer_low`` and ``outer_high`` those with the matched layers.
    """

    def __init__(self, sim, shell: float):
        self.flat = without_extent(sim)
        if len(self.flat) == 3:
            raise ValueError("the simulation has no extent along any axis")
        self.centre = np.array(sim.center, dtype=np.float64)
        self.unit = max(sim.size) / EXTENT
        half = np.array(sim.size, dtype=np.float64) / 2 / self.unit
        half[list(self.flat)] = THICK / 2
        self.sides = _sides(sim)
        self.planes = tuple(int(s) for s in sim.symmetry)
        self.low, self.high = np.round(-half, 9), np.round(half, 9)
        for axis, sign in enumerate(self.planes):
            if sign and "periodic" in self.sides[axis]:
                raise NotImplementedError(f"periodic sides and a symmetry along {'xyz'[axis]}: give magnetic "
                                          "walls for the symmetry 1 and electric ones for -1, which are the "
                                          "same then")
            if sign:
                self.low[axis] = 0.0
                self.sides[axis][0] = "pmc" if sign > 0 else "pec"
        depth = round(shell / self.unit, 9)
        add = np.array([[depth * (s == "shell") for s in row] for row in self.sides])
        self.outer_low, self.outer_high = self.low - add[:, 0], self.high + add[:, 1]
        self.depth = depth if add.any() else 0.0
        #: the shortest distance between two periodic sides
        self.period = min([w for a, w in enumerate(self.high - self.low)
                           if "periodic" in self.sides[a] and a not in self.flat], default=math.inf)
        self.beyond = 0.05 * float(np.max(self.outer_high - self.outer_low))

    def length(self, value: float) -> float:
        return round(float(value) / self.unit, 9)

    def point(self, p) -> np.ndarray:
        """A point in um; an infinite coordinate stays infinite."""
        return np.round((np.asarray(p, dtype=np.float64) - self.centre) / self.unit, 9)

    def stretch(self, low: float, high: float, axis: int) -> tuple[float, float]:
        """An extent along an axis: an end at or beyond a side of the domain goes on through the
        matched layers, and past them, so that it leaves no face there."""
        if high >= self.high[axis] - ROUNDING:
            high = float(self.outer_high[axis]) + self.beyond
        if low <= self.low[axis] + ROUNDING:
            low = float(self.outer_low[axis]) - self.beyond
        return low, high


# --- drawing -------------------------------------------------------------------------------------

class Draw:
    """Draws the shapes of :mod:`openem.em` with the kernel OpenCASCADE of Gmsh.

    Calling it with a shape gives ``[(dimension, number), ...]``, 3 for solids and 2 for surfaces. With
    ``joined`` the solids that a body is put together from are made one before it is cut with the others.
    """

    def __init__(self, gmsh, frame: Frame, joined: bool = False):
        self.occ, self.frame, self.joined = gmsh.model.occ, frame, joined
        self.free = False                  # inside a Transformed: in its own frame, not stretched

    def __call__(self, shape) -> list:
        for cls, draw in ((Box, self._box), (Sphere, self._sphere), (Cylinder, self._cylinder),
                          (PolySlab, self._slab), (GeometryGroup, self._group),
                          (GeometryArray, self._array), (ClipOperation, self._clip),
                          (Transformed, self._moved), (TriangleMesh, self._triangles)):
            if type(shape) is cls:
                return draw(shape)
        raise NotImplementedError(f"openem.fem cannot draw a {type(shape).__name__} yet: give the "
                                  "shape as boxes, spheres, cylinders, polygon slabs or a TriangleMesh")

    def section(self, drawn: list) -> list:
        """What the plane of a domain without extent along an axis cuts out of the parts ``drawn`` of a shape,
        or its line where there are two such axes, drawn out along the axis."""
        flat, beyond = self.frame.flat, self.frame.beyond
        if not flat or not drawn:
            return drawn
        low, high = self.frame.outer_low - 2 * beyond, self.frame.outer_high + 2 * beyond
        low[list(flat)] = high[list(flat)] = 0.0
        if len(flat) == 1:
            tool = 2, self.rectangle(low, high, flat[0])
        else:
            tool = 1, self.occ.addLine(*(self.occ.addPoint(*p) for p in (low, high)))
        least = max(d for d, _ in drawn) - len(flat)
        cut = [part for part in self.occ.intersect(drawn, [tool])[0] if part[0] >= least]
        for a in flat:
            way = (self.frame.high[a] + beyond) * np.eye(3)[a]
            self.occ.translate(cut, *-way)
            cut = [next(new for new in self.occ.extrude([(d, n)], *(2 * way)) if new[0] == d + 1)
                   for d, n in cut]
        return cut

    def _span(self, low, high, axis) -> tuple[float, float]:
        if self.free:
            if math.isinf(low) or math.isinf(high):
                raise ValueError("a shape of infinite extent cannot be transformed: give it a finite size "
                                 "that reaches well outside the simulation")
            return low, high
        return self.frame.stretch(low, high, axis)

    def _box(self, box) -> list:
        low, high = (self.frame.point(p) for p in box.bounds)
        flat = [a for a in range(3) if not high[a] - low[a] > ROUNDING]
        if len(flat) > 1:
            raise NotImplementedError("openem.fem cannot draw a wire without a thickness (a Box with "
                                      "two sizes of zero): give it a width, as a flat strip or a cylinder")
        for a in range(3):
            if a not in flat:
                low[a], high[a] = self._span(low[a], high[a], a)
        if not flat:
            return [(3, self.occ.addBox(*low, *(high - low)))]
        return [(2, self.rectangle(low, high, flat[0]))]

    def rectangle(self, low, high, axis: int) -> int:
        """The flat surface across an axis between two corners in the unit of the mesh."""
        p, q = (a for a in range(3) if a != axis)
        corners = np.tile(low, (4, 1))
        corners[1:3, p], corners[2:4, q] = high[p], high[q]
        return self._surface(corners)

    def _surface(self, corners, arcs=None) -> int:
        """A flat surface with straight edges, or arcs through the points ``arcs`` (None: straight)."""
        occ = self.occ
        points = [occ.addPoint(*c) for c in corners]
        lines = []
        for i, a in enumerate(points):
            b = points[(i + 1) % len(points)]
            if arcs is None or arcs[i] is None:
                lines.append(occ.addLine(a, b))
            else:
                lines.append(occ.addCircleArc(a, occ.addPoint(*arcs[i]), b, center=False))
        return occ.addPlaneSurface([occ.addWire(lines)])

    def _sphere(self, sphere) -> list:
        return [(3, self.occ.addSphere(*self.frame.point(sphere.center), self.frame.length(sphere.radius)))]

    def _cylinder(self, c) -> list:
        axis, unit = c.axis, np.eye(3)[c.axis]
        centre = self.frame.point(c.center)
        half = c.length / 2 / self.frame.unit
        low, high = np.round([centre[axis] - half, centre[axis] + half], 9)
        if not high - low > ROUNDING:
            r = self.frame.length(c.radius)
            return [(2, self.occ.addDisk(*centre, r, r, zAxis=unit))]
        if c.sidewall_angle:
            ends = [self.frame.length(r) for r in (c.radius_bottom, c.radius_top)]
            ends = [0.0 if abs(r) < TIP * max(ends) else r for r in ends]
            if min(ends) < 0:
                raise NotImplementedError("a Cylinder whose slanted wall ends in a tip inside its length: "
                                          "make it shorter, so that it ends at the tip")
            centre[axis] = low
            return [(3, self.occ.addCone(*centre, *(unit * (high - low)), *ends))]
        low, high = self._span(low, high, axis)
        centre[axis] = low
        return [(3, self.occ.addCylinder(*centre, *(unit * (high - low)), self.frame.length(c.radius)))]

    def _slab(self, slab) -> list:
        axis = slab.axis
        p, q = (a for a in range(3) if a != axis)

        def at(polygon, level) -> np.ndarray:
            out = np.full((len(polygon), 3), level)
            for a, values in zip((p, q), np.asarray(polygon).T):
                out[:, a] = np.round((values - self.frame.centre[a]) / self.frame.unit, 9)
            return out

        low, high = np.round((np.array(slab.slab_bounds) - self.frame.centre[axis]) / self.frame.unit, 9)
        if slab.sidewall_angle:
            wires = []
            for polygon, level in ((slab.base_polygon, low), (slab.top_polygon, high)):
                points = [self.occ.addPoint(*c) for c in at(polygon, level)]
                wires.append(self.occ.addWire([self.occ.addLine(a, b) for a, b
                                               in zip(points, points[1:] + points[:1])]))
            return [d for d in self.occ.addThruSections(wires, makeRuled=True) if d[0] == 3]
        flat = not high - low > ROUNDING
        if not flat:
            low, high = self._span(low, high, axis)
        arcs = None
        corners = slab.reference_polygon
        if slab.bulges is not None and any(slab.bulges):
            corners = slab.vertices
            ahead = np.roll(corners, -1, axis=0)
            # the point in the middle of an arc lies beside the chord by half of it times the bulge
            middle = (corners + ahead) / 2 + np.array(slab.bulges)[:, None] / 2 * np.stack(
                [(ahead - corners)[:, 1], -(ahead - corners)[:, 0]], axis=1)
            arcs = [m if b else None for m, b in zip(at(middle, low), slab.bulges)]
        face = self._surface(at(corners, low), arcs)
        if flat:
            return [(2, face)]
        made = self.occ.extrude([(2, face)], *(np.eye(3)[axis] * (high - low)))
        return [d for d in made if d[0] == 3]

    def _group(self, group) -> list:
        return self._one([d for part in group.geometries for d in self(part)])

    def _one(self, parts: list) -> list:
        solids = [d for d in parts if d[0] == 3]
        if not self.joined or len(solids) < 2:
            return parts
        return [d for d in parts if d[0] == 2] + self.occ.fuse(solids[:1], solids[1:])[0]

    def _array(self, array) -> list:
        return self._group(array._geometry_group)

    def _clip(self, clip) -> list:
        a, b = self(clip.geometry_a), self(clip.geometry_b)
        if clip.operation == "union":
            return self._one(a + b)
        if clip.operation == "intersection":
            return self.occ.intersect(a, b)[0]
        if clip.operation == "difference":
            return self.occ.cut(a, b)[0]
        first = self.occ.cut(a, b, removeObject=False, removeTool=False)[0]
        return first + self.occ.cut(b, a)[0]

    def _moved(self, moved) -> list:
        before, self.free = self.free, True
        try:
            shapes = self(moved.geometry)
        finally:
            self.free = before
        # x -> L x + t in um, where the unit of the mesh is u and its origin c: X = (x - c) / u
        linear, c = moved.transform[:3, :3], self.frame.centre
        shift = (linear @ c + moved.transform[:3, 3] - c) / self.frame.unit
        size = abs(np.linalg.det(linear)) ** (1 / 3)
        turn = linear / size
        if not np.allclose(turn @ turn.T, np.eye(3), atol=1e-9):
            matrix = np.eye(4)
            matrix[:3, :3], matrix[:3, 3] = linear, shift
            self.occ.affineTransform(shapes, list(matrix.ravel()))
            return shapes
        if abs(size - 1) > 1e-12:
            self.occ.dilate(shapes, 0, 0, 0, size, size, size)
        if np.linalg.det(turn) < 0:        # a mirror in the plane x = 0 and a turn
            self.occ.mirror(shapes, 1, 0, 0, 0)
            turn = turn @ np.diag([-1.0, 1.0, 1.0])
        angle = math.acos(min(1.0, max(-1.0, (np.trace(turn) - 1) / 2)))
        if angle > 1e-12:
            values, vectors = np.linalg.eigh((turn + turn.T) / 2)
            about = vectors[:, np.argmax(values)]
            # the sense of the turn, seen on the part of the matrix that changes sign with it
            odd = np.array([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]])
            self.occ.rotate(shapes, 0, 0, 0, *about, angle if odd @ about >= 0 else -angle)
        self.occ.translate(shapes, *np.round(shift, 9))
        return shapes

    def _triangles(self, mesh) -> list:
        if len(mesh.triangles) > 5000:
            raise NotImplementedError(f"a TriangleMesh of {len(mesh.triangles)} triangles: openem.fem "
                                      "draws at most 5000; give the shape with fewer of them")
        corners, number = np.unique(self.frame.point(mesh.triangles.reshape(-1, 3)), axis=0,
                                    return_inverse=True)
        occ, lines = self.occ, {}
        points = [occ.addPoint(*c) for c in corners]
        faces = []
        for tri in number.reshape(-1, 3):
            if len(set(tri)) < 3:
                continue
            loop = []
            for a, b in zip(tri, np.roll(tri, -1)):
                key = (min(a, b), max(a, b))
                if key not in lines:
                    lines[key] = occ.addLine(points[key[0]], points[key[1]])
                loop.append(lines[key])
            faces.append(occ.addPlaneSurface([occ.addWire(loop)]))
        return [(3, occ.addVolume([occ.addSurfaceLoop(faces, sewing=True)]))]


# --- pieces --------------------------------------------------------------------------------------

@dataclass
class _Pieces:
    """What the cutting gives: numbers of the solids and faces that are meshed, and what they are."""

    volumes: dict                 # solid: (medium, in the matched layers)
    faces: dict                   # face: as in Mesh.faces
    sheets: set                   # faces of metals without a thickness
    of: dict                      # name of a structure: {(dimension, number)}
    who: dict                     # (dimension, number): what the body is called that the piece belongs to
    ends: set                     # the faces at the two ends of the axes without extent
    sharp: list | None = None     # what _sharp_edges found


def _cut(gmsh, sim, frame: Frame, ports, joined: bool) -> _Pieces:
    """Draw everything, cut it, and remove what is not meshed. ``joined``: see :class:`Draw`."""
    occ, model = gmsh.model.occ, gmsh.model
    draw = Draw(gmsh, frame, joined)
    structures = [s for s in sim.scene.sorted_structures]
    inner = (3, occ.addBox(*frame.low, *(frame.high - frame.low)))
    inputs, owner = [inner], ["inner"]
    if frame.depth:
        inputs.append((3, occ.addBox(*frame.outer_low, *(frame.outer_high - frame.outer_low))))
        owner.append("outer")
    for i, s in enumerate(structures):
        what = kind(s.medium)
        drawn = draw.section(draw(s.geometry))
        flat = [d for d in drawn if d[0] == 2]
        if flat and what == "solid":       # a layer without a thickness does nothing to the fields
            occ.remove(flat, recursive=True)
            drawn = [d for d in drawn if d[0] == 3]
        if flat and what == "pmc":
            raise NotImplementedError("openem.fem takes no magnetic conductor without a thickness: "
                                      "give it one")
        inputs += drawn
        owner += [i] * len(drawn)
    for p in ports:
        face = _face(p, frame)
        if getattr(p, "turn", 0):
            face = Box(size=face.size).rotated(math.radians(p.turn), p.voltage_axis).translated(*face.center)
        if isinstance(p, WavePort):
            low, high = _behind(p, face, frame)
            if high[p.axis] - low[p.axis] > ROUNDING:
                inputs.append((3, occ.addBox(*low, *(high - low))))
                owner.append("left out")
            low[p.axis] = high[p.axis] = frame.point(p.center)[p.axis]
            inputs.append((2, draw.rectangle(low, high, p.axis)))
        else:
            inputs += draw(face)
        owner.append(p)
    _, kids = occ.fragment(inputs[:1], inputs[1:])
    occ.synchronize()

    holds, sheet, port = {}, {}, {}
    inside, domain, gone = set(kids[0]), set(), set()
    of = {}
    for what, parts in zip(owner, kids):
        if what in ("inner", "outer"):
            domain |= set(parts)
            continue
        if what == "left out":
            gone |= {n for _, n in parts}
            continue
        for d, n in parts:
            if not isinstance(what, int):
                name = port.setdefault(n, _key(what))
                if isinstance(what, WavePort) and name[0] == "guide" and name[1] != what.name:
                    raise NotImplementedError(f"wave ports {name[1]!r} and {what.name!r} share a part of "
                                              "their planes: openem.fem takes two on one plane if they have "
                                              "the same center, size and direction")
            else:
                (holds if d == 3 else sheet)[n] = what
                if structures[what].name:
                    of.setdefault(structures[what].name, set()).add((d, n))
    media = [s.medium for s in structures]
    kinds = [kind(m) for m in media]
    calls = [_called(sim, s) for s in structures]

    neighbours, buried = {}, set()
    for d, v in model.getEntities(3):
        if (d, v) in domain:
            embedded = {n for e, n in model.mesh.getEmbedded(3, v) if e == 2}
            buried |= embedded
            for f in set(model.getAdjacencies(3, v)[1]) | embedded:
                neighbours.setdefault(int(f), []).append(v)

    owners = {(3, v): holds[v] for _, v in domain if v in holds} | {
        (2, f): sheet[f] for f in neighbours if f in sheet}

    volumes, faces, sheets = {}, {}, set()
    for d, v in domain:
        if v not in gone and (v not in holds or kinds[holds[v]] == "solid"):
            volumes[v] = (media[holds[v]] if v in holds else sim.medium, (d, v) not in inside)
    for f, around in neighbours.items():
        meshed = [v for v in around if v in volumes]
        if not meshed:
            continue
        in_shell = all(volumes[v][1] for v in meshed)
        metal = [holds[v] for v in around if v in holds and kinds[holds[v]] != "solid"]
        film = None
        if f in sheet and any(holds.get(v, -1) < sheet[f] for v in around):
            if kinds[sheet[f]] == "film":
                film = ("film", media[sheet[f]])
            else:
                metal.append(sheet[f])
                sheets.add(f)
        if metal:
            top = max(metal)
            if kinds[top] == "pmc":
                faces[f] = "pmc"
            elif in_shell:                 # a matched layer has no place for the loss of a wall
                faces[f] = "wall"
            else:
                faces[f] = ("metal", media[top]) if kinds[top] == "metal" else "pec"
        elif film and (f in port or in_shell or len(around) == 1 and f not in buried):
            raise NotImplementedError(
                "openem.fem takes a film of a Medium2D inside the domain only: one lies " + (
                    f"on {port[f][0]} {port[f][1]!r}" if f in port else "in a matched layer, beyond an "
                    "absorbing side: end it before that" if in_shell else
                    "on a side of the domain or on a plane of symmetry"))
        elif film:
            faces[f] = film
        elif f in port:
            faces[f] = port[f]
        elif any(v in gone for v in around):
            faces[f] = "wall"
        elif len(around) == 1 and f not in buried:
            faces[f] = _wall(model, f, frame)
    for p in ports:
        mine = [f for f in neighbours if port.get(f) == _key(p)]
        free = [f for f in mine if faces.get(f) == _key(p)]
        if not free and not any(f in faces for f in mine):
            raise ValueError(f"port {p.name!r} lies outside the domain or inside a conductor")
        if not isinstance(p, WavePort) and sum(occ.getMass(2, f) for f in free) < SEATED * sum(
                occ.getMass(2, f) for f in mine):
            raise ValueError(f"{_key(p)[0]} {p.name!r} lies on a conductor, which shorts it: it must "
                             "span the gap between two conductors")
    if sheets and any("periodic" in row for row in frame.sides) and any(
            faces[f][0] == "metal" for f in sheets):
        raise NotImplementedError("openem.fem takes no lossy metal without a thickness between periodic "
                                  "sides: give it one")
    films, guides = ({c for f, k in faces.items() if k[0] == what for c in _curves(model, f)}
                     for what in ("film", "guide"))
    if films & guides:
        raise NotImplementedError("openem.fem takes no film of a Medium2D through the cross-section of a "
                                  "wave port: end it before the port, or give it a thickness")
    # what is not meshed goes, and with it the faces, curves and points nothing else needs
    occ.remove([e for e in model.getEntities(3) if e[1] not in volumes], recursive=True)
    occ.remove([e for e in occ.getEntities(2) if e[1] not in neighbours or e[1] not in faces
                and not any(v in volumes for v in neighbours[e[1]])], recursive=True)
    occ.synchronize()
    ends = {f for f in faces if any(extrude.lies(model, (2, f), a, side[a]) for a in frame.flat
                                    for side in (frame.low, frame.high))}
    return _Pieces(volumes, faces, sheets, of, {piece: calls[i] for piece, i in owners.items()}, ends)


def _curves(model, face: int) -> set:
    """The curves around a face and those that lie in it."""
    return {int(c) for c in model.getAdjacencies(2, face)[1]} | {
        n for d, n in model.mesh.getEmbedded(2, face) if d == 1}


def _key(port) -> tuple:
    """What the face of a port or of a lumped element is called in :attr:`Mesh.faces`."""
    return ("element" if isinstance(port, LumpedElement) else
            "guide" if isinstance(port, WavePort) else "port"), port.name


def planes(ports) -> list[list]:
    """The ports, with the wave ports on one and the same plane as one entry."""
    found = {}
    for p in ports:
        found.setdefault((p.center, p.size, p.direction) if isinstance(p, WavePort) else p.name, []).append(p)
    return list(found.values())


def with_width(part, sim):
    """A lumped port or element that is drawn as a line as a strip, which a current along a surface needs:
    a quarter of its length wide, or less where the conductors at its ends are narrower, and turned to the
    side on which they are wide enough."""
    if isinstance(part, (WavePort, CoaxialPort, CoaxialLumpedResistor)) or np.count_nonzero(part.size) != 1:
        return part
    along = part.voltage_axis
    metals, length = pec_point_sample_sim(sim), part.size[along]
    best = (0, None)
    for width in length / np.array([4.0, 8.0, 16.0, 32.0]):
        for side in ((along + 1) % 3, (along + 2) % 3):
            at = np.array(part.center) + [np.eye(3)[along] * a + np.eye(3)[side] * b for a in (
                -length / 2, length / 2) for b in (-width / 2, width / 2)]
            touch = np.count_nonzero(in_conductor(metals, list(at.T)))
            if best[1] is None or touch > best[0]:
                best = touch, tuple(width if a == side else s for a, s in enumerate(part.size))
        if best[0] == 4:
            break
    if isinstance(part, LumpedPort):
        return replace(part, size=best[1])
    return part.updated_copy(size=best[1])


def _face(port, frame: Frame):
    """The face of a port or a lumped element, half of it where a plane of symmetry runs through it."""
    if isinstance(port, (CoaxialPort, CoaxialLumpedResistor)):
        for a, sign in enumerate(frame.planes):
            off = abs(port.center[a] - frame.centre[a])
            if sign and 1e-9 * port.outer_diameter < off and (
                    a == port.normal_axis or off < port.outer_diameter / 2):
                raise ValueError(f"{_key(port)[0]} {port.name!r} crosses the plane of symmetry without being "
                                 "symmetric")
        return port.geometry               # what lies beyond the plane is not meshed
    if frame.flat and not isinstance(port, WavePort):
        raise NotImplementedError(f"{_key(port)[0]} {port.name!r}: in a domain without extent along an axis "
                                  "openem.fem takes wave ports and mode sources only")
    size = [math.inf if a in frame.flat else s for a, s in enumerate(port.size)]
    flat = [a for a in range(3) if size[a] == 0]
    if len(flat) != 1:
        raise NotImplementedError(f"{_key(port)[0]} {port.name!r} has the size {tuple(port.size)}: for "
                                  "openem.fem it is a flat rectangle, with one size of zero across its "
                                  "voltage_axis")
    box = Box(center=port.center, size=size)
    low, high = (np.array(b) for b in box.bounds)
    for a, sign in enumerate(frame.planes):
        if sign and low[a] < frame.centre[a]:
            if abs(port.center[a] - frame.centre[a]) > 1e-9 * max(port.size) and high[a] > frame.centre[a]:
                raise ValueError(f"{_key(port)[0]} {port.name!r} crosses the plane of symmetry without being "
                                 "symmetric")
            low[a] = frame.centre[a]
    return Box.from_bounds(low, high)


def _behind(port: WavePort, face: Box, frame: Frame) -> tuple[np.ndarray, np.ndarray]:
    """The corners of the box behind a wave port with the rectangle ``face``: through the matched layers, or
    of the plate on which its guide ends."""
    low, high = (np.clip(frame.point(b), frame.low, frame.high) for b in face.bounds)
    thick = math.inf
    if port.closed or isinstance(port, EndedPort):
        thick = PLATE * min(x for a, x in enumerate(high - low) if a != port.axis and a not in frame.flat)
    if port.direction == "+":
        low[port.axis] = max(frame.outer_low[port.axis], low[port.axis] - thick)
    else:
        high[port.axis] = min(frame.outer_high[port.axis], high[port.axis] + thick)
    return low, high


def _wall(model, face: int, frame: Frame):
    """What the outermost face ``face`` is, from the side of the box it lies on."""
    box = np.array(model.getBoundingBox(2, face)).reshape(2, 3)
    for side, ends in enumerate((frame.outer_low, frame.outer_high)):
        for a in range(3):
            if np.all(np.abs(box[:, a] - ends[a]) < 1e-5):
                what = frame.sides[a][side]
                return {"shell": "behind", "pec": "wall", "pmc": "pmc", "periodic": ("periodic", a)}[what]
    raise RuntimeError("a face at the outside of the mesh lies on none of the walls of the domain")


# --- the size of the elements --------------------------------------------------------------------

def _sharp_edges(model, pieces: _Pieces) -> list:
    """Curves at which the field of a metal grows without bound: rims of sheets and edges where the
    metal fills less than half of the surroundings. Each as ``(curve, points, directions)``."""
    if pieces.sharp is not None:
        return pieces.sharp
    metals = {f for f, k in pieces.faces.items() if k == "pec" or k[0] == "metal"}
    hull = {f for f, k in pieces.faces.items()
            if k in ("wall", "pmc", "behind") or k[0] in ("periodic", "guide")}
    by_curve, sides = {}, dict.fromkeys(pieces.sheets, 0)
    for f in metals | hull:
        for c in model.getAdjacencies(2, f)[1]:
            by_curve.setdefault(int(c), []).append(f)
    out = []
    for c, faces in by_curve.items():
        mine = [f for f in faces if f in metals]
        if not mine or len(mine) < len(faces):            # it ends at a wall of the domain
            continue
        low, high = (v[0] for v in model.getParametrizationBounds(1, c))
        at = low + (high - low) * np.array([0.03, 0.25, 0.5, 0.75, 0.97])
        points = np.array(model.getValue(1, c, at)).reshape(-1, 3)
        along = np.array(model.getDerivative(1, c, at)).reshape(-1, 3)
        length = np.linalg.norm(along, axis=1, keepdims=True)
        if np.min(length) * (high - low) < ROUNDING:             # a point, such as the pole of a ball
            continue
        along = along / length
        if len(mine) > 1 and not _opens_up(model, c, mine, sides, points[2], along[2], at[2]):
            continue
        out.append((c, points, along))
    pieces.sharp = out
    return out


def _meshed_side(model, face: int, place, far: float) -> int:
    """The side of a face of a solid conductor on which there are elements, by steps of ``far`` and less from
    a point in it, given by its two parameters: 1 where its normal points, -1 on the other, or 0 where it
    cannot be told."""
    volume, point = model.getAdjacencies(2, face)[0][0], np.array(model.getValue(2, face, place))
    normal = np.array(model.getNormal(face, place))
    for _ in range(8):                                       # nearer, where the body is thin there
        inside = [bool(model.isInside(3, volume, list(point + step * normal))) for step in (far, -far)]
        if inside[0] != inside[1]:
            return 1 if inside[0] else -1
        far /= 4
    return 0


def _opens_up(model, curve, faces, sides: dict, point, along, at) -> bool:
    """Whether the field has an angle of more than :data:`OPEN` to itself around a curve between the
    conductors ``faces``. ``sides`` keeps what :func:`_meshed_side` says of a face, and 0 for sheets, with the
    field on both."""
    first = np.cross(along, np.eye(3)[np.argmin(np.abs(along))])
    first /= np.linalg.norm(first)
    second = np.cross(along, first)
    reach = 1e-3 * max(model.occ.getMass(1, curve), 1e-3)
    around = []
    for f in faces:
        normal = np.array(model.getNormal(f, model.reparametrizeOnSurface(1, curve, [at], f)))
        # the way from the curve into the face
        into = np.cross(normal, along)
        near = np.array([point + reach * into, point - reach * into])
        place = np.array(model.getClosestPoint(2, f, near.ravel())[1]).reshape(2, -1)
        there = bool(model.isInside(2, f, list(place[0]), parametric=True))
        into = into if there else -into
        if f not in sides:
            sides[f] = _meshed_side(model, f, list(place[0 if there else 1]), reach / 2)
        turned = np.cross(along, into)                    # where a turn around the curve leads from there
        angle = np.arctan2(into @ second, into @ first) % (2 * np.pi)
        around.append((angle, sides[f] * (normal @ turned) >= 0))
    around.sort()
    ends = [angle for angle, _ in around[1:]] + [around[0][0] + 2 * np.pi]
    return max((end - angle for (angle, meshed), end in zip(around, ends) if meshed), default=0.0) > OPEN


def _to_segments(p, a, b) -> tuple[np.ndarray, np.ndarray]:
    """Nearest points on the segments ``a``-``b`` ``(m, 3)`` to the points ``p`` ``(n, 3)``: the
    vectors that lead there ``(n, m, 3)`` and their lengths."""
    d = b - a
    t = np.einsum("nmk,mk->nm", p[:, None] - a[None], d) / np.maximum(np.einsum("mk,mk->m", d, d), 1e-300)
    to = a[None] + np.clip(t, 0, 1)[..., None] * d[None] - p[:, None]
    return to, np.linalg.norm(to, axis=2)


def _segments(model, curve: int) -> np.ndarray:
    """A curve as straight pieces ``(n, 2, 3)``."""
    low, high = (v[0] for v in model.getParametrizationBounds(1, curve))
    count = 2 if model.getType(1, curve) == "Line" else 25
    line = np.array(model.getValue(1, curve, np.linspace(low, high, count))).reshape(-1, 3)
    return np.stack([line[:-1], line[1:]], axis=1)


def _clearance(model, edges, pieces: _Pieces) -> list:
    """For every sharp edge, the distance from it to the nearest other edge across from it or to the
    nearest conductor it does not touch: the length over which the field at the edge changes."""
    if not edges:
        return []

    def across(to, along) -> np.ndarray:
        """Lengths of the vectors ``to``, infinite where they run along the edge or to itself."""
        far = np.linalg.norm(to, axis=-1)
        return np.where((np.abs(np.sum(to * along, axis=-1)) < 0.35 * far) & (far > 1e-6), far, np.inf)

    at = np.concatenate([points for _, points, _ in edges])
    along = np.concatenate([a for _, _, a in edges])
    edge = np.repeat(np.arange(len(edges)), [len(points) for _, points, _ in edges])
    best = np.full(len(at), np.inf)
    for n, (c, _, _) in enumerate(edges):
        parts = _segments(model, c)
        use = edge != n
        to = _to_segments(at[use], parts[:, 0], parts[:, 1])[0]
        best[use] = np.minimum(best[use], across(to, along[use][:, None]).min(axis=1, initial=np.inf))

    def corners(curves) -> set:
        return {int(p) for c in curves for p in model.getAdjacencies(1, c)[1]}

    own = [corners([c]) for c, _, _ in edges]
    for f, k in pieces.faces.items():
        if not conducts(k) or f in pieces.ends:
            continue
        # a conductor the edge touches, if only at its end, is not across from it
        curves = _curves(model, f)
        reached = corners(curves) | {n for d, n in model.mesh.getEmbedded(2, f) if d == 0}
        box = np.array(model.getBoundingBox(2, f)).reshape(2, 3)
        far = np.linalg.norm(np.maximum(0, np.maximum(box[0] - at, at - box[1])), axis=1)
        use = np.nonzero(np.array([not reached & mine for mine in own])[edge] & (far < best))[0]
        if not len(use):
            continue
        # the nearest point lies within the face or on the curves around it
        for parts in (_segments(model, c) for c in curves):
            to = _to_segments(at[use], parts[:, 0], parts[:, 1])[0]
            best[use] = np.minimum(best[use], across(to, along[use][:, None]).min(axis=1))
        below, place = (np.array(v).reshape(len(use), -1)
                        for v in model.getClosestPoint(2, f, at[use].ravel()))
        far = across(below - at[use], along[use])
        for i in np.nonzero(far < best[use])[0]:
            if model.isInside(2, f, list(place[i]), parametric=True):
                best[use[i]] = far[i]
    return [float(best[edge == n].min()) for n in range(len(edges))]


def _set_sizes(gmsh, frame: Frame, pieces: _Pieces, freqs, per_wavelength, through, density, sizes,
               at_edges, finest, limit) -> float:
    """Size fields of Gmsh: the smallest of all holds. Returns about how many tetrahedra the volumes need by
    the wavelength alone."""
    if not density > 0:
        raise ValueError(f"density must be positive, not {density}")
    model, fields = gmsh.model, []
    add = model.mesh.field

    def constant(value, volumes=(), faces=()):
        n = add.add("Constant")
        add.setNumber(n, "VIn", value)
        add.setNumber(n, "VOut", 1e22)
        add.setNumbers(n, "VolumesList", list(volumes))
        add.setNumbers(n, "SurfacesList", list(faces))
        fields.append(n)

    def filled(volumes, size) -> float:
        """About how many tetrahedra of a size fill some volumes: 3 on a triangle in every layer and 6 on a
        line."""
        drawn, axes = sum(model.occ.getMass(3, v) for v in volumes), frame.flat
        each = (8.5, 2.3 * 3, 6)[len(axes)] * math.prod(extrude.layers(frame, a) for a in axes)
        return drawn / THICK ** len(axes) / size ** (3 - len(axes)) * each

    groups = {}
    for v, key in pieces.volumes.items():
        groups.setdefault(key, []).append(v)
    expected = 0.0
    largest, smallest = 0.0, math.inf
    for (medium, shell), volumes in groups.items():
        size = frame.length(min(C_0 / f / max(index_of(medium, f), 1e-3) for f in freqs)) / (
            per_wavelength) / density
        if shell:
            size = min(size, frame.depth / through / density)
        size = min(size, frame.period / PER_PERIOD)
        largest, smallest = max(largest, size), min(smallest, size)
        constant(size, volumes)
        expected += filled(volumes, size)
    for name, value in (sizes or {}).items():
        if name not in pieces.of:
            raise ValueError(f"sizes names {name!r}, but no structure is called that")
        value = frame.length(value) / density
        smallest = min(smallest, value)
        solids = [n for d, n in pieces.of[name] if d == 3 and n in pieces.volumes]
        constant(value, solids, [n for d, n in pieces.of[name] if d == 2 and n in pieces.faces])
        expected += filled(solids, value)
    if expected > limit:
        raise ValueError(f"the mesh would have about {expected:.2g} tetrahedra, more than max_elements "
                         f"({limit:.2g}): make the domain smaller, lower the highest frequency or the "
                         "density, or draw a good conductor with a LossyMetalMedium, whose inside is not "
                         "meshed")

    edges = _sharp_edges(model, pieces) if at_edges else []
    wanted = {}
    for (c, _, _), near in zip(edges, _clearance(model, edges, pieces)):
        wanted[c] = max(near / at_edges, finest) / density
    for f, k in pieces.faces.items():
        if k[0] in ("port", "element") and at_edges:
            curves = [int(c) for c in model.getAdjacencies(2, f)[1]]
            if any(model.getType(1, c) != "Line" for c in curves):
                continue                       # the current of a ring does not crowd at its rims
            short = min(model.occ.getMass(1, c) for c in curves)
            for c in curves:
                wanted[c] = min(wanted.get(c, np.inf), short / max(at_edges, AT_EDGES) / density)
    # edges with about the same size and as many points along them share a field
    classes = {}
    for c, size in wanted.items():
        if size < largest:
            step = round(4 * math.log2(size))
            points = 2 ** math.ceil(math.log2(max(2.0, model.occ.getMass(1, c) / size)))
            classes.setdefault((step, min(points, 4096)), []).append(c)
    for (step, points), curves in classes.items():
        size = 2 ** (step / 4)
        far = add.add("Distance")
        add.setNumbers(far, "CurvesList", curves)
        add.setNumber(far, "Sampling", points + 1)
        n = add.add("Threshold")
        add.setNumber(n, "InField", far)
        add.setNumber(n, "SizeMin", size)
        add.setNumber(n, "SizeMax", size + GROWTH * 1000)
        add.setNumber(n, "DistMin", size)
        add.setNumber(n, "DistMax", size + 1000)
        fields.append(n)
    least = add.add("Min")
    add.setNumbers(least, "FieldsList", fields)
    add.setAsBackgroundMesh(least)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    # how exactly the sizes are added up along a curve to divide it: with the usual 1e-9 that takes minutes
    gmsh.option.setNumber("Mesh.LcIntegrationPrecision", 1e-3)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", PER_TURN * density)
    gmsh.option.setNumber("Mesh.MeshSizeMin", _size_at_tips(
        model, min([smallest, *wanted.values()]), PER_TURN * density))
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
    return expected


def _size_at_tips(model, smallest: float, per_turn: float) -> float:
    """The size that no element may fall below, 0 without a limit. At the tip of a cone the radius goes to
    zero, and elements of which ``per_turn`` go around would do so too: Gmsh then makes some next to it that
    are folded over, or none at all. ``smallest`` is what the fields ask for."""
    tip = False
    for d in (1, 2):
        for _, n in model.getEntities(d):
            if model.getType(d, n) in ("Line", "Plane"):
                continue
            ends = np.array(model.getParametrizationBounds(d, n))
            at = np.stack(np.meshgrid(*np.linspace(*ends, 5).T, indexing="ij"), axis=-1)
            bent = np.asarray(model.getCurvature(d, n, at.ravel()))
            if model.getType(d, n) == "Cone" and not bent.max() < 1e6 * bent.min():
                tip = True
            elif bent.max() > 0:
                smallest = min(smallest, 2 * math.pi / per_turn / bent.max())
    return smallest / AT_TIPS if tip else 0.0


# --- the mesh itself -----------------------------------------------------------------------------

def _elements(model, which: int, parts: dict, numbers: dict) -> tuple[np.ndarray, np.ndarray]:
    """Nodes ``(n, k)`` and group numbers ``(n,)`` of all elements of the kind ``which`` in the
    parts ``{number of the part: key}``."""
    count = 10 if which == 11 else 6 if which == 9 else 4 if which == 4 else 3
    nodes, tags = [np.empty((0, count), np.int64)], [np.empty(0, np.int64)]
    for part, key in parts.items():
        found = model.mesh.getElementsByType(which, part)[1].astype(np.int64).reshape(-1, count)
        nodes.append(found)
        tags.append(np.full(len(found), numbers[key]))
    return np.concatenate(nodes), np.concatenate(tags)


#: Corners and, for curved elements, the nodes in the middle of the edges of the four faces of a
#: tetrahedron, in the order of Gmsh
_FACES = np.array([[0, 1, 2, 4, 5, 6], [0, 1, 3, 4, 9, 7], [0, 2, 3, 6, 8, 7], [1, 2, 3, 5, 8, 9]])


def open_along(nodes: np.ndarray, tets: np.ndarray, triangles: np.ndarray, sheet: np.ndarray):
    """Open a mesh along faces inside it, so that its two sides share no node there but at the rim.

    Args:
        nodes: ``(n, 3)`` coordinates.
        tets: ``(m, 4 or 10)`` node numbers from 0.
        triangles: ``(k, 3 or 6)`` of all faces that carry a condition.
        sheet: ``(k,)`` which of them to open the mesh along.

    Returns:
        ``(nodes, tets, triangles, source)``: the sheet's triangles come once for each side that has
        elements, and ``source`` ``(k',)`` says which of the given triangles each one was.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    width = 3 if tets.shape[1] == 4 else 6
    faces = tets[:, _FACES[:, :width]].reshape(-1, width)
    owner = np.repeat(np.arange(len(tets)), 4)

    def key(f):
        f = np.sort(f[:, :3], axis=1).astype(np.int64)
        return (f[:, 0] * len(nodes) + f[:, 1]) * len(nodes) + f[:, 2]

    order = np.argsort(key(faces), kind="stable")
    sorted_keys = key(faces)[order]
    wanted = key(triangles)
    first = np.searchsorted(sorted_keys, wanted)
    if np.any(first >= len(order)) or np.any(sorted_keys[np.minimum(first, len(order) - 1)] != wanted):
        raise RuntimeError("a face of the mesh belongs to no tetrahedron")
    second = np.minimum(first + 1, len(order) - 1)
    has_two = (second > first) & (sorted_keys[second] == wanted)

    # the pairs (tetrahedron, node) around the sheet, joined where two elements share a face off it
    touched = np.zeros(len(nodes), dtype=bool)
    touched[triangles[sheet]] = True
    t, c = np.nonzero(touched[tets])
    pair = t * len(nodes) + tets[t, c]                    # ascending within and across elements?
    pairs = np.unique(pair)
    twin = np.nonzero(sorted_keys[1:] == sorted_keys[:-1])[0]
    twin = twin[~np.isin(sorted_keys[twin], wanted[sheet])]
    one, two = order[twin], order[twin + 1]
    shared = np.sort(faces[one], axis=1)
    use = touched[shared]
    at = shared[use]
    a = np.searchsorted(pairs, (np.repeat(owner[one], width).reshape(-1, width)[use]) * len(nodes) + at)
    b = np.searchsorted(pairs, (np.repeat(owner[two], width).reshape(-1, width)[use]) * len(nodes) + at)
    graph = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(len(pairs),) * 2)
    part = connected_components(graph, directed=False)[1]
    node = pairs % len(nodes)
    # each part of the surroundings of a node gets a node of its own; the first keeps the old one
    groups, which = np.unique(np.stack([node, part]), axis=1, return_inverse=True)
    which = np.asarray(which).reshape(-1)
    fresh = np.concatenate([[False], groups[0][1:] == groups[0][:-1]])
    number = np.where(fresh, len(nodes) + np.cumsum(fresh) - 1, groups[0])
    new_tets = tets.copy()
    new_tets[t, c] = number[which[np.searchsorted(pairs, pair)]]
    new_nodes = np.concatenate([nodes, nodes[groups[0][fresh]]])

    def seen_from(face_rows, rows):
        """The triangles ``rows`` with the node numbers of the elements that own ``face_rows``."""
        old = faces[face_rows]
        new = new_tets[:, _FACES[:, :width]].reshape(-1, width)[face_rows]
        place = np.argmax(old[:, None, :] == triangles[rows][:, :, None], axis=2)
        return np.take_along_axis(new, place, axis=1)

    every = np.arange(len(triangles))
    back = every[sheet & has_two]
    return (new_nodes, new_tets,
            np.concatenate([seen_from(order[first], every), seen_from(order[second[back]], back)]),
            np.concatenate([every, back]))


def drawn_to(nodes: np.ndarray, cells: np.ndarray, sharp: np.ndarray, same=None) -> np.ndarray:
    """The nodes of a mesh, where the middle one of every edge that leaves a sharp edge of a metal is moved to
    a quarter of its length.

    The distance from the metal then goes with the square of the place in the unit element, and what is linear
    there grows with the root of the distance, as the potential does at the edge of a sheet, where the field
    has no bound (R. D. Henshell and K. G. Shaw, Int. J. Numer. Meth. Eng. 9, 495 (1975); R. S. Barsoum, ibid.
    10, 25 (1976)). At a right angle, where it is the power 2/3, this comes closer than a polynomial, too.

    Args:
        nodes: ``(n, 3)``.
        cells: ``(m, 10)`` nodes of the elements, in the order of Gmsh.
        sharp: ``(n,)`` which nodes lie on a sharp edge.
        same: :attr:`Mesh.same`: nodes that are the same one between periodic sides move together.
    """
    same = np.arange(len(nodes)) if same is None else same
    cells = np.hstack([cells[:, :4], cells[:, [4, 6, 5, 7, 9, 8]]])      # the middles as in EDGES
    ends = cells[:, EDGES]
    leaves = sharp[ends[..., 0]] != sharp[ends[..., 1]]
    while leaves.any():
        ordered = np.where(sharp[ends[..., :1]], ends, ends[..., ::-1])[leaves]
        near, far, middle = ordered[:, 0], ordered[:, 1], cells[:, 4:][leaves]
        out = nodes.copy()
        out[middle] = 0.375 * nodes[near] + 0.75 * nodes[middle] - 0.125 * nodes[far]      # along the curve
        mine = np.nonzero(leaves.any(axis=1))[0]
        size = np.linalg.det(np.einsum("nkc,qkb->nqcb", out[cells[mine]], shape(rule(3, 3)[0])[1]))
        folded = mine[np.any(size * size[:, :1] <= 0, axis=1)]
        if not len(folded):
            return out
        stays = np.zeros(len(nodes), dtype=bool)                          # a bent element would fold over
        stays[same[cells[folded, 4:]]] = True
        leaves &= ~stays[same[cells[:, 4:]]]
    return nodes


def depth_of_layers(sim, freqs) -> float:
    """The thickness of the matched layers in um, where none is given."""
    index = index_of(sim.medium, float(np.max(freqs)))
    return SHELL * C_0 / math.sqrt(np.min(freqs) * np.max(freqs)) / index


def make(sim, freqs, *, ports=(), order: int = 2, per_wavelength: float | None = None,
         density: float = 1.0, edges: float = AT_EDGES, finest: float = 0.0, sizes: dict | None = None,
         shell: float | None = None, max_elements: float = 3e6) -> Mesh:
    """Mesh a simulation.

    Args:
        sim: An :class:`openem.em.Simulation`. Its grid and monitors play no part, nor do its sources
            unless it has no extent along an axis: there they say which walls end the mesh.
        freqs: The frequencies to be solved, in Hz: the highest sets the size of the elements.
        ports: :class:`openem.rf.LumpedPort` objects, each a flat rectangle between two conductors or
            over the whole length between two periodic sides, :class:`CoaxialPort` and
            :class:`openem.rf.WavePort` objects.
        order: The order of the finite elements the mesh is for: how many a wavelength needs.
        per_wavelength: Elements per wavelength in each medium, instead of :data:`PER_WAVELENGTH`.
        density: Divides all sizes, for a study of the convergence.
        edges: Elements, at a sharp edge of a metal, across the distance from there to the nearest
            other edge or conductor. The field is singular at such an edge, and the elements there
            limit the accuracy of a circuit more than those elsewhere. 0 for no refinement.
        finest: No element at such an edge is made smaller than this, in um (divided by ``density``).
            With it, many elements at the edges of wide strips need not mean as many across a narrow
            gap, which would be most of the mesh.
        sizes: ``{name of a structure: largest element in um}``.
        shell: Thickness of the matched layers in um, instead of half a wavelength at the middle of
            the band.
        max_elements: Refuse a mesh with more tetrahedra than about this: before it is made, if the wavelength
            alone asks for more, and else when it is there.

    Returns:
        A :class:`Mesh`.
    """
    freqs = _band(freqs)

    def made(joined):
        with _drawn(sim, freqs, ports, shell, joined) as (gmsh, frame, pieces):
            expected = _set_sizes(gmsh, frame, pieces, freqs, per_wavelength or _usual(sim, order),
                                  THROUGH[order], density, sizes, edges, frame.length(finest), max_elements)
            curved = any(gmsh.model.getType(d, n) not in ("Plane", "Line") for d in (1, 2)
                         for _, n in gmsh.model.getEntities(d))
            gmsh.option.setNumber("Mesh.ElementOrder", 2 if curved else 1)
            repeats = any("periodic" in row for row in frame.sides)
            gmsh.option.setNumber("Mesh.HighOrderOptimize", 1 if curved and not repeats else 0)
            for left in reversed(range(AGAIN + 1)):
                _generate(gmsh, frame)
                _refuse_more(len(gmsh.model.mesh.getElementsByType(KINDS[2 if curved else 1][0])[0]),
                             max_elements, expected, edges)
                if frame.flat:                             # what is still folded gets smaller elements
                    pass
                elif curved and repeats:
                    _bent_alike(gmsh, frame)
                elif curved and len(_folded(gmsh.model)):  # rare, and several times as long as all before it
                    gmsh.model.mesh.optimize("HighOrderElastic")
                    gmsh.model.mesh.optimize("HighOrder")
                folded = _folded(gmsh.model) if curved and left else ()
                if not len(folded):
                    break
                _halve(gmsh.model, folded)
            # with elements of first order the field is constant along an edge, no longer if that is bent
            mesh = _collect(gmsh, frame, pieces, 2 if curved else 1, order > 1)
        _look_for(sim, mesh)
        return mesh

    return _or_joined(sim, made)


def _or_joined(sim, work):
    """What ``work(False)`` gives, or where that fails ``work(True)``, which draws every body as one piece:
    the kernel cuts one body more surely than the several that it was put together from."""
    try:
        return work(False)
    except (LostBody, RuntimeError) as failed:
        if all(len(_shapes(s.geometry)) < 2 for s in sim.structures):
            raise
        try:
            return work(True)
        except (LostBody, RuntimeError):
            raise failed from None


def index_of(medium, freq: float) -> float:
    """The largest refractive index, in size, that a wave can meet in a medium."""
    return math.sqrt(max(abs(complex(e)) for e in medium.eps_diagonal(freq)) * medium.mu_largest(freq))


def _band(freqs) -> np.ndarray:
    freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    if not (len(freqs) and np.all(freqs > 0)):
        raise ValueError("freqs must be positive frequencies in Hz")
    return freqs


@contextmanager
def _drawn(sim, freqs, ports, shell, joined=False):
    """Gmsh with the geometry of a simulation: ``(gmsh, frame, pieces)``. There is one Gmsh in a process, so
    that others wait."""
    frame = Frame(sim, depth_of_layers(sim, freqs) if shell is None else shell)
    if any(getattr(p, "turn", 0) and any(s and a != p.voltage_axis for a, s in enumerate(sim.symmetry))
           for p in ports):
        raise NotImplementedError("a port that is turned takes a symmetry along its voltage axis only: solve "
                                  "the whole structure")
    gmsh = library()
    with _GMSH:
        started = not gmsh.isInitialized()
        if started:
            gmsh.initialize(readConfigFiles=False, interruptible=False)
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", min(THREADS, os.cpu_count() or 1))
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)
        gmsh.model.add("openem")
        try:
            ports = [*(on[0] for on in planes(ports)), *sim.lumped_elements]
            pieces = _cut(gmsh, sim, frame, ports, joined)
            _check_ports(gmsh.model, pieces, ports, frame, min(freqs), max(freqs))
            _repeat(gmsh.model, pieces, frame)
            yield gmsh, frame, pieces
        finally:
            if started:
                gmsh.finalize()
            else:
                gmsh.model.remove()


def _refuse_more(cells: int, limit: float, expected: float, edges: float) -> None:
    """Say what helps where a mesh has more tetrahedra than it may, though the wavelength asks for fewer."""
    if cells > limit:
        raise ValueError(
            f"the mesh has {cells:.2g} tetrahedra, more than max_elements ({limit:.2g}); the wavelength and "
            f"the sizes given ask for about {expected:.2g} of them. " + (
                'Most of the others are at the sharp edges of metals: take a smaller "edges" (now '
                f'{edges:g}) or a "finest", the smallest length there, and solve with two values to see how '
                "far the result still moves" if edges else
                "The others follow small details and round surfaces: leave details out, or lower the density"))


def count(sim, freqs, *, ports=(), order: int = 2, density: float = 1.0, sizes: dict | None = None,
          max_elements: float = 3e6, edges: float = AT_EDGES, finest: float = 0.0) -> tuple[int, int, float]:
    """About how many tetrahedra a mesh of :func:`make` has, how many unknowns the elements on it, and how
    many seconds go by here before the first tetrahedron. A large one is counted on a coarser one, of about
    :data:`COUNTED` tetrahedra. What the arguments mean: see there."""
    freqs, start = _band(freqs), time.perf_counter()

    def counted(joined):
        with _drawn(sim, freqs, ports, None, joined) as (gmsh, frame, pieces):
            def draw(density, limit):
                return _set_sizes(gmsh, frame, pieces, freqs, _usual(sim, order), THROUGH[order], density,
                                  sizes, edges, frame.length(finest), limit)
            grows = 3 - len(frame.flat)
            coarser = max(1.0, (draw(density, max_elements) / COUNTED) ** (1 / grows))
            drawn = time.perf_counter() - start
            if coarser > 1:
                draw(density / coarser, math.inf)
            gmsh.option.setNumber("Mesh.ElementOrder", 1)
            _generate(gmsh, frame)
            mesh = gmsh.model.mesh

            def triangles(faces) -> int:
                return sum(len(mesh.getElementsByType(KINDS[1][1], f)[0]) for f in faces)
            cells = len(mesh.getElementsByType(KINDS[1][0])[0])
            outside = triangles(f for f in pieces.faces if len(gmsh.model.getAdjacencies(2, f)[0]) == 1)
            fixed = triangles(f for f, k in pieces.faces.items() if k in ("pec", "wall", "behind"))
            faces = (4 * cells + outside) / 2
            lines = len(mesh.getNodes()[0]) + faces - cells - 1                         # Euler's formula
        free = np.array([lines - 1.5 * fixed, faces - fixed, cells]) @ [
            order, order * (order - 1), order * (order - 1) * (order - 2) / 2]
        return round(cells * coarser ** grows), round(free * coarser ** grows), drawn
    return _or_joined(sim, counted)


def _repeat(model, pieces: _Pieces, frame: Frame) -> None:
    """Ask for the same mesh on both of two periodic sides."""
    for a in (a for a in range(3) if a not in frame.flat):    # the mesh is drawn out along the others
        sides = ([], [])
        for f, k in pieces.faces.items():
            if k == ("periodic", a):
                box = np.array(model.getBoundingBox(2, f))
                high = int(abs(box[a] - frame.high[a]) < 1e-5)
                box[[a, a + 3]] = 0.0
                sides[high].append((f, box, model.occ.getMass(2, f)))
        low, high = sides
        pairs = [(f, g) for f, box, size in high for g, other, same in low
                 if np.abs(box - other).max() < 1e-5 and abs(size - same) < 1e-6 * (size + same)]
        if not len(pairs) == len(low) == len(high):
            raise ValueError(f"the structures at the two periodic sides along {'xyz'[a]} differ: what "
                             "reaches beyond one side must be drawn at the other one, too")
        if pairs:
            shift = np.eye(4)
            shift[a, 3] = frame.high[a] - frame.low[a]
            model.mesh.setPeriodic(2, [f for f, _ in pairs], [g for _, g in pairs], list(shift.ravel()))


def _leads(medium, *freqs) -> bool:
    """Whether a medium that is meshed is a good conductor: its current is far above the displacement
    current of the vacuum and of itself."""
    eps = [complex(medium.eps_model(float(f))) for f in freqs]
    return all(abs(e.imag) > 100 * max(1.0, abs(e.real)) for e in eps)


def _check_ports(model, pieces: _Pieces, ports, frame: Frame, *freqs) -> None:
    """Both ends of every port and element must lie along conductors, or at two periodic sides."""
    metals = {f for f, k in pieces.faces.items() if conducts(k)}
    for v, (medium, _) in pieces.volumes.items():          # a metal that is solved inside
        if _leads(medium, *freqs):
            metals |= {int(f) for f in model.getAdjacencies(3, v)[1]}
    touched = {c for f in metals for c in _curves(model, f)}
    for p in ports:
        if isinstance(p, WavePort):
            continue
        mine = [f for f, k in pieces.faces.items() if k == _key(p)]
        curves = {c for f in mine for c in _curves(model, f)}
        box = _face(p, frame)
        if not isinstance(box, Box):
            if any(model.getType(1, c) != "Line" and c not in touched for c in curves):
                raise ValueError(f"the ring of {_key(p)[0]} {p.name!r} does not end at conductors on both "
                                 "sides")
            continue
        if "periodic" in frame.sides[p.voltage_axis] and box.size[p.voltage_axis] >= (1 - 1e-9) * (
                frame.high - frame.low)[p.voltage_axis] * frame.unit:
            continue
        height = frame.length(box.size[p.voltage_axis])
        wide = frame.length(max(w for a, w in enumerate(box.size) if a != p.voltage_axis))
        for end, name in zip(box.bounds, ("lower", "upper")):
            level = frame.point(end)[p.voltage_axis]
            at = [c for c in curves & touched if np.all(np.abs(np.array(model.getBoundingBox(1, c)).reshape(
                2, 3)[:, p.voltage_axis] - level) < max(1e-5, (1 - SEATED) * height))]
            if sum(model.occ.getMass(1, c) for c in at) < SEATED * wide:
                raise ValueError(f"the {name} end of {_key(p)[0]} {p.name!r} does not lie along a conductor: "
                                 "it spans the gap between two conductors, which must touch both of its ends")


def _generate(gmsh, frame: Frame) -> None:
    """Let Gmsh make the mesh. An error that it raises by itself leaves it in a state in which every later
    mesh of the process fails with the same error, so it is asked to go on to its end, and what it said is
    raised here. Curved elements that stay folded are not an error yet: :func:`make` and :func:`_collect` see
    to them."""
    usual = gmsh.option.getNumber("General.AbortOnError")
    gmsh.option.setNumber("General.AbortOnError", 0)
    try:
        if frame.flat:
            extrude.generate(gmsh, frame)
        else:
            gmsh.model.mesh.generate(3)
    finally:
        gmsh.option.setNumber("General.AbortOnError", usual)
    said = gmsh.logger.getLastError()
    if said and "Optimization failed" not in said:
        raise RuntimeError(f"Gmsh could not make the mesh: {said.strip()}. Another density, or sizes for "
                           "thin parts, often help")


def _bent_alike(gmsh, frame: Frame) -> None:
    """Move the nodes of curved elements so that none is folded, and those on two periodic sides in the same
    way. Gmsh moves each for itself: those on the high side are then put where the ones on the low side are,
    and only what lies inside moves once more."""
    from scipy.spatial import cKDTree
    mesh, pairs = gmsh.model.mesh, []
    tags, places = mesh.getNodes()[:2]
    places = np.array(places).reshape(-1, 3)
    for a in range(3):
        if "periodic" in frame.sides[a]:
            low, high = (np.nonzero(np.abs(places[:, a] - side[a]) < 1e-5)[0]
                         for side in (frame.low, frame.high))
            across = [b for b in range(3) if b != a]
            off, which = cKDTree(places[low][:, across]).query(places[high][:, across], k=2)
            if len(low) != len(high) or np.any(off[:, 0] > 0.1 * off[:, 1]):
                raise RuntimeError("Gmsh made different meshes on two periodic sides")
            pairs.append((a, tags[high], tags[low[which[:, 0]]]))
    try:
        for fixed in (0, 1):
            gmsh.option.setNumber("Mesh.HighOrderFixBoundaryNodes", fixed)
            try:
                mesh.optimize("HighOrder")
            except Exception:                    # some are still folded, which _collect tells
                pass
            for a, high, low in pairs if not fixed else ():
                tags, places = mesh.getNodes()[:2]
                now = dict(zip(tags.tolist(), np.array(places).reshape(-1, 3)))
                for there, here in zip(high.tolist(), low.tolist()):
                    place = now[here].copy()
                    place[a] = frame.high[a]
                    mesh.setNode(there, list(place), [])
            if not len(_folded(gmsh.model)):
                break
    finally:
        gmsh.option.setNumber("Mesh.HighOrderFixBoundaryNodes", 0)


def _folded(model) -> np.ndarray:
    """The curved tetrahedra that are folded over."""
    tags = np.array(model.mesh.getElementsByType(KINDS[2][0])[0], dtype=np.int64)
    return tags[np.array(model.mesh.getElementQualities(tags, "minSJ")) <= 0]


def _halve(model, cells) -> None:
    """Take the mesh away and ask for half the size around these tetrahedra. Most of those that no moving of
    their nodes unfolds have all corners on one round surface, or on two that meet at a flat angle."""
    found = []
    for cell in cells:
        corners = np.array([model.mesh.getNode(n)[0] for n in model.mesh.getElement(cell)[1][:4]])
        edges = corners[:, None] - corners
        found.append((*corners.mean(axis=0), np.sqrt(np.sum(edges ** 2, axis=-1)).max()))
    left, add = np.array(found), model.mesh.field
    fields = [max(add.list())]                           # the one that held until now
    while len(left):
        *centre, longest = left[0]
        here = np.linalg.norm(left[:, :3] - centre, axis=1) < longest
        ball = add.add("Ball")
        for name, value in zip(("XCenter", "YCenter", "ZCenter", "Radius", "VIn", "VOut"),
                               (*centre, 1.5 * longest, left[here, 3].min() / 2, 1e22)):
            add.setNumber(ball, name, value)
        fields.append(ball)
        left = left[~here]
    least = add.add("Min")
    add.setNumbers(least, "FieldsList", fields)
    add.setAsBackgroundMesh(least)
    model.mesh.clear()


def _shapes(geometry) -> list:
    """The shapes that a body is put together from."""
    if isinstance(geometry, GeometryArray):
        geometry = geometry._geometry_group
    if isinstance(geometry, GeometryGroup):
        return [one for part in geometry.geometries for one in _shapes(part)]
    if isinstance(geometry, ClipOperation) and geometry.operation == "union":
        return _shapes(geometry.geometry_a) + _shapes(geometry.geometry_b)
    if isinstance(geometry, Transformed):
        return [geometry.updated_copy(geometry=one) for one in _shapes(geometry.geometry)]
    return [geometry]


def _called(sim, structure) -> str:
    return repr(structure.name) if structure.name else (
        f"the body structures[{sim.structures.index(structure)}]")


def _probes(body, low, high, away: float) -> tuple[np.ndarray, int]:
    """Points (um) all over the part of a shape between two corners, and the dimension of the shape."""
    matrix, own = np.eye(4), body
    while isinstance(own, Transformed):
        matrix, own = matrix @ own.transform, own.geometry
    start, end = np.array(own.bounds)
    if own is body:
        start, end = np.maximum(start, low), np.minimum(end, high)
    if np.any(start > end):
        return np.empty((0, 3)), 3
    wide = end - start > away / 1000
    for count in (1 << 9, 1 << 13, 1 << 17):
        # even all over a box: multiples of powers of the root of x^4 = x + 1, without their whole part
        parts = np.arange(1, count + 1)[:, None] * 1.2207440846 ** -np.arange(1.0, 4) % 1
        at = start + (end - start) * parts
        held = own.inside(*at.T)
        for step in away * np.vstack([np.eye(3)[wide], -np.eye(3)[wide]]):
            held &= own.inside(*(at + step).T)
        found = at[held] @ matrix[:3, :3].T + matrix[:3, 3]
        found = found[np.all((found >= low) & (found <= high), axis=1)]
        if len(found) >= PROBES:
            break
    return found[:PROBES], int(wide.sum())


def _holding(nodes: np.ndarray, elements: np.ndarray, points: np.ndarray) -> tuple:
    """``(points, elements, firm)``: the pairs in which an element, ``(n, 10)`` nodes of a tetrahedron or
    ``(n, 6)`` of a triangle, holds a point, or misses it by no more than its curved sides may be off
    (:func:`_complete`); firm are those with the point inside by more than that."""
    from scipy.spatial import cKDTree

    d = 2 if elements.shape[1] == 6 else 3
    corners = nodes[elements[:, :d + 1]]
    middle = corners.mean(axis=1)
    reach = 1.1 * np.linalg.norm(corners - middle[:, None], axis=2).max(axis=1)
    tree = cKDTree(points)
    near = np.flatnonzero(tree.query_ball_point(middle, reach, return_length=True, workers=-1))
    lists = tree.query_ball_point(middle[near], reach[near], workers=-1)
    which = np.repeat(near, [len(found) for found in lists])
    if not len(which):
        return np.empty(0, int), np.empty(0, int), np.empty(0, bool)
    of = np.concatenate([np.array(found, dtype=int) for found in lists if found])
    order = [0, 1, 2, 3, 5, 4] if d == 2 else [0, 1, 2, 3, 4, 6, 5, 7, 9, 8]
    p = nodes[elements[which][:, order]]
    a, b = EDGES[np.all(EDGES <= d, axis=1)].T
    chord = np.linalg.norm(p[:, b] - p[:, a], axis=2)
    along = np.einsum("ijk,ijk->ij", p[:, d + 1:] - p[:, a], p[:, b] - p[:, a]) / chord ** 2
    bow = np.linalg.norm(p[:, d + 1:] - p[:, a] - along[..., None] * (p[:, b] - p[:, a]), axis=2)
    # a curved side stays between its ends and the point twice as far off the chord as its middle
    hull = np.concatenate([p[:, :d + 1], 2 * p[:, d + 1:] - (p[:, a] + p[:, b]) / 2], axis=1)
    room, at = 1e-6 + bow.max(axis=1, keepdims=True), points[of]
    near = np.all((at > hull.min(axis=1) - room) & (at < hull.max(axis=1) + room), axis=1)
    of, which, p, bow, chord = (x[near] for x in (of, which, p, bow, chord))
    bent = np.any(bow > 1e-9 * chord, axis=1)
    p[~bent, d + 1:] = (p[~bent][:, a] + p[~bent][:, b]) / 2       # a middle may have moved along its edge
    at, turn = np.full((len(p), d), 1 / (d + 1)), np.empty((len(p), 3, d))
    some = np.arange(len(p))
    for _ in range(8):                    # Newton's steps, one of which does where nothing is bent
        values, slopes = shape(at[some])
        turn[some] = np.linalg.pinv(np.einsum("enx,end->edx", p[some], slopes))
        miss = points[of[some]] - np.einsum("enx,en->ex", p[some], values)
        at[some] = np.clip(at[some] + np.einsum("exd,ex->ed", turn[some], miss), -1.0, 2.0)
        some = some[bent[some]]
    miss = np.linalg.norm(points[of] - np.einsum("enx,en->ex", p, shape(at)[0]), axis=1)
    lowest = 1 / np.linalg.norm(turn, axis=1).max(axis=1)                        # of the heights
    off = 1e-6 + OFF_ROUND[0] * bow.max(axis=1) ** 3 / lowest ** 2
    deep = np.minimum(at.min(axis=1), 1 - at.sum(axis=1)) * lowest
    held = (deep > -off) & (miss < off)
    return of[held], which[held], deep[held] > off[held]


class LostBody(ValueError):
    """A body is not in the mesh where it was drawn."""


def _look_for(sim, mesh: Mesh) -> None:
    """Raise :class:`LostBody` if a shape is not in the mesh where it was drawn: points all over it must not
    lie in elements of another medium, those of a metal in none, and those of a sheet must lie on a wall.

    The boolean operations of the kernel can go wrong without a word. A body that they take for one outside
    the domain is left out, and the field would be solved as if it were not there."""
    structures, away = sim.scene.sorted_structures, AWAY * mesh.unit
    low, high = (np.asarray(c) * mesh.unit + mesh.centre for c in (mesh.low, mesh.high))
    axes = list(mesh.flat)                       # where the mesh is as thick as it likes
    low[axes] = high[axes] = mesh.centre[axes]
    found = []
    for i, structure in enumerate(structures):
        for one in _shapes(structure.geometry):
            points, d = _probes(one, low, high, away)
            d += len(axes)
            if len(points) and (d == 3 or kind(structure.medium) != "solid"):
                found.append((i, type(one).__name__, d, points))
    if not found:
        return
    points = np.concatenate([p for *_, p in found])
    part = np.repeat(np.arange(len(found)), [len(p) for *_, p in found])
    body, flat = np.array([i for i, *_ in found])[part], np.array([d < 3 for _, _, d, _ in found])[part]
    for j, later in enumerate(structures):                   # what a later body covers is no longer there
        near = np.flatnonzero((body < j) & np.all((points > np.array(later.geometry.bounds[0]) - away) & (
            points < np.array(later.geometry.bounds[1]) + away), axis=1))
        if len(near):
            inside = np.array([later.geometry.inside(*(points[near] + step).T)
                               for step in away * np.vstack([np.zeros(3), np.eye(3), -np.eye(3)])])
            covered = np.where(flat[near], inside.all(axis=0), inside.any(axis=0))    # a sheet may lie on it
            body[near[covered]] = -1
    at = (points - mesh.centre) / mesh.unit
    media = [medium for medium, _ in mesh.volumes]
    lost = np.zeros(len(points), dtype=bool)
    solid = np.flatnonzero((body >= 0) & ~flat)
    if len(solid):
        of, which, firm = _holding(mesh.nodes, mesh.cells, at[solid])
        same = np.array([[kind(s.medium) == "solid" and m == s.medium for m in media] for s in structures])
        right = same[body[solid[of]], mesh.bodies[which]]
        lost[solid[of[firm & ~right]]] = True
        lost[solid[of[right]]] = False
    sheet = np.flatnonzero((body >= 0) & flat)
    if len(sheet):
        of, _, firm = _holding(mesh.nodes, mesh.cells, at[sheet])
        lost[sheet[of[firm]]] = True
        walls = mesh.triangles[np.isin(mesh.sides, [n for n, k in enumerate(mesh.faces) if conducts(k)
                                                    or k == "pmc" or k[0] == "film"])]
        if len(walls):
            lost[sheet[_holding(mesh.nodes, walls, at[sheet])[0]]] = False
    for n in np.unique(part[lost]):
        i, what, *_ = found[n]
        share = 100 * np.mean(lost[part == n])
        raise LostBody(
            f"{_called(sim, structures[i])} is not in the mesh as it was drawn: Gmsh lost {share:.0f} % of "
            f"a {what} of it when it cut the bodies with each other. Draw it with other shapes: a "
            "conical hollow, for one, with a small flat face in place of its tip")


def _extents(nodes: np.ndarray, elements: np.ndarray) -> np.ndarray:
    """The volume of each tetrahedron, or the area of each triangle, with its curved sides."""
    d = 2 if elements.shape[1] in (3, 6) else 3
    p = nodes[elements[:, :d + 1]]
    sides = p[:, 1:] - p[:, :1]
    out = np.linalg.norm(np.cross(sides[:, 0], sides[:, 1]), axis=1) / 2 if d == 2 else np.einsum(
        "ex,ex->e", np.cross(sides[:, 0], sides[:, 1]), sides[:, 2]) / 6
    if elements.shape[1] > d + 1:
        a, b = EDGES[np.all(EDGES <= d, axis=1)].T
        middles = nodes[elements[:, [3, 5, 4] if d == 2 else [4, 6, 5, 7, 9, 8]]]
        bent = np.flatnonzero(np.any(np.abs(middles - (p[:, a] + p[:, b]) / 2) > 1e-12, axis=(1, 2)))
        p, total = np.concatenate([p[bent], middles[bent]], axis=1), 0.0
        at, weights = rule(d, 3)
        for w, slope in zip(weights, shape(at)[1]):
            sides = np.einsum("enx,nd->edx", p, slope)
            total = total + w * (np.linalg.norm(np.cross(sides[:, 0], sides[:, 1]), axis=1) if d == 2
                                 else np.linalg.det(sides))
        out[bent] = total
    return np.abs(out)


def _complete(model, frame: Frame, pieces: _Pieces, order: int) -> None:
    """Raise an error if the elements do not fill the volume of each medium, and the area of each wall, sheet
    and port, that the kernel has for its pieces.

    How much may be missing follows from the elements at round faces. The middles of their edges lie on the
    face, a distance s off the chord of length h between the corners. A curved edge is a parabola through the
    three points, which leaves a circle by s^3 / h^2 at most: times h, that is what an area may be off by. For
    a triangle between three of them see :data:`OFF_ROUND`: times its area, that is what a volume may be."""
    which_tet, which_tri = KINDS[order]
    mesh, rounding = model.mesh, 1e-5
    tags, xyz, _ = mesh.getNodes()
    nodes = np.zeros((int(tags.max()) + 1, 3))
    nodes[tags.astype(np.int64)] = xyz.reshape(-1, 3)
    faces = {}

    def face(f) -> tuple:
        """Area of the elements on a face, what of it may be missing, and of the volume next to it."""
        if f not in faces:
            each = mesh.getElementsByType(which_tri, f)[1].astype(np.int64).reshape(-1, 3 * order)
            area, edge, volume = _extents(nodes, each), 0.0, 0.0
            if order == 2:
                p = nodes[each]
                a, b, middle = p[:, [0, 1, 2]], p[:, [1, 2, 0]], p[:, 3:]
                chord = np.linalg.norm(b - a, axis=2)
                bow, low = np.linalg.norm(middle - (a + b) / 2, axis=2), 2 * area / chord.max(axis=1)
                edge = (bow ** 3 / chord).sum()
                volume = OFF_ROUND[1] * (bow.max(axis=1) ** 3 / low ** 2 * area).sum()
            faces[f] = area.sum(), edge, volume
        return faces[f]

    for d, parts in ((3, pieces.volumes), (2, pieces.faces)):
        groups = {}
        for n, key in parts.items():
            groups.setdefault(key, []).append(n)
        for key, group in groups.items():
            drawn = sum(model.occ.getMass(d, n) for n in group)
            if d == 3:
                made = sum(_extents(nodes, mesh.getElementsByType(which_tet, n)[1].astype(np.int64).reshape(
                    -1, 4 if order == 1 else 10)).sum() for n in group)
                may = sum(face(int(f))[2] for n in group for f in model.getAdjacencies(3, n)[1])
            else:
                made, may = (sum(face(f)[i] for f in group) for i in (0, 1))
            if abs(made - drawn) > may + rounding * drawn:
                names = sorted({pieces.who.get((d, n), "the background") for n in group})
                raise RuntimeError(
                    f"the elements of {', '.join(names[:5])} do not fill what was drawn: "
                    f"{made * frame.unit ** d:.6g} of {drawn * frame.unit ** d:.6g} um^{d}. Raise the "
                    "density, or draw the bodies with other shapes")


def _collect(gmsh, frame: Frame, pieces: _Pieces, order: int, drawn: bool) -> Mesh:
    """Take the elements from Gmsh, open the sheets with an impedance and, if ``drawn``, move the nodes next
    to the sharp edges of metals (:func:`drawn_to`)."""
    model = gmsh.model
    which_tet, which_tri = KINDS[order]
    volumes, faces = (list(dict.fromkeys(d.values())) for d in (pieces.volumes, pieces.faces))
    body, side = ({k: i for i, k in enumerate(kinds)} for kinds in (volumes, faces))
    tags, xyz, _ = model.mesh.getNodes()
    place = np.full(int(tags.max()) + 1, -1)
    place[tags.astype(np.int64)] = np.arange(len(tags))
    nodes = xyz.reshape(-1, 3)
    cells, bodies = _elements(model, which_tet, pieces.volumes, body)
    opened = {f: k for f, k in pieces.faces.items() if f in pieces.sheets and k[0] == "metal"}
    closed = {f: k for f, k in pieces.faces.items() if f not in opened}
    plain, plain_sides = _elements(model, which_tri, closed, side)
    split, split_sides = _elements(model, which_tri, opened, side)
    cells, triangles = place[cells], place[np.concatenate([plain, split])]
    sides = np.concatenate([plain_sides, split_sides])
    if not len(cells):
        raise RuntimeError("Gmsh made no tetrahedra")
    if order == 2:
        bad = len(_folded(model))
        if bad:
            raise RuntimeError(f"{bad} curved elements are folded over: raise the density, or give sizes for "
                               "the thin parts next to round surfaces")
    _complete(model, frame, pieces, order)
    if len(split):
        sheet = np.arange(len(triangles)) >= len(plain)
        nodes, cells, triangles, source = open_along(nodes, cells, triangles, sheet)
        sides = sides[source]
    if order == 1:
        nodes, cells, triangles = with_middles(nodes, cells, triangles)
    if drawn:
        sharp = np.zeros(len(nodes), dtype=bool)
        # along a port the field is even: what resists or drives there is a sheet of its own
        fed = {c for f, k in pieces.faces.items() if k[0] in ("port", "element")
               for c in model.getAdjacencies(2, f)[1]}
        for curve in {c for c, *_ in _sharp_edges(model, pieces)} - fed:
            sharp[place[model.mesh.getNodes(1, curve, includeBoundary=True)[0].astype(np.int64)]] = True
        nodes = drawn_to(nodes, cells, sharp, _same(nodes, frame)["same"])
    used = np.unique(cells)                               # points no element uses are left out
    place = np.full(len(nodes), -1)
    place[used] = np.arange(len(used))
    nodes, cells = nodes[used], place[cells]
    made = Mesh(unit=frame.unit, centre=frame.centre, nodes=nodes, cells=cells, bodies=bodies,
                triangles=place[triangles], sides=sides, volumes=volumes, faces=faces, low=frame.low,
                high=frame.high, depth=frame.depth, **_same(nodes, frame), planes=frame.planes,
                flat=frame.flat)
    thin = LAYER * _lengths(nodes, cells, frame.flat).min() if frame.flat else 1.0
    for a in frame.flat:
        for along in (nodes[:, a], made.low[a:a + 1], made.high[a:a + 1]):
            along *= thin * extrude.layers(frame, a) / THICK
    return made


def _same(nodes: np.ndarray, frame: Frame) -> dict:
    """:attr:`Mesh.same` and :attr:`Mesh.shifted`, by the places of the nodes."""
    from scipy.spatial import cKDTree
    out, moved, shifted = np.arange(len(nodes)), nodes.copy(), np.zeros(len(nodes), dtype=np.int8)
    for a in range(3):
        if "periodic" in frame.sides[a]:
            beyond = np.abs(nodes[:, a] - frame.high[a]) < 1e-5
            moved[beyond, a], shifted[beyond] = frame.low[a], shifted[beyond] + 2 ** a
    far = np.nonzero(shifted)[0]
    if len(far):
        off, out[far] = cKDTree(nodes).query(moved[far])
        if off.max() > 1e-5:
            raise RuntimeError("Gmsh made different meshes on two periodic sides")
    return dict(same=out, shifted=shifted)
