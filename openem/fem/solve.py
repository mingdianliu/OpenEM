# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Run a simulation with finite elements and give its results the form they have from FDTD.

:func:`run` takes what :func:`openem.run` and :func:`openem.rf.solve` take; :func:`modes` finds the
resonances of a structure. The mesh comes from :mod:`openem.fem.mesh`, the solution from
:mod:`openem.fem.problem`.
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from openem.cpml import ETA_0
from openem.em.constants import C_0
from openem.em.data import FieldData, FluxData, SimulationData
from openem.em import FluxDataArray, ScalarFieldDataArray
from openem.em.grid import GridSpec
from openem.em.monitor import AbstractFieldProjectionMonitor, FieldMonitor, FluxMonitor
from openem.em.source import TFSF, FixedInPlaneKSpec, PlaneWave
from openem.em.lumped import CoaxialLumpedResistor, LinearLumpedElement
from openem.fem import mesh as meshing
from openem.fem import problem as equations
from openem.fem.assembly import Layers
from openem.fem.fields import Points
from openem.ports import LumpedPort
from openem.scene import projection, waves, wideband
from openem.waveports import WavePort

COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
#: Samples per wavelength on the faces of a projection monitor
PROJECTED = 50
#: Flux is integrated in patches of this part of a wavelength, with four Gauss points along each side
PATCH = 0.2
#: Solutions that a sweep over many frequencies begins with
FIRST = 5
#: With an element shorter than this part of the wavelength over 2 pi the potentials of
#: :mod:`openem.fem.space` are used. They take a tenth more memory and the same time, lose no digits at low
#: frequencies, and single precision suffices for the factors however small the elements are.
SMALL = 5e-2
#: What a matched layer may send back of a wave that meets it straight on, as a part of its field, if it were
#: not for the size of the elements
REFLECTION = 1e-5


# --- where the fields are wanted -----------------------------------------------------------------

class _Samples:
    """The points of all monitors, each list with the place it has among them."""

    def __init__(self, sim):
        self.sim, self.lists, self.count = sim, [], 0

    def grid(self, x, y, z) -> tuple[slice, tuple]:
        """The points of three coordinate vectors: where they are, and the shape to give them."""
        points = np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1).reshape(-1, 3)
        self.lists.append(points)
        self.count += len(points)
        return slice(self.count - len(points), self.count), (len(x), len(y), len(z))

    def folded(self) -> tuple[np.ndarray, np.ndarray]:
        """All points, those below a plane of symmetry mirrored to the part that is meshed, and the
        signs the six components take on the way back."""
        points = np.concatenate(self.lists) if self.lists else np.empty((0, 3))
        signs = np.ones((len(points), 6))
        for a, sign in enumerate(self.sim.symmetry):
            if sign:
                below = points[:, a] < self.sim.center[a]
                points[below, a] = 2 * self.sim.center[a] - points[below, a]
                # even: the electric field along the plane stays and the one across it turns round;
                # the magnetic field does the opposite
                turn = np.full(6, float(sign))
                turn[a] *= -1
                turn[3:] *= -1
                turn[3 + a] = float(sign)
                signs[below] *= turn
        return points, signs


def _edges(sim) -> tuple[np.ndarray, np.ndarray]:
    return tuple(np.array(b) for b in sim.bounds)


def _field_plan(sim, mon, samples: _Samples):
    """What a field monitor needs, and the function that makes its data from the fields: on the grid
    of the simulation, without what lies beyond its domain."""
    from openem.nb.backend import _apply_interval_space, _comp_coords
    grid, where = sim.discretize_monitor(mon), {}
    low, high = _edges(sim)
    for comp in mon.fields:
        axes = _apply_interval_space(mon, *_comp_coords(grid, comp, colocate=mon.colocate))
        # the points of the grid beyond the domain lie in its absorbing cells, which are not those here
        axes = [a if len(a) == 1 else a[(a >= lo - 1e-9) & (a <= hi + 1e-9)]
                for a, lo, hi in zip(axes, low, high)]
        where[comp] = (samples.grid(*axes), axes)
        if mon.colocate:
            where = dict.fromkeys(mon.fields, where[comp])
            break

    def data(fields, freqs=mon.freqs):
        made = {}
        for comp, ((at, shape), (x, y, z)) in where.items():
            values = fields[:, at, COMPONENTS.index(comp)].reshape(-1, *shape).transpose(1, 2, 3, 0)
            made[comp] = ScalarFieldDataArray(values, coords=dict(x=x, y=y, z=z, f=list(freqs)))
        return FieldData(monitor=mon, grid_expanded=grid, **made)
    return data


def _gauss(low: float, high: float, longest: float) -> tuple[np.ndarray, np.ndarray]:
    """Points and weights of Gauss's rule with four points in each of some equal pieces."""
    pieces = max(1, math.ceil((high - low) / longest))
    x, w = np.polynomial.legendre.leggauss(4)
    half = (high - low) / pieces / 2
    middle = low + half * (2 * np.arange(pieces) + 1)
    return (middle[:, None] + half * x).ravel(), np.tile(half * w, pieces)


def _flux_plan(sim, mon, samples: _Samples, shortest: float):
    """The power through a plane, or out of a box."""
    low, high = (np.clip(b, *_edges(sim)) for b in mon.bounds)
    flat = [a for a in range(3) if mon.size[a] == 0]
    if len(flat) > 1:
        raise NotImplementedError(f"flux monitor {mon.name!r} must be a plane or a box")
    faces = []
    for a in flat or range(3):
        for sign in ([mon.normal_dir or "+"] if flat else "-+"):
            if not flat and f"{'xyz'[a]}{sign}" in (mon.exclude_surfaces or ()):
                continue
            rules = [([low[a] if sign == "-" else high[a]], [1.0]) if k == a
                     else _gauss(low[k], high[k], PATCH * shortest) for k in range(3)]
            weights = np.einsum("i,j,k->ijk", *(r[1] for r in rules)).ravel()
            faces.append((samples.grid(*(r[0] for r in rules))[0], a, 1.0 if sign == "+" else -1.0, weights))

    def data(fields):
        total = 0.0
        for at, a, sign, weights in faces:
            b, c = (a + 1) % 3, (a + 2) % 3
            f = fields[:, at]
            through = np.real(f[..., b] * np.conj(f[..., 3 + c]) - f[..., c] * np.conj(f[..., 3 + b])) / 2
            total = total + sign * through @ weights
        return FluxData(monitor=mon, flux=FluxDataArray(total, coords=dict(f=list(mon.freqs))))
    return data


def _projection_plan(sim, mon, samples: _Samples, shortest: float):
    """The faces around the structure from which :mod:`openem.farfield` works out the far field."""
    faces, places = [], []
    low, high = _edges(sim)
    for face, sign, axis in projection.surface_monitors(mon, sim):
        ends = np.array([np.clip(b, low, high) for b in face.bounds])
        face = face.updated_copy(center=tuple(ends.mean(axis=0)), size=tuple(ends[1] - ends[0]))
        counts = np.maximum(3, np.ceil((ends[1] - ends[0]) / shortest * PROJECTED) + 1).astype(int)
        axes = [ends[:1, a] if a == axis else np.linspace(*ends[:, a], counts[a]) for a in range(3)]
        faces.append((face, sign, axis))
        places.append((samples.grid(*axes), axes))

    def data(fields):
        datas = []
        for (face, _, _), ((at, shape), axes) in zip(faces, places):
            coords = dict(zip("xyz", axes), f=list(mon.freqs))
            datas.append(FieldData(monitor=face, **{comp: ScalarFieldDataArray(
                fields[:, at, n].reshape(-1, *shape).transpose(1, 2, 3, 0), coords=coords)
                for n, comp in enumerate(COMPONENTS)}))
        return projection.project(sim, mon, faces, datas)
    return data


def _plans(sim, samples: _Samples, freqs) -> list:
    """``[(monitor, function that makes its data), ...]``."""
    plans = []
    for mon in sim.monitors:
        if getattr(mon, "apodization", None) and any(
                v is not None for v in (mon.apodization.start, mon.apodization.end, mon.apodization.width)):
            raise NotImplementedError(f"monitor {mon.name!r} has an apodization, which is a window in time: "
                                      "openem.fem solves one frequency at a time")
        if isinstance(mon, FieldMonitor):
            plans.append((mon, _field_plan(sim, mon, samples)))
            continue
        if not isinstance(mon, (FluxMonitor, AbstractFieldProjectionMonitor)):
            raise NotImplementedError(f"openem.fem has no {type(mon).__name__} (monitor {mon.name!r}): "
                                      "it takes field, flux and field projection monitors")
        medium = sim.medium
        try:
            medium = sim.monitor_medium(mon)
        except ValueError:                # it meets several: the densest sets the samples
            medium = max(sim.scene.mediums, key=lambda m: 0.0 if meshing.kind(m) != "solid" else
                         abs(complex(m.eps_model(float(freqs[-1])))))
        index = 1.0 if meshing.kind(medium) != "solid" else abs(
            np.sqrt(complex(medium.eps_model(float(freqs[-1])))))
        shortest = C_0 / freqs[-1] / max(index, 1.0)
        plan = _flux_plan if isinstance(mon, FluxMonitor) else _projection_plan
        plans.append((mon, plan(sim, mon, samples, shortest)))
    return plans


# --- plane waves ---------------------------------------------------------------------------------

@dataclass
class _Wave:
    """A plane wave: per frequency the unit vectors along its way and its electric field, and the field
    (V/um) at the centre of the domain."""

    source: object
    index: float
    direction: dict
    polarization: dict
    strength: dict

    def outside(self, points) -> np.ndarray:
        """Which points lie outside the box of a TFSF source, where only what is scattered is wanted."""
        if not isinstance(self.source, TFSF):
            return np.zeros(len(points), dtype=bool)
        low, high = (np.array(b) for b in self.source.bounds)
        slack = 1e-9 * np.max(np.where(np.isfinite(high - low), high - low, 0))
        return np.any((points < low - slack) | (points > high + slack), axis=1)

    def fields(self, points, centre, freq: float) -> np.ndarray:
        """The six components of the wave at points in um, ``(n, 6)``."""
        direction, polarization = self.direction[freq], self.polarization[freq]
        k = 2 * np.pi * freq * self.index / C_0 * direction
        phase = self.strength[freq] * np.exp(1j * (points - centre) @ k)
        magnetic = np.cross(direction, polarization) * self.index / ETA_0
        return phase[:, None] * np.concatenate([polarization, magnetic])


def _at(src, freq: float):
    """The source with the angle it has at ``freq``. With ``FixedInPlaneKSpec`` the wave vector across its
    axis stays as it is at ``freq0``, so the sine of the angle goes as 1 / freq."""
    if not src.angle_theta or not isinstance(src.angular_spec, FixedInPlaneKSpec):
        return src
    sine = math.sin(src.angle_theta) * src.source_time.freq0 / freq
    if abs(sine) >= 1:
        raise ValueError(f"the tilted wave of the source does not travel at {freq:.6g} Hz: its wave vector "
                         "across the axis, the one it has at freq0, is longer than that of any wave there")
    return src.updated_copy(angle_theta=math.asin(sine))


def _wave(sim, freqs) -> _Wave:
    """The only source of a simulation, as the plane wave it is."""
    if len(sim.sources) != 1 or not isinstance(sim.sources[0], (PlaneWave, TFSF)):
        raise NotImplementedError("without ports openem.fem needs one source, a PlaneWave or a TFSF, "
                                  f"and the simulation has {[type(s).__name__ for s in sim.sources]}")
    if sim.normalize_index is None:
        raise NotImplementedError("with normalize_index=None the results hold the spectrum of the pulse, "
                                  "which openem.fem does not have: leave normalize_index at 0")
    src = sim.sources[0]
    if any("shell" not in row or row[0] != row[1] for row in meshing._sides(sim)):
        raise NotImplementedError("openem.fem sends a plane wave through open space only: all sides "
                                  "must absorb")
    eps = np.array([complex(sim.medium.eps_model(float(f))) for f in freqs])
    if np.abs(eps.imag).max() > 0 or np.ptp(eps.real) > 1e-12:
        raise NotImplementedError("openem.fem sends a plane wave through a medium without loss and "
                                  "dispersion only")
    index = math.sqrt(eps[0].real)
    turned = {f: _at(src, float(f)) for f in freqs}
    direction = {f: waves.travel(s) for f, s in turned.items()}
    polarization = {f: waves.polarization(s) for f, s in turned.items()}
    for a, sign in enumerate(sim.symmetry):
        if sign and any(abs(direction[f][a]) > 1e-9 or abs(abs(polarization[f][a]) - (sign < 0)) > 1e-9
                        for f in freqs):
            raise ValueError(f"the plane wave does not have the symmetry {sign} along {'xyz'[a]}")
    # the strength of the sources of OpenEM: a TFSF carries 1 W/um^2 along its axis, a PlaneWave 1 W
    # through the plane of the grid that it crosses, with its absorbing cells; the phase is zero at the
    # centre of the plane it enters by
    axis = src.injection_axis
    start = np.array(src.center, dtype=np.float64)
    if isinstance(src, TFSF):
        start[axis] = src.bounds[0 if src.direction == "+" else 1][axis]
        power = 1.0
    else:
        b, c = (a for a in range(3) if a != axis)
        low, high = _edges(sim)
        if any(src.bounds[0][a] > low[a] or src.bounds[1][a] < high[a] for a in (b, c)):
            raise NotImplementedError("openem.fem takes a PlaneWave only over the whole domain: give it an "
                                      "infinite size across its axis, or use a TFSF")
        lines = sim.grid.boundaries.to_list
        power = 1.0 / (np.ptp(lines[b]) * np.ptp(lines[c]))
    start = np.where(np.isfinite(start), start, sim.center)
    away = np.array(sim.center) - start
    return _Wave(src, index, direction, polarization, {
        f: math.sqrt(2 * ETA_0 * power / index / abs(way[axis]))
        * np.exp(2j * np.pi * f * index / C_0 * (away @ way)) for f, way in direction.items()})


# --- running -------------------------------------------------------------------------------------

def _own(sim):
    from openem.em import Simulation
    if not isinstance(sim, Simulation):
        raise TypeError(f"openem.fem takes an openem.em.Simulation or a description, not a "
                        f"{type(sim).__module__}.{type(sim).__name__}")
    if sim.internal_absorbers:
        raise NotImplementedError("openem.fem has no internal_absorbers")
    if any(medium.is_magnetic and meshing.kind(medium) == "solid" for medium in sim.scene.mediums):
        raise NotImplementedError("openem.fem takes no medium with a permeability yet: solve this with "
                                  "openem.run")
    return sim


def _with_grid(sim, freqs):
    """``sim`` with a grid to place the samples of field monitors on, if it has none of its own."""
    try:
        sim.grid
    except ValueError:
        return sim.updated_copy(grid_spec=GridSpec.auto(wavelength=C_0 / max(freqs)))
    return sim


def _with_widths(sim, ports) -> tuple:
    """``sim`` and ``ports`` with a width for every port and element that is drawn as a line."""
    elements = [meshing.with_width(e, sim) for e in sim.lumped_elements]
    if elements != list(sim.lumped_elements):
        sim = sim.updated_copy(lumped_elements=elements)
    return sim, [meshing.with_width(p, sim) for p in ports]


def _in_metal(sim, points) -> np.ndarray:
    """Which of the points lie in something that is not meshed."""
    found = np.zeros(len(points), dtype=bool)
    for s in sim.scene.sorted_structures:
        found[np.asarray(s.geometry.inside(*points.T))] = meshing.kind(s.medium) != "solid"
    return found


def _check_points(sim, m: meshing.Mesh, points, lost) -> None:
    """Warn of points without an element that are not in or at a metal: their fields are not known."""
    lost, largest = points[lost], m.edge_lengths()[1]
    for step in np.concatenate([np.zeros((1, 3)), np.eye(3), -np.eye(3)]) * 0.01 * largest:
        if len(lost):
            lost = lost[~_in_metal(sim, lost + step)]
    if len(lost):
        warnings.warn(f"no element was found at {len(lost)} points of the monitors, the first of them "
                      f"{tuple(lost[0].round(6).tolist())}: their fields are given as zero", stacklevel=3)


# --- from objects to equations -------------------------------------------------------------------

def _permittivity(medium, sim):
    """The relative permittivity as a function of the frequency, a matrix. Where the simulation asks for loss
    tangents that hold over a band (:mod:`openem.scene.wideband`), such a medium stays what it is at the
    middle of it."""
    if not medium.is_spatially_uniform:
        raise NotImplementedError(f"openem.fem needs uniform media, not a {type(medium).__name__}")
    if getattr(medium, "nonlinear_spec", None) or getattr(medium, "modulation_spec", None):
        raise NotImplementedError("openem.fem takes linear media that do not change in time")

    def eps(f):
        return np.array([[complex(medium.eps_comp(a, b, f)) for b in range(3)] for a in range(3)])
    limits = wideband.band(sim)
    if limits is None or not wideband.marked(medium):
        return eps
    held = eps(0.5 * (limits[0] + limits[1]))
    return lambda f: held


def _over_a_square(element):
    """The impedance of a lumped element as that of a sheet, a function of the frequency in ohm."""
    if isinstance(element, CoaxialLumpedResistor):
        ratio = math.log(element.outer_diameter / element.inner_diameter) / (2 * math.pi)
        return lambda f: element.resistance / ratio
    squares = element.size[element.lateral_axis] / element.size[element.voltage_axis]
    if isinstance(element, LinearLumpedElement):
        if element.dist_type != "on":
            raise NotImplementedError(f"element {element.name!r}: openem.fem spreads a network over the "
                                      'whole rectangle, dist_type="on"')
        return lambda f: complex(element.impedance(np.array([f]))[0]) * squares
    return lambda f: element.resistance * squares


def _along(part, m: meshing.Mesh):
    """Unit vectors along the voltage of a port or a lumped element: a function of points of the mesh."""
    if not isinstance(part, (meshing.CoaxialPort, CoaxialLumpedResistor)):
        return lambda x: np.broadcast_to(np.eye(3)[part.voltage_axis], x.shape)
    centre, across = m.inward(part.center), np.delete(np.eye(3), part.normal_axis, axis=0)

    def radial(x):
        out = (x - centre) @ across.T @ across
        return out / np.linalg.norm(out, axis=-1, keepdims=True)
    return radial


def _port(port, m: meshing.Mesh) -> equations.Surface:
    """A port as a sheet with its resistance, which carries the current of its source. Its voltage is that of
    the upper end against the lower one, or of the inner conductor against the outer one."""
    along = _along(port, m)
    if isinstance(port, meshing.CoaxialPort):
        # as the current of the line is spread: 1 / (2 pi r), over the resistance ln(b / a) / (2 pi) of a ring
        squares = 2 * math.pi / math.log(port.outer_diameter / port.inner_diameter)
        centre, normal = m.inward(port.center), np.eye(3)[port.normal_axis]

        def flow(x):
            out = (x - centre) * (1 - normal)
            return out / (2 * math.pi * np.sum(out * out, axis=-1, keepdims=True))
    else:
        width = max(w for axis, w in enumerate(port.size) if axis != port.voltage_axis)
        squares = width / port.size[port.voltage_axis]

        def flow(x):
            return -along(x) * m.unit / width
    resistance = float(port.impedance)
    return equations.Surface(m.side(("port", port.name)), lambda f: resistance * squares, along, flow)


def _shares(ports, sim) -> np.ndarray:
    """How many times the voltage over the meshed part of each port its whole voltage is, and for a wave port
    the amplitude of a wave with a part of its power."""
    out = np.ones(len(ports))
    for n, port in enumerate(ports):
        guide, ring = isinstance(port, WavePort), isinstance(port, meshing.CoaxialPort)
        size = port.outer_diameter if ring else max(port.size)
        for a, sign in enumerate(sim.symmetry):
            if sign and abs(port.center[a] - sim.center[a]) <= 1e-9 * size:
                if guide:
                    out[n] *= math.sqrt(2)
                    continue
                if (sign < 0) != (not ring and a == port.voltage_axis):
                    raise ValueError(f"port {port.name!r}: the symmetry {sign} along {'xyz'[a]} leaves no "
                                     "voltage on it")
                out[n] *= 2.0
    return out


def _problem(sim, m: meshing.Mesh, ports, order: int, freqs, *, wave: bool = False) -> equations.Problem:
    """The equations of a simulation on its mesh."""
    if any(k[0] == "periodic" for k in m.faces):
        raise NotImplementedError("openem.fem has no periodic sides yet: solve this with openem.run")
    surfaces = [equations.Surface(m.side(("guide", p.name)), lambda f: ETA_0) if isinstance(p, WavePort) else
                _port(p, m) for p in ports]
    for e in sim.lumped_elements:
        surfaces.append(equations.Surface(m.side(("element", e.name)), _over_a_square(e), _along(e, m)))
    for kind in m.faces:
        if kind[0] == "metal":
            surfaces.append(equations.Surface(m.side(kind), lambda f, metal=kind[1]: complex(
                metal.surface_impedance(f)), metal=True))
    if wave and "pmc" in m.faces:       # only a wave from outside meets a magnetic wall with a source on it
        surfaces.append(equations.Surface(m.side("pmc"), lambda f: math.inf))
    layers, middle = None, math.sqrt(freqs[0] * freqs[-1])
    if m.depth:
        index = math.sqrt(abs(complex(sim.medium.eps_model(middle))))
        k = 2 * math.pi * middle * index / C_0 * m.unit
        layers = Layers(m.low, m.high, m.depth, 3 * math.log(1 / REFLECTION) / (2 * k * m.depth))
    return equations.Problem(
        m.nodes, m.cells, m.bodies, [(_permittivity(medium, sim), lambda f: 1.0) for medium, _ in m.volumes],
        unit=m.unit, order=order, conductors=m.side("pec", "wall"), ends=m.side("behind"), surfaces=surfaces,
        matched=[n for n, (_, matched) in enumerate(m.volumes) if matched], layers=layers, middle=middle,
        potentials=2 * math.pi * min(freqs) / C_0 * m.edge_lengths()[0] < SMALL)


class _Ports:
    """Ports of both kinds: what enters and leaves through them, with the time dependence exp(+i w t) of
    :mod:`openem.rf`. The square of the amplitude of a wave is its power."""

    def __init__(self, ports, drive, sim, m: meshing.Mesh, problem: equations.Problem, together=None):
        self.ports, self.problem, self.shares = ports, problem, _shares(ports, sim)
        self.driven = np.array([[float(p.name == n) for n in drive] for p in ports])
        self.feeds = self.delays = None
        if together is not None:               # one case, with the amplitude and the delay of every port
            self.driven = self.driven.sum(axis=1, keepdims=True)
            self.feeds, self.delays = (np.array([given.get(p.name, usual) for p in ports])
                                       for given, usual in zip(together, (1.0, 0.0)))
        wave = np.array([isinstance(p, WavePort) for p in ports])
        self.guides, self.lumped = np.nonzero(wave)[0], np.nonzero(~wave)[0]
        self.sections = [problem.section(m.side(("guide", ports[n].name)), ports[n].axis)
                         for n in self.guides]
        self.flows = problem.flows()
        self.resistances = np.array([float(ports[n].impedance) for n in self.lumped])
        # a magnetic wall halves the current of a line and its power, an electric one the power only
        self.halved = [math.prod(2.0 if sign < 0 else 0.5 for a, sign in enumerate(sim.symmetry)
                                 if sign and a != ports[n].axis) for n in self.guides]
        self.lines = {ports[n].name: {} for n in self.guides}

    def __call__(self, freq: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The unknowns for each driven port, with 1 V of source or 1 W of a wave that enters, the voltages of
        the lumped ports and the amplitudes of the waves that leave the others, each ``(ports, cases)``."""
        problem, r = self.problem, self.resistances
        # the source is a current along the surface, so that the meshed part of a port has its part
        sides = problem.sources(freq, self.flows, np.conj(self.sources(freq))[self.lumped], r)
        if len(self.guides):
            which = [self.ports[n].mode_index for n in self.guides]
            modes = [problem.guided(freq, s, n) for s, n in zip(self.sections, which)]
            for n, index, found in zip(self.guides, which, modes):
                if found.fades()[index]:
                    raise ValueError(f"mode {index} of port {self.ports[n].name!r} does not propagate at "
                                     f"{freq:.6g} Hz: take higher frequencies, or a mode that does")
            for n, index, half, found in zip(self.guides, which, self.halved, modes):
                if found.line is not None:
                    self.lines[self.ports[n].name][freq] = half * np.conj(found.line[index])
            share = self.shares[self.guides, None]
            found, leaving = problem.fed(freq, modes, which, self.driven[self.guides] / share, sides)
            leaving = np.conj(leaving) * share
        else:
            found, leaving = problem.solve(freq, sides), np.empty((0, sides.shape[1]))
        return found, self.shares[self.lumped, None] * np.conj(self.flows.T @ found), leaving

    def sources(self, freq: float) -> np.ndarray:
        """What drives every port in every case, ``(ports, cases)``."""
        if self.feeds is None:
            return self.driven
        return self.driven * (self.feeds * np.exp(-2j * np.pi * freq * self.delays))[:, None]

    def scattering(self, volts: np.ndarray, leaving: np.ndarray, freqs) -> np.ndarray:
        """The S-parameters ``(frequencies, ports, cases)`` from voltages and amplitudes over frequency. Of
        ports that are driven together it is the part of each voltage that they send back, as large as that
        of a driven port that nothing leaves."""
        if self.feeds is not None:
            return 2 * volts - np.array([self.sources(f) for f in freqs])
        out = np.empty((len(volts), *self.driven.shape), dtype=np.complex128)
        out[:, self.guides] = leaving
        out[:, self.lumped] = volts / np.sqrt(2 * self.resistances[:, None])
        for case, k in enumerate(np.argmax(self.driven, axis=0)):
            if k in self.lumped:
                out[:, :, case] *= math.sqrt(8 * self.ports[k].impedance)          # the source has 1 V
                out[:, k, case] -= 1.0
        return out


class _Fields:
    """The fields at the points of the monitors, those beyond a plane of symmetry from their mirror images."""

    def __init__(self, sim, m: meshing.Mesh, samples: _Samples, problem: equations.Problem):
        points, self.signs = samples.folded()
        self.problem, self.unit = problem, m.unit
        self.points = Points(problem.space, m.inward(points))
        if len(points):
            _check_points(sim, m, points, self.points.cell < 0)

    def __call__(self, unknowns: np.ndarray, freq: float) -> np.ndarray:
        """Electric (V/um) and magnetic field (A/um) of every case, ``(cases, points, 6)``, from the unknowns
        ``(unknowns, cases)``."""
        electric, curl = self.points.fields(unknowns)
        magnetic = curl / (1j * self.problem.wave_number(freq) * ETA_0)
        return np.concatenate([electric, magnetic], axis=2) * self.signs / self.unit


def _describe(m: meshing.Mesh, problem: equations.Problem) -> str:
    smallest, largest = m.edge_lengths()
    return (f"mesh: {len(m.cells)} tetrahedra, {len(m.nodes)} nodes, edges from {smallest:.4g} to "
            f"{largest:.4g} um\nunknowns: {problem.size}, entries of the matrix: "
            f"{len(problem.pattern.columns)}\n")


def run(sim, ports=None, freqs=None, drive=None, *, feeds: dict | None = None, delays: dict | None = None,
        sweep: float | None = None, progress=None, info: dict | None = None, order: int | None = None,
        density: float | None = None,
        per_wavelength: float | None = None, edges: float = meshing.AT_EDGES, finest: float = 0.0,
        sizes: dict | None = None, shell: float | None = None, max_elements: float | None = None):
    """Solve a simulation with finite elements, one frequency after the other.

    The structures, media, walls, symmetries, plane waves, ports and monitors are those of the
    simulation. Its grid only says where a field monitor has its samples; ``run_time`` and the
    spectrum of the source play no part.

    Example::

        from openem import em, fem
        wave = em.PlaneWave(...)                 # or em.TFSF(...)
        sim = em.Simulation(..., sources=[wave], monitors=[em.FieldMonitor(..., name="near")])
        data = fem.run(sim)
        data["near"].Ez

        line = em.Simulation(..., structures=[...])
        ports = [openem.rf.LumpedPort("in", ...), openem.rf.LumpedPort("out", ...)]
        result = fem.run(line, ports, freqs=np.linspace(1e9, 5e9, 9))
        result.s_param("out", "in")

    Args:
        sim: An :class:`openem.em.Simulation`, a description (a dict of :mod:`openem.spec`) or what
            :func:`openem.spec.build` made of one. The last two bring their own ports, frequencies, driven
            ports and, with ``"solver": "fem"``, orders and sizes of the elements; what is given here as
            well goes before it.
        ports: :class:`openem.rf.LumpedPort` objects, each a flat rectangle between two conductors (or a
            line, which is solved as a strip a quarter of its length wide, or less on narrow conductors),
            :class:`openem.rf.WavePort` and :class:`openem.fem.CoaxialPort` objects. The guide of a wave
            port goes on behind it: nothing drawn there, over the size of the port, plays a part. Between two
            periodic sides, a lumped port over the whole end of the domain with the impedance 376.73 ohm x
            length / width sends and absorbs a plane wave at normal incidence.
        freqs: Frequencies in Hz. The ones of the monitors are always solved. Each costs a solution; see
            ``sweep``.
        drive: Names of the ports to drive; all by default.
        feeds, delays: With one of them the driven ports, lumped ones, are driven at the same time, as
            :func:`openem.rf.solve_together` does it, and the result is an :class:`openem.rf.ActiveData`.
        sweep: With ports: solve only at as many of ``freqs`` as it takes until two more solutions move no
            S-parameter at any of them by more than this, and draw the curve through those
            (:func:`openem.rf.between`). 1e-3 takes eight to fifteen for most bands. 0, the default, solves
            at all.
        progress: Called as ``progress(number, freq)`` before each solution. What it raises ends the run.
        info: Is filled with the numbers of ``cells`` (tetrahedra), ``unknowns`` and ``solutions``.
        order: Order of the elements, 1 to 3; 2 by default.
        density: Divides the size of all elements. Solve with 1, the default, and, say, 1.4 to see how
            far a result still moves.
        per_wavelength, edges, finest, sizes, shell, max_elements: See :func:`openem.fem.mesh.make`.

    Returns:
        With ports an :class:`openem.rf.PortData`, whose ``sim_data`` holds the fields of each driven
        port for a source of 1 V, or for 1 W that enters through a wave port; otherwise a
        :class:`openem.em.SimulationData`.
    """
    from openem import spec
    chosen = dict(order=2, density=1.0, sizes=None, max_elements=3e6, sweep=0.0)
    if isinstance(sim, dict):
        sim = spec.build(sim)
    if isinstance(sim, spec.Built):
        if "resonances" in sim.spec:
            raise ValueError('a description that asks for "resonances" is one for openem.fem.modes')
        if drive is None and not (feeds or delays):
            drive, feeds, delays = sim.drive or None, sim.feeds.get("feeds"), sim.feeds.get("delays")
        ports = sim.ports if ports is None else ports
        freqs = sim.freqs if freqs is None else freqs
        chosen.update(sim.fem)
        sim = sim.sim
    order, density, sizes, max_elements, sweep = (
        chosen[name] if value is None else value for name, value in (
            ("order", order), ("density", density), ("sizes", sizes), ("max_elements", max_elements),
            ("sweep", sweep)))
    sim, ports = _own(sim), list(ports or [])
    asked = np.unique(np.atleast_1d(np.asarray([] if freqs is None else freqs, dtype=np.float64)))
    shown = np.unique(np.concatenate([np.empty(0), *(np.asarray(m.freqs, float) for m in sim.monitors
                                                     if hasattr(m, "freqs"))]))
    every_one = np.union1d(asked, shown)
    if not len(every_one):
        raise ValueError("give freqs, or a monitor with frequencies")
    for p in ports:
        if not isinstance(p, (LumpedPort, WavePort, meshing.CoaxialPort)):
            raise NotImplementedError(f"port {p.name!r} is a {type(p).__name__}: openem.fem takes lumped "
                                      "and wave ports, and a CoaxialPort at the end of a coaxial line")
    if ports and sim.sources:
        raise NotImplementedError("openem.fem takes ports or a plane wave, not both")
    drive = [p.name for p in ports] if drive is None else [drive] if isinstance(drive, str) else list(drive)
    unknown = set(drive) - {p.name for p in ports}
    if unknown:
        raise ValueError(f"drive names {sorted(unknown)}, which are no ports")
    drive = [p.name for p in ports if p.name in drive]
    together = feeds is not None or delays is not None
    if together and any(isinstance(p, WavePort) for p in ports):
        raise NotImplementedError("only lumped ports are driven at the same time: drive wave ports one by "
                                  "one, and add the results")
    sim, ports = _with_widths(_with_grid(sim, every_one), ports)
    wave = None if ports else _wave(sim, every_one)
    samples = _Samples(sim)
    plans = _plans(sim, samples, every_one)
    m = meshing.make(sim, every_one, ports=ports, order=order, per_wavelength=per_wavelength, density=density,
                     edges=edges, finest=finest, sizes=sizes, shell=shell, max_elements=max_elements)
    if wave is not None and (any(matched and medium != sim.medium for medium, matched in m.volumes)
                             or "wall" in m.faces and -1 not in sim.symmetry):
        raise NotImplementedError("a plane wave needs objects that end inside the domain: one of them "
                                  "reaches an absorbing side")
    problem = _problem(sim, m, ports, order, every_one, wave=wave is not None)
    fields_of = _Fields(sim, m, samples, problem)
    text, answers, fields = _describe(m, problem), {}, {}
    if wave is None:
        solve_ports = _Ports(ports, drive, sim, m, problem, (feeds or {}, delays or {}) if together else None)
    else:
        centre = np.array(m.centre)
        every = np.concatenate(samples.lists) if samples.lists else np.empty((0, 3))
        # inside a conductor, where there is no element, the whole field is zero
        inner = ~wave.outside(every) & (fields_of.points.cell >= 0)

    def solve_at(f: float) -> None:
        nonlocal text
        if progress is not None:
            progress(len(answers) + 1, f)
        start = time.perf_counter()
        if wave is None:
            found, *answers[f] = solve_ports(f)
            if f in shown:
                fields[f] = fields_of(found, f)
        else:
            strength = wave.strength[f]
            incident = equations.PlaneWave(wave.direction[f], wave.polarization[f] * strength * m.unit,
                                           wave.index)
            around = (_permittivity(sim.medium, sim), lambda f: 1.0)
            values = fields_of(problem.scattered(f, [incident], around), f)
            values[0, inner] += wave.fields(every[inner], centre, f)
            answers[f], fields[f] = None, values
        solver = problem.solver
        text += (f"{f:.6g} Hz: {time.perf_counter() - start:.2f} s, factors in "
                 f"{'single' if solver.single else 'double'} precision, residual {solver.residual:.1e} after "
                 f"{solver.solves} solves\n")

    def data_of(case: int) -> SimulationData:
        """The monitors of one driven port, or of the plane wave."""
        made = []
        for mon, plan in plans:
            made.append(plan(np.stack([fields[float(f)][case] for f in mon.freqs])))
        return SimulationData(simulation=sim, data=tuple(made), log=text)
    asked = asked if len(asked) else every_one
    if wave is None and sweep > 0:
        for f in shown:
            solve_at(float(f))
        moved = _sweep(solve_at, answers, solve_ports, asked, sweep)
        text += f"{len(answers)} solutions; the last one moved the S-parameters by {moved:.1e}\n"
    else:
        for f in every_one:
            solve_at(float(f))
    if info is not None:
        info.update(cells=len(m.cells), unknowns=problem.size, solutions=len(answers))
    if wave is not None:
        return data_of(0)
    return (_active_data if together else _port_data)(solve_ports, drive, asked, answers, data_of)


def _curves(answers: dict, freqs) -> list[np.ndarray]:
    """The voltages and the amplitudes of ``answers`` at ``freqs``, each ``(frequencies, ports, cases)``."""
    from openem.rf import between
    solved = sorted(answers)
    table = [np.array([answers[f][n] for f in solved]) for n in (0, 1)]
    if np.all(np.isin(freqs, solved)):
        return [t[np.searchsorted(solved, freqs)] for t in table]
    cut = table[0].shape[1]
    return np.split(between(solved, np.concatenate(table, axis=1), freqs), [cut], axis=1)


def _sweep(solve_at, answers: dict, solved_ports: _Ports, freqs, tolerance: float) -> float:
    """Solve at some of ``freqs`` until two more solutions move no S-parameter at any of them by more than
    ``tolerance``, or none is left; returns by how much the last one did."""
    def solve(numbers):
        for n in numbers:
            if freqs[n] not in answers:
                solve_at(float(freqs[n]))

    solve(np.unique(np.linspace(0, len(freqs) - 1, FIRST).round().astype(int)))
    last, quiet, moved = None, 0, math.inf
    while True:
        now = solved_ports.scattering(*_curves(answers, freqs), freqs)
        left = np.nonzero(~np.isin(freqs, list(answers)))[0]
        if last is not None:
            change = np.abs(now - last).max(axis=(1, 2))
            moved = float(change.max())
            quiet = quiet + 1 if moved < tolerance else 0
        if quiet == 2 or not len(left):
            return 0.0 if last is None else moved
        if last is None or quiet:             # in the middle of the widest gap
            solved = np.array(sorted(answers))
            gap = np.argmax(np.diff(solved))
            pick = left[np.argmin(np.abs(freqs[left] - (solved[gap] + solved[gap + 1]) / 2))]
        else:                                 # where the curve moves most
            pick = left[np.argmax(change[left])]
        solve([pick])
        last = now


def _port_data(solved_ports: _Ports, drive, freqs, answers: dict, data_of):
    """Voltages, currents and S-parameters as :func:`openem.rf.solve` gives them."""
    from openem import rf
    ports, lumped = solved_ports.ports, solved_ports.lumped
    names, r = [p.name for p in ports], solved_ports.resistances[:, None]
    volts, leaving = _curves(answers, freqs)
    s = np.full((len(freqs), len(ports), len(ports)), np.nan, dtype=np.complex128)
    s[:, :, [names.index(name) for name in drive]] = solved_ports.scattering(volts, leaving, freqs)
    out = rf.PortData(ports=ports, freqs=np.asarray(freqs), s=s, line={
        name: _curves({f: (np.array([[z]]), np.empty((0, 1))) for f, z in values.items()}, freqs)[0].ravel()
        for name, values in solved_ports.lines.items() if values})
    for n, name in enumerate(drive):
        k = names.index(name)
        v = volts[:, :, n].T
        if k in lumped:
            source = (lumped == k)[:, None] * 1.0
            whole, current = (np.full((len(ports), len(freqs)), np.nan, complex) for _ in range(2))
            whole[lumped], current[lumped] = v, (source - v) / r
            out.v[name], out.i[name] = whole, current
            out.voltage_time[name] = (np.empty(0), np.empty((len(lumped), 0)))
        else:
            out.incident[name] = np.ones(len(freqs))
        out.sim_data[name] = data_of(n)
        out.tail[name], out.truncation[name], out.decayed[name] = 0.0, 0.0, True
    return out


def _active_data(solved_ports: _Ports, drive, freqs, answers: dict, data_of):
    """Ports that are driven together, as :func:`openem.rf.solve_together` gives them."""
    from openem import rf
    volts, _ = _curves(answers, freqs)
    source = np.array([solved_ports.sources(f)[:, 0] for f in freqs]).T
    volts, names = volts[:, :, 0].T, [p.name for p in solved_ports.ports]
    reference = source[names.index(drive[0])]
    reflection = np.full(volts.shape, np.nan, dtype=np.complex128)
    rows = [names.index(name) for name in drive]
    reflection[rows] = 2 * volts[rows] / source[rows] - 1
    return rf.ActiveData(
        ports=solved_ports.ports, freqs=np.asarray(freqs), driven=drive, reflection=reflection,
        source=source / reference, v=volts / reference,
        i=(source - volts) / solved_ports.resistances[:, None] / reference,
        voltage_time=(np.empty(0), np.empty((len(names), 0))), decayed=True, truncation=0.0,
        sim_data=data_of(0))


@dataclass
class Modes:
    """Resonances, by their distance from the frequency asked for, or from the low to the high end of a band.

    Attributes:
        freqs: Real frequencies in Hz.
        q: Quality factors, ``inf`` without any loss.
        data: For each of them the data of the monitors of the simulation, at its frequency instead of
            theirs, with the largest sampled electric field at 1 V/um.
        strength: In a band: how strongly each of them still rings at a few places after a short pulse has
            struck the structure there, as a part of the strongest.
        log: The size of the mesh and of the matrix.
    """

    freqs: np.ndarray
    q: np.ndarray
    data: list = field(default_factory=list)
    strength: np.ndarray | None = None
    log: str = ""


#: There may be fewer resonances than this in an octave of a band.
IN_A_BAND = 512
#: The least quality factor of a resonance in a band. One below it is over within a period or two, as those of
#: the layers that absorb are for the most part, and its frequency means little.
LEAST_Q = 3
#: Resonances nearer to each other than this part of their frequency are looked for together.
CLOSE = 0.01
#: The layers that absorb have resonances as well. Calculated for the frequency of one of them they are other
#: layers, and its field is another one, while the field of a structure stays. Of two fields without anything
#: in common no more than one has a cosine above this with a third.
SAME = math.sqrt(0.5)


def _in_band(problem: equations.Problem, low: float, high: float) -> tuple:
    """What :meth:`openem.fem.problem.Problem.resonances` gives for all resonances from low to high with the
    least quality factor or more: searched octave by octave, so that what it finds is always nearer than the
    gradients at zero."""
    found, unknowns = [], []
    while low < high:
        end = min(2 * low, high)
        middle = math.sqrt((low ** 2 + end ** 2) / 2)            # the nearest ones are so by the squares
        reach = math.hypot((end ** 2 - low ** 2) / 2, end ** 2 / LEAST_Q)
        f, x = problem.resonances(middle, IN_A_BAND, reach)
        if len(f) == IN_A_BAND:
            raise ValueError(f"there are more than {IN_A_BAND} resonances between {low:.6g} and {end:.6g} "
                             "Hz: give a narrower band")
        if end < high:                     # the next one starts between two resonances, not at one
            before, after = f.real[f.real <= end], f.real[f.real > end]
            end = (max([low, *before]) + min([math.sqrt(middle ** 2 + reach), *after])) / 2
        order = np.argsort(f.real)
        order = order[(f.real[order] >= low) & (f.real[order] <= end)
                      & (f.real[order] >= -2 * LEAST_Q * f.imag[order])]
        found.append(f[order])
        unknowns.append(x[:, order])
        low = end
    return np.concatenate(found), np.hstack(unknowns)


def _followed(problem: equations.Problem, freq: complex, field: np.ndarray, others: int,
              least: float) -> tuple:
    """A resonance with its media and layers taken at its own frequency: ``(frequency, field, same)``, where
    ``same`` is the cosine between the field and that before. So many others lie near it. Of resonances at one
    frequency any sum is one as well: taken is the sum next to the field before, so that two stay two. Once
    ``same`` is below ``least`` the search ends."""
    first = field = field / np.linalg.norm(field)
    for _ in range(8):
        near, fields = problem.resonances(freq.real, min(others + 2, problem.size - 2))
        alike = np.abs(fields.conj().T @ field)[:, 0] / np.linalg.norm(fields, axis=0)
        found = near[np.argmax(alike)]
        fields = fields[:, np.abs(near - found) < 1e-6 * abs(found)]
        field = fields @ np.linalg.lstsq(fields, field, rcond=None)[0]
        field, moved, freq = field / np.linalg.norm(field), abs(found / freq - 1), found
        same = abs(np.vdot(first, field))
        if moved < 1e-7 or same < least:
            break
    return freq, field, same


def _strengths(found, electric, band) -> np.ndarray:
    """How strongly the resonances ring after the pulse of :func:`openem.resonance.ring`, from their fields
    ``(resonances, places, 3)``."""
    from openem.resonance import kicks, strike
    if not len(found):
        return np.zeros(0)
    middle, width, after = strike(band)
    # a current excites a resonance by its field there, over the integral of eps E . E, which is one
    excited = np.einsum("npa,pa->n", electric, kicks(electric.shape[1]))
    rings = np.abs(excited) * np.abs(electric).max(axis=(1, 2)) * np.exp(
        2 * np.pi * found.imag * after - ((found.real - middle) / width) ** 2 / 2)
    return rings / rings.max()


def modes(sim, near=None, count: int = 1, *, ports=None, at=None, weakest: float = 1e-4,
          info: dict | None = None, order: int | None = None, density: float | None = None,
          per_wavelength: float | None = None, edges: float = meshing.AT_EDGES, sizes: dict | None = None,
          shell: float | None = None, max_elements: float | None = None) -> Modes:
    """The resonances of a structure: the ``count`` nearest to a frequency, or all in a band.

    Losses in the media, in walls of a :class:`openem.em.LossyMetalMedium` and by radiation into
    absorbing sides count in the quality factor. What depends on the frequency is taken at each
    resonance: the problem is solved again there until it no longer moves. The monitors may be field
    monitors only.

    Example::

        walls = em.LossyMetalMedium(conductivity=57, frequency_range=(9e9, 10e9))
        sim = em.Simulation(
            size=(30e3, 30e3, 30e3), run_time=1e-9,
            boundary_spec=em.BoundarySpec.all_sides(em.PECBoundary()),
            structures=[em.Structure(geometry=em.Box(size=(em.inf,) * 3), medium=walls),
                        em.Structure(geometry=em.Sphere(radius=13.5e3), medium=em.Medium())])
        found = fem.modes(sim, near=9.7e9, count=3)
        found.freqs, found.q

    Args:
        sim: As for :func:`run`. A description brings its band, its ports and its ``"resonances"``.
        near: A frequency in Hz, or the lowest and the highest one of a band.
        count: How many, next to one frequency; of a band all with a quality factor of 3 or more are found.
        ports: Lumped ports that load the structure with their impedances; none is driven.
        at: In a band: places ``(n, 3)`` in um where the structure is struck and heard, by default a few
            without symmetry (:func:`openem.resonance.places`).
        weakest: In a band: what rings weaker there than this part of the strongest is left out. So is what
            belongs to the layers that absorb, which shows in a field that changes with the layers.
        info: Is filled with the numbers of ``cells`` (tetrahedra), ``unknowns`` and ``solutions``, which are
            the resonances found.
        order, density, per_wavelength, edges, sizes, shell, max_elements: See :func:`run`.
    """
    from openem import resonance, spec
    chosen = dict(order=2, density=1.0, sizes=None, max_elements=3e6)
    if isinstance(sim, dict):
        sim = spec.build(sim)
    if isinstance(sim, spec.Built):
        near = (float(sim.freqs.min()), float(sim.freqs.max())) if near is None else near
        ports = sim.ports if ports is None else ports
        asked = sim.spec.get("resonances", {})
        weakest = asked.get("weakest", weakest)
        if at is None and asked.get("at", "auto") != "auto":
            at = np.array(asked["at"]) * sim.scale
        chosen.update((name, sim.fem[name]) for name in chosen if name in sim.fem)
        sim = sim.sim
    chosen.update((name, value) for name, value in (("order", order), ("density", density), ("sizes", sizes),
                                                    ("max_elements", max_elements)) if value is not None)
    if near is None:
        raise ValueError("give near: a frequency in Hz, or the lowest and the highest one of a band")
    band = None if np.ndim(near) == 0 else tuple(float(f) for f in near)
    low, high = band or (float(near), float(near))
    if band:
        resonance.strike(band)                                   # refuses a band that is none
    sim, ports = _with_grid(_own(sim), [high]), list(ports or [])
    if sim.sources:
        raise ValueError("resonances have no source: take the sources out of the simulation")
    if any(not isinstance(mon, FieldMonitor) for mon in sim.monitors):
        raise NotImplementedError("modes takes field monitors only")
    if any(isinstance(p, WavePort) for p in ports):
        raise NotImplementedError("modes takes lumped ports as loads, and no wave ports: end the guide with "
                                  "an absorbing side")
    sim, ports = _with_widths(sim, ports)
    samples = _Samples(sim)
    plans = [(mon, _field_plan(sim, mon.updated_copy(freqs=[low]), samples)) for mon in sim.monitors]
    heard = []
    if band:
        try:
            at = resonance.places(sim) if at is None else np.atleast_2d(np.asarray(at, dtype=np.float64))
        except ValueError as problem:
            raise ValueError(f"{problem} (at)") from problem
        heard = [samples.grid(*p[:, None])[0].start for p in at]
    m = meshing.make(sim, (low, high), ports=ports, per_wavelength=per_wavelength, edges=edges, shell=shell,
                     **chosen)
    problem = _problem(sim, m, ports, chosen["order"], [low, high])
    fields_of = _Fields(sim, m, samples, problem)
    strength = None
    if band:
        found, unknowns = _in_band(problem, low, high)
        strength = _strengths(found, fields_of(unknowns, low)[:, heard, :3], band)
        keep = strength >= weakest
        found, unknowns, strength = found[keep], unknowns[:, keep], strength[keep]
    else:
        found, unknowns = problem.resonances(low, count)
    changes = bool(problem.surfaces) or problem.layers is not None or not np.array_equal(
        problem.tensors(0.9 * low), problem.tensors(1.1 * high))
    found, kept = list(found), []
    for n, freq in enumerate(found):
        if changes:
            others = int(np.sum(np.abs(np.array(found) - freq) < CLOSE * abs(freq))) - 1
            least = SAME if band else 0.0
            found[n], unknowns[:, n:n + 1], same = _followed(problem, freq, unknowns[:, n:n + 1], others,
                                                             least)
            if same < least:
                continue
        kept.append(n)
    freqs = np.array(found, dtype=np.complex128)[kept]
    lossless = np.abs(freqs.imag) <= 1e-9 * freqs.real
    out = Modes(freqs=freqs.real, strength=None if strength is None else strength[kept],
                q=np.where(lossless, math.inf, -freqs.real / (2 * np.where(lossless, -1.0, freqs.imag))),
                log=_describe(m, problem))
    for n, freq in zip(kept, out.freqs):
        values = fields_of(unknowns[:, n:n + 1], freq)
        values = values / max(np.abs(values[..., :3]).max(initial=0.0), 1e-300)
        out.data.append(SimulationData(simulation=sim, log=out.log, data=tuple(
            plan(values, [freq]) for _, plan in plans)))
    if info is not None:
        info.update(cells=len(m.cells), unknowns=problem.size, solutions=len(kept))
    return out
