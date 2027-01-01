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
from openem.scene import projection, waves
from openem.waveports import WavePort

COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
#: Samples per wavelength on the faces of a projection monitor
PROJECTED = 50
#: Flux is integrated in patches of this part of a wavelength, with four Gauss points along each side
PATCH = 0.2
#: Solutions that a sweep over many frequencies begins with
FIRST = 5
#: With an element shorter than this part of the wavelength over 2 pi the potentials of
#: :mod:`openem.fem.space` are used: a little more work than without them, and no loss of digits
SMALL = 3e-3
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

    def data(fields):
        made = {}
        for comp, ((at, shape), (x, y, z)) in where.items():
            values = fields[:, at, COMPONENTS.index(comp)].reshape(-1, *shape).transpose(1, 2, 3, 0)
            made[comp] = ScalarFieldDataArray(values, coords=dict(x=x, y=y, z=z, f=list(mon.freqs)))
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
    """A plane wave: unit vectors, and per frequency its field (V/um) at the centre of the domain."""

    source: object
    index: float
    direction: np.ndarray
    polarization: np.ndarray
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
        k = 2 * np.pi * freq * self.index / C_0 * self.direction
        phase = self.strength[freq] * np.exp(1j * (points - centre) @ k)
        magnetic = np.cross(self.direction, self.polarization) * self.index / ETA_0
        return phase[:, None] * np.concatenate([self.polarization, magnetic])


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
    direction, polarization = waves.travel(src), waves.polarization(src)
    if src.angle_theta and isinstance(src.angular_spec, FixedInPlaneKSpec) and any(
            abs(f / src.source_time.freq0 - 1) > 1e-9 for f in freqs):
        raise NotImplementedError("a tilted plane wave with FixedInPlaneKSpec changes its angle with the "
                                  "frequency: give it angular_spec=FixedAngleSpec(), or solve at its freq0")
    for a, sign in enumerate(sim.symmetry):
        across = abs(polarization[a])
        if sign and (abs(direction[a]) > 1e-9 or abs(across - (sign < 0)) > 1e-9):
            raise ValueError(f"the plane wave does not have the symmetry {sign} along {'xyz'[a]}")
    # the strength of the sources of OpenEM: a TFSF carries 1 W/um^2 along its axis, a PlaneWave 1 W
    # through the plane of the grid that it crosses, with its absorbing cells; the phase is zero at the
    # centre of the plane it enters by
    axis = src.injection_axis
    start = np.array(src.center, dtype=np.float64)
    if isinstance(src, TFSF):
        start[axis] = src.bounds[0 if src.direction == "+" else 1][axis]
        power = 1.0 / abs(direction[axis])
    else:
        b, c = (a for a in range(3) if a != axis)
        low, high = _edges(sim)
        if any(src.bounds[0][a] > low[a] or src.bounds[1][a] < high[a] for a in (b, c)):
            raise NotImplementedError("openem.fem takes a PlaneWave only over the whole domain: give it an "
                                      "infinite size across its axis, or use a TFSF")
        lines = sim.grid.boundaries.to_list
        power = 1.0 / (np.ptp(lines[b]) * np.ptp(lines[c])) / abs(direction[axis])
    start = np.where(np.isfinite(start), start, sim.center)
    amplitude = math.sqrt(2 * ETA_0 * power / index)
    away = (np.array(sim.center) - start) @ direction
    return _Wave(src, index, direction, polarization, {
        f: amplitude * np.exp(2j * np.pi * f * index / C_0 * away) for f in freqs})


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

def _permittivity(medium):
    """The relative permittivity as a function of the frequency: a number, a diagonal or a matrix."""
    if not medium.is_spatially_uniform:
        raise NotImplementedError(f"openem.fem needs uniform media, not a {type(medium).__name__}")
    if getattr(medium, "nonlinear_spec", None) or getattr(medium, "modulation_spec", None):
        raise NotImplementedError("openem.fem takes linear media that do not change in time")
    return lambda f: np.array([[complex(medium.eps_comp(a, b, f)) for b in range(3)] for a in range(3)])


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
        m.nodes, m.cells, m.bodies, [(_permittivity(medium), lambda f: 1.0) for medium, _ in m.volumes],
        unit=m.unit, order=order, conductors=m.side("pec", "wall"), ends=m.side("behind"), surfaces=surfaces,
        matched=[n for n, (_, matched) in enumerate(m.volumes) if matched], layers=layers, middle=middle,
        potentials=2 * math.pi * min(freqs) / C_0 * m.edge_lengths()[0] < SMALL)


class _Ports:
    """Ports of both kinds: what enters and leaves through them, with the time dependence exp(+i w t) of
    :mod:`openem.rf`. The square of the amplitude of a wave is its power."""

    def __init__(self, ports, drive, sim, m: meshing.Mesh, problem: equations.Problem):
        self.ports, self.problem, self.shares = ports, problem, _shares(ports, sim)
        self.driven = np.array([[float(p.name == n) for n in drive] for p in ports])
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
        sides = problem.sources(freq, self.flows, self.driven[self.lumped], r)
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

    def scattering(self, volts: np.ndarray, leaving: np.ndarray) -> np.ndarray:
        """The S-parameters ``(frequencies, ports, cases)`` from voltages and amplitudes over frequency."""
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


def run(sim, ports=None, freqs=None, drive=None, *, order: int = 2, density: float = 1.0,
        per_wavelength: float | None = None, edges: float = meshing.AT_EDGES, finest: float = 0.0,
        sizes: dict | None = None, shell: float | None = None, max_elements: float = 3e6,
        sweep: float = 0.0, progress=None):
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
            :func:`openem.spec.build` made of one. The last two bring their own ports, frequencies and
            driven ports.
        ports: :class:`openem.rf.LumpedPort` objects, each a flat rectangle between two conductors,
            :class:`openem.rf.WavePort` and :class:`openem.fem.CoaxialPort` objects. The guide of a wave
            port goes on behind it: nothing drawn there, over the size of the port, plays a part. Between two
            periodic sides, a lumped port over the whole end of the domain with the impedance 376.73 ohm x
            length / width sends and absorbs a plane wave at normal incidence.
        freqs: Frequencies in Hz. The ones of the monitors are always solved. Each costs a solution; see
            ``sweep``.
        drive: Names of the ports to drive; all by default.
        order: Order of the elements, 1 to 3.
        density: Divides the size of all elements. Solve with 1 and, say, 1.4 to see how far a
            result still moves.
        per_wavelength, edges, finest, sizes, shell, max_elements: See :func:`openem.fem.mesh.make`.
        sweep: With ports: solve only at as many of ``freqs`` as it takes until two more solutions move no
            S-parameter at any of them by more than this, and draw the curve through those
            (:func:`openem.rf.between`). 1e-3 takes eight to fifteen for most bands. 0 solves at all.
        progress: Called as ``progress(number, freq)`` before each solution. What it raises ends the run.

    Returns:
        With ports an :class:`openem.rf.PortData`, whose ``sim_data`` holds the fields of each driven
        port for a source of 1 V, or for 1 W that enters through a wave port; otherwise a
        :class:`openem.em.SimulationData`.
    """
    from openem import spec
    if isinstance(sim, dict):
        sim = spec.build(sim)
    if isinstance(sim, spec.Built):
        ports = sim.ports if ports is None else ports
        drive = (sim.drive or None) if drive is None else drive
        freqs = sim.freqs if freqs is None else freqs
        sim = sim.sim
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
    sim = _with_grid(sim, every_one)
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
        solve_ports = _Ports(ports, drive, sim, m, problem)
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
            incident = equations.PlaneWave(wave.direction, wave.polarization * strength * m.unit, wave.index)
            around = (_permittivity(sim.medium), lambda f: 1.0)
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
    return data_of(0) if wave is not None else _port_data(solve_ports, drive, asked, answers, data_of)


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
        now = solved_ports.scattering(*_curves(answers, freqs))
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
    s[:, :, [names.index(name) for name in drive]] = solved_ports.scattering(volts, leaving)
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


@dataclass
class Modes:
    """Resonances, by their distance from the frequency asked for.

    Attributes:
        freqs: Real frequencies in Hz.
        q: Quality factors, ``inf`` without any loss.
        data: For each of them the data of the monitors of the simulation, whatever their frequencies,
            with the largest sampled electric field at 1 V/um.
        log: The size of the mesh and of the matrix.
    """

    freqs: np.ndarray
    q: np.ndarray
    data: list = field(default_factory=list)
    log: str = ""


def modes(sim, near: float, count: int = 1, *, order: int = 2, density: float = 1.0,
          per_wavelength: float | None = None, edges: float = meshing.AT_EDGES, sizes: dict | None = None,
          shell: float | None = None, max_elements: float = 3e6) -> Modes:
    """The ``count`` resonances of a structure nearest to the frequency ``near`` (Hz).

    Losses in the media, in walls of a :class:`openem.em.LossyMetalMedium` and by radiation into
    absorbing sides count in the quality factor. What depends on the frequency is taken at each
    resonance: the problem is solved again there until it no longer moves. The monitors may be field
    monitors only. For the other arguments see :func:`run`.

    Example::

        walls = em.LossyMetalMedium(conductivity=57, frequency_range=(9e9, 10e9))
        sim = em.Simulation(
            size=(30e3, 30e3, 30e3), run_time=1e-9,
            boundary_spec=em.BoundarySpec.all_sides(em.PECBoundary()),
            structures=[em.Structure(geometry=em.Box(size=(em.inf,) * 3), medium=walls),
                        em.Structure(geometry=em.Sphere(radius=13.5e3), medium=em.Medium())])
        found = fem.modes(sim, near=9.7e9, count=3)
        found.freqs, found.q
    """
    sim = _with_grid(_own(sim), [near])
    if sim.sources:
        raise ValueError("resonances have no source: take the sources out of the simulation")
    if any(not isinstance(mon, FieldMonitor) for mon in sim.monitors):
        raise NotImplementedError("modes takes field monitors only")
    samples = _Samples(sim)
    plans = [(mon, _field_plan(sim, mon.updated_copy(freqs=[near]), samples)) for mon in sim.monitors]
    points, signs = samples.folded()
    m = meshing.make(sim, near, order=order, per_wavelength=per_wavelength, density=density, edges=edges,
                     sizes=sizes, shell=shell, max_elements=max_elements)
    problem = _problem(sim, m, (), order, [near, near])
    fields_of = _Fields(sim, m, samples, problem)
    found, unknowns = problem.resonances(near, count)
    changes = bool(problem.surfaces) or problem.layers is not None or not np.array_equal(
        problem.tensors(0.9 * near), problem.tensors(1.1 * near))
    out = Modes(freqs=np.zeros(count), q=np.zeros(count), log=_describe(m, problem))
    for n, freq in enumerate(found):
        shown = unknowns[:, n:n + 1]
        for _ in range(8 if changes else 0):
            # the same mode is the one nearest to where it was; its neighbours are asked for too, so that
            # two at the same frequency keep their order
            again, others = problem.resonances(freq.real, min(count, 3))
            pick = int(np.argmin(np.abs(again - freq)))
            moved, freq, shown = abs(again[pick] / freq - 1), again[pick], others[:, pick:pick + 1]
            if moved < 1e-7:
                break
        out.freqs[n] = freq.real
        out.q[n] = -freq.real / (2 * freq.imag) if abs(freq.imag) > 1e-9 * freq.real else math.inf
        values = fields_of(shown, freq.real)
        values = values / max(np.abs(values[..., :3]).max(initial=0.0), 1e-300)
        out.data.append(SimulationData(simulation=sim, data=tuple(plan(values) for _, plan in plans),
                                       log=out.log))
    return out
