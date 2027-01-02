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
from openem.em.constants import C_0, EPSILON_0
from openem.em.data import (DiffractionData, DiffractionDataArray, FieldData, FluxData, FluxDataArray,
                            ModeAmpsDataArray, ModeData, ModeIndexDataArray, PermittivityData,
                            ScalarFieldDataArray, SimulationData)
from openem.em.grid import GridSpec
from openem.em.mode import ModeSpec
from openem.em.monitor import (AbstractFieldProjectionMonitor, DiffractionMonitor, FieldMonitor,
                               FluxMonitor, ModeMonitor, PermittivityMonitor)
from openem.em.source import TFSF, FixedInPlaneKSpec, ModeSource, PlaneWave
from openem.em.lumped import CoaxialLumpedResistor, LinearLumpedElement
from openem.fem import mesh as meshing
from openem.fem import problem as equations
from openem.fem.assembly import Layers
from openem.fem.fields import Points
from openem.fem.guide import MORE
from openem.fem.sweep import over_a_band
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
#: Frequencies of a band at which the modes of wave ports are found at least
GUIDED = 9
#: With an element shorter than this part of the wavelength over 2 pi the potentials of
#: :mod:`openem.fem.space` are used. They take a tenth more memory and the same time, lose no digits at low
#: frequencies, and single precision suffices for the factors however small the elements are.
SMALL = 5e-2
#: What a matched layer may send back of a wave that meets it straight on, as a part of its field, if it were
#: not for the size of the elements
REFLECTION = 1e-5
#: The smallest part of its wave number that a wave has across the matched layers they are made for
GRAZING = 0.25
#: How much of the damping of a wave the matched layers add to what dies away by itself between periodic
#: sides. More makes the waves in the layers too short for the elements there: on gratings the error was least
#: with a quarter to a half
SLOWER = 0.25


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
        for a in meshing.without_extent(self.sim):        # the fields are the same all along it
            points[:, a] = self.sim.center[a]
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


def _on_grid(sim, mon, comps) -> tuple:
    """The part of the grid of the simulation that a monitor covers, and ``{component: [x, y, z]}``: where
    that grid has each component, without what lies beyond the domain."""
    from openem.nb.backend import _apply_interval_space, _comp_coords
    grid, where = sim.discretize_monitor(mon), {}
    low, high = _edges(sim)
    for comp in comps:
        axes = _apply_interval_space(mon, *_comp_coords(grid, comp, colocate=mon.colocate))
        # the points of the grid beyond the domain lie in its absorbing cells, which are not those here
        where[comp] = [a if len(a) == 1 else a[(a >= lo - 1e-9) & (a <= hi + 1e-9)]
                       for a, lo, hi in zip(axes, low, high)]
    return grid, where


def _permittivity_plan(sim, mon):
    """The function that makes the data of a permittivity monitor: what was drawn at the places of the
    electric field on the grid. On a face between two media that is their mean, as the field along the face
    belongs to both, and at a conductor -1e8."""
    grid, where = _on_grid(sim, mon, COMPONENTS[:3])

    bodies = [s for s in sim.scene.sorted_structures if meshing.kind(s.medium) != "film"]

    def holding(points) -> np.ndarray:
        """Which of ``bodies`` holds each point, from 1 on, or 0: those below a plane of symmetry mirrored."""
        points = np.meshgrid(*(np.where(bool(sign) & (x < c), 2 * c - x, x)
                               for x, c, sign in zip(points, sim.center, sim.symmetry)), indexing="ij")
        found = np.zeros(points[0].shape, dtype=np.int64)
        for n, body in enumerate(bodies, 1):
            found[np.asarray(body.geometry.inside(*points))] = n
        return found

    def data(_):
        made, near = [], 1e-7 * max(sim.size)
        of = np.array([[np.diag(_permittivity(what, sim)(f)) if meshing.kind(what) == "solid" else [-1e8] * 3
                        for what in (sim.medium, *(body.medium for body in bodies))] for f in mon.freqs])
        for a, axes in enumerate(where.values()):
            around = np.array([holding([x + near * ((a + 1) % 3 == k) * i + near * ((a + 2) % 3 == k) * j
                                        for k, x in enumerate(axes)]) for i in (-1, 1) for j in (-1, 1)])
            each = [part[around] for part in of[:, :, a]]
            values = [np.where((e.real == -1e8).any(axis=0), -1e8, e.mean(axis=0)) for e in each]
            made.append(ScalarFieldDataArray(np.stack(values, axis=-1), coords=dict(
                zip("xyzf", (*axes, list(mon.freqs))))))
        return PermittivityData(mon, *made, grid_expanded=grid)
    return data


def _field_plan(sim, mon, samples: _Samples):
    """What a field monitor needs, and the function that makes its data from the fields: on the grid
    of the simulation, without what lies beyond its domain."""
    grid, where = _on_grid(sim, mon, mon.fields[:1] if mon.colocate else mon.fields)
    where = {comp: (samples.grid(*axes), axes) for comp, axes in where.items()}
    if mon.colocate:
        where = dict.fromkeys(mon.fields, where[mon.fields[0]])

    def data(fields, freqs=mon.freqs):
        made = {}
        for comp, ((at, shape), (x, y, z)) in where.items():
            values = fields[:, at, COMPONENTS.index(comp)].reshape(-1, *shape).transpose(1, 2, 3, 0)
            made[comp] = ScalarFieldDataArray(values, coords=dict(x=x, y=y, z=z, f=list(freqs)))
        return FieldData(monitor=mon, grid_expanded=grid, **made)
    return data


def _normal(sim, mon) -> int | None:
    """The axis across a plane, None for a box. A plane may lack an extent along an axis along which the
    simulation has none."""
    axes = [a for a in range(3) if mon.size[a] == 0]
    if len(axes) > 1:
        axes = [a for a in axes if sim.size[a]]
        if len(axes) != 1:
            raise NotImplementedError(f"{type(mon).__name__} {mon.name!r} must be a plane or a box")
    return axes[0] if axes else None


def _gauss(low: float, high: float, longest: float) -> tuple[np.ndarray, np.ndarray]:
    """Points and weights of Gauss's rule with four points in each of some equal pieces; where there is no
    length, one point with the weight of 1 um."""
    if low == high:
        return np.array([low]), np.ones(1)
    pieces = max(1, math.ceil((high - low) / longest))
    x, w = np.polynomial.legendre.leggauss(4)
    half = (high - low) / pieces / 2
    middle = low + half * (2 * np.arange(pieces) + 1)
    return (middle[:, None] + half * x).ravel(), np.tile(half * w, pieces)


def _flux_plan(sim, mon, samples: _Samples, shortest: float):
    """The power through a plane, or out of a box."""
    low, high = (np.clip(b, *_edges(sim)) for b in mon.bounds)
    normal, faces = _normal(sim, mon), []
    for a in np.nonzero(sim.size)[0] if normal is None else [normal]:
        for sign in "-+" if normal is None else [mon.normal_dir or "+"]:
            if normal is None and f"{'xyz'[a]}{sign}" in (mon.exclude_surfaces or ()):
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
        axes = [ends[:1, a] if a == axis or not sim.size[a] else np.linspace(*ends[:, a], counts[a])
                for a in range(3)]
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


def _diffraction_plan(sim, mon, samples: _Samples, shortest: float, medium, wave):
    """The plane waves that leave a cell between periodic sides through a plane, by the integrals over the
    plane of the fields along it. Of each the part that travels towards ``normal_dir`` is told from the other
    by its magnetic field."""
    axis = _normal(sim, mon)
    first, second = (a for a in range(3) if a != axis)
    if any(sim.size[a] and meshing._sides(sim)[a] != ["periodic", "periodic"] for a in (first, second)):
        raise NotImplementedError(f"diffraction monitor {mon.name!r} needs periodic sides along "
                                  f"{'xyz'[first]} and {'xyz'[second]}")
    low, high = _edges(sim)
    rules = [(mon.center[a:a + 1], [1.0]) if a == axis else _gauss(low[a], high[a], PATCH * shortest)
             for a in range(3)]
    if medium.is_magnetic:
        raise NotImplementedError(f"diffraction monitor {mon.name!r} lies in a medium with a permeability: "
                                  "move it out of there")
    at, shape = samples.grid(*(r[0] for r in rules))
    way = 1.0 if mon.normal_dir == "+" else -1.0
    handed = -way if axis == 1 else way                    # of the two axes and the way the waves go
    freqs, size = [float(f) for f in mon.freqs], [sim.size[a] or 1.0 for a in (first, second)]
    found = [_Orders(sim, axis, f, medium, wave) for f in freqs]
    numbers = [np.unique(np.concatenate([o.numbers[n] for o in found])) for n in (0, 1)]

    def waves_of(o: _Orders, fields):
        """The fields of the orders at one frequency: along p, away from the normal, and along q, across it,
        both in the plane, where a wave has E_p = Z_p H_q and E_q = -Z_q H_p."""
        flat = np.moveaxis(fields.reshape(*shape, 6), axis, 0)[0]
        sums = [np.exp(-1j * np.outer(k, rules[a][0] - mon.center[a])) * rules[a][1] / each
                for a, k, each in ((first, o.first[:, 0], size[0]), (second, o.second[0], size[1]))]
        e1, e2, h1, h2 = (sums[0] @ flat[..., c] @ sums[1].T for c in (first, second, 3 + first, 3 + second))
        across = np.hypot(o.first, o.second)
        one = np.where(across > 0, across, 1.0)
        cos, sin = np.where(across > 0, o.first / one, 1.0), o.second / one
        steep = np.where(o.travels, o.along, o.k) / o.k                     # the cosine with the normal
        z = handed * ETA_0 / o.index
        p = (cos * e1 + sin * e2 + z * steep * (cos * h2 - sin * h1)) / 2
        q = (cos * e2 - sin * e1 - z / steep * (cos * h1 + sin * h2)) / 2
        return p * o.travels, q * o.travels * steep, z

    def data(fields):
        made = np.zeros((4, *(len(n) for n in numbers), len(freqs)), dtype=np.complex128)
        for n, o in enumerate(found):
            p, q, z = waves_of(o, fields[n, at])
            place = np.ix_(*(np.searchsorted(every, some) for every, some in zip(numbers, o.numbers)))
            for part, values in zip(made, (p, q, -q / z, p / z)):
                # the square is a power, and for the waves towards - the sign is the other one
                part[..., n][place] = way * math.sqrt(size[0] * size[1]) * values
        turns = [np.array([o.turns[n] for o in found]) for n in (0, 1)]
        coords = dict(orders_x=numbers[0], orders_y=numbers[1], f=freqs)
        return DiffractionData(
            monitor=mon, sim_size=tuple(size), medium=medium,
            bloch_vecs=tuple(float(t[0]) if np.all(t == t[0]) else t for t in turns),
            **{name: DiffractionDataArray(values, coords=coords) for name, values in zip(
                ("Etheta", "Ephi", "Htheta", "Hphi", "Er", "Hr"), (*made, 0 * made[0], 0 * made[0]))})
    return data


def _plans(sim, samples: _Samples, freqs, wave=None) -> list:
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
        if isinstance(mon, PermittivityMonitor):
            plans.append((mon, _permittivity_plan(sim, mon)))
            continue
        if not isinstance(mon, (FluxMonitor, AbstractFieldProjectionMonitor, DiffractionMonitor)):
            raise NotImplementedError(f"openem.fem has no {type(mon).__name__} (monitor {mon.name!r}): "
                                      "it takes field, flux, diffraction, field projection and "
                                      "permittivity monitors")
        medium = sim.medium
        try:
            medium = sim.monitor_medium(mon)
        except ValueError:                # it meets several: the densest sets the samples
            medium = max(sim.scene.mediums, key=lambda m: 0.0 if meshing.kind(m) != "solid" else
                         meshing.index_of(m, float(freqs[-1])))
        index = 1.0 if meshing.kind(medium) != "solid" else meshing.index_of(medium, float(freqs[-1]))
        shortest = C_0 / freqs[-1] / max(index, 1.0)
        if isinstance(mon, DiffractionMonitor):
            plans.append((mon, _diffraction_plan(sim, mon, samples, shortest, medium, wave)))
            continue
        plan = _flux_plan if isinstance(mon, FluxMonitor) else _projection_plan
        plans.append((mon, plan(sim, mon, samples, shortest)))
    return plans


# --- plane waves ---------------------------------------------------------------------------------

@dataclass
class _Wave:
    """A plane wave: per frequency the unit vector along its way, its electric field for a source of the
    strength 1, and the strength (V/um) at the centre of the domain."""

    source: object
    index: float
    direction: dict
    polarization: dict
    strength: dict

    def outside(self, points) -> np.ndarray:
        """Which points lie outside the box of a TFSF source or behind the plane of another one, where only
        what is scattered is wanted."""
        if not isinstance(self.source, TFSF):
            axis = self.source.injection_axis
            ahead = (points[:, axis] - self.source.center[axis]) * (1 if self.source.direction == "+" else -1)
            return ahead < -1e-9 * np.abs(ahead).max(initial=0.0)
        low, high = (np.array(b) for b in self.source.bounds)
        slack = 1e-9 * np.max(np.where(np.isfinite(high - low), high - low, 0))
        return np.any((points < low - slack) | (points > high + slack), axis=1)

    def turns(self, freq: float, axis: int, sim) -> float:
        """The phase in turns that the wave gains over the length of the domain along an axis."""
        return freq * self.index / C_0 * self.direction[freq][axis] * sim.size[axis]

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
    """The only source of a simulation, as the plane wave it is, or several that are parts of one wave, such
    as the two fields of a wave that turns. The results are for the pulse of the first one."""
    if not sim.sources or not all(isinstance(s, (PlaneWave, TFSF)) for s in sim.sources):
        raise NotImplementedError("without ports openem.fem needs one source, a PlaneWave or a TFSF, "
                                  f"and the simulation has {[type(s).__name__ for s in sim.sources]}")
    if sim.normalize_index is None:
        raise NotImplementedError("with normalize_index=None the results hold the spectrum of the pulse, "
                                  "which openem.fem does not have: leave normalize_index at 0")
    src = sim.sources[0]

    def bare(s):
        return s.updated_copy(name=None, pol_angle=0, source_time=s.source_time.updated_copy(
            amplitude=1, phase=0))
    if any(type(s) is not type(src) or bare(s) != bare(src) for s in sim.sources[1:]):
        raise NotImplementedError("openem.fem takes one plane wave at a time: several sources may differ in "
                                  "the direction of the field and the amplitude and phase of the pulse only")
    shares = [s.source_time.amplitude / src.source_time.amplitude * np.exp(
        1j * (s.source_time.phase - src.source_time.phase)) for s in sim.sources]
    if sim.medium.is_magnetic:
        raise NotImplementedError("openem.fem sends a plane wave only through a medium without a "
                                  "permeability")
    eps = np.array([complex(sim.medium.eps_model(float(f))) for f in freqs])
    if np.abs(eps.imag).max() > 0 or np.ptp(eps.real) > 1e-12:
        raise NotImplementedError("openem.fem sends a plane wave through a medium without loss and "
                                  "dispersion only")
    index = math.sqrt(eps[0].real)
    turned = {f: _at(src, float(f)) for f in freqs}
    direction = {f: waves.travel(s) for f, s in turned.items()}
    parts = {f: np.array([waves.polarization(_at(s, float(f))) for s in sim.sources]) for f in freqs}
    found = _Wave(src, index, direction, {f: shares @ each for f, each in parts.items()}, {})
    for a, (sign, row) in enumerate(zip(sim.symmetry, meshing._sides(sim))):
        if sign and any(abs(direction[f][a]) > 1e-9 or np.any(np.abs(np.abs(parts[f][:, a]) - (sign < 0))
                                                              > 1e-9) for f in freqs):
            raise ValueError(f"the plane wave does not have the symmetry {sign} along {'xyz'[a]}")
        if not sim.size[a]:
            if any(abs(way[a]) > 1e-9 for way in direction.values()):
                raise ValueError(f"the simulation has no extent along {'xyz'[a]}, and the plane wave travels "
                                 "along it")
        elif a == src.injection_axis:
            if row[0 if src.direction == "+" else 1] != "shell":
                raise NotImplementedError(f"the side along {'xyz'[a]} from which the plane wave comes has to "
                                          "absorb")
        elif row == ["periodic", "periodic"]:
            for f in direction:
                turns = found.turns(f, a, sim)
                if abs(np.exp(2j * np.pi * (turns - _turns(sim, a, f, found))) - 1) > 1e-6:
                    raise ValueError(f"the plane wave gains a phase of {turns:.6g} turns over the period "
                                     f"along {'xyz'[a]}, and the sides have another one: make them with "
                                     "em.Boundary.bloch_from_source")
        elif row != ["shell", "shell"]:
            if any(abs(way[a]) > 1e-9 for way in direction.values()):
                raise NotImplementedError("openem.fem sends a tilted plane wave through open space or "
                                          f"between periodic sides, and the {'xyz'[a]} axis has walls")
            if any(side in ("pec", "pmc") and np.any(np.abs(np.abs(each[:, a]) - (side == "pec")) > 1e-9)
                   for side in row for each in parts.values()):
                raise ValueError(f"the walls along {'xyz'[a]} shorten the plane wave out: an electric wall "
                                 "stands across its electric field, a magnetic one along it")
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
        power = 1.0 / math.prod(np.ptp(lines[a]) if sim.size[a] else 1.0 for a in (b, c))
    start = np.where(np.isfinite(start), start, sim.center)
    away = np.array(sim.center) - start
    for f, way in direction.items():
        found.strength[f] = math.sqrt(2 * ETA_0 * power / index / abs(way[axis])) * np.exp(
            2j * np.pi * f * index / C_0 * (away @ way))
    return found


def _turns(sim, axis: int, freq: float, wave: _Wave | None) -> float:
    """The phase in turns that the fields gain over the period along an axis. With a plane wave that keeps its
    angle, between sides without a phase, it is that of the wave."""
    if not sim.size[axis]:
        return 0.0
    turns = getattr(sim.boundary_spec.to_list[axis][0], "bloch_vec", 0.0)
    if wave is not None and not turns and not isinstance(wave.source.angular_spec, FixedInPlaneKSpec):
        turns = wave.turns(freq, axis, sim)
    return turns


def _factors(sim, freqs, wave: _Wave | None):
    """What :class:`openem.fem.problem.Problem` takes for ``turns``, None where all fields are the same on
    two periodic sides."""
    axes = [a for a, row in enumerate(meshing._sides(sim)) if "periodic" in row]

    def factors(freq: float) -> np.ndarray:
        return np.exp(2j * np.pi * np.array([_turns(sim, a, freq, wave) if a in axes else 0.0
                                             for a in range(3)]))
    return factors if any(np.abs(factors(float(f)) - 1).max() > 1e-12 for f in freqs) else None


class _Orders:
    """The plane waves in a medium that travel away from a cell with periodic sides along the two axes other
    than ``axis``.

    Attributes:
        k, index: The wave number (1/um) and the index of the medium.
        turns: The phase in turns over the period along the two axes.
        numbers: The numbers of the waves along the two axes, in ascending order.
        travels: Which pairs of them travel, ``(first, second)``.
        first, second, along: The parts of their wave vectors along the two axes, and that along ``axis``,
            positive, and 0 for those that do not travel.
        fades: How fast those die away along ``axis`` (1/um), 0 for the others.
    """

    def __init__(self, sim, axis: int, freq: float, medium, wave: _Wave | None = None, more: int = 0):
        """With ``more`` numbers on either side of those with which waves can travel."""
        self.index = np.sqrt(complex(medium.eps_model(freq)) * medium.mu_diagonal(freq)[0]).real
        self.k = k = 2 * np.pi * freq * self.index / C_0
        self.turns, self.numbers, parts = [], [], []
        for a in (a for a in range(3) if a != axis):
            turns, most = _turns(sim, a, freq, wave), k * sim.size[a] / (2 * np.pi)
            self.turns.append(turns)
            if not sim.size[a]:
                self.numbers.append(np.zeros(1, dtype=int))
                parts.append(np.zeros(1))
                continue
            self.numbers.append(np.arange(math.ceil(-most - turns) - more,
                                          math.floor(most - turns) + more + 1))
            parts.append(2 * np.pi / sim.size[a] * (self.numbers[-1] + turns))
        self.first, self.second = np.meshgrid(*parts, indexing="ij")
        left = k ** 2 - self.first ** 2 - self.second ** 2
        self.travels = left > 1e-9 * k ** 2
        self.along = np.sqrt(np.where(self.travels, left, 0.0))
        self.fades = np.sqrt(np.where(self.travels, 0.0, abs(left)))


def _reaches_out(sim, m: meshing.Mesh) -> bool:
    """Whether an object goes on into the matched layers, but for the one behind a stack of layers between
    periodic sides that a plane wave meets."""
    src = sim.sources[0]
    layered = all("periodic" in row or not sim.size[a] for a, row in enumerate(meshing._sides(sim))
                  if a != src.injection_axis)
    for body, (medium, matched) in enumerate(m.volumes):
        if matched and medium != sim.medium:
            along = m.nodes[m.cells[m.bodies == body, :4], src.injection_axis].mean(axis=1)
            if not layered or np.any(along < 0 if src.direction == "+" else along > 0):
                return True
    x = m.nodes[m.side("wall")[:, :3]]
    at_side = np.any(np.all((np.abs(x - m.low) < 1e-6) | (np.abs(x - m.high) < 1e-6), axis=1), axis=1)
    middle = x.mean(axis=1)
    return bool(np.any(np.any((middle < m.low - 1e-6) | (middle > m.high + 1e-6), axis=1) & ~at_side))


# --- running -------------------------------------------------------------------------------------

def _own(sim):
    from openem.em import Simulation
    if not isinstance(sim, Simulation):
        raise TypeError(f"openem.fem takes an openem.em.Simulation or a description, not a "
                        f"{type(sim).__module__}.{type(sim).__name__}")
    if sim.internal_absorbers:
        raise NotImplementedError("openem.fem has no internal_absorbers")
    if any(medium.is_gyrotropic and meshing.kind(medium) == "solid" for medium in sim.scene.mediums):
        raise NotImplementedError("openem.fem takes a permeability along x, y and z, not the tensor of a "
                                  "Ferrite: solve this with openem.run")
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


@dataclass
class _Guide:
    """The guide of a mode source as a wave port: what the source sends enters through it, and what comes back
    leaves through it.

    Attributes:
        sim: The simulation as it was given.
        ports: The port of the source, and one on the same plane for every mode of a mode monitor.
        read: For every mode monitor the numbers of its ports, and how far it stands in front of the plane.
    """

    sim: object
    ports: list
    read: list

    @classmethod
    def of(cls, sim) -> tuple:
        """``(sim without the source, its absorbers and the mode monitors, the guide)``."""
        src, across = sim.sources[0], f"the plane of the mode source, {sim.sources[0].name or 'source'!r}"
        if len(sim.sources) > 1:
            raise NotImplementedError("openem.fem takes a ModeSource as the only source")
        if sim.normalize_index is None:
            raise NotImplementedError("with normalize_index=None the results hold the spectrum of the pulse, "
                                      "which openem.fem does not have: leave normalize_index at 0")
        if src.frame is not None:
            raise NotImplementedError("openem.fem takes a ModeSource without a frame: draw the walls of the "
                                      "guide")
        axis, forward = _normal(sim, src), 1.0 if src.direction == "+" else -1.0

        def face(plane):
            low, high = (np.clip(b, *_edges(sim)) for b in plane.bounds)
            return (low + high) / 2, np.where(sim.size, high - low, 1.0)      # all powers are those per um

        def ahead(plane):
            return float(forward * (plane.center[axis] - src.center[axis]))
        for each in sim.internal_absorbers:
            if each.size[axis] != 0 or each.direction == src.direction or ahead(each) > 0:
                raise NotImplementedError("openem.fem takes an InternalAbsorber behind a ModeSource only, "
                                          "for what comes back on the guide")
        centre, size = face(src)
        plane = {"center": tuple(centre), "size": tuple(size), "direction": src.direction}
        make = meshing.EndedPort if sim.internal_absorbers else WavePort
        ports, read = [_mode_port(make, "the mode source", plane, src.mode_spec, src.mode_index)], []
        for mon in sim.monitors:
            if not isinstance(mon, ModeMonitor):
                continue
            far, (at, wide) = ahead(mon), face(mon)
            at[axis] = centre[axis]
            if mon.size[axis] != 0 or not np.allclose([at, wide], [centre, size], atol=1e-6 * size.max()):
                raise NotImplementedError("openem.fem reads modes on the guide of the mode source only: "
                                          f"give monitor {mon.name!r} the size of {across}, and the same "
                                          "place across the guide")
            if not _runs_on(sim, axis, centre, size, forward * far):
                raise NotImplementedError(f"the guide changes between {across}, and monitor {mon.name!r}: "
                                          "openem.fem reads modes where the guide is that of the source")
            first = len(ports)
            ports += [_mode_port(make, f"{mon.name}, mode {n}", plane, mon.mode_spec, n)
                      for n in range(mon.mode_spec.num_modes)]
            read.append((mon, np.arange(first, len(ports)), far))
        kept = [m for m in sim.monitors if not isinstance(m, ModeMonitor)]
        return sim.updated_copy(sources=(), internal_absorbers=(), monitors=kept), cls(sim, ports, read)

    def freqs(self) -> np.ndarray:
        return np.concatenate([np.empty(0), *(np.asarray(mon.freqs, float) for mon, _, _ in self.read)])

    def data(self, solved: _Ports, freqs, answers: dict, fields: SimulationData) -> SimulationData:
        """``fields``, the other monitors, with what the mode monitors read."""
        leaving, made = solved.scattering(*_curves(answers, freqs), freqs)[:, :, 0], []
        ways = self.ports[0].direction + {"+": "-", "-": "+"}[self.ports[0].direction]
        for mon, numbers, far in self.read:
            index, line, sent = np.zeros((3, len(mon.freqs), len(numbers)), dtype=np.complex128)
            for n, f in enumerate(map(float, mon.freqs)):
                (_, modes, parts), = solved.modes(f)
                index[n] = modes.b[np.abs(parts[numbers]).argmax(axis=1)] / solved.problem.wave_number(f)
                sent[n] = parts[numbers] @ parts[0]
                line[n] = [np.conj(solved.lines[self.ports[k].name].get(f, np.nan)) for k in numbers]
            turn = np.exp(2j * np.pi * np.asarray(mon.freqs)[:, None] / C_0 * index * far)
            amps = np.stack([turn * sent * (far >= 0),
                             np.conj(leaving[np.searchsorted(freqs, mon.freqs)][:, numbers]) / turn])
            places = dict(f=list(mon.freqs), mode_index=np.arange(len(numbers)))
            made.append(ModeData(
                monitor=mon, amps=ModeAmpsDataArray(amps, coords=dict(direction=list(ways), **places)),
                n_complex=ModeIndexDataArray(index, coords=places),
                line_impedance=None if np.isnan(line).any() else ModeIndexDataArray(line, coords=places)))
        return SimulationData(simulation=self.sim, data=(*fields.data, *made), log=fields.log)


def _mode_port(make, name: str, plane: dict, spec: ModeSpec, number: int) -> WavePort:
    """The wave port, made by ``make``, for mode ``number`` of those that ``spec`` asks for."""
    plain = ModeSpec(num_modes=spec.num_modes, target_neff=spec.target_neff, turned_pair=spec.turned_pair,
                     precision=spec.precision)
    if spec != plain or (spec.target_neff is not None and spec.num_modes > 1):
        raise NotImplementedError(f"{name}: openem.fem takes the modes of a ModeSpec by their number, one of "
                                  "them by a target_neff, or a turned_pair, without other settings")
    if spec.target_neff is not None:
        return make(name, near_index=spec.target_neff, **plane)
    if spec.turned_pair is not None and number - spec.turned_pair[0] in (0, 1):
        first, angle = spec.turned_pair
        return make(name, mode_index=int(first), **plane,
                    polarization=math.degrees(angle) + 90.0 * (number - first))
    return make(name, mode_index=number, **plane)


def _runs_on(sim, axis: int, centre, size, far: float, across: int = 40, along: int = 9) -> bool:
    """Whether the cross-section stays the same up to ``far`` along the axis."""
    grid = [np.zeros(1) if a == axis else ((np.arange(across) + 0.5) / across - 0.5) * size[a]
            for a in range(3)]
    points = centre + np.stack(np.meshgrid(*grid, indexing="ij"), axis=-1).reshape(-1, 3)
    mediums = list(sim.scene.mediums)

    def found(way):
        out, at = np.full(len(points), -1), points + way * np.eye(3)[axis]
        for s in sim.scene.sorted_structures:
            out[np.asarray(s.geometry.inside(*at.T))] = mediums.index(s.medium)
        return out
    first = found(1e-3 * far)
    return all(np.array_equal(first, found(part * far)) for part in np.linspace(1e-3, 1 - 1e-3, along)[1:])


def _in_metal(sim, points) -> np.ndarray:
    """Which of the points lie in something that is not meshed."""
    found = np.zeros(len(points), dtype=bool)
    for s in sim.scene.sorted_structures:
        if meshing.kind(s.medium) != "film":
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


def _permeability(medium):
    """The relative permeability as a function of the frequency, a matrix."""
    return (lambda f: np.diag(medium.mu_diagonal(f))) if medium.is_magnetic else lambda f: 1.0


def _film(medium, m: meshing.Mesh, triangles) -> list[equations.Surface]:
    """The surfaces of a film without a thickness: one, or one for each of its two directions."""
    def along(part, **more):
        # its permittivity minus one is that of a layer times its thickness, in um
        return equations.Surface(triangles, lambda f: 1 / (-2j * np.pi * f * EPSILON_0 * (
            complex(part.eps_model(f)) - 1)), **more)
    if medium.ss == medium.tt:
        return [along(medium.ss)]
    across = np.argmin(np.ptp(m.nodes[triangles].reshape(-1, 3), axis=0))
    return [along(part, direction=lambda p, a=a: np.broadcast_to(np.eye(3)[a], np.shape(p)))
            for a, part in zip((a for a in range(3) if a != across), (medium.ss, medium.tt))]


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


def _problem(sim, m: meshing.Mesh, ports, order: int, freqs, *, wave: _Wave | None = None
             ) -> equations.Problem:
    """The equations of a simulation on its mesh."""
    turns = _factors(sim, freqs, wave)
    for p in ports if turns else ():
        if m.shifted[m.side(meshing._key(p))].any():
            raise NotImplementedError(f"port {p.name!r} touches a periodic side with a phase: keep it "
                                      "inside the domain")
    surfaces = [equations.Surface(m.side(("guide", on[0].name)), lambda f: ETA_0) if isinstance(
        on[0], WavePort) else _port(on[0], m) for on in meshing.planes(ports)]
    for e in sim.lumped_elements:
        surfaces.append(equations.Surface(m.side(("element", e.name)), _over_a_square(e), _along(e, m)))
    for kind in m.faces:
        if kind[0] == "metal":
            surfaces.append(equations.Surface(m.side(kind), lambda f, metal=kind[1]: complex(
                metal.surface_impedance(f)), metal=True))
        if kind[0] == "film":
            surfaces += _film(kind[1], m, m.side(kind))
    if wave is not None and "pmc" in m.faces:             # only a wave from outside has a source there
        surfaces.append(equations.Surface(m.side("pmc"), lambda f: math.inf))
    layers, middle = None, math.sqrt(freqs[0] * freqs[-1])
    for medium in {medium for medium, matched in m.volumes if matched and medium.is_magnetic}:
        if any(complex(medium.eps_model(float(f))).real < 0 > np.min(np.real(medium.mu_diagonal(float(f))))
               for f in freqs):
            raise NotImplementedError("a medium with a permittivity and a permeability below zero reaches an "
                                      "absorbing side: the phase of a wave there runs against its power, and "
                                      "the matched layers of openem.fem would let it grow. End the medium "
                                      "before that side, or solve this with openem.run")
    if m.depth:
        k = 2 * math.pi * middle / C_0 * m.unit * m.depth
        travels, dies = _across_layers(sim, m, freqs, wave)
        layers = Layers(m.low, m.high, m.depth, 1.5 * math.log(1 / REFLECTION) / k * (
            1 / travels - 1j * SLOWER / dies))
    return equations.Problem(
        m.nodes, m.cells, m.bodies, [(_permittivity(medium, sim), _permeability(medium)) for medium, _ in
                                      m.volumes],
        unit=m.unit, order=order, conductors=m.side("pec", "wall"), ends=m.side("behind"), surfaces=surfaces,
        matched=[n for n, (_, matched) in enumerate(m.volumes) if matched], layers=layers, middle=middle,
        same=m.same, shifted=m.shifted, turns=turns,
        potentials=2 * math.pi * min(freqs) / C_0 * m.edge_lengths()[0] < SMALL)


def _across_layers(sim, m: meshing.Mesh, freqs, wave: _Wave | None) -> tuple[float, float]:
    """What the strength of the matched layers is made for: the wave number across them, and how fast what
    does not travel dies away, both in the wave number of empty space. With periodic sides they are the
    smallest of all orders, but not below :data:`GRAZING`."""
    sides, middle = meshing._sides(sim), math.sqrt(freqs[0] * freqs[-1])
    across = [a for a, row in enumerate(sides) if "periodic" not in row and sim.size[a]]
    usual = meshing.index_of(sim.medium, middle)
    travels, dies = [usual], [math.inf]
    if len(across) == 1:
        for medium, matched in m.volumes:
            for f in freqs if matched else ():
                orders = _Orders(sim, across[0], float(f), medium, wave, more=1)
                travels += list(orders.along[orders.travels] * orders.index / orders.k)
                dies += list(orders.fades[~orders.travels] * orders.index / orders.k)
    return max(min(travels), GRAZING * usual), max(min(dies), GRAZING * usual)


class _Ports:
    """Ports of both kinds: what enters and leaves through them, with the time dependence exp(+i w t) of
    :mod:`openem.rf`. The square of the amplitude of a wave is its power."""

    def __init__(self, ports, drive, sim, m: meshing.Mesh, problem: equations.Problem, together=None):
        self.ports, self.problem = ports, problem
        self.shares = _shares(ports, sim) / math.sqrt(m.thickness())
        self.driven = np.array([[float(p.name == n) for n in drive] for p in ports])
        self.feeds = self.delays = None
        if together is not None:               # one case, with the amplitude and the delay of every port
            self.driven = self.driven.sum(axis=1, keepdims=True)
            self.feeds, self.delays = (np.array([given.get(p.name, usual) for p in ports])
                                       for given, usual in zip(together, (1.0, 0.0)))
        wave = np.array([isinstance(p, WavePort) for p in ports])
        self.guides, self.lumped = np.nonzero(wave)[0], np.nonzero(~wave)[0]
        # ports on one plane have one cross-section, and are modes of it or mixtures of its modes
        self.planes = meshing.planes([ports[n] for n in self.guides])
        self.sections = [problem.section(m.side(("guide", on[0].name)), on[0].axis) for on in self.planes]
        self.flows = problem.flows()
        self.resistances = np.array([float(ports[n].impedance) for n in self.lumped])
        # a magnetic wall halves the current of a line and its power, an electric one the power only
        self.halved = [math.prod(2.0 if sign < 0 else 0.5 for a, sign in enumerate(sim.symmetry)
                                 if sign and a != ports[n].axis) * m.thickness() for n in self.guides]
        self.lines = {ports[n].name: {} for n in self.guides}
        self.least = None                             # modes to look for on each cross-section of a band
        self.known, self.signs = {}, {}

    def __call__(self, freq: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The unknowns for each driven port, with 1 V of source or 1 W of a wave that enters, the voltages of
        the lumped ports and the amplitudes of the waves that leave the others, each ``(ports, cases)``."""
        problem, waves = self.problem, self.entering(freq)
        # the source is a current along the surface, so that the meshed part of a port has its part
        sides = problem.sources(freq, self.flows, np.conj(self.sources(freq))[self.lumped], self.resistances)
        leaving = np.empty((len(self.guides), sides.shape[1]), dtype=np.complex128)
        if len(self.guides):
            modes = self.modes(freq)
            found, out = problem.fed(freq, [m for _, m, _ in modes], [p.T @ waves[n] for n, _, p in modes],
                                     sides)
            for (n, _, part), each in zip(modes, out):
                leaving[n] = part @ each
        else:
            found = problem.solve(freq, sides)
        return found, self.shares[self.lumped, None] * np.conj(self.flows.T @ found), self.left(leaving)

    def entering(self, freq: float) -> np.ndarray:
        """The waves that enter through the wave ports, as amplitudes at the whole cross-section and with the
        time dependence of the fields, ``(wave ports, cases)``."""
        return np.conj(self.sources(freq))[self.guides] / self.shares[self.guides, None]

    def left(self, leaving: np.ndarray) -> np.ndarray:
        """Waves that leave through the wave ports, from amplitudes like those of :meth:`entering`."""
        return np.conj(leaving) * self.shares[self.guides, None]

    def modes(self, freq: float) -> list[tuple]:
        """For every cross-section the numbers of its wave ports, its modes, and how much of each of them is
        in the waves of these ports, ``(ports, modes)``."""
        if freq not in self.known:
            names, out = [self.ports[n].name for n in self.guides], []
            for on, section, least in zip(self.planes, self.sections, self.least or [0] * len(self.planes)):
                modes = self.problem.guided(
                    freq, section, max(least, *(p.mode_index + (p.polarization is not None) for p in on)),
                    max(p.near_index or 0.0 for p in on))
                out.append(([names.index(p.name) for p in on], modes,
                            np.array([self._taken(p, section, modes, freq) for p in on])))
            self.known[freq] = out
        return self.known[freq]

    def _taken(self, port: WavePort, section, modes, freq: float) -> np.ndarray:
        """How much of each mode of its cross-section is in the wave of a port."""
        first = int(port.mode_index)
        if port.near_index is not None:
            first = int(np.argmin(np.abs(modes.b / self.problem.wave_number(freq) - port.near_index)))
        last = first + (port.polarization is not None)
        if modes.fades()[last]:
            raise ValueError(f"mode {last} of port {port.name!r} does not propagate at {freq:.6g} Hz: take "
                             "higher frequencies, or a mode that does")
        if last > first:
            try:
                return section.mixed(modes, first, math.radians(port.polarization))
            except ValueError as error:
                raise ValueError(f"port {port.name!r}: {error}") from None
        if modes.line is not None:
            half = self.halved[[self.ports[n].name for n in self.guides].index(port.name)]
            self.lines[port.name][freq] = half * np.conj(modes.line[first])
        # the sign of a mode is that of its largest component, which may be another one further up the band
        before = self.signs.setdefault(port.name, modes.currents[:, first])
        return np.eye(len(modes.b))[first] * (1 if (before @ modes.fields[:, first]).real >= 0 else -1)

    def small_answers(self, small, freqs) -> tuple[list, np.ndarray]:
        """The voltages and the amplitudes at many frequencies from a few fields
        (:class:`openem.fem.sweep.Small`), and what these leave of the sources at each."""
        problem, flows, out, left = self.problem, small.times(self.flows), [], []
        behind, count = self._small_guides(small, freqs), len(self.guides)
        for n, f in enumerate(freqs):
            k, matrix = problem.wave_number(f), small.matrix(f)
            sides = problem.sources(f, flows, np.conj(self.sources(f)[self.lumped]), self.resistances)
            if count:
                waves, currents = self.entering(f), behind[n][:len(matrix), -count:]
                matrix = matrix - 1j * k * ETA_0 * behind[n][:len(matrix), :-count]
                sides = sides - 2j * k * ETA_0 * currents @ waves
            y, rest = small.solve(matrix, sides)
            first, leaving = len(matrix) - len(y), np.empty((0, y.shape[1]))
            if count:
                leaving = currents[first:].T @ y / 2 - behind[n][len(matrix):, -count:] @ waves
            out.append((self.shares[self.lumped, None] * np.conj(flows[first:].T @ y), self.left(leaving)))
            left.append(rest)
        return out, np.array(left)

    def _small_guides(self, small, freqs) -> list | np.ndarray:
        """What the wave ports add to the small equation at ``freqs``: their part of the matrix and, beside
        it, the products with the currents of their modes, and below these the products of the ports. It
        changes smoothly with the frequency: a curve through a few at which the modes are known."""
        from openem.rf import between
        if not len(self.guides):
            return [None] * len(freqs)
        if self.least is None:
            # as many modes at all frequencies as it takes at the highest one
            self.known.clear()
            self.least = [len(m.b) - 1 - MORE for _, m, _ in self.modes(float(np.max(freqs)))]
            for n in np.linspace(0, len(freqs) - 1, GUIDED).round().astype(int):
                self.modes(float(freqs[n]))
        given, count = [], len(self.guides)
        for f in sorted(self.known):
            k, size = self.problem.wave_number(f), small.fields.shape[1]
            out = np.zeros((len(small.probes.T) + size + count, size + count), dtype=np.complex128)
            for ports, modes, part in self.known[f]:
                matrix, currents = small.port(k, modes)
                out[:len(matrix), :size] += matrix / (-1j * k * ETA_0)
                out[:len(matrix), size + np.array(ports)] = currents @ part.T
                out[len(matrix) + np.array(ports)[:, None], size + np.array(ports)] = part @ part.T
            given.append(out)
        given = np.array(given)
        size = np.ones(given.shape[2])
        size[:-count], size[-count:] = (np.abs(given[..., part]).max() for part in (
            slice(None, -count), slice(-count, None)))
        # a few sums of all these numbers say how they change
        shape = given.shape[1:]
        sums, each, parts = np.linalg.svd((given / size).reshape(len(given), -1), full_matrices=False)
        return (between(sorted(self.known), sums * each, freqs) @ parts).reshape(len(freqs), *shape) * size

    def sources(self, freq: float) -> np.ndarray:
        """What drives every port in every case, ``(ports, cases)``."""
        if self.feeds is None:
            return self.driven
        return self.driven * (self.feeds * np.exp(-2j * np.pi * freq * self.delays))[:, None]

    def scattering(self, volts: np.ndarray, leaving: np.ndarray, freqs) -> np.ndarray:
        """The S-parameters ``(frequencies, ports, cases)`` from voltages and amplitudes over frequency. Of
        ports that are driven together it is the wave that leaves each, and for a lumped one the part of its
        voltage that it sends back, as large as that of a driven port that nothing leaves."""
        out = np.empty((len(volts), *self.driven.shape), dtype=np.complex128)
        out[:, self.guides] = leaving
        if self.feeds is not None:
            out[:, self.lumped] = 2 * volts - np.array([self.sources(f)[self.lumped] for f in freqs])
            return out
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
        self.points = Points(problem.space, m.inward(points), problem.pattern.xp)
        if len(points):
            _check_points(sim, m, points, self.points.cell < 0)

    def __call__(self, unknowns: np.ndarray, freq: float) -> np.ndarray:
        """Electric (V/um) and magnetic field (A/um) of every case, ``(cases, points, 6)``, from the unknowns
        ``(unknowns, cases)``."""
        turns = self.problem.turns
        electric, curl = self.points.fields(unknowns, turns(freq) if turns else (1, 1, 1))
        inverse = self.problem.tensors(freq)[0][self.problem.bodies[self.points.cell]]
        magnetic = np.einsum("pab,cpb->cpa", inverse, curl) / (1j * self.problem.wave_number(freq) * ETA_0)
        return np.concatenate([electric, magnetic], axis=2) * self.signs / self.unit


def _describe(m: meshing.Mesh, problem: equations.Problem) -> str:
    smallest, largest = m.edge_lengths()
    return (f"mesh: {len(m.cells)} tetrahedra, {len(m.nodes)} nodes, edges from {smallest:.4g} to "
            f"{largest:.4g} um\nunknowns: {problem.size}, entries of the matrix: "
            f"{len(problem.pattern.columns)}\n")


def run(sim, ports=None, freqs=None, drive=None, *, feeds: dict | None = None, delays: dict | None = None,
        sweep: float | None = None, progress=None, info: dict | None = None, order: int | None = None,
        density: float | None = None,
        per_wavelength: float | None = None, edges: float | None = None, finest: float | None = None,
        sizes: dict | None = None, shell: float | None = None, max_elements: float | None = None):
    """Solve a simulation with finite elements, one frequency after the other.

    The structures, media, walls, symmetries, plane waves, ports and monitors are those of the
    simulation. A :class:`openem.em.ModeSource` is a wave port at its plane, which sends 1 W and takes up what
    comes back, as an :class:`openem.em.InternalAbsorber` behind it does; mode monitors are read on its guide,
    up to where the cross-section changes. The grid only says where a field monitor has its samples;
    ``run_time`` and the spectrum of the source play no part.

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
            port goes on behind it: nothing drawn there, over the size of the port, plays a part. That of a
            ``closed`` one ends there on a metal plate, and what is drawn behind the plate counts. Between two
            periodic sides, a lumped port over the whole end of the domain with the impedance 376.73 ohm x
            length / width sends and absorbs a plane wave at normal incidence.
        freqs: Frequencies in Hz. The ones of the monitors are always solved. Each costs a solution; see
            ``sweep``.
        drive: Names of the ports to drive; all by default.
        feeds, delays: With one of them the driven ports are driven at the same time, as
            :func:`openem.rf.solve_together` does it, and the result is an :class:`openem.rf.ActiveData`. The
            wave of a wave port has its feed at the plane of the port itself.
        sweep: With ports: solve only at as many of ``freqs`` as it takes until each of two more solutions
            moves no S-parameter at any of them by more than this. The fields at the others are the best sums
            of those that were found (:mod:`openem.fem.sweep`), or, where the sides of a cell have a phase
            between them, the S-parameters are a curve through the solutions (:func:`openem.rf.between`).
            1e-3 takes six to fifteen for most bands. 0, the default, solves at all.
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
    chosen = dict(order=2, density=1.0, sizes=None, max_elements=3e6, sweep=0.0, edges=meshing.AT_EDGES,
                  finest=0.0)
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
    order, density, sizes, max_elements, sweep, edges, finest = (
        chosen[name] if value is None else value for name, value in (
            ("order", order), ("density", density), ("sizes", sizes), ("max_elements", max_elements),
            ("sweep", sweep), ("edges", edges), ("finest", finest)))
    ports, guide = list(ports or []), None
    asked = np.unique(np.atleast_1d(np.asarray([] if freqs is None else freqs, dtype=np.float64)))
    if not ports and any(isinstance(s, ModeSource) for s in getattr(sim, "sources", ())):
        sim, guide = _Guide.of(sim)
        ports, drive, asked = guide.ports, guide.ports[0].name, np.union1d(asked, guide.freqs())
    sim = _own(sim)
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
        raise NotImplementedError("openem.fem takes ports or a source, not both")
    drive = [p.name for p in ports] if drive is None else [drive] if isinstance(drive, str) else list(drive)
    unknown = set(drive) - {p.name for p in ports}
    if unknown:
        raise ValueError(f"drive names {sorted(unknown)}, which are no ports")
    drive = [p.name for p in ports if p.name in drive]
    together = feeds is not None or delays is not None
    sim, ports = _with_widths(_with_grid(sim, every_one), ports)
    wave = None if ports else _wave(sim, every_one)
    samples = _Samples(sim)
    plans = _plans(sim, samples, every_one, wave)
    m = meshing.make(sim, every_one, ports=ports, order=order, per_wavelength=per_wavelength, density=density,
                     edges=edges, finest=finest, sizes=sizes, shell=shell, max_elements=max_elements)
    if wave is not None and _reaches_out(sim, m):
        raise NotImplementedError("a plane wave needs objects that end inside the domain: one of them "
                                  "reaches an absorbing side")
    problem = _problem(sim, m, ports, order, every_one, wave=wave)
    fields_of = _Fields(sim, m, samples, problem)
    text, answers, fields = _describe(m, problem), {}, {}
    if wave is None:
        solve_ports = _Ports(ports, drive, sim, m, problem, (feeds or {}, delays or {}) if together else None)
    else:
        centre = np.array(m.centre)
        every = np.concatenate(samples.lists) if samples.lists else np.empty((0, 3))
        # inside a conductor, where there is no element, the whole field is zero
        inner = ~wave.outside(every) & (fields_of.points.cell >= 0)

    def solve_at(f: float) -> np.ndarray | None:
        nonlocal text
        if progress is not None:
            progress(len(answers) + 1, f)
        start, found = time.perf_counter(), None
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
        return found

    def data_of(case: int) -> SimulationData:
        """The monitors of one driven port, or of the plane wave."""
        made = []
        for mon, plan in plans:
            made.append(plan(np.stack([fields[float(f)][case] for f in mon.freqs])))
        return SimulationData(simulation=sim, data=tuple(made), log=text)
    asked = asked if len(asked) else every_one
    if wave is None and sweep > 0:
        solved = {float(f): solve_at(float(f)) for f in shown}
        if problem.turns is None:
            between, moved = over_a_band(solve_at, solve_ports, solved, asked, sweep)
            solutions = len(answers)
            answers.update((f, each) for f, each in between.items() if f not in answers)
        else:
            moved = _sweep(solve_at, answers, solve_ports, asked, sweep)
            solutions = len(answers)
        text += f"{solutions} solutions; the last one moved the S-parameters by {moved:.1e}\n"
    else:
        for f in every_one:
            solve_at(float(f))
        solutions = len(answers)
    if info is not None:
        info.update(cells=len(m.cells), unknowns=problem.size, solutions=solutions)
    if wave is not None:
        return data_of(0)
    if guide is not None:
        return guide.data(solve_ports, asked, answers, data_of(0))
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
    lumped, guides, names = solved_ports.lumped, solved_ports.guides, [p.name for p in solved_ports.ports]
    source = np.array([solved_ports.sources(f)[:, 0] for f in freqs]).T
    volts, leaving = (each[:, :, 0].T for each in _curves(answers, freqs))
    reflection, given, v, i = (np.full(source.shape, np.nan, dtype=np.complex128) for _ in range(4))
    reference, driven = source[names.index(drive[0])], np.isin(names, drive)
    with np.errstate(divide="ignore", invalid="ignore"):
        reflection[lumped] = 2 * volts / source[lumped] - 1
        reflection[guides] = leaving / source[guides]
    reflection[~driven] = np.nan
    given[lumped], v[lumped] = source[lumped] / reference, volts / reference
    i[lumped] = (source[lumped] - volts) / solved_ports.resistances[:, None] / reference
    return rf.ActiveData(
        ports=solved_ports.ports, freqs=np.asarray(freqs), driven=drive, reflection=reflection, source=given,
        v=v, i=i, voltage_time=(np.empty(0), np.empty((len(lumped), 0))), decayed=True, truncation=0.0,
        sim_data=data_of(0), waves={names[n]: np.stack([source[n], out]) / reference
                                    for n, out in zip(guides, leaving)})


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
          per_wavelength: float | None = None, edges: float | None = None, finest: float | None = None,
          sizes: dict | None = None, shell: float | None = None, max_elements: float | None = None) -> Modes:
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
        order, density, per_wavelength, edges, finest, sizes, shell, max_elements: See :func:`run`.
    """
    from openem import resonance, spec
    chosen = dict(order=2, density=1.0, sizes=None, max_elements=3e6, edges=meshing.AT_EDGES, finest=0.0)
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
                                                    ("max_elements", max_elements), ("edges", edges),
                                                    ("finest", finest)) if value is not None)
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
    m = meshing.make(sim, (low, high), ports=ports, per_wavelength=per_wavelength, shell=shell, **chosen)
    problem = _problem(sim, m, ports, chosen["order"], [low, high])
    if problem.turns:
        raise NotImplementedError("modes takes no phase between periodic sides: give them a bloch_vec of 0")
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
