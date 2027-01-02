# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A simulation: the structures, the sources, the monitors, and the grid they are solved on."""

from __future__ import annotations

import json
import math
import pathlib
import warnings
from functools import cached_property

import numpy as np

from openem.em.base import (Component, component, entry, finite, flag, instance, not_negative,
                            number, one_of, optional, point, positive, several, text)
from openem.em.boundary import AbsorbingEdge, BlochBoundary, BoundarySpec, Periodic, PMCBoundary
from openem.em.constants import C_0
from openem.em.geometry import Box, Geometry, flat_axis
from openem.em.grid import (MARGIN, AutoGrid, Coords, CustomGridBoundaries, Grid, GridSpec,
                            QuasiUniformGrid, UniformGrid, around, cells_of_span, extended, mirrored,
                            up_to_a_magnetic_wall)
from openem.em.medium import AbstractMedium, AnisotropicMedium, LossyMetalMedium, Medium, PECMedium
from openem.em.monitor import Steps
from openem.em.sheet import Medium2D, on_the_grid, sheet_axis
from openem.em.source import FixedAngleSpec, PlaneWave
from openem.em.subpixel import SubpixelSpec


def _priority(value) -> int:
    if isinstance(value, bool) or number(value) != int(value):
        raise ValueError(f"must be an integer, not {value!r}")
    return int(value)


@component
class Structure(Component):
    """A shape filled with a medium.

    Where structures overlap, the one with the higher ``priority`` holds, and of two with the same
    the one that is listed later. A structure without a priority of its own gets one from
    ``Simulation.structure_priority_mode``. ``background_medium`` is a remark on what lies around
    the structure; nothing is worked out from it.
    """

    geometry: Geometry = entry(instance("Geometry"))
    medium: AbstractMedium = entry(instance("AbstractMedium"))
    name: str | None = entry(optional(text), None)
    background_medium: AbstractMedium | None = entry(optional(instance("AbstractMedium")), None)
    priority: int | None = entry(optional(_priority), None)

    def _check(self) -> None:
        if isinstance(self.medium, Medium2D):
            sheet_axis(self.geometry)


@component
class Scene(Component):
    """The structures in the medium around them. Where structures overlap the one with the higher
    priority holds, and among equals the later one."""

    medium: AbstractMedium = entry(instance("AbstractMedium"), Medium())
    structures: tuple = entry(several(instance("Structure")), ())
    structure_priority_mode: str = entry(one_of("equal", "conductor"), "equal")

    @property
    def sorted_structures(self) -> list:
        """The structures, each one over those before it. A structure without a priority has 0; with
        the mode ``"conductor"`` a lossy metal has 90 and a perfect conductor 100."""
        def rank(st: Structure) -> int:
            if st.priority is not None:
                return st.priority
            if self.structure_priority_mode == "equal":
                return 0
            return 100 if _has_pec(st.medium) else 90 * isinstance(st.medium, LossyMetalMedium)

        return sorted(self.structures, key=rank)

    @property
    def mediums(self) -> list:
        """The different media, the one around the structures first."""
        return list(dict.fromkeys([self.medium, *(s.medium for s in self.structures)]))


@component
class RunTimeSpec(Component):
    """How long a simulation runs: ``source_factor`` times as long as the longest source lasts, and
    then ``quality_factor`` times as long as light needs along the longest side of the domain in the
    medium with the highest refractive index at the frequency of the source. Metals do not count.
    Tidy3D 2.12 takes the mean of the refractive indices instead of the highest, so its time is the
    shorter one when there are structures."""

    quality_factor: float = entry(positive)
    source_factor: float = entry(positive, 3.0)


def _run_time(value):
    return instance("RunTimeSpec")(value) if isinstance(value, Component) else positive(value)


def _index_of(medium: AbstractMedium, freq: float) -> float:
    """The largest refractive index of a medium, 1 for one that light does not pass through."""
    if _has_pec(medium) or isinstance(medium, (LossyMetalMedium, Medium2D)):
        return 1.0
    eps = np.stack([np.asarray(e) for e in medium.eps_diagonal(freq)])
    if medium.is_magnetic:
        eps = eps * medium.mu_largest(freq)
    return max(1.0, float(np.max(np.sqrt(eps[eps.real > 0]).real, initial=1.0)))


def _subpixel(value):
    return flag(value) if isinstance(value, (bool, np.bool_)) else instance("SubpixelSpec")(value)


def _courant(value) -> float:
    out = positive(value)
    if out > 1:
        raise ValueError(f"must not be above 1, but is {out!r}: the run would grow without end")
    return out


def _index(value) -> int:
    if isinstance(value, bool) or value != int(value) or value < 0:
        raise ValueError(f"must be the index of a source or None, not {value!r}")
    return int(value)


@component
class Simulation(Component):
    """A simulation.

    ``run_time`` is in seconds, or a :class:`RunTimeSpec`; the run ends earlier once the field energy
    has fallen to ``shutoff`` of its peak (0 for never). ``courant`` is the time step as a part of the
    largest stable one. ``lumped_elements`` are resistors, capacitors and inductors
    (:mod:`openem.em.lumped`), which lie over the structures. ``internal_absorbers`` are planes inside
    the domain that take up waves of one direction. ``symmetry`` is 1, -1 or 0 per axis:
    the fields are even, odd or not symmetric about the centre plane. Quantities in frequency are
    divided by the spectrum of the source ``normalize_index`` (None for none).
    ``structure_priority_mode`` says which structure holds where they overlap, see :class:`Scene`.
    """

    center: tuple = entry(point, (0.0, 0.0, 0.0))
    size: tuple = entry(several(lambda v: finite(not_negative(v)), 3))
    run_time: float | RunTimeSpec = entry(_run_time)
    grid_spec: GridSpec = entry(instance("GridSpec"), GridSpec())
    medium: AbstractMedium = entry(instance("AbstractMedium"), Medium())
    structures: tuple = entry(several(instance("Structure")), ())
    structure_priority_mode: str = entry(one_of("equal", "conductor"), "equal")
    sources: tuple = entry(several(instance("Source")), ())
    monitors: tuple = entry(several(instance("Monitor")), ())
    lumped_elements: tuple = entry(several(instance("LumpedElement")), ())
    boundary_spec: BoundarySpec = entry(instance("BoundarySpec"), BoundarySpec())
    internal_absorbers: tuple = entry(several(instance("InternalAbsorber")), ())
    symmetry: tuple = entry(several(one_of(0, 1, -1), 3), (0, 0, 0))
    subpixel: bool | SubpixelSpec = entry(_subpixel, True)
    courant: float = entry(_courant, 0.99)
    shutoff: float = entry(not_negative, 1e-5)
    normalize_index: int | None = entry(optional(_index), 0)

    def _check(self) -> None:
        for kind in ("monitors", "lumped_elements"):
            names = [m.name for m in getattr(self, kind)]
            if len(set(names)) < len(names):
                raise ValueError(f"the names of the {kind.replace('_', ' ')} must differ, but are "
                                 f"{names}")
        if isinstance(self.run_time, RunTimeSpec):
            self._duration
        if self.normalize_index is not None and self.sources \
                and self.normalize_index >= len(self.sources):
            raise ValueError(f"Simulation.normalize_index is {self.normalize_index}, but there "
                             f"are only {len(self.sources)} sources")
        for kind, objects in (("source", self.sources), ("monitor", self.monitors),
                              ("internal absorber", self.internal_absorbers)):
            for i, obj in enumerate(objects):
                if not self._holds(obj):
                    raise ValueError(f"{kind} {obj.name or i!r} with the bounds {obj.bounds} lies "
                                     f"outside the simulation, whose bounds are {self.bounds}")
        for axis, (sides, sign) in enumerate(zip(self.boundary_spec.to_list, self.symmetry)):
            if sign and (sides[0] != sides[1] or isinstance(sides[0], BlochBoundary)):
                raise ValueError(f"a symmetry along {'xyz'[axis]} needs the same boundary on both "
                                 "sides, and not a Bloch boundary")
        for medium in self.scene.mediums:
            valid, used = medium.frequency_range, self.frequency_range
            if self.sources and valid is not None and not valid[0] <= used[0] <= used[1] <= valid[1]:
                warnings.warn(f"the sources reach from {used[0]:.4g} to {used[1]:.4g} Hz, outside "
                              f"the frequency_range {valid} of the medium "
                              f"{medium.name or type(medium).__name__}", stacklevel=4)

    def _holds(self, box: Box) -> bool:
        return all(low < high_d and high > low_d if low_d < high_d else low <= low_d <= high
                   for low, high, low_d, high_d in zip(*box.bounds, *self.bounds))

    # --- the domain --------------------------------------------------------------------------

    @property
    def bounds(self) -> tuple:
        """Corners of the domain, without absorbing cells."""
        return Box(center=self.center, size=self.size).bounds

    @property
    def zero_dims(self) -> list[int]:
        """The axes along which the domain is flat, one cell thick."""
        return [a for a in range(3) if self.size[a] == 0]

    @cached_property
    def scene(self) -> Scene:
        return Scene(medium=self.medium, structures=self.structures,
                     structure_priority_mode=self.structure_priority_mode)

    @cached_property
    def volumetric_structures(self) -> tuple:
        """The structures and over them the lumped elements, each one over those before it, with every
        sheet of a :class:`openem.em.Medium2D` given what stands for it on the grid."""
        ordered = self.scene.sorted_structures
        ordered += [s for element in self.lumped_elements for s in element.to_structures(self.grid)]
        if not any(isinstance(s.medium, Medium2D) for s in ordered):
            return tuple(ordered)
        walls = [isinstance(sides[0], PMCBoundary) for sides in self.boundary_spec.to_list]
        return tuple(on_the_grid(ordered, self.medium, self.grid.boundaries.to_list, self._repeats, walls))

    @property
    def _repeats(self) -> list[bool]:
        """Whether each axis repeats itself."""
        return [isinstance(sides[0], (Periodic, BlochBoundary))
                for sides in self.boundary_spec.to_list]

    @property
    def num_pml_layers(self) -> list:
        """Number of absorbing cells, ``[[minus, plus], ...]``; none along a flat axis."""
        return [[side.num_layers if isinstance(side, AbsorbingEdge) and size else 0
                 for side in sides]
                for sides, size in zip(self.boundary_spec.to_list, self.size)]

    @cached_property
    def grid(self) -> Grid:
        """The grid, with its absorbing cells."""
        lines = []
        for axis, spec in enumerate(self._placed()):
            center, size = self.center[axis], self.size[axis]
            b = spec.lines(center, size)
            if size and isinstance(self.boundary_spec.to_list[axis][1], PMCBoundary):
                b = up_to_a_magnetic_wall(b, center + size / 2)
            if self.symmetry[axis] and size:
                b = mirrored(b, center)
            lines.append(extended(b, *self.num_pml_layers[axis]))
        return Grid(boundaries=Coords(**dict(zip("xyz", lines))))

    def _placed(self) -> list:
        """How the lines are placed along each axis, with every :class:`openem.em.AutoGrid` and
        :class:`openem.em.QuasiUniformGrid` replaced by the lines the mesh generator gives for it."""
        out = list(self.grid_spec.to_list)
        asked = dict.fromkeys(spec for spec in out if isinstance(spec, (AutoGrid, QuasiUniformGrid)))
        if not asked:
            return out
        from openem.scene.meshing import lines_asked       # it is made for these objects itself
        for spec in asked:
            largest = freq = None
            if self.grid_spec.wavelength is not None:
                freq = C_0 / self.grid_spec.wavelength
            elif self.sources:
                freq = max(s.source_time.freq0 for s in self.sources)
            if isinstance(spec, QuasiUniformGrid):
                largest, freq = spec.dl, freq or C_0 / (10 * spec.dl)
            elif freq is None:
                raise ValueError("a grid made automatically needs GridSpec.wavelength when the "
                                 "simulation has no source to take it from")
            else:
                # a flat axis takes one cell of the largest size; the generator needs a thickness
                largest = C_0 / freq / spec.min_steps_per_wvl
            thick = self.updated_copy(size=[s or largest for s in self.size])
            made = lines_asked(thick, spec, freq)
            for axis, own in enumerate(self.grid_spec.to_list):
                if own == spec:
                    out[axis] = (CustomGridBoundaries(coords=made[axis]) if self.size[axis]
                                 else UniformGrid(dl=largest))
        return out

    # --- the time steps ----------------------------------------------------------------------

    @property
    def subpixel_spec(self) -> SubpixelSpec:
        """``subpixel`` with True and False written out."""
        if isinstance(self.subpixel, SubpixelSpec):
            return self.subpixel
        return SubpixelSpec() if self.subpixel else SubpixelSpec.staircasing()

    @cached_property
    def dt(self) -> float:
        """Time step in seconds: ``courant`` times the largest stable one of the smallest cell,
        ``1 / (c sqrt(sum 1 / d**2))`` over the axes with more than one cell, less what the
        treatment of the conductor surfaces gives up. A plane wave whose angle is the same at every
        frequency needs a shorter one (:func:`openem.tilted.stable_step`)."""
        smallest = [float(d.min()) for d in self.grid.sizes.to_list if d.size > 1]
        if not smallest:
            raise ValueError("the grid has a single cell: there is no time step for it")
        media, treat = self.scene.mediums, self.subpixel_spec
        given_up = max(
            treat.pec.timestep_reduction if any(map(_has_pec, media)) else 0.0,
            treat.lossy_metal.timestep_reduction
            if any(isinstance(m, LossyMetalMedium) and not m.penetrable for m in media) else 0.0)
        stable = 1 / np.sqrt(np.sum([1 / d ** 2 for d in smallest]))
        slowest = min(m.n_cfl for m in media) * min(m.mu_cfl for m in media)
        for source in self.sources:
            if isinstance(source, PlaneWave) and source.angle_theta \
                    and isinstance(source.angular_spec, FixedAngleSpec):
                from openem.scene.modes import delay
                from openem.tilted import stable_step
                cells = [float(d.min()) * 1e-6 if d.size > 1 else np.inf
                         for d in self.grid.sizes.to_list]
                stable = stable_step(cells, delay(self, source), flat_axis(source),
                                     slowest ** 2)
                if not stable:
                    raise ValueError("the plane wave cannot travel at its angle in every medium of "
                                     "the simulation, which FixedAngleSpec needs")
                return float(self.courant * (1 - given_up) * stable)
        return float(self.courant * (1 - given_up) * slowest * stable / C_0)

    @cached_property
    def tmesh(self) -> np.ndarray:
        """The times of the steps, from 0 to ``run_time``."""
        return np.arange(0.0, self._duration + self.dt, self.dt)

    @property
    def _duration(self) -> float:
        """``run_time`` in seconds."""
        if not isinstance(self.run_time, RunTimeSpec):
            return self.run_time
        ends = [t for s in self.sources if (t := s.source_time.end_time()) is not None]
        if not ends:
            raise ValueError("a RunTimeSpec needs a source that ends: give run_time in seconds")
        freq = max(s.source_time.freq0 for s in self.sources)
        slowest = max(_index_of(m, freq) for m in self.scene.mediums)
        return (self.run_time.source_factor * max(ends)
                + self.run_time.quality_factor * slowest * max(self.size) / C_0)

    @property
    def steps(self) -> Steps:
        """:attr:`tmesh` without its memory."""
        return Steps(self.num_time_steps, self.dt)

    @property
    def num_time_steps(self) -> int:
        return math.ceil((self._duration + self.dt) / self.dt)

    @property
    def frequency_range(self) -> tuple[float, float]:
        """The band of the sources: where the spectrum of any is above ``exp(-8)`` of its peak."""
        if not self.sources:
            return 0.0, 0.0
        low, high = zip(*(s.source_time.frequency_range_sigma(4.0) for s in self.sources))
        return min(low), max(high)

    # --- parts of the grid -------------------------------------------------------------------

    def _part(self, spans: list) -> Grid:
        lines = {}
        for (a, b), repeats, (start, stop) in zip(self.grid.boundaries.to_dict.items(),
                                                  self._repeats, spans):
            lines[a] = around(b, start, stop, repeats)
        return Grid(boundaries=Coords(**lines))

    def discretize(self, box: Box, extend: bool = False) -> Grid:
        """The cells a box reaches into. ``extend`` adds the ones that are needed to interpolate
        every field component inside the box."""
        spans = []
        for low, high, b in zip(*box.bounds, self.grid.boundaries.to_list):
            start, stop = cells_of_span(b, low, high)
            if extend and start < stop:
                start -= low < (b[start] + b[start + 1]) / 2
                stop += 1
            spans.append((start, max(start, stop)))
        return self._part(spans)

    def discretize_monitor(self, monitor) -> Grid:
        """The cells a monitor records on: those it reaches into, and the next ones that are needed
        to bring the fields to the grid lines. Along an axis in which it is flat the grid is
        ``[position, position]``."""
        spans = []
        for c, s, b in zip(monitor.center, monitor.size, self.grid.boundaries.to_list):
            reach = s / 2 + MARGIN
            start, stop = cells_of_span(b, c - reach, c + reach)
            spans.append((start - (not monitor.colocate), stop + 1) if start < stop
                         else (start, start))
        part = self._part(spans).boundaries.to_dict
        return Grid(boundaries=Coords(**{
            a: b if s else (c, c)
            for (a, b), c, s in zip(part.items(), monitor.center, monitor.size)}))

    # --- the media on the grid ---------------------------------------------------------------

    def monitor_medium(self, monitor) -> AbstractMedium:
        """The medium a monitor lies in: that of the structures it meets, or the one around them
        when it meets none. ValueError when there are several."""
        # looked at on the grid lines inside the monitor, at its ends within the domain, and
        # halfway between
        points = []
        for low, high, b in zip(*monitor.bounds, self.grid.boundaries.to_list):
            ends = np.clip([low, high], b[0], b[-1])
            at = np.unique(np.concatenate([ends, b[(b >= low) & (b <= high)]]))
            points.append(np.unique(np.concatenate([at, (at[:-1] + at[1:]) / 2])))
        met = [s.medium for s in self.structures if _held(s.geometry, points) is not None]
        media = list(dict.fromkeys(met)) or [self.medium]
        if len(media) > 1:
            raise ValueError(f"monitor {monitor.name!r} meets {len(media)} media")
        return media[0]

    def epsilon_on_grid(self, grid: Grid, coord_key: str = "centers", freq: float | None = None
                        ) -> np.ndarray:
        """Relative permittivity at the positions ``coord_key`` of a grid, complex ``(nx, ny,
        nz)``: at those of ``Ex`` the entry that belongs to the x direction, and so on; the mean of
        the three where there is no direction. Every point takes the medium of the structure with
        the highest priority that holds it, with no averaging."""
        points = grid[coord_key].to_list
        axis = "xyz".index(coord_key[1]) if coord_key[0] == "E" else None

        def values(medium, at: list):
            if medium.is_spatially_uniform:
                return medium.eps_model(freq) if axis is None else medium.eps_comp(axis, axis, freq)
            entries = [axis or 0]
            if axis is None and isinstance(medium, AnisotropicMedium):
                entries = [0, 1, 2]
            at = Coords(**dict(zip("xyz", at)))
            return sum(medium.eps_comp_on_grid(a, a, freq, at) for a in entries) / len(entries)

        out = np.empty([r.size for r in points], dtype=np.complex128)
        out[...] = values(self.medium, points)
        for s in self.volumetric_structures:
            held = _held(s.geometry, points)
            if held is not None:
                window, mask = held
                np.copyto(out[window], values(s.medium, [r[w] for r, w in zip(points, window)]),
                          where=mask)
        return out

    def epsilon(self, box: Box, coord_key: str = "centers", freq: float | None = None
                ) -> np.ndarray:
        """The same on the cells a box reaches into, those of :meth:`discretize`."""
        return self.epsilon_on_grid(self.discretize(box), coord_key, freq)

    # --- files -------------------------------------------------------------------------------

    def to_file(self, path) -> None:
        """Write the simulation as JSON."""
        path = pathlib.Path(path)
        if path.suffix != ".json":
            raise ValueError(f"a simulation is written as JSON: end the name {path.name!r} in "
                             ".json")
        path.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    @classmethod
    def from_file(cls, path) -> "Simulation":
        """Read a simulation that :meth:`to_file` wrote."""
        out = Component.from_dict(json.loads(pathlib.Path(path).read_text(encoding="utf-8")))
        if not isinstance(out, cls):
            raise ValueError(f"{path} holds a {type(out).__name__}, not a simulation")
        return out


def _held(geometry: Geometry, points: list):
    """Which points of a grid a shape holds: the slices around it and a mask of what they cut out;
    None when it holds none."""
    window = []
    for r, low, high in zip(points, *geometry.bounds):
        # wide enough that rounding of the bounds cannot leave out a point on the surface
        slack = 1e-9 * (1 + max(abs(v) for v in (low, high))) if np.isfinite(high - low) else 0.0
        window.append(slice(int(np.searchsorted(r, low - slack, side="left")),
                            int(np.searchsorted(r, high + slack, side="right"))))
    if any(w.start >= w.stop for w in window):
        return None
    mask = geometry.inside_meshgrid(*(r[w] for r, w in zip(points, window)))
    return (tuple(window), mask) if mask.any() else None


def _has_pec(medium) -> bool:
    parts = (medium.components if isinstance(medium, AnisotropicMedium)
             else medium.elements if isinstance(medium, Medium2D) else {})
    return isinstance(medium, PECMedium) or any(map(_has_pec, parts.values()))
