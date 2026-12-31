# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A simulation: the structures, the sources, the monitors, and the grid they are solved on."""

from __future__ import annotations

import json
import pathlib
from functools import cached_property

import numpy as np

from openem.em.base import (Component, component, entry, finite, flag, instance, not_negative,
                            one_of, optional, point, positive, several, text)
from openem.em.boundary import AbsorbingEdge, BlochBoundary, BoundarySpec, Periodic
from openem.em.constants import C_0
from openem.em.geometry import Box, Geometry
from openem.em.grid import (MARGIN, AutoGrid, Coords, Grid, GridSpec, UniformGrid, around,
                            cells_of_span, extended, mirrored)
from openem.em.medium import AbstractMedium, AnisotropicMedium, LossyMetalMedium, Medium, PECMedium
from openem.em.subpixel import SubpixelSpec


@component
class Structure(Component):
    """A shape filled with a medium."""

    geometry: Geometry = entry(instance("Geometry"))
    medium: AbstractMedium = entry(instance("AbstractMedium"))
    name: str | None = entry(optional(text), None)


@component
class Scene(Component):
    """The structures in the medium around them. Where structures overlap the later one holds."""

    medium: AbstractMedium = entry(instance("AbstractMedium"), Medium())
    structures: tuple = entry(several(instance("Structure")), ())

    @property
    def sorted_structures(self) -> list:
        """The structures, each one over those before it."""
        return list(self.structures)

    @property
    def mediums(self) -> list:
        """The different media, the one around the structures first."""
        return list(dict.fromkeys([self.medium, *(s.medium for s in self.structures)]))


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

    ``run_time`` is in seconds; the run ends earlier once the field energy has fallen to
    ``shutoff`` of its peak (0 for never). ``courant`` is the time step as a part of the largest
    stable one. ``symmetry`` is 1, -1 or 0 per axis: the fields are even, odd or not symmetric
    about the centre plane. Quantities in frequency are divided by the spectrum of the source
    ``normalize_index`` (None for none).
    """

    center: tuple = entry(point, (0.0, 0.0, 0.0))
    size: tuple = entry(several(lambda v: finite(not_negative(v)), 3))
    run_time: float = entry(positive)
    grid_spec: GridSpec = entry(instance("GridSpec"), GridSpec())
    medium: AbstractMedium = entry(instance("AbstractMedium"), Medium())
    structures: tuple = entry(several(instance("Structure")), ())
    sources: tuple = entry(several(instance("Source")), ())
    monitors: tuple = entry(several(instance("Monitor")), ())
    boundary_spec: BoundarySpec = entry(instance("BoundarySpec"), BoundarySpec())
    symmetry: tuple = entry(several(one_of(0, 1, -1), 3), (0, 0, 0))
    subpixel: bool | SubpixelSpec = entry(_subpixel, True)
    courant: float = entry(_courant, 0.99)
    shutoff: float = entry(not_negative, 1e-5)
    normalize_index: int | None = entry(optional(_index), 0)

    def _check(self) -> None:
        names = [m.name for m in self.monitors]
        if len(set(names)) < len(names):
            raise ValueError(f"the names of the monitors must differ, but are {names}")
        if self.normalize_index is not None and self.sources \
                and self.normalize_index >= len(self.sources):
            raise ValueError(f"Simulation.normalize_index is {self.normalize_index}, but there "
                             f"are only {len(self.sources)} sources")
        for kind, objects in (("source", self.sources), ("monitor", self.monitors)):
            for i, obj in enumerate(objects):
                if not self._holds(obj):
                    raise ValueError(f"{kind} {obj.name or i!r} with the bounds {obj.bounds} lies "
                                     f"outside the simulation, whose bounds are {self.bounds}")
        for axis, (sides, sign) in enumerate(zip(self.boundary_spec.to_list, self.symmetry)):
            if sign and (sides[0] != sides[1] or isinstance(sides[0], BlochBoundary)):
                raise ValueError(f"a symmetry along {'xyz'[axis]} needs the same boundary on both "
                                 "sides, and not a Bloch boundary")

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
        return Scene(medium=self.medium, structures=self.structures)

    @property
    def volumetric_structures(self) -> tuple:
        """The structures with every medium that only exists on a sheet given a thickness; the
        structures themselves, since there is no such medium here."""
        return self.structures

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
            if self.symmetry[axis] and size:
                b = mirrored(b, center)
            lines.append(extended(b, *self.num_pml_layers[axis]))
        return Grid(boundaries=Coords(**dict(zip("xyz", lines))))

    def _placed(self) -> list:
        """How the lines are placed along each axis, with every :class:`openem.em.AutoGrid`
        replaced by the lines the mesh generator gives for it."""
        out = list(self.grid_spec.to_list)
        asked = dict.fromkeys(spec for spec in out if isinstance(spec, AutoGrid))
        if not asked:
            return out
        from openem.scene.meshing import auto_grid       # it is made for these objects itself
        if self.grid_spec.wavelength is None and not self.sources:
            raise ValueError("a grid made automatically needs GridSpec.wavelength when the "
                             "simulation has no source to take it from")
        freq = (C_0 / self.grid_spec.wavelength if self.grid_spec.wavelength
                else max(s.source_time.freq0 for s in self.sources))
        for spec in asked:
            # a flat axis takes one cell of the largest size; the generator needs a thickness
            largest = C_0 / freq / spec.min_steps_per_wvl
            thick = self.updated_copy(size=[s or largest for s in self.size],
                                      grid_spec=GridSpec.uniform(dl=largest))
            made = auto_grid(thick, spec.min_steps_per_wvl, freq_max=freq,
                             grading=spec.max_scale, min_step=spec.dl_min).grid_spec.to_list
            for axis, own in enumerate(self.grid_spec.to_list):
                if own == spec:
                    out[axis] = made[axis] if self.size[axis] else UniformGrid(dl=largest)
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
        treatment of the conductor surfaces gives up."""
        smallest = [float(d.min()) for d in self.grid.sizes.to_list if d.size > 1]
        if not smallest:
            raise ValueError("the grid has a single cell: there is no time step for it")
        media, treat = self.scene.mediums, self.subpixel_spec
        given_up = max(
            treat.pec.timestep_reduction if any(map(_has_pec, media)) else 0.0,
            treat.lossy_metal.timestep_reduction
            if any(isinstance(m, LossyMetalMedium) for m in media) else 0.0)
        stable = 1 / np.sqrt(np.sum([1 / d ** 2 for d in smallest]))
        slowest = min(m.n_cfl for m in media)
        return float(self.courant * (1 - given_up) * slowest * stable / C_0)

    @cached_property
    def tmesh(self) -> np.ndarray:
        """The times of the steps, from 0 to ``run_time``."""
        return np.arange(0.0, self.run_time + self.dt, self.dt)

    @property
    def num_time_steps(self) -> int:
        return len(self.tmesh)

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
        for (a, b), sides, (start, stop) in zip(self.grid.boundaries.to_dict.items(),
                                                self.boundary_spec.to_list, spans):
            lines[a] = around(b, start, stop, isinstance(sides[0], (Periodic, BlochBoundary)))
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
        the three where there is no direction. Every point takes the medium of the last structure
        that holds it, with no averaging."""
        points = grid[coord_key].to_list
        axis = "xyz".index(coord_key[1]) if coord_key[0] == "E" else None

        def values(medium, at: list):
            if not medium.is_spatially_uniform:
                return medium.eps_on_grid(*at, freq)
            return medium.eps_model(freq) if axis is None else medium.eps_comp(axis, axis, freq)

        out = np.empty([r.size for r in points], dtype=np.complex128)
        out[...] = values(self.medium, points)
        for s in self.structures:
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
    return isinstance(medium, PECMedium) or (
        isinstance(medium, AnisotropicMedium) and any(map(_has_pec, medium.components.values())))
