# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The grid: how its lines are placed along each axis, and where the fields lie on it (K. S. Yee,
IEEE Trans. Antennas Propag. 14, 302 (1966)). Positions are in um."""

from __future__ import annotations

import math
from functools import cached_property

import numpy as np

from openem.em.base import (Component, array, component, entry, finite, instance, optional, positive,
                            several)
from openem.em.constants import SINGLE_EPS
from openem.em.refinement import limit, snapping_point

#: The positions at which the material and the fields can be asked for
COORD_KEYS = ("centers", "boundaries", "Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
#: A monitor reaches this much further than drawn (um), so that rounding cannot cost it a cell
MARGIN = SINGLE_EPS / 2


def _increasing(value) -> np.ndarray:
    out = array(1)(value)
    if out.size < 2 or np.any(np.diff(out) <= 0):
        raise ValueError("must be at least two positions in increasing order")
    return out


@component
class Coords(Component):
    """One coordinate vector per axis."""

    x: np.ndarray = entry(array(1))
    y: np.ndarray = entry(array(1))
    z: np.ndarray = entry(array(1))

    @property
    def to_list(self) -> list:
        return [self.x, self.y, self.z]

    @property
    def to_dict(self) -> dict:
        """The vectors by the name of their axis."""
        return {"x": self.x, "y": self.y, "z": self.z}


class FieldGrid:
    """The positions of the three components of a field: ``x``, ``y`` and ``z``, one
    :class:`Coords` each."""

    def __init__(self, x: Coords, y: Coords, z: Coords):
        self.x, self.y, self.z = x, y, z


class YeeGrid:
    """The positions of all field components: ``E`` and ``H``, or by name in ``grid_dict``."""

    def __init__(self, positions: dict):
        self.grid_dict = positions
        self.E = FieldGrid(*(positions["E" + a] for a in "xyz"))
        self.H = FieldGrid(*(positions["H" + a] for a in "xyz"))


@component
class Grid(Component):
    """A grid, given by the lines between its cells. ``grid[key]`` are the positions of a field
    component (``"Ex"`` ... ``"Hz"``), of the ``"centers"`` or of the ``"boundaries"``."""

    boundaries: Coords = entry(instance("Coords"))

    @cached_property
    def centers(self) -> Coords:
        """Middle of each cell."""
        return Coords(**{a: (b[:-1] + b[1:]) / 2 for a, b in zip("xyz", self.boundaries.to_list)})

    @cached_property
    def sizes(self) -> Coords:
        """Size of each cell."""
        return Coords(**{a: np.diff(b) for a, b in zip("xyz", self.boundaries.to_list)})

    @property
    def num_cells(self) -> list[int]:
        return [b.size - 1 for b in self.boundaries.to_list]

    @cached_property
    def yee(self) -> YeeGrid:
        """An E component lies in the middle of a cell along its own axis and on the lower lines
        along the two others; an H component the other way round."""
        lines, middles = self.boundaries.to_list, self.centers.to_list
        return YeeGrid({
            field + own: Coords(**{
                a: middles[i] if (a == own) == (field == "E") else lines[i][:-1]
                for i, a in enumerate("xyz")})
            for field in "EH" for own in "xyz"})

    def __getitem__(self, key: str) -> Coords:
        if key not in COORD_KEYS:
            raise KeyError(f"a grid has no positions {key!r}: use one of {', '.join(COORD_KEYS)}")
        return getattr(self, key) if key in COORD_KEYS[:2] else self.yee.grid_dict[key]


# --- the lines along one axis ----------------------------------------------------------------

@component
class UniformGrid(Component):
    """Equal cells no larger than ``dl``, a whole number of them across the domain."""

    dl: float = entry(positive)

    def lines(self, center: float, size: float) -> np.ndarray:
        if size == 0:
            return np.array([center, center + self.dl])
        count = max(1, math.ceil(size / self.dl))
        return center - size / 2 + (size / count) * np.arange(count + 1)


@component
class CustomGridBoundaries(Component):
    """Lines at given positions. Those outside the domain are left out; where they end inside it,
    cells of the size of the last one are added up to its edge."""

    coords: np.ndarray = entry(_increasing)

    def lines(self, center: float, size: float) -> np.ndarray:
        if size == 0:
            # a flat domain is one cell thick: the one its plane lies in
            i = int(np.searchsorted(self.coords, center, side="right")) - 1
            i = min(max(i, 0), self.coords.size - 2)
            return self.coords[i:i + 2]
        low = float(np.nextafter(np.float32(center - size / 2), np.float32(-np.inf)))
        high = float(np.nextafter(np.float32(center + size / 2), np.float32(np.inf)))
        kept = self.coords[(self.coords >= low) & (self.coords <= high)]
        if kept.size < 2:
            raise ValueError(f"CustomGridBoundaries.coords has {kept.size} positions within the "
                             f"domain from {center - size / 2} to {center + size / 2}: two at "
                             "least are needed")
        before, after = [], []
        first, last = kept[1] - kept[0], kept[-1] - kept[-2]
        line = kept[0] - first
        while line >= low:
            before.append(line)
            line = line - first
        line = kept[-1] + last
        while line <= high:
            after.append(line)
            line = line + last
        return np.concatenate([before[::-1], kept, after])


@component
class CustomGrid(Component):
    """Cells of given sizes ``dl``, with the middle of the domain in the middle of them or with the
    first line at ``custom_offset``. Those outside the domain are left out, and where they end
    inside it the first and the last one are repeated up to its edges."""

    dl: tuple = entry(several(positive, least=1))
    custom_offset: float | None = entry(optional(finite), None)

    def lines(self, center: float, size: float) -> np.ndarray:
        at = np.concatenate([[0.0], np.cumsum(self.dl)])
        start = center - at[-1] / 2 if self.custom_offset is None else self.custom_offset
        return CustomGridBoundaries(coords=start + at).lines(center, size)


def mirrored(lines: np.ndarray, center: float) -> np.ndarray:
    """The lines moved so that the one closest to ``center`` lies on it, with the lower half
    replaced by the mirror image of the upper one."""
    i = int(np.argmin(np.abs(lines - center)))
    upper = (lines + (center - lines[i]))[i:]
    return np.concatenate([2 * center - upper[:0:-1], upper])


def up_to_a_magnetic_wall(lines: np.ndarray, wall: float) -> np.ndarray:
    """The lines for a domain whose upper end is a magnetic ``wall``: one and a half cells in place of the
    last one, so that the wall lies in the middle of the last cell. Where the lines end before the wall, it
    is the middle of one more cell. The H along the wall, which is zero there, is in the middle of the
    cells; the E along it, which is not, would lie on a line that the solver does not keep."""
    last = lines[-1] - lines[-2]
    if wall - lines[-1] < 1e-6 * last:
        lines = np.append(lines[:-1], wall - last / 3)
    # a hair nearer to the wall than the line before it, for whatever takes the line closest to the wall
    return np.append(lines, wall + (1 - 2e-6) * (wall - lines[-1]))


def extended(lines: np.ndarray, below: int, above: int) -> np.ndarray:
    """The lines with ``below`` and ``above`` more cells at either end, as large as the last."""
    return np.concatenate([
        lines[0] - (lines[1] - lines[0]) * np.arange(below, 0, -1), lines,
        lines[-1] + (lines[-1] - lines[-2]) * np.arange(1, above + 1)])


@component
class AutoGrid(Component):
    """Lines placed by OpenEM's own mesh generator, :mod:`openem.mesh`: at least
    ``min_steps_per_wvl`` cells per wavelength in every medium, lines on the faces of the
    structures, cells that grow by no more than about ``max_scale`` from one to the next. Lines
    closer than ``dl_min`` (um) are merged. ``min_steps_per_sim_size`` asks for at least so many
    cells along the longest side of the domain, for one that is small against the wavelength; None,
    the default here, asks for nothing."""

    min_steps_per_wvl: float = entry(positive, 10.0)
    max_scale: float = entry(positive, 1.4)
    dl_min: float | None = entry(limit, None)
    min_steps_per_sim_size: float | None = entry(optional(positive), None)

    def _check(self) -> None:
        if self.min_steps_per_wvl < 6:
            raise ValueError("AutoGrid.min_steps_per_wvl must be at least 6: with fewer cells the "
                             "waves travel at a wrong speed")
        _check_growth(self)


@component
class QuasiUniformGrid(Component):
    """Cells of the size ``dl`` (um) or a little below, whatever the media are, with lines on the
    faces of the structures; ``max_scale`` and ``dl_min`` as for an :class:`AutoGrid`."""

    dl: float = entry(positive)
    max_scale: float = entry(positive, 1.4)
    dl_min: float | None = entry(limit, None)

    def _check(self) -> None:
        _check_growth(self)


def _check_growth(spec) -> None:
    if not 1.2 <= spec.max_scale < 2:
        raise ValueError(f"{type(spec).__name__}.max_scale must be at least 1.2 and below 2")


_ALONG_AN_AXIS = instance("AutoGrid", "UniformGrid", "CustomGridBoundaries", "QuasiUniformGrid",
                          "CustomGrid")


@component
class GridSpec(Component):
    """How the lines are placed along each axis. ``wavelength`` (um, in vacuum) is the one an
    :class:`AutoGrid` counts its cells for; that of the central frequency of the sources, the
    highest if they differ, when it is None.

    What follows counts along the axes with an :class:`AutoGrid` or a :class:`QuasiUniformGrid`, along
    the second kind for the lines only: ``override_structures``, boxes with cells of their own
    (:class:`openem.em.MeshOverrideStructure`, or a structure, which asks for the cells of its medium
    without being in the simulation); ``snapping_points``, through which lines are put, along the axes
    where the coordinate is not None; and ``layer_refinement_specs``
    (:class:`openem.em.LayerRefinementSpec`)."""

    grid_x: Component = entry(_ALONG_AN_AXIS, AutoGrid())
    grid_y: Component = entry(_ALONG_AN_AXIS, AutoGrid())
    grid_z: Component = entry(_ALONG_AN_AXIS, AutoGrid())
    wavelength: float | None = entry(optional(positive), None)
    override_structures: tuple = entry(
        several(instance("MeshOverrideStructure", "Structure")), ())
    snapping_points: tuple = entry(several(snapping_point), ())
    layer_refinement_specs: tuple = entry(several(instance("LayerRefinementSpec")), ())

    @classmethod
    def auto(cls, min_steps_per_wvl: float = 10.0, wavelength: float | None = None,
             max_scale: float = 1.4, dl_min: float | None = None,
             min_steps_per_sim_size: float | None = None, **fields) -> "GridSpec":
        """An :class:`AutoGrid` along all axes. The lines are OpenEM's own: another program makes
        another grid from the same numbers. :func:`openem.scene.meshing.auto_grid` offers more
        settings. ``fields`` are further ones of the :class:`GridSpec`."""
        same = AutoGrid(min_steps_per_wvl=min_steps_per_wvl, max_scale=max_scale, dl_min=dl_min,
                        min_steps_per_sim_size=min_steps_per_sim_size)
        return cls(grid_x=same, grid_y=same, grid_z=same, wavelength=wavelength, **fields)

    @classmethod
    def quasiuniform(cls, dl: float, max_scale: float = 1.4, dl_min: float | None = None,
                     **fields) -> "GridSpec":
        """A :class:`QuasiUniformGrid` along all axes."""
        same = QuasiUniformGrid(dl=dl, max_scale=max_scale, dl_min=dl_min)
        return cls(grid_x=same, grid_y=same, grid_z=same, **fields)

    @classmethod
    def uniform(cls, dl: float) -> "GridSpec":
        """Cells no larger than ``dl`` along all axes."""
        same = UniformGrid(dl=dl)
        return cls(grid_x=same, grid_y=same, grid_z=same)

    @classmethod
    def from_grid(cls, grid: Grid) -> "GridSpec":
        """The lines of an existing grid."""
        return cls(**{f"grid_{a}": CustomGridBoundaries(coords=b)
                      for a, b in zip("xyz", grid.boundaries.to_list)})

    @property
    def to_list(self) -> list:
        return [self.grid_x, self.grid_y, self.grid_z]


# --- parts of a grid -------------------------------------------------------------------------

def cells_of_span(lines: np.ndarray, low: float, high: float) -> tuple[int, int]:
    """First cell that a span reaches into and the one after the last; equal when it lies outside.
    A span that begins or ends on a line reaches into the cell above that line."""
    count = lines.size - 1
    return (max(0, int(np.searchsorted(lines, low, side="right")) - 1),
            min(count, int(np.searchsorted(lines, high, side="right"))))


def around(lines: np.ndarray, start: int, stop: int, periodic: bool) -> np.ndarray:
    """Lines ``start`` to ``stop``, which may lie outside the grid: beyond its ends the cells
    repeat those of the other end where the domain is periodic, and mirror the last ones where it
    is not."""
    below, above = max(0, -start), max(0, stop - (lines.size - 1))
    if below or above:
        sizes = np.pad(np.diff(lines), (below, above), mode="wrap" if periodic else "symmetric")
        lines = np.concatenate([
            lines[0] - np.cumsum(sizes[:below][::-1])[::-1], lines,
            lines[-1] + np.cumsum(sizes[sizes.size - above:])])
    return lines[start + below:stop + below + 1]
