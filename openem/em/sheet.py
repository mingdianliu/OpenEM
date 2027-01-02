# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Media that exist on a sheet without a thickness, and what stands for them on a grid.

A sheet is described by what it adds to the space around it: a surface conductivity, or in general
``(eps - 1) t``, the permittivity of a thin layer times its thickness. On the grid it fills one
layer of cells: the field components that lie in the sheet get the permittivity of the media on
either side of it, each for its half cell, plus ``(eps - 1) t`` over the thickness of the layer.

A sheet in a wall that is given as a boundary, :class:`openem.em.PMCBoundary`, has its full strength, as it
has one cell further in, and so has a lumped element there. In a plane of ``symmetry`` of the simulation,
where the whole structure is given, one half of its strength counts on either side, as the other half belongs
to the image.
"""

from __future__ import annotations

import numpy as np

from openem.em.base import component, entry, finite, instance, integer, one_of, positive, several
from openem.em.constants import EPSILON_0
from openem.em.dispersive import DispersiveMedium, PoleResidue
from openem.em.geometry import Geometry, across
from openem.em.medium import AbstractMedium, AnisotropicMedium, Medium, PECMedium

#: How far above and below a sheet the media next to it are looked up (um)
BESIDE = 5e-7


def _as_poles(medium) -> PoleResidue:
    """A uniform isotropic medium as pairs of poles; a conductivity is a pole at 0."""
    if isinstance(medium, DispersiveMedium):
        return medium.pole_residue
    sigma = medium.conductivity
    return PoleResidue(eps_inf=medium.permittivity,
                       poles=[(0, sigma / (2 * EPSILON_0))] if sigma else [],
                       allow_gain=medium.allow_gain)


def _sum(parts, **fields) -> PoleResidue:
    """The medium whose susceptibility is the sum of those of ``(medium, weight)``."""
    parts = [(_as_poles(m), w) for m, w in parts]
    return PoleResidue(eps_inf=1 + sum(w * (m.eps_inf - 1) for m, w in parts),
                       poles=[(a, c * w) for m, w in parts for a, c in m.poles], **fields)


def _component(medium, axis: int):
    """The medium that acts along one axis of ``medium``."""
    out = list(medium.components.values())[axis] if isinstance(medium, AnisotropicMedium) else medium
    if not out.is_spatially_uniform or not isinstance(out, (Medium, DispersiveMedium, PECMedium)):
        raise NotImplementedError(f"a sheet next to a {type(medium).__name__} is not supported")
    if type(out) not in (Medium, PECMedium) and isinstance(out, Medium):
        return Medium(permittivity=out.permittivity, conductivity=out.conductivity)
    return out


@component
class AnisotropicMediumFromMedium2D(AnisotropicMedium):
    """What stands for a :class:`Medium2D` in the layer of cells around it. The two in-plane
    entries act on the field components in the plane of the sheet; the third is the medium above
    it."""


@component
class Medium2D(AbstractMedium):
    """A medium on a sheet: ``ss`` along the first and ``tt`` along the second of the two axes in
    its plane, in the order x, y, z. Each is given as a medium whose permittivity minus 1 is
    ``(eps - 1) t`` in um, and whose conductivity is that of the surface, in S."""

    takes_permeability = False

    ss: AbstractMedium = entry(instance("Medium", "DispersiveMedium", "PECMedium"))
    tt: AbstractMedium = entry(instance("Medium", "DispersiveMedium", "PECMedium"))

    def _check(self) -> None:
        if isinstance(self.ss, PECMedium) != isinstance(self.tt, PECMedium):
            raise ValueError("Medium2D.ss and .tt must both be perfect conductors, or neither")
        if self.ss.is_magnetic or self.tt.is_magnetic:
            raise ValueError("Medium2D.ss and .tt take no permeability: a sheet has no volume for it")
        for m in (self.ss, self.tt):
            if not m.is_spatially_uniform or getattr(m, "modulation_spec", None) is not None:
                raise NotImplementedError("Medium2D takes media that do not vary in space or time")
            if isinstance(m, DispersiveMedium) and m.eps_inf < 1:
                raise ValueError("Medium2D.ss and .tt must have a permittivity of at least 1 at "
                                 f"infinite frequency, not {m.eps_inf!r}: the time step would "
                                 "depend on the grid around the sheet")

    @classmethod
    def from_medium(cls, medium, thickness: float, **fields) -> "Medium2D":
        """A layer of a :class:`Medium` that is ``thickness`` (um) thick, as a sheet."""
        return cls.from_anisotropic_medium(
            AnisotropicMedium(xx=medium, yy=medium, zz=medium), axis=2, thickness=thickness,
            **fields)

    #: The same for a dispersive medium
    from_dispersive_medium = from_medium

    @classmethod
    def from_anisotropic_medium(cls, medium: AnisotropicMedium, axis: int, thickness: float,
                                **fields) -> "Medium2D":
        """A layer of ``medium`` with its normal along ``axis``, ``thickness`` (um) thick, as a
        sheet."""
        flat = [m if isinstance(m, PECMedium) else _sum([(m, positive(thickness))])
                for m in (_component(medium, a) for a in across(axis))]
        return cls(ss=flat[0], tt=flat[1], **fields)

    @property
    def elements(self) -> dict:
        return {"ss": self.ss, "tt": self.tt}

    def _isotropic(self, thickness: float) -> PoleResidue:
        share = 0.5 / positive(thickness)
        return _sum([(self.ss, share), (self.tt, share)])

    def to_pole_residue(self, thickness: float) -> PoleResidue:
        """The layer ``thickness`` (um) thick that this sheet stands for, the mean of its two
        directions."""
        return self._isotropic(thickness)

    def to_medium(self, thickness: float) -> Medium:
        """The same as a :class:`Medium`, for a sheet that is not dispersive."""
        layer = self._isotropic(thickness)
        if any(a != 0 for a, _ in layer.poles):
            raise ValueError("a dispersive sheet has no Medium: use to_pole_residue")
        return Medium(permittivity=layer.eps_inf,
                      conductivity=sum(2 * EPSILON_0 * c.real for _, c in layer.poles))

    def to_anisotropic_medium(self, axis: int, thickness: float) -> AnisotropicMedium:
        """The layer with its normal along ``axis``; empty space acts along the normal."""
        layer = [m if isinstance(m, PECMedium) else _sum([(m, 1 / positive(thickness))])
                 for m in (self.ss, self.tt)]
        layer.insert(axis, Medium())
        return AnisotropicMedium(**dict(zip(("xx", "yy", "zz"), layer)))

    def volumetric_equivalent(self, axis: int, adjacent_media: tuple, adjacent_dls: tuple
                              ) -> AnisotropicMediumFromMedium2D:
        """What stands for the sheet, with its normal along ``axis``, on a grid whose cells below
        and above it are ``adjacent_dls`` (um) thick and filled with ``adjacent_media``. A field
        component in the plane of the sheet has the half of either cell to itself; next to a
        perfect conductor it is part of that conductor."""
        thickness = sum(adjacent_dls) / 2
        parts = [None] * 3
        parts[axis] = _component(adjacent_media[1], axis)
        for along, own in zip(across(axis), (self.ss, self.tt)):
            beside = [_component(m, along) for m in adjacent_media]
            if any(isinstance(m, PECMedium) for m in (own, *beside)):
                parts[along] = PECMedium()
                continue
            gains = own.allow_gain or any(m.allow_gain for m in beside)
            parts[along] = _sum([*((m, dl / (2 * thickness))
                                   for m, dl in zip(beside, adjacent_dls)), (own, 1 / thickness)],
                                allow_gain=gains)
        return AnisotropicMediumFromMedium2D(**dict(zip(("xx", "yy", "zz"), parts)))

    def eps_diagonal(self, frequency) -> tuple:
        """The permittivity along ``ss`` and ``tt``."""
        return self.ss.eps_model(frequency), self.tt.eps_model(frequency)

    def eps_model(self, frequency):
        """Mean of the two directions."""
        return sum(self.eps_diagonal(frequency)) / 2

    def eps_comp(self, row: int, col: int, frequency):
        raise ValueError("a Medium2D has no permittivity in space: see volumetric_equivalent")


#: A perfectly conducting sheet, ready made
PEC2D = Medium2D(ss=PECMedium(), tt=PECMedium())


# --- sheets on the grid ----------------------------------------------------------------------

def sheet_axis(geometry: Geometry) -> int:
    """The normal of a shape that lies in one plane across a coordinate axis; ValueError for any
    other shape."""
    low, high = geometry.bounds
    flat = [a for a in range(3)
            if np.isfinite(low[a]) and high[a] - low[a] <= 1e-9 * max(1.0, abs(low[a]))]
    if len(flat) != 1:
        raise ValueError("a Medium2D needs a flat shape in a plane across x, y or z, but this one "
                         f"has the bounds {geometry.bounds}")
    return flat[0]


@component
class SheetPart(Geometry):
    """The part of a flat shape, moved along its normal to ``position``, that has the same media on
    either side of it: where the topmost of ``neighbours`` just below the shape has the number
    ``below`` in ``numbers``, and just above it the number ``above``; -1 stands for none."""

    geometry: Geometry = entry(instance("Geometry"))
    axis: int = entry(one_of(0, 1, 2))
    position: float = entry(finite)
    neighbours: tuple = entry(several(instance("Geometry")), ())
    numbers: tuple = entry(several(integer(0)), ())
    below: int = entry(integer(-1), -1)
    above: int = entry(integer(-1), -1)

    @property
    def bounds(self) -> tuple:
        return tuple(tuple(self.position if a == self.axis else v for a, v in enumerate(end))
                     for end in self.geometry.bounds)

    def topmost(self, points: list, side: int) -> np.ndarray:
        """The number of the topmost neighbour just below (-1) or above (1) the shape as it was
        drawn, at points of its plane."""
        points = list(points)
        points[self.axis] = self.geometry.bounds[0][self.axis] + side * BESIDE
        out = np.full(np.broadcast(*points).shape, -1)
        for shape, number in zip(self.neighbours, self.numbers):
            out[np.broadcast_to(shape.inside(*points), out.shape)] = number
        return out

    def drawn(self, points: list) -> np.ndarray:
        """Whether points of its plane lie in the shape."""
        points = list(points)
        points[self.axis] = self.geometry.bounds[0][self.axis]
        return self.geometry.inside(*points)

    def inside(self, x, y, z) -> np.ndarray:
        points = [np.asarray(v, dtype=np.float64) for v in (x, y, z)]
        return ((points[self.axis] == self.position) & self.drawn(points)
                & (self.topmost(points, -1) == self.below) & (self.topmost(points, 1) == self.above))


def on_the_grid(structures: list, background, lines: list, periodic: list, walls: list) -> list:
    """The structures with every sheet replaced by what stands for it on the grid: moved to the
    nearest grid line across its normal, with a medium for the layer of cells around it. Where the
    media next to it change along the sheet, it is taken apart. What lies on or in a conductor is
    left out: there is no field along it there, as at the two ends of a resistor that stands
    between two plates.

    Args:
        structures: Each one over those before it. Those before a sheet are what it lies in.
        background: The medium around the structures.
        lines: The grid lines along x, y and z.
        periodic: Whether each axis repeats itself.
        walls: Whether each axis begins with a magnetic wall. A sheet on it has the half cell above it to
            itself.
    """
    from openem.scene.media import is_pec_like, moved    # made for these objects as well
    out = []
    for place, st in enumerate(structures):
        if not isinstance(st.medium, Medium2D):
            out.append(st)
            continue
        axis = sheet_axis(st.geometry)
        found = _layer(lines[axis], st.geometry.bounds[0][axis], periodic[axis], walls[axis], "xyz"[axis])
        if found is None:
            continue
        position, cells = found
        media, near = [background], []
        for other in structures[:place]:
            if isinstance(other.medium, Medium2D) or not _reaches(other.geometry, st.geometry):
                continue
            if other.medium not in media:
                media.append(other.medium)
            near.append((other.geometry, media.index(other.medium)))
        part = SheetPart(geometry=st.geometry, axis=axis, position=position,
                         neighbours=[g for g, _ in near], numbers=[n for _, n in near])
        sides = _sides(part, lines)
        alone = len(sides) == 1
        for below, above in sides:
            beside = media[max(below, 0)], media[max(above, 0)]
            if any(is_pec_like(medium) for medium in beside):
                continue
            shape = moved(st.geometry, axis, position) if alone else None
            out.append(st.updated_copy(
                geometry=shape or part.updated_copy(below=below, above=above),
                medium=st.medium.volumetric_equivalent(axis, beside, cells)))
    return out


def _layer(b: np.ndarray, position: float, periodic: bool, wall: bool, name: str) -> tuple | None:
    """The grid line nearest to ``position`` and the thickness of the cells below and above it;
    None for a position outside the grid."""
    if not b[0] <= position <= b[-1]:
        return None
    if len(b) < 3 and not periodic:
        raise ValueError(f"a sheet with its normal along {name} needs a grid with more than one "
                         f"cell along {name}")
    cells = np.diff(b)
    i = int(np.argmin(np.abs(b - position)))
    if i == len(cells) and not periodic:
        raise ValueError(f"a sheet on the upper end of the grid along {name} has no field on it: "
                         "move it into the simulation")
    i %= len(cells)
    below = cells[i - 1] if i or periodic else 0.0 if wall else cells[i]
    return float(b[i]), (float(below), float(cells[i]))


def _reaches(shape: Geometry, sheet: Geometry) -> bool:
    """Whether the box around ``shape`` meets the space next to ``sheet``."""
    return all(low - BESIDE <= top and high + BESIDE >= bottom for low, high, bottom, top
               in zip(*shape.bounds, *sheet.bounds))


def _sides(part: SheetPart, lines: list) -> list:
    """The pairs of media below and above a sheet that occur at the points of the grid."""
    if not part.neighbours:
        return [(-1, -1)]
    points = [np.zeros(1)] * 3
    for a in across(part.axis):
        low, high = (end[a] for end in part.geometry.bounds)
        r = np.sort(np.concatenate([lines[a], (lines[a][1:] + lines[a][:-1]) / 2]))
        points[a] = r[(r >= low - BESIDE) & (r <= high + BESIDE)]
    points = np.meshgrid(*points, indexing="ij", sparse=True)
    held = np.broadcast_to(part.drawn(points), np.broadcast(*points).shape)
    pairs = np.stack([part.topmost(points, side)[held] for side in (-1, 1)], axis=1)
    return [tuple(p) for p in np.unique(pairs, axis=0).tolist()] or [(-1, -1)]
