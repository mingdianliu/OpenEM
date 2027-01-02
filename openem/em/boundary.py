# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""What ends the simulation domain on each of its six sides."""

from __future__ import annotations

import math

import numpy as np

from openem.em.base import (Component, component, entry, finite, flag, instance, integer, not_negative,
                            one_of, optional, positive, several, text)
from openem.em.constants import C_0
from openem.em.geometry import Box, across, flat_axis
from openem.em.mode import ModeSpec
from openem.em.source import PlaneWave


@component
class AbsorberParams(Component):
    """How the conductivity of absorbing cells grows with depth ``d`` from 0 to 1: ``min + (max -
    min) d^order``, in units of ``2 eps0 / dt``."""

    sigma_order: int = entry(integer(0), 3)
    sigma_min: float = entry(not_negative, 0.0)
    sigma_max: float = entry(not_negative, 1.5)


@component
class PMLParams(AbsorberParams):
    """The same for a perfectly matched layer, with the stretching ``kappa`` and the frequency
    shift ``alpha`` (same units as ``sigma``) of the complex-frequency-shifted form (J. A. Roden
    and S. D. Gedney, Microw. Opt. Technol. Lett. 27, 334 (2000)). All three grow with depth.

    Two limits keep the layers absorbing (``openem/cpml.py``): a cell of the last layer has at most a
    loss ``sigma dl / (eps0 c)`` of 11, which the preset reaches where the cells at the edge are about twice
    as large as the smallest of the grid, and ``alpha`` is at most half the angular frequency of the
    source (the lowest, if there are several) times ``eps0``."""

    kappa_order: int = entry(integer(0), 3)
    kappa_min: float = entry(not_negative, 0.0)
    kappa_max: float = entry(not_negative, 1.5)
    alpha_order: int = entry(integer(0), 3)
    alpha_min: float = entry(not_negative, 0.0)
    alpha_max: float = entry(not_negative, 1.5)


@component
class BoundaryEdge(Component):
    """What lies at one side of the domain."""

    name: str | None = entry(optional(text), None)


@component
class PECBoundary(BoundaryEdge):
    """A wall on which the tangential electric field vanishes."""


@component
class PMCBoundary(BoundaryEdge):
    """A wall on which the tangential magnetic field vanishes. What lies in it, a film or a lumped element,
    acts with its full strength. Where the wall stands for a plane of symmetry, a film in that plane is given
    with half of its conductance, because the other half belongs to the image; with ``symmetry`` of the
    simulation it is given whole."""


@component
class Periodic(BoundaryEdge):
    """The fields repeat from this side to the opposite one."""


@component
class BlochBoundary(BoundaryEdge):
    """The fields repeat with a phase: ``exp(2 pi i bloch_vec)`` over the length of the domain."""

    bloch_vec: float = entry(finite)


@component
class ABCBoundary(BoundaryEdge):
    """A side on which the field obeys the wave equation of one direction (G. Mur, IEEE Trans.
    Electromagn. Compat. 23, 377 (1981)): it takes no cells, and lets out without reflection the waves
    that meet it at a right angle at the central frequency of the first source. They travel in a medium
    of ``permittivity`` and ``conductivity`` (S/um); when both are None, in the one found there."""

    permittivity: float | None = entry(optional(positive), None)
    conductivity: float | None = entry(optional(not_negative), None)


@component
class BroadbandModeABCSpec(Component):
    """Asks a :class:`ModeABCBoundary` to follow the index of its mode over ``frequency_range``, two
    frequencies in Hz."""

    frequency_range: tuple = entry(several(positive, 2))

    def _check(self) -> None:
        if self.frequency_range[0] >= self.frequency_range[1]:
            raise ValueError("BroadbandModeABCSpec.frequency_range must rise")


def _share(value) -> float:
    if not (value := finite(value)) >= 0.0:
        raise ValueError(f"must be 0 or more, got {value:g}")
    return value


def _band(value):
    return instance("BroadbandModeABCSpec")(value) if isinstance(value, Component) else positive(value)


@component
class ModeABCBoundary(BoundaryEdge):
    """The same for a guided mode: number ``mode_index`` of those that ``mode_spec`` asks for on
    ``plane``. ``freq_spec`` is the frequency in Hz at which its index is taken, None for the central one
    of the first source, or a :class:`BroadbandModeABCSpec`."""

    plane: Box = entry(instance("Box"))
    mode_spec: ModeSpec = entry(instance("ModeSpec"), ModeSpec())
    mode_index: int = entry(integer(0), 0)
    freq_spec: float | BroadbandModeABCSpec | None = entry(optional(_band), None)

    def _check(self) -> None:
        flat_axis(self.plane)


@component
class InternalAbsorber(Box):
    """A plane inside the domain that takes up the waves that travel towards ``direction``, as
    ``boundary_spec`` says. ``grid_shift`` moves it by so many cells along its normal: 1 or -1 puts it
    right behind a source given the same place. A conducting frame and a plate behind it close it off."""

    direction: str = entry(one_of("+", "-"))
    boundary_spec: BoundaryEdge = entry(instance("ABCBoundary", "ModeABCBoundary"))
    grid_shift: int = entry(lambda value: int(finite(value)), 0)
    name: str | None = entry(optional(text), None)

    def _check(self) -> None:
        flat_axis(self)


@component
class AbsorbingEdge(BoundaryEdge):
    """Cells added outside the domain that take up what enters them. With ``extrude_structures``
    the media at the edge of the domain continue into them."""

    num_layers: int = entry(integer(1))
    parameters: AbsorberParams = entry(instance("PMLParams"))
    extrude_structures: bool = entry(flag, True)


@component
class MatchedEdge(AbsorbingEdge):
    """Layers in which the coordinate across them is stretched.

    ``loss`` adds a real loss, electric and magnetic alike, that rises from 0 to this value in the last
    layer. Its unit is the speed of the wave over the size of the cell, not that of ``sigma_max``. The
    layers end on metal, and a TM wave just below the cut-off of a guide can draw power from the two
    together and grow slowly. 30 layers with a loss of 0.0007 stop that in the exact solution for a guide
    with 11, 17 and 34 cells to a wavelength, not with 68 (tests/test_guide_layers.py); 12 layers would
    need far more of it. The price is reflection at an angle: of what meets the 30 layers head on -120 dB
    or less comes back, at 45 degrees -92, -85 and -68 dB on these three grids, at 60 degrees -80, -70 and
    -57 dB, where 12 layers without the loss stay below -93 dB. That is still far less than an
    :class:`Absorber`, whose 40 layers send back -14 dB of what meets them at 56 degrees with 34 cells to a
    wavelength. In a medium with a permeability the magnetic loss is smaller by that permeability."""

    loss: float = entry(_share, 0.0)


@component
class PML(MatchedEdge):
    """A perfectly matched layer. A wave that meets the usual 12 cells head on comes back with up to
    3.4e-4 of its amplitude, from 30 cells with up to 1.3e-5 (10 to 100 cells to a wavelength)."""

    num_layers: int = entry(integer(1), 12)
    parameters: PMLParams = entry(instance("PMLParams"), PMLParams(
        sigma_order=3, sigma_min=0.0, sigma_max=1.5, kappa_order=3, kappa_min=1.0, kappa_max=3.0,
        alpha_order=1, alpha_min=0.0, alpha_max=0.0))


@component
class StablePML(MatchedEdge):
    """A perfectly matched layer with more cells and a frequency shift, for structures that make
    the usual one grow.

    It is the strength of the layers that makes such a structure grow, so here ``sigma_max`` counts less than
    in a :class:`PML`: its unit is the speed of the wave over the size of the cell (times ``eps0``), not
    ``2 eps0 / dt``, which is 3.5 times as much where all cells are alike. What meets the 40 layers at up to
    60 degrees from the normal comes back with 1.6e-4 of its amplitude or less (10 to 100 cells to a
    wavelength), at 80 degrees with up to 4.7e-2, from a :class:`PML` of 12 cells with up to 3.6e-4."""

    num_layers: int = entry(integer(1), 40)
    parameters: PMLParams = entry(instance("PMLParams"), PMLParams(
        sigma_order=3, sigma_min=0.0, sigma_max=1.0, kappa_order=3, kappa_min=1.0, kappa_max=5.0,
        alpha_order=1, alpha_min=0.0, alpha_max=0.9))


@component
class Absorber(AbsorbingEdge):
    """A medium whose loss grows slowly with depth: it reflects more than a perfectly matched
    layer and stays stable with every medium."""

    num_layers: int = entry(integer(1), 40)
    parameters: AbsorberParams = entry(instance("AbsorberParams"), AbsorberParams(
        sigma_order=3, sigma_min=0.0, sigma_max=6.4))
    extrude_structures: bool = entry(flag, False)


@component
class Boundary(Component):
    """The two sides of one axis."""

    minus: BoundaryEdge = entry(instance("BoundaryEdge"), PML())
    plus: BoundaryEdge = entry(instance("BoundaryEdge"), PML())

    def _check(self) -> None:
        for kind in (Periodic, BlochBoundary):
            if isinstance(self.minus, kind) != isinstance(self.plus, kind):
                raise ValueError(f"{kind.__name__} must be given for both sides of an axis")
        if isinstance(self.minus, BlochBoundary) and self.minus.bloch_vec != self.plus.bloch_vec:
            raise ValueError("both sides of an axis must have the same bloch_vec")

    @property
    def to_list(self) -> list:
        """``[minus, plus]``."""
        return [self.minus, self.plus]

    @classmethod
    def _both(cls, edge: BoundaryEdge) -> "Boundary":
        return cls(minus=edge, plus=edge)

    @classmethod
    def pml(cls, **fields) -> "Boundary":
        """:class:`PML` on both sides, with these fields."""
        return cls._both(PML(**fields))

    @classmethod
    def stable_pml(cls, **fields) -> "Boundary":
        return cls._both(StablePML(**fields))

    @classmethod
    def absorber(cls, **fields) -> "Boundary":
        return cls._both(Absorber(**fields))

    @classmethod
    def periodic(cls) -> "Boundary":
        return cls._both(Periodic())

    @classmethod
    def pec(cls) -> "Boundary":
        return cls._both(PECBoundary())

    @classmethod
    def pmc(cls) -> "Boundary":
        return cls._both(PMCBoundary())

    @classmethod
    def bloch(cls, bloch_vec: float) -> "Boundary":
        return cls._both(BlochBoundary(bloch_vec=bloch_vec))

    @classmethod
    def bloch_from_source(cls, source: PlaneWave, domain_size: float, axis: int,
                          medium=None) -> "Boundary":
        """The Bloch boundary that fits an oblique plane wave: the wavelengths that its wave
        vector along ``axis``, at the central frequency and in ``medium`` (vacuum when None),
        makes over ``domain_size`` um."""
        if axis == source.injection_axis:
            raise ValueError("a Bloch boundary follows the plane of the source: axis must not be "
                             "the one the source sends along")
        first = axis == across(source.injection_axis)[0]
        turn = math.cos(source.angle_phi) if first else math.sin(source.angle_phi)
        along = math.sin(source.angle_theta) * turn * (1 if source.direction == "+" else -1)
        freq = source.source_time.freq0
        index = 1.0
        if medium is not None:
            if getattr(medium, "is_magnetic", False):
                raise NotImplementedError("a plane wave in a medium with a permeability is not supported yet")
            index = float(np.sqrt(medium.eps_model(freq)).real)
        return cls.bloch(freq * index / C_0 * along * domain_size)


@component
class BoundarySpec(Component):
    """The sides of all three axes; perfectly matched layers unless said otherwise."""

    x: Boundary = entry(instance("Boundary"), Boundary())
    y: Boundary = entry(instance("Boundary"), Boundary())
    z: Boundary = entry(instance("Boundary"), Boundary())

    def __getitem__(self, axis: str) -> Boundary:
        return {"x": self.x, "y": self.y, "z": self.z}[axis]

    @property
    def to_list(self) -> list:
        """``[[minus, plus], [minus, plus], [minus, plus]]``."""
        return [self.x.to_list, self.y.to_list, self.z.to_list]

    @classmethod
    def all_sides(cls, boundary: BoundaryEdge) -> "BoundarySpec":
        """The same on all six sides."""
        both = Boundary(minus=boundary, plus=boundary)
        return cls(x=both, y=both, z=both)

    @classmethod
    def _where(cls, chosen: tuple, boundary: Boundary) -> "BoundarySpec":
        return cls(**{axis: boundary if on else Boundary.periodic()
                      for axis, on in zip("xyz", chosen)})

    @classmethod
    def pml(cls, x: bool = False, y: bool = False, z: bool = False) -> "BoundarySpec":
        """Perfectly matched layers on the axes named, periodic on the others."""
        return cls._where((x, y, z), Boundary.pml())

    @classmethod
    def pec(cls, x: bool = False, y: bool = False, z: bool = False) -> "BoundarySpec":
        """Electric walls on the axes named, periodic on the others."""
        return cls._where((x, y, z), Boundary.pec())

    @classmethod
    def pmc(cls, x: bool = False, y: bool = False, z: bool = False) -> "BoundarySpec":
        """Magnetic walls on the axes named, periodic on the others."""
        return cls._where((x, y, z), Boundary.pmc())
