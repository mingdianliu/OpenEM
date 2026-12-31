# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""What ends the simulation domain on each of its six sides."""

from __future__ import annotations

import math

import numpy as np

from openem.em.base import (Component, component, entry, finite, flag, instance, integer,
                            not_negative, optional, text)
from openem.em.constants import C_0
from openem.em.geometry import across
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
    and S. D. Gedney, Microw. Opt. Technol. Lett. 27, 334 (2000)); ``alpha`` falls with depth."""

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
    """A wall on which the tangential magnetic field vanishes."""


@component
class Periodic(BoundaryEdge):
    """The fields repeat from this side to the opposite one."""


@component
class BlochBoundary(BoundaryEdge):
    """The fields repeat with a phase: ``exp(2 pi i bloch_vec)`` over the length of the domain."""

    bloch_vec: float = entry(finite)


@component
class AbsorbingEdge(BoundaryEdge):
    """Cells added outside the domain that take up what enters them. With ``extrude_structures``
    the media at the edge of the domain continue into them."""

    num_layers: int = entry(integer(1))
    parameters: AbsorberParams = entry(instance("PMLParams"))
    extrude_structures: bool = entry(flag, True)


@component
class PML(AbsorbingEdge):
    """A perfectly matched layer."""

    num_layers: int = entry(integer(1), 12)
    parameters: PMLParams = entry(instance("PMLParams"), PMLParams(
        sigma_order=3, sigma_min=0.0, sigma_max=1.5, kappa_order=3, kappa_min=1.0, kappa_max=3.0,
        alpha_order=1, alpha_min=0.0, alpha_max=0.0))


@component
class StablePML(AbsorbingEdge):
    """A perfectly matched layer with more cells and a frequency shift, for structures that make
    the usual one grow."""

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
        index = 1.0 if medium is None else float(np.sqrt(medium.eps_model(freq)).real)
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
