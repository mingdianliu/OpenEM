# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Sources: a current on a point, a line, a plane or in a box, and waves sent from a plane."""

from __future__ import annotations

import numpy as np

from openem.em.arrays import FieldDataset
from openem.em.base import (Component, component, entry, extent, finite, flag, instance, integer,
                            one_of, optional, positive, several, text)
from openem.em.geometry import Box, flat_axis
from openem.em.mode import ModeSpec
from openem.em.pulse import SourceTime

COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")


@component
class Source(Box):
    """Any source: where it is and how it changes with time."""

    name: str | None = entry(optional(text), None)
    source_time: SourceTime = entry(instance("SourceTime"))


@component
class CurrentSource(Source):
    """An electric (``Ex`` ...) or magnetic (``Hx`` ...) current along one axis.

    With ``interpolate`` a flat source between two grid positions is shared among them; without it
    the nearest one takes all.
    """

    polarization: str = entry(one_of(*COMPONENTS))
    interpolate: bool = entry(flag, True)


@component
class UniformCurrentSource(CurrentSource):
    """The same current density all over a box, a plane or a line. The amplitude of the pulse is the
    density (A/um^2, times the thickness of a flat axis), or with ``current_amplitude_definition="total"``
    the current through the cross-section (A). ``confine_to_bounds`` leaves out the places of the grid
    that lie outside the box although part of the cell around them is in it."""

    confine_to_bounds: bool = entry(flag, False)
    current_amplitude_definition: str = entry(one_of("density", "total"), "density")


@component
class PointDipole(CurrentSource):
    """A current at a point."""

    size: tuple = entry(extent, (0.0, 0.0, 0.0))

    def _check(self) -> None:
        if any(self.size):
            raise ValueError("a PointDipole has no size: use a UniformCurrentSource")


@component
class CustomCurrentSource(Source):
    """Currents given over a region: ``Ex``, ``Ey`` and ``Ez`` of the dataset are electric current
    densities (A/um^2), ``Hx``, ``Hy`` and ``Hz`` magnetic ones (V/um^2), complex, at one
    frequency. The positions of the data count from the centre of the source."""

    current_dataset: FieldDataset = entry(instance("FieldDataset"))
    interpolate: bool = entry(flag, True)
    confine_to_bounds: bool = entry(flag, False)


@component
class CustomFieldSource(Source):
    """Waves whose fields on the plane of the source are given: ``Ex``, ``Ey``, ``Ez`` (V/um) and
    ``Hx``, ``Hy``, ``Hz`` (A/um), complex, at one frequency. Those along the plane are turned into
    the electric and magnetic surface currents that radiate them (the equivalence principle): with
    both fields of a wave it leaves to one side, with one of them to both, each half as strong. The
    positions of the data count from the centre of the source."""

    field_dataset: FieldDataset = entry(instance("FieldDataset"))

    def _check(self) -> None:
        along = [f"{field}{a}" for i, a in enumerate("xyz") if i != flat_axis(self)
                 for field in "EH"]
        if all(getattr(self.field_dataset, name) is None for name in along):
            raise ValueError("CustomFieldSource.field_dataset has no field along the plane: give at "
                             f"least one of {', '.join(along)}")

    @property
    def injection_axis(self) -> int:
        """The axis along the normal of the plane."""
        return flat_axis(self)


def _nodes(value) -> int:
    out = integer(1)(value)
    if out > 20:
        raise ValueError(f"must not be above 20, but is {out}")
    return out


@component
class DirectionalSource(Source):
    """A source of waves that travel towards ``direction`` along its ``injection_axis``.

    The profile of its fields is worked out at ``num_freqs`` frequencies and interpolated between
    them; at one frequency only, the central one of the pulse, when that is 1.
    """

    direction: str = entry(one_of("+", "-"))
    num_freqs: int = entry(_nodes, 1)

    @property
    def frequency_grid(self) -> np.ndarray:
        """The frequencies in Hz at which the profile is worked out: the zeros of the Chebyshev
        polynomial of degree ``num_freqs``, stretched over the band in which the spectrum of the
        pulse is above ``exp(-9 / 8)`` of its peak."""
        if self.num_freqs == 1:
            return np.array([self.source_time.freq0])
        low, high = self.source_time.frequency_range_sigma(1.5)
        zeros = np.cos(np.pi * (2 * np.arange(self.num_freqs)[::-1] + 1) / (2 * self.num_freqs))
        return 0.5 * (low + high) + 0.5 * (high - low) * zeros


@component
class PlanarSource(DirectionalSource):
    """A source that sends its waves from a plane."""

    def _check(self) -> None:
        flat_axis(self)

    @property
    def injection_axis(self) -> int:
        """The axis along the normal of the plane."""
        return flat_axis(self)


@component
class AngledView(Component):
    """``angle_theta`` tilts the direction of travel away from the injection axis and
    ``angle_phi`` turns it about that axis, counted from the first of the two other axes in the
    order x, y, z. ``pol_angle`` turns the electric field out of the plane of incidence (0 is p,
    pi/2 is s)."""

    angle_theta: float = entry(finite, 0.0)
    angle_phi: float = entry(finite, 0.0)
    pol_angle: float = entry(finite, 0.0)


@component
class AngledSource(DirectionalSource, AngledView):
    """A source with the angles of :class:`AngledView`."""


@component
class AbstractAngularSpec(Component):
    """What an oblique plane wave keeps from one frequency to the next."""


@component
class FixedInPlaneKSpec(AbstractAngularSpec):
    """The wave vector across the injection axis is that of the central frequency at all
    frequencies, so that the angle changes with the frequency."""


@component
class FixedAngleSpec(AbstractAngularSpec):
    """The angle is the same at all frequencies."""


@component
class PlaneWave(PlanarSource, AngledSource):
    """A plane wave sent out from a plane; for the angles see :class:`AngledSource` and for what
    they mean away from the central frequency ``angular_spec``.

    A size that is infinite, or reaches over the simulation, fills the whole plane. With a smaller one
    the wave leaves from that rectangle only, like light from a hole in a screen; a wave with a fixed
    angle (``FixedAngleSpec``) cannot do that and is refused. The source carries one watt, counted as a
    flux monitor on the plane counts it. The cells at the rim of the rectangle are half filled and count
    less, so within the rectangle the field is stronger than that of one watt spread evenly over it: by
    7 % with 10 x 16 cells across it, by 3 % with 20 x 32 and by 1.6 % with 40 x 64.
    """

    num_freqs: int = entry(_nodes, 3)
    angular_spec: AbstractAngularSpec = entry(instance("AbstractAngularSpec"), FixedInPlaneKSpec())


@component
class TFSF(AngledSource):
    """A plane wave inside a box and nothing of it outside, so that a monitor beyond the box sees
    what a scatterer in the box sends out. The wave enters along ``injection_axis``. Along an axis
    in which the structure repeats the size may be infinite."""

    injection_axis: int = entry(one_of(0, 1, 2))
    angular_spec: AbstractAngularSpec = entry(instance("AbstractAngularSpec"), FixedInPlaneKSpec())

    def _check(self) -> None:
        if self.zero_dims:
            raise ValueError(f"TFSF must be a box with a volume, but has the size {self.size}; "
                             "along the flat axis of a simulation give it any other size")


@component
class GaussianBeam(PlanarSource, AngledSource):
    """A beam with a round Gaussian profile, sent out from a plane; for the angles see
    :class:`AngledSource`.

    ``waist_radius`` (um) is the distance from the axis at which the field has fallen to ``1 / e``
    where the beam is narrowest. That place lies ``waist_distance`` (um) from the source plane along
    the axis of the beam, towards lower coordinates when positive, for both directions of travel: a
    beam towards ``"+"`` then widens as it leaves, one towards ``"-"`` still narrows. The profile is
    the paraxial one of :mod:`openem.scene.beams`, for waists wide against the wavelength.
    """

    waist_radius: float = entry(positive, 1.0)
    waist_distance: float = entry(finite, 0.0)


@component
class AstigmaticGaussianBeam(PlanarSource, AngledSource):
    """A Gaussian beam with an elliptic profile: ``waist_sizes`` and ``waist_distances`` hold what
    :class:`GaussianBeam` has as ``waist_radius`` and ``waist_distance``, first for the direction
    across the beam in the plane of incidence (that of the electric field when ``pol_angle`` is 0),
    then for the one normal to that plane."""

    waist_sizes: tuple = entry(several(positive, 2), (1.0, 1.0))
    waist_distances: tuple = entry(several(finite, 2), (0.0, 0.0))


@component
class Lens(Component):
    """The lens that a focused beam comes from, seen along the axis of the beam.

    ``numerical_aperture`` is that of the cone of light. ``waist_distance`` (um) lies between the plane
    and the focus as for a :class:`GaussianBeam`. With ``fill_lens`` the lens is lit evenly, otherwise by
    a Gaussian beam of ``beam_diameter``, where its power has fallen to ``1 / e^2``, on a lens of
    ``lens_diameter``, in the same units. The beam is a sum of ``num_plane_waves`` plane waves along each
    of the two axes across it. ``lens_offset`` (um) moves the focus along the axes of the plane."""

    numerical_aperture: float = entry(positive)
    waist_distance: float = entry(finite, 0.0)
    fill_lens: bool = entry(flag, True)
    lens_diameter: float | None = entry(optional(positive), None)
    beam_diameter: float | None = entry(optional(positive), None)
    num_plane_waves: int = entry(integer(1), 51)
    lens_offset: tuple = entry(several(finite, 2), (0.0, 0.0))

    def _check(self) -> None:
        super()._check()
        given = self.lens_diameter is not None, self.beam_diameter is not None
        if any(given) if self.fill_lens else not all(given):
            raise ValueError(f"{type(self).__name__}: lens_diameter and beam_diameter go together "
                             "with fill_lens=False")
        if not self.fill_lens and self.beam_diameter > self.lens_diameter:
            raise ValueError(f"{type(self).__name__}.beam_diameter must not be above lens_diameter")


@component
class ThinLensBeam(Lens, PlanarSource, AngledSource):
    """A beam focused by a lens, sent out from a plane, with the fields of B. Richards and E. Wolf
    (Proc. R. Soc. Lond. A 253, 358 (1959)); see :class:`Lens`, and :class:`AngledSource` for the
    angles."""


@component
class PECFrame(Component):
    """Conducting walls around a source, ``length`` cells long in the direction it sends to."""

    length: int = entry(integer(1), 2)


@component
class ModeSource(PlanarSource):
    """A guided mode sent along a waveguide: the ``mode_index``-th of those that ``mode_spec``
    asks for on the plane; ``frame`` puts conducting walls around it. ``closed_rim`` is for a line that is
    open at the sides: the currents of the source that reach the rim of its plane run on along it to the
    conductors there, where they would leave charges otherwise
    (:func:`openem.scene.guided.with_closed_rim`)."""

    mode_spec: ModeSpec = entry(instance("ModeSpec"), ModeSpec())
    mode_index: int = entry(integer(0), 0)
    frame: PECFrame | None = entry(optional(instance("PECFrame")), None)
    closed_rim: bool = entry(flag, False)

    def _check(self) -> None:
        super()._check()
        if self.mode_index >= self.mode_spec.num_modes:
            raise ValueError(f"ModeSource.mode_index is {self.mode_index}, but its mode_spec only "
                             f"asks for {self.mode_spec.num_modes} modes (counted from 0)")
