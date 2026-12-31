# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Sources: a current on a point, a line, a plane or in a box, and waves sent from a plane."""

from __future__ import annotations

import numpy as np

from openem.em.arrays import FieldDataset
from openem.em.base import (component, entry, extent, finite, flag, instance, integer, one_of,
                            optional, positive, several, text)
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
    """The same current density all over a box, a plane or a line."""

    confine_to_bounds: bool = entry(flag, False)
    current_amplitude_definition: str = entry(one_of("density"), "density")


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
class AngledSource(DirectionalSource):
    """``angle_theta`` tilts the direction of travel away from the injection axis and
    ``angle_phi`` turns it about that axis, counted from the first of the two other axes in the
    order x, y, z. ``pol_angle`` turns the electric field out of the plane of incidence (0 is p,
    pi/2 is s)."""

    angle_theta: float = entry(finite, 0.0)
    angle_phi: float = entry(finite, 0.0)
    pol_angle: float = entry(finite, 0.0)


@component
class PlaneWave(PlanarSource, AngledSource):
    """A plane wave sent out from a plane; for the angles see :class:`AngledSource`. The wave vector
    along the plane is that of the central frequency at all frequencies."""

    num_freqs: int = entry(_nodes, 3)


@component
class TFSF(AngledSource):
    """A plane wave inside a box and nothing of it outside, so that a monitor beyond the box sees
    what a scatterer in the box sends out. The wave enters along ``injection_axis``; its wave
    vector across that axis is that of the central frequency at all frequencies. Along an axis in
    which the structure repeats the size may be infinite."""

    injection_axis: int = entry(one_of(0, 1, 2))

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
class ModeSource(PlanarSource):
    """A guided mode sent along a waveguide: the ``mode_index``-th of those that ``mode_spec``
    asks for on the plane."""

    mode_spec: ModeSpec = entry(instance("ModeSpec"), ModeSpec())
    mode_index: int = entry(integer(0), 0)

    def _check(self) -> None:
        super()._check()
        if self.mode_index >= self.mode_spec.num_modes:
            raise ValueError(f"ModeSource.mode_index is {self.mode_index}, but its mode_spec only "
                             f"asks for {self.mode_spec.num_modes} modes (counted from 0)")
