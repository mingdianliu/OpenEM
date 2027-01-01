# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Which guided modes of a plane are wanted, and how they are looked for."""

from __future__ import annotations

import math

import numpy as np

from openem.em.base import (Component, component, entry, finite, flag, instance, integer, number,
                            one_of, optional, positive, several)

#: What modes can be told apart by, and whether the larger value comes first by itself
SORT_KEYS = {"n_eff": True, "k_eff": False, "TE_fraction": True, "TM_fraction": True,
             "wg_TE_fraction": True, "wg_TM_fraction": True, "mode_area": False,
             "fill_fraction_box": True}


def _step(value) -> float | bool:
    if isinstance(value, bool):
        return 0.005 if value else False
    out = number(value)
    if not 0 <= out < 1:
        raise ValueError(f"must be True, False or a part of the frequency below 1, not {out!r}")
    return out or False


def _kept(value) -> str | int:
    if isinstance(value, str):
        return one_of("all", "filtered")(value)
    return integer(1)(value)


@component
class ModeSortSpec(Component):
    """In which order the modes that were found come back, and which of them.

    First come those whose ``filter_key`` lies ``filter_order`` (``"over"`` or ``"under"``)
    ``filter_reference``, then the others; within either part they are sorted by ``sort_key``, or by
    its distance from ``sort_reference`` when that is given. ``sort_order`` None is the closest
    first with a reference, and without one the largest first, or the smallest for ``k_eff`` and
    ``mode_area``. ``keep_modes`` ``"filtered"`` drops the second part (and a mode that belongs to
    it at any frequency), a number keeps that many modes.

    The keys: ``n_eff`` and ``k_eff``, the real and imaginary part of the effective index;
    ``TE_fraction`` and ``TM_fraction``, the share of the first and the second axis of the plane in
    the transverse electric field; ``wg_TE_fraction`` and ``wg_TM_fraction``, one minus the share of
    the component along the normal in ``|E|^2`` and in ``|H|^2``; ``mode_area`` (um^2);
    ``fill_fraction_box``, the part of ``|E|^2`` within ``bounding_box``.

    Between frequencies the modes keep their place by the likeness of their fields, starting from
    the ``track_freq`` one; with None each frequency is sorted on its own.
    """

    filter_key: str | None = entry(optional(one_of(*SORT_KEYS)), None)
    filter_reference: float = entry(finite, 0.0)
    filter_order: str = entry(one_of("over", "under"), "over")
    bounding_box: Component | None = entry(optional(instance("Box")), None)
    keep_modes: str | int = entry(_kept, "all")
    sort_key: str = entry(one_of(*SORT_KEYS), "n_eff")
    sort_reference: float | None = entry(optional(finite), None)
    sort_order: str | None = entry(optional(one_of("ascending", "descending")), None)
    track_freq: str | None = entry(optional(one_of("central", "lowest", "highest")), "central")

    def _check(self) -> None:
        if "fill_fraction_box" in (self.filter_key, self.sort_key) and self.bounding_box is None:
            raise ValueError("ModeSortSpec needs a bounding_box to tell modes apart by "
                             "fill_fraction_box")
        if self.keep_modes == "filtered" and self.filter_key is None:
            raise ValueError("ModeSortSpec.keep_modes 'filtered' needs a filter_key")


@component
class UniformSampling(Component):
    """``num_points`` frequencies at equal distances, the lowest and the highest among them."""

    num_points: int = entry(integer(2))

    def sampling_points(self, freqs) -> np.ndarray:
        """The frequencies for a monitor with the frequencies ``freqs`` (Hz)."""
        return np.linspace(np.min(freqs), np.max(freqs), self.num_points)


@component
class ChebSampling(Component):
    """``num_points`` frequencies at the extrema of a Chebyshev polynomial, which lie closer
    together towards the ends of the band; the lowest and the highest are among them. A polynomial
    through such points does not swing between them."""

    num_points: int = entry(integer(3))

    def sampling_points(self, freqs) -> np.ndarray:
        """The frequencies for a monitor with the frequencies ``freqs`` (Hz)."""
        low, high = np.min(freqs), np.max(freqs)
        along = np.cos(np.pi * np.arange(self.num_points - 1, -1, -1) / (self.num_points - 1))
        return 0.5 * (low + high) + 0.5 * (high - low) * along


@component
class CustomSampling(Component):
    """Given frequencies (Hz)."""

    freqs: tuple = entry(several(positive, least=2))

    def sampling_points(self, freqs) -> np.ndarray:
        """The frequencies, whatever those of the monitor are."""
        return np.asarray(self.freqs, dtype=np.float64)


@component
class ModeInterpSpec(Component):
    """Modes solved at a few frequencies and interpolated to the many of a monitor: indices and
    fields, real and imaginary part each on its own, the modes brought back to 1 W afterwards.
    ``method`` is ``"linear"``, ``"cubic"`` (a spline, from 4 frequencies on) or ``"poly"`` (one
    polynomial through all, from 3 on, for Chebyshev points). A mode solver with ``reduce_data``
    returns the modes at the frequencies they were solved at."""

    sampling_spec: Component = entry(instance("UniformSampling", "ChebSampling", "CustomSampling"))
    method: str = entry(one_of("linear", "cubic", "poly"), "linear")
    reduce_data: bool = entry(flag, False)

    def _check(self) -> None:
        least = {"linear": 2, "cubic": 4, "poly": 3}[self.method]
        if self.num_points < least:
            raise ValueError(f"ModeInterpSpec.method {self.method!r} needs at least {least} "
                             f"frequencies, not {self.num_points}")

    @classmethod
    def uniform(cls, num_points: int, method: str = "linear", reduce_data: bool = False
                ) -> "ModeInterpSpec":
        return cls(sampling_spec=UniformSampling(num_points=num_points), method=method,
                   reduce_data=reduce_data)

    @classmethod
    def cheb(cls, num_points: int, reduce_data: bool = False) -> "ModeInterpSpec":
        """Chebyshev points with one polynomial through them."""
        return cls(sampling_spec=ChebSampling(num_points=num_points), method="poly",
                   reduce_data=reduce_data)

    @classmethod
    def custom(cls, freqs, method: str = "linear", reduce_data: bool = False) -> "ModeInterpSpec":
        return cls(sampling_spec=CustomSampling(freqs=freqs), method=method,
                   reduce_data=reduce_data)

    @property
    def num_points(self) -> int:
        """At how many frequencies the modes are solved."""
        spec = self.sampling_spec
        return len(spec.freqs) if isinstance(spec, CustomSampling) else spec.num_points

    def sampling_points(self, freqs) -> np.ndarray:
        """The frequencies (Hz) the modes are solved at for a monitor with ``freqs``."""
        return self.sampling_spec.sampling_points(freqs)


@component
class ModeSpec(Component):
    """The ``num_modes`` modes with the largest effective index, or those closest to
    ``target_neff`` when it is given.

    ``num_pml`` is the number of absorbing cells inside the edges of the plane along its two axes.
    ``filter_pol`` ``"te"`` or ``"tm"`` puts the modes first whose electric field lies mostly along
    the first or the second axis of the plane. ``angle_theta`` and ``angle_phi`` tilt the direction
    of travel away from the normal of the plane, as for a plane wave. ``bend_radius`` (um) is that
    of a bent waveguide, negative when its centre lies on the upper side, and ``bend_axis`` (0 or
    1) the axis of the plane it turns about. ``group_index_step`` asks for the group index as well:
    True, or the step in frequency it is taken from, as a part of the frequency. ``sort_spec`` puts
    the modes in another order and follows them from one frequency to the next; ``track_freq``
    stands in for the field of that name there; None leaves it to ``sort_spec``, which follows the
    modes from the central frequency, so to follow them from none write
    ``sort_spec=ModeSortSpec(track_freq=None)``. ``interp_spec`` solves at fewer frequencies than
    are asked for. ``precision`` is accepted and has no effect: the modes are always found in double
    precision. ``angle_rotation`` is refused by the mode solver: a tilted waveguide is always
    solved on the plane as it lies.

    ``turned_pair`` is a number and an angle in radians. A round or a square guide carries pairs of modes
    with the same index, and which two of their mixtures the solver finds is a matter of chance. The mode
    of that number and the next one are then turned so that the mean electric field of the first points
    along the angle, counted from the first axis of the plane towards the second, and that of the second
    a quarter turn further. Two modes that are no such pair are refused.
    """

    num_modes: int = entry(integer(1), 1)
    target_neff: float | None = entry(optional(positive), None)
    num_pml: tuple = entry(several(integer(0), 2), (0, 0))
    filter_pol: str | None = entry(optional(one_of("te", "tm")), None)
    angle_theta: float = entry(finite, 0.0)
    angle_phi: float = entry(finite, 0.0)
    bend_radius: float | None = entry(optional(finite), None)
    bend_axis: int | None = entry(optional(one_of(0, 1)), None)
    group_index_step: float | bool = entry(_step, False)
    track_freq: str | None = entry(optional(one_of("central", "lowest", "highest")), None)
    precision: str = entry(one_of("auto", "single", "double"), "auto")
    angle_rotation: bool = entry(flag, False)
    sort_spec: ModeSortSpec = entry(instance("ModeSortSpec"), ModeSortSpec())
    interp_spec: ModeInterpSpec | None = entry(optional(instance("ModeInterpSpec")), None)
    turned_pair: tuple | None = entry(optional(several(finite, 2)), None)

    def _check(self) -> None:
        if self.turned_pair is not None:
            first = self.turned_pair[0]
            if first != int(first) or not 0 <= first < self.num_modes - 1:
                raise ValueError("ModeSpec.turned_pair starts with the number of the first of two modes, "
                                 f"counted from 0: with num_modes = {self.num_modes} that is 0 to "
                                 f"{self.num_modes - 2}, got {first:g}")
        if self.filter_pol is not None and (
                self.sort_spec.updated_copy(track_freq=None) != ModeSortSpec(track_freq=None)):
            raise ValueError("ModeSpec has both filter_pol and an order of its own in sort_spec: "
                             "use sort_spec alone, with filter_key='TE_fraction' or 'TM_fraction'")
        if self.interp_spec is not None and not (self.track_freq or self.sort_spec.track_freq):
            raise ValueError("ModeSpec.interp_spec needs the modes to be followed through the band: "
                             "set sort_spec.track_freq")
        if abs(self.angle_theta) >= math.pi / 2:
            raise ValueError("ModeSpec.angle_theta must lie between -pi/2 and pi/2: for a steeper "
                             "waveguide choose a plane across another axis")
        if self.bend_radius == 0:
            raise ValueError("ModeSpec.bend_radius must not be 0: None is a straight waveguide")
        if self.bend_radius is not None and self.bend_axis is None:
            raise ValueError("ModeSpec.bend_radius needs a bend_axis: 0 or 1, the axis of the "
                             "plane the waveguide turns about")
