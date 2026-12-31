# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Which guided modes of a plane are wanted, and how they are looked for."""

from __future__ import annotations

import math

from openem.em.base import (Component, component, entry, finite, integer, number, one_of, optional,
                            positive, several)


def _step(value) -> float | bool:
    if isinstance(value, bool):
        return 0.005 if value else False
    out = number(value)
    if not 0 <= out < 1:
        raise ValueError(f"must be True, False or a part of the frequency below 1, not {out!r}")
    return out or False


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
    True, or the step in frequency it is taken from, as a part of the frequency. Between
    frequencies the modes keep their place by the likeness of their fields, starting from the
    ``track_freq`` one (None: they stay in the order of the effective index). ``precision`` is
    accepted and has no effect: the modes are always found in double precision.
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
    track_freq: str | None = entry(optional(one_of("central", "lowest", "highest")), "central")
    precision: str = entry(one_of("auto", "single", "double"), "auto")

    def _check(self) -> None:
        if abs(self.angle_theta) >= math.pi / 2:
            raise ValueError("ModeSpec.angle_theta must lie between -pi/2 and pi/2: for a steeper "
                             "waveguide choose a plane across another axis")
        if self.bend_radius == 0:
            raise ValueError("ModeSpec.bend_radius must not be 0: None is a straight waveguide")
        if self.bend_radius is not None and self.bend_axis is None:
            raise ValueError("ModeSpec.bend_radius needs a bend_axis: 0 or 1, the axis of the "
                             "plane the waveguide turns about")
