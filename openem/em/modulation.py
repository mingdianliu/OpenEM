# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Media whose permittivity swings in time: what a modulation adds to it is
``Re[a(t) s(r)]`` with ``a(t) = A exp(i phase - 2 pi i f t)`` and ``s(r) = S(r) exp(i phase(r))``.
"""

from __future__ import annotations

import math

import numpy as np

from openem.em.arrays import SPACE, data_over
from openem.em.base import (Component, component, entry, finite, instance, not_negative, one_of,
                            optional, positive)


def number_or_data(value):
    """A number, or data over ``x``, ``y`` and ``z``."""
    return data_over(*SPACE)(value) if hasattr(value, "dims") else finite(value)


@component
class ContinuousWaveTimeModulation(Component):
    """A swing of constant strength at the frequency ``freq0`` (Hz)."""

    amplitude: float = entry(lambda v: finite(not_negative(v)), 1.0)
    phase: float = entry(finite, 0.0)
    freq0: float = entry(positive)

    def amp_time(self, time):
        """``a(t)`` at times in seconds, complex."""
        return self.amplitude * np.exp(1j * (self.phase - 2 * np.pi * self.freq0
                                             * np.asarray(time)))


@component
class SpaceModulation(Component):
    """The strength of a modulation and its phase in space, each one number or data over ``x``,
    ``y`` and ``z``. ``interp_method`` is how the data is read between its positions."""

    amplitude: object = entry(number_or_data, 1.0)
    phase: object = entry(number_or_data, 0.0)
    interp_method: str = entry(one_of("nearest", "linear"), "nearest")


@component
class SpaceTimeModulation(Component):
    """The product of a swing in time and a pattern in space."""

    space_modulation: SpaceModulation = entry(instance("SpaceModulation"), SpaceModulation())
    time_modulation: ContinuousWaveTimeModulation = entry(
        instance("ContinuousWaveTimeModulation"))

    @property
    def max_modulation(self) -> float:
        """The largest change it makes anywhere and at any time."""
        strength = self.space_modulation.amplitude
        return self.time_modulation.amplitude * float(np.max(np.abs(np.asarray(strength))))


@component
class ModulationSpec(Component):
    """The modulation of the permittivity of a medium, and of its conductivity (S/um)."""

    permittivity: SpaceTimeModulation | None = entry(
        optional(instance("SpaceTimeModulation")), None)
    conductivity: SpaceTimeModulation | None = entry(
        optional(instance("SpaceTimeModulation")), None)

    @property
    def applied_modulation(self) -> bool:
        """Whether anything is modulated."""
        return self.permittivity is not None or self.conductivity is not None


def lowest_index(medium, permittivity: float) -> float:
    """The factor a medium of this permittivity at infinite frequency puts on the time step: its
    refractive index where the modulation makes it smallest, at most 1. ValueError when the
    modulation takes the permittivity below 0."""
    spec = medium.modulation_spec
    if spec is not None and spec.permittivity is not None:
        permittivity = permittivity - spec.permittivity.max_modulation
        if permittivity <= 0:
            raise ValueError(f"{type(medium).__name__}.modulation_spec takes the permittivity down "
                             f"to {permittivity!r}: it must stay above 0")
    return min(1.0, math.sqrt(permittivity))
