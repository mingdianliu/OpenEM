# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The permeability of a ferrite that a static magnetic field holds saturated."""

from __future__ import annotations

import numpy as np

from openem.em.base import Component, component, entry, finite, not_negative, optional, positive, several
from openem.em.constants import MU_0


@component
class Ferrite(Component):
    """What a saturated ferrite takes for its ``permeability``:

        em.Medium(permittivity=12.9, permeability=em.Ferrite(saturation=0.2387, bias=(0, 0, 0.3)))

    Its magnetization precesses about the static field along one axis of the grid. With ``m`` and ``h``
    the parts of the wave across that axis, whose direction is ``b`` (Landau, Lifshitz and Gilbert, linear in
    the wave),

        dm/dt = b x (w0 m - wm h + a dm/dt),        w0 = g mu0 H0,    wm = g mu0 Ms

    so the permeability is a tensor whose entries across the axis are ``mu = 1 + w0 wm / (w0^2 - w^2)`` and
    ``+-i k`` with ``k = w wm / (w0^2 - w^2)``, and 1 along it (Pozar, Microwave Engineering, chapter 9).

    All fields are in A/um, as everywhere in :mod:`openem.em`: 1 A/um is 1e6 A/m or 12566 oersted, and a
    saturation ``mu0 Ms`` of 0.1 tesla (1000 gauss) is 0.0796 A/um.

    Attributes:
        saturation: the magnetization ``Ms``.
        bias: the static field inside the body, with one entry that is not 0. Inside a flat body it is
            lower than the field applied from outside.
        line_width: the full width, in the static field, of the resonance at ``frequency``; it gives the
            damping ``a = g mu0 dH / (2 w)``.
        frequency: where the line width was measured (Hz).
        gyromagnetic_ratio: ``g`` in rad/(s T).
    """

    saturation: float = entry(positive)
    bias: tuple = entry(several(finite, 3))
    line_width: float = entry(not_negative, 0.0)
    frequency: float | None = entry(optional(positive), None)
    gyromagnetic_ratio: float = entry(positive, 1.76085963e11)

    def _check(self) -> None:
        if sum(h != 0 for h in self.bias) != 1:
            raise ValueError("Ferrite.bias must lie along x, y or z: exactly one entry is not 0")
        if self.line_width and self.frequency is None:
            raise ValueError("Ferrite.line_width needs the frequency at which it was measured")

    @property
    def axis(self) -> int:
        """The axis of the static field."""
        return next(a for a, h in enumerate(self.bias) if h != 0)

    def rates(self) -> tuple[float, float, float]:
        """``(w0, wm, a)``: the two rates in rad/s and the damping, all with the sign of the static field
        along its axis."""
        field = self.bias[self.axis]
        way, tesla = np.sign(field), 1e12 * MU_0                     # A/um to tesla
        a = 0.0
        if self.line_width:
            a = self.gyromagnetic_ratio * tesla * self.line_width / (4 * np.pi * self.frequency)
        return (float(self.gyromagnetic_ratio * tesla * field),
                float(way * self.gyromagnetic_ratio * tesla * self.saturation), float(way * a))

    def tensor(self, frequency: float) -> np.ndarray:
        """The relative permeability at a frequency (Hz), ``(3, 3)`` complex; 1 at None, which stands for a
        frequency without end."""
        out = np.eye(3, dtype=np.complex128)
        if frequency is None:
            return out
        w0, wm, a = self.rates()
        turn, w = np.array([[0.0, -1.0], [1.0, 0.0]]), 2 * np.pi * float(frequency)
        across = [(self.axis + 1) % 3, (self.axis + 2) % 3]
        out[np.ix_(across, across)] += np.linalg.solve(
            -1j * w * np.eye(2) - (w0 - 1j * w * a) * turn, -wm * turn)
        return out
