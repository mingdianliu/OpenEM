# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""What a rough surface does to the surface impedance of a metal.

Both models are known by the factor on the power that a surface dissipates, a function of the skin
depth ``delta``. The surface stores more magnetic energy too: ``factor(delta)`` is the complex
factor on the impedance ``(1 - i) / (sigma delta)`` of the smooth surface that has this real part
and belongs to a response which does not come before its cause.
"""

from __future__ import annotations

import numpy as np

from openem.em.base import Component, component, entry, positive, several


@component
class HammerstadSurfaceRoughness(Component):
    """A surface with bumps of root mean square height ``rq`` (um). The power goes up by
    ``1 + (roughness_factor - 1) (2 / pi) arctan(1.4 rq^2 / delta^2)`` (E. Hammerstad, O. Jensen,
    IEEE MTT-S International Microwave Symposium, 1980)."""

    rq: float = entry(positive)
    roughness_factor: float = entry(positive, 2.0)

    def factor(self, delta):
        # arctan(w / w0) sums the responses w v / (w^2 + v^2) of relaxations v above w0; with the
        # root of -i w of the smooth surface each of them is a rational function of that root
        y = np.sqrt(-1.4j) * self.rq / np.asarray(delta)
        rise = np.arctan(y) + np.log((1 + y) / np.sqrt(1 + y ** 2))
        return 1 + (self.roughness_factor - 1) * 2 / np.pi * rise


@component
class HuraySurfaceRoughness(Component):
    """A matte surface with metal balls on it. ``relative_area`` is the area of the matte surface over
    that of a flat one; ``coeffs`` has a pair for every size of ball: their surface over the flat
    area, and their radius ``r`` (um). A ball adds ``3/2 f / (1 + delta / r + delta^2 / (2 r^2))`` to
    the factor on the power (P. G. Huray et al., DesignCon, 2010; J. E. Bracken, DesignCon, 2012)."""

    relative_area: float = entry(positive, 1.0)
    coeffs: tuple = entry(several(several(positive, 2)))

    @classmethod
    def from_cannonball_huray(cls, radius: float) -> HuraySurfaceRoughness:
        """Fourteen balls of one ``radius`` stacked on a square of side ``6 radius`` (B. Simonovich,
        White paper, 2015)."""
        return cls(coeffs=((14 * 4 * np.pi / 36, radius),))

    def factor(self, delta):
        delta = np.asarray(delta)
        return self.relative_area + 1.5 * sum(
            share / (1 + (1 + 1j) * delta / (2 * r)) for share, r in self.coeffs)
