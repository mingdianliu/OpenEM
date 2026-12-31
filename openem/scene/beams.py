# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The field of a Gaussian beam source, from the paraxial wave equation.

Along the axis of a beam a round Gaussian profile stays one, with the complex beam parameter
``q = l - i zR`` at the distance ``l`` from the waist, where ``zR = k w0^2 / 2`` is the Rayleigh
range of a waist of radius ``w0`` (A. E. Siegman, Lasers, University Science Books 1986, chapters
16 and 17, written here for ``exp(-i w t)``). An elliptic beam is the product of one such factor
for each of the two directions across the axis. The electric field points the same way everywhere
and the magnetic field is that of a plane wave along the axis: the formulas hold for waists that
are wide against the wavelength in the medium.
"""

from __future__ import annotations

import numpy as np

from openem.cpml import ETA_0
from openem.scene.kinds import is_a
from openem.scene.waves import polarization, travel
from openem.units import C_UM


def gaussian_beam_field(src, index: float, freq: float, x, y, z, pol_angle: float | None = None
                        ) -> dict:
    """The six field components of the beam of ``src``, a GaussianBeam or an
    AstigmaticGaussianBeam, on the points of three coordinate vectors (um), ``{"Ex": (nx, ny, nz)
    complex, ...}``: unit electric field and no phase at the centre of the source, in a medium of
    refractive index ``index``, with ``exp(-i w t)``. The angles are those of
    :mod:`openem.scene.waves`; ``pol_angle`` stands in for that of the source.

    The waist lies ``waist_distance`` along the axis of the beam from the centre of the source,
    towards lower coordinates when that is positive, whichever way the beam travels. The two
    waists of an elliptic beam belong to the direction in the plane of incidence, across the axis,
    and to the one normal to that plane.
    """
    if is_a(src, "AstigmaticGaussianBeam"):
        radii, distances = src.waist_sizes, src.waist_distances
    else:
        radii, distances = [src.waist_radius] * 2, [src.waist_distance] * 2
    k = 2.0 * np.pi * freq / C_UM * index
    k_hat, e = travel(src), polarization(src, pol_angle)
    h = np.cross(k_hat, e) * index / ETA_0
    points = np.meshgrid(*(np.asarray(v, dtype=np.float64).ravel() - float(c)
                           for v, c in zip((x, y, z), src.center)), indexing="ij", sparse=True)

    def along(direction):
        return sum(d * r for d, r in zip(direction, points))

    p = polarization(src, 0.0)
    onward = 1.0 if str(src.direction) == "+" else -1.0
    ahead = along(k_hat)
    wave = np.exp(1j * k * ahead)
    for across, radius, distance in zip((p, np.cross(k_hat, p)), radii, distances):
        start = onward * float(distance) - 0.5j * k * float(radius) ** 2     # q at the source
        q = start + ahead
        wave = wave * np.sqrt(start / q) * np.exp(0.5j * k * along(across) ** 2 / q)
    return {f"{f}{a}": v * wave for f, vec in (("E", e), ("H", h)) for a, v in zip("xyz", vec)}
