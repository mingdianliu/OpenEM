# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The plane wave of a source: which way it goes, where its electric field points, and its field.

The angles are those of the source objects. ``angle_theta`` tilts the direction of travel away
from the injection axis, ``angle_phi`` turns it about that axis, counted from the first of the two
other axes in the order x, y, z, and ``direction`` ``"-"`` turns the whole of it round.
``pol_angle`` is counted from the plane of incidence: 0 is p, 90 degrees is s.
"""

from __future__ import annotations

import math

import numpy as np

from openem.cpml import ETA_0
from openem.grid import normal_axis
from openem.scene.kinds import is_a, is_own
from openem.units import C_UM


def _along(axis: int, first: float, second: float, normal: float) -> np.ndarray:
    """A vector from its parts along the two axes other than ``axis``, in ascending order, and
    along ``axis``."""
    out = np.zeros(3)
    out[[a for a in range(3) if a != axis]] = first, second
    out[axis] = normal
    return out


def _normal(src) -> int:
    """The axis a plane wave enters along."""
    return int(src.injection_axis) if hasattr(src, "injection_axis") else normal_axis(src.size)


def travel(src, direction: str | None = None) -> np.ndarray:
    """Unit vector of the direction of travel; ``direction`` stands in for that of the source, and
    has to be given for a monitor, which has none."""
    if not is_own(src) and direction is None:
        return np.asarray(src._dir_vector, dtype=np.float64)
    theta, phi = float(src.angle_theta), float(src.angle_phi)
    sign = 1.0 if str(src.direction if direction is None else direction) == "+" else -1.0
    return sign * _along(_normal(src), math.sin(theta) * math.cos(phi),
                         math.sin(theta) * math.sin(phi), math.cos(theta))


def polarization(src, pol_angle: float | None = None) -> np.ndarray:
    """Unit vector of the electric field; ``pol_angle`` stands in for that of the source."""
    if not is_own(src) and pol_angle is None:
        return np.asarray(src._pol_vector, dtype=np.float64)
    theta, phi = float(src.angle_theta), float(src.angle_phi)
    angle = float(src.pol_angle if pol_angle is None else pol_angle)
    axis = _normal(src)
    p = _along(axis, math.cos(theta) * math.cos(phi), math.cos(theta) * math.sin(phi),
               -math.sin(theta))
    s = _along(axis, -math.sin(phi), math.cos(phi), 0.0)
    return math.cos(angle) * p + math.sin(angle) * s


def plane_wave_field(src, index: float, freq: float, x, y, z, pol_angle: float | None = None
                     ) -> dict:
    """The six field components of the plane wave of ``src`` on the points of three coordinate
    vectors (um), ``{"Ex": (nx, ny, nz) complex, ...}``: unit electric field, no phase at the
    centre of the source, in a medium of refractive index ``index``, with ``exp(-i w t)``."""
    k_hat = travel(src)
    e = polarization(src, pol_angle)
    h = np.cross(k_hat, e) * index / ETA_0
    k = 2.0 * np.pi * freq / C_UM * index * k_hat
    phase = np.ones((1, 1, 1), dtype=np.complex128)
    for axis, points in enumerate((x, y, z)):
        shape = [1, 1, 1]
        shape[axis] = -1
        phase = phase * np.exp(1j * k[axis] * (np.asarray(points, dtype=np.float64).ravel()
                                               - float(src.center[axis]))).reshape(shape)
    return {f"{f}{a}": v * phase for f, vec in (("E", e), ("H", h)) for a, v in zip("xyz", vec)}


def keeps_angle(src) -> bool:
    """Whether ``src`` is a plane wave at an angle that is to be the same at every frequency."""
    return (is_a(src, "PlaneWave") and float(src.angle_theta) != 0.0
            and is_a(getattr(src, "angular_spec", None), "FixedAngleSpec"))
