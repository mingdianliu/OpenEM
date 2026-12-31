# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The plane wave of a source (:mod:`openem.scene.waves`): it solves Maxwell's equations, and it
is the wave Tidy3D means by the same angles."""

import itertools

import numpy as np
import pytest

from openem import em
from openem.cpml import ETA_0
from openem.scene import waves
from openem.units import C_UM

F0 = 3e14
INDEX = 1.5
AXES = list(itertools.product(range(3), "+-"))
ANGLES = [(0.0, 0.0, 0.0), (0.0, 0.7, 1.1), (0.4, 1.1, 0.7), (-0.6, 0.3, 2.9), (1.2, 4.0, 0.2)]


def _source(lib, axis: int, direction: str, theta: float, phi: float, pol: float):
    size = [lib.inf] * 3
    size[axis] = 0.0
    return lib.PlaneWave(center=(0.1, 0.2, 0.3), size=tuple(size), direction=direction,
                         source_time=lib.GaussianPulse(freq0=F0, fwidth=F0 / 10),
                         angle_theta=theta, angle_phi=phi, pol_angle=pol)


def _field(src, x, y, z) -> tuple[np.ndarray, np.ndarray]:
    out = waves.plane_wave_field(src, INDEX, F0, [x], [y], [z])
    return tuple(np.array([out[f + a][0, 0, 0] for a in "xyz"]) for f in "EH")


@pytest.mark.parametrize("axis, direction", AXES)
@pytest.mark.parametrize("theta, phi, pol", ANGLES)
def test_it_solves_maxwells_equations(axis, direction, theta, phi, pol):
    """Of unit amplitude, across the direction of travel, which leans ``theta`` off the axis; and
    curl E = i w mu H, curl H = -i w eps E by differences around a point."""
    src = _source(em, axis, direction, theta, phi, pol)
    k_hat, e = waves.travel(src), waves.polarization(src)
    assert np.linalg.norm(k_hat) == pytest.approx(1.0) and np.linalg.norm(e) == pytest.approx(1.0)
    assert abs(k_hat @ e) < 1e-15
    assert k_hat[axis] == pytest.approx((1 if direction == "+" else -1) * np.cos(theta))
    point, step = np.array([0.5, -0.3, 0.45]), 1e-4
    curl = [np.zeros(3, complex), np.zeros(3, complex)]
    for d in range(3):
        shift = step * np.eye(3)[d]
        for n, (up, down) in enumerate(zip(_field(src, *(point + shift)),
                                           _field(src, *(point - shift)))):
            curl[n] += np.cross(np.eye(3)[d], (up - down) / (2 * step))
    k0 = 2 * np.pi * F0 / C_UM
    e, h = _field(src, *point)
    assert np.allclose(curl[0], 1j * k0 * ETA_0 * h, atol=1e-6 * k0)
    assert np.allclose(curl[1], -1j * k0 * INDEX ** 2 / ETA_0 * e, atol=1e-6 * k0 / ETA_0)


@pytest.mark.parametrize("axis, direction", AXES)
@pytest.mark.parametrize("theta, phi, pol", ANGLES)
def test_it_is_the_wave_of_the_same_tidy3d_source(axis, direction, theta, phi, pol):
    td = pytest.importorskip("tidy3d")
    ours, theirs = (_source(lib, axis, direction, theta, phi, pol) for lib in (em, td))
    assert np.allclose(waves.travel(ours), waves.travel(theirs), atol=1e-15)
    assert np.allclose(waves.polarization(ours), waves.polarization(theirs), atol=1e-15)
    assert np.allclose(waves.polarization(ours, 0.3), waves.polarization(theirs, 0.3), atol=1e-15)
