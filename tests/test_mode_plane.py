# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The amplitudes of a mode monitor do not depend on where its plane lies between two grid lines."""

import numpy as np
import pytest

import openem

F0, CELL, FIRST = 2.0e14, 0.06, 0.9


def _amplitudes(library, parts):
    """A straight guide on a coarse grid: the amplitudes ``(part, direction)`` of its mode on planes
    the given parts of a cell behind a grid line, and the angle the mode turns through in a cell."""
    spec = library.ModeSpec(num_modes=1, target_neff=2.2)
    guide = library.Structure(geometry=library.Box(size=(library.inf, 0.4, library.inf)),
                              medium=library.Medium(permittivity=6.0))
    data = openem.run(library.Simulation(
        size=(4.8, 2.4, 0), run_time=3e-13, grid_spec=library.GridSpec.uniform(CELL), structures=[guide],
        boundary_spec=library.BoundarySpec.pml(x=True, y=True),
        sources=[library.ModeSource(
            center=(-1.5, 0, 0), size=(0, 1.8, library.inf), direction="+", mode_spec=spec,
            source_time=library.GaussianPulse(freq0=F0, fwidth=1.5e13))],
        monitors=[library.ModeMonitor(
            center=(FIRST + part * CELL, 0, 0), size=(0, 1.8, library.inf), freqs=[F0], name=f"m{i}",
            mode_spec=spec) for i, part in enumerate(parts)]))
    found = np.array([[data[f"m{i}"].amps.sel(direction=way).values.item() for way in "+-"]
                      for i in range(len(parts))])
    index = float(np.real(data["m0"].n_complex.values.item()))
    return found, 2 * np.pi * F0 / 2.99792458e14 * index * CELL


@pytest.fixture(autouse=True, params=["cpu", "gpu"])
def engine(request, monkeypatch, tmp_path):
    if request.param == "gpu":
        pytest.importorskip("cupy", reason="needs CUDA and cupy")
    monkeypatch.setenv("OPENEM_ENGINE", request.param)
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")


def test_a_plane_between_two_grid_lines():
    """The power stays within what one linear interpolation does to E and H, the phase goes on evenly,
    and nothing seems to come back. With H interpolated twice the power was lower by sin(angle / 2)^2,
    7 % here, half way between two lines."""
    td = pytest.importorskip("tidy3d")
    parts = np.array([0.0, 0.25, 0.5, 0.75])
    found, angle = _amplitudes(td, parts)

    def kept(part):
        """of a wave, by the interpolation between two points ``angle`` apart"""
        part = part % 1.0
        return np.sqrt(1 - 2 * part * (1 - part) * (1 - np.cos(angle)))

    power = np.abs(found[:, 0]) ** 2
    expected = np.array([kept(p) * kept(p + 0.5) for p in parts]) / kept(0.5)
    assert angle > 0.5
    np.testing.assert_allclose(power, expected, atol=2e-3)
    assert power[2] == pytest.approx(power[0], abs=1e-3)           # half way between two lines
    turned = np.unwrap(np.angle(found[:, 0]))
    np.testing.assert_allclose(turned - turned[0], parts * angle, atol=0.02)
    assert np.abs(found[:, 1]).max() < 1e-3


def test_the_same_with_our_own_objects():
    found, _ = _amplitudes(openem.em, [0.0, 0.25, 0.5, 0.75])
    np.testing.assert_allclose(np.abs(found[:, 0]) ** 2, 1.0, atol=1e-3)
    assert np.abs(found[:, 1]).max() < 1e-3
