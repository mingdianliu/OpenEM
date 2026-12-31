# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A mode monitor whose waveguide leaves its plane at an angle, in a simulation made with Tidy3D. The
base package of Tidy3D has no mode solver for it, so OpenEM's own one is used."""

from __future__ import annotations

import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

from openem import em  # noqa: E402

F0, ANGLE = 2e14, np.deg2rad(20.0)


def _sim(lib):
    """A slab 0.3 um thick of index 3.2 that rises at 20 degrees in the xz plane, one cell along y,
    with a line current in it; the plane of the monitor stands across x."""
    half, along, up = 0.15, np.array([np.cos(ANGLE), np.sin(ANGLE)]), np.array([-np.sin(ANGLE), np.cos(ANGLE)])
    corners = [s * 20 * along + t * half * up for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    pml = lib.Boundary.pml(num_layers=10)
    return lib.Simulation(
        size=(4.0, 0.04, 3.6), grid_spec=lib.GridSpec.uniform(dl=0.04), run_time=1.5e-13,
        structures=[lib.Structure(
            geometry=lib.PolySlab(vertices=corners, axis=1, slab_bounds=(-1, 1)),
            medium=lib.Medium(permittivity=3.2 ** 2))],
        sources=[lib.PointDipole(center=tuple(np.array([-1.2, 0, -1.2 * np.tan(ANGLE)])),
                                 polarization="Ey",
                                 source_time=lib.GaussianPulse(freq0=F0, fwidth=F0 / 10))],
        monitors=[
            lib.ModeMonitor(center=(1.2, 0, 1.2 * np.tan(ANGLE)), size=(0, lib.inf, 2.0), freqs=[F0], name="m",
                            mode_spec=lib.ModeSpec(num_modes=1, target_neff=3.0, angle_theta=ANGLE, angle_phi=np.pi / 2)),
            lib.FluxMonitor(center=(1.2, 0, 1.2 * np.tan(ANGLE)), size=(0, lib.inf, 2.0), freqs=[F0], name="p")],
        boundary_spec=lib.BoundarySpec(x=pml, y=lib.Boundary.periodic(), z=pml))


def test_the_modes_of_a_tilted_guide(monkeypatch):
    """Both libraries give the same amplitudes, and the guided mode carries nearly all the power
    that passes the plane, forwards."""
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    from openem.nb import backend
    amps = []
    for lib in (td, em):
        data = backend.openem_run(_sim(lib), verbose=False)
        a = data["m"].amps
        amps.append([complex(np.asarray(a.sel(direction=d)).ravel()[0]) for d in "+-"])
        power = float(np.asarray(data["p"].flux).ravel()[0])
        assert abs(amps[-1][0]) ** 2 == pytest.approx(power, rel=0.05)
        assert abs(amps[-1][1]) ** 2 < 0.01 * power
        assert 2.5 < float(np.asarray(data["m"].n_eff).ravel()[0]) < 3.2
    np.testing.assert_allclose(amps[0], amps[1], rtol=1e-4, atol=1e-6 * abs(amps[1][0]))
    # the same direction written with a negative angle
    sim = _sim(td)
    mode = sim.monitors[0]
    spec = mode.mode_spec.updated_copy(angle_theta=-ANGLE, angle_phi=-np.pi / 2)
    data = backend.openem_run(sim.updated_copy(
        monitors=[mode.updated_copy(mode_spec=spec), sim.monitors[1]]), verbose=False)
    again = complex(np.asarray(data["m"].amps.sel(direction="+")).ravel()[0])
    assert abs(again) == pytest.approx(abs(amps[0][0]), rel=1e-6)
