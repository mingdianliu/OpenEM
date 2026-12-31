# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Mode sources in bent guides and in guides of a fully anisotropic medium."""

import numpy as np
import pytest

import openem
from openem import em

F0 = 2.0e14
PULSE = em.GaussianPulse(freq0=F0, fwidth=1.5e13)
CORE = em.Medium(permittivity=6.0)


@pytest.fixture(autouse=True)
def cpu(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")


def _bend(spec, radius=2.0, width=0.4):
    """A quarter of a ring in the x-y plane, its centre at the origin, entered at x = 0 along +x and
    left at y = 0 along -y; the powers there and behind the source."""
    ring = [em.Structure(geometry=em.Cylinder(radius=radius + s * width / 2, length=1, axis=2), medium=m)
            for s, m in ((1, CORE), (-1, em.Medium()))]
    data = openem.run(em.Simulation(
        center=(0.9, 0.9, 0), size=(4.4, 4.4, 0), run_time=4e-13, grid_spec=em.GridSpec.uniform(0.04),
        structures=ring, boundary_spec=em.BoundarySpec.pml(x=True, y=True),
        sources=[em.ModeSource(center=(0, radius, 0), size=(0, 1.8, em.inf), direction="+", mode_spec=spec,
                               source_time=PULSE)],
        monitors=[em.FluxMonitor(center=(-0.3, radius, 0), size=(0, 1.8, em.inf), freqs=[F0], name="back"),
                  em.FluxMonitor(center=(0.3, radius, 0), size=(0, 1.8, em.inf), freqs=[F0], name="in"),
                  em.ModeMonitor(center=(radius, 0, 0), size=(1.8, 0, em.inf), freqs=[F0], name="out",
                                 mode_spec=em.ModeSpec(num_modes=1, target_neff=2.2, bend_radius=radius, bend_axis=1))]))
    return (abs(data["back"].flux.values.item()), data["in"].flux.values.item(),
            abs(data["out"].amps.sel(direction="-").values.item()) ** 2)


def test_the_mode_of_a_bend():
    """It goes through a tight bend with less loss than the mode of the straight guide; the powers are
    those per um of the direction without a size."""
    straight = _bend(em.ModeSpec(num_modes=1, target_neff=2.2))
    bent = _bend(em.ModeSpec(num_modes=1, target_neff=2.2, bend_radius=2.0, bend_axis=1))
    assert bent[0] < 5e-4 and bent[1] == pytest.approx(1.0, abs=0.01)
    assert bent[2] > 0.997 and straight[2] < 0.99


def test_a_fully_anisotropic_plane_is_refused_by_our_mode_solver():
    tensor = em.FullyAnisotropicMedium(permittivity=[[6, 0, 0.5], [0, 6, 0], [0.5, 0, 6]])
    sim = em.Simulation(
        size=(2, 2, 0), run_time=1e-13, grid_spec=em.GridSpec.uniform(0.05),
        structures=[em.Structure(geometry=em.Box(size=(em.inf, 0.4, em.inf)), medium=tensor)],
        boundary_spec=em.BoundarySpec.pml(x=True, y=True),
        sources=[em.ModeSource(center=(-0.5, 0, 0), size=(0, 1.8, em.inf), direction="+", source_time=PULSE,
                               mode_spec=em.ModeSpec(num_modes=1))])
    with pytest.raises(NotImplementedError, match="FullyAnisotropicMedium"):
        openem.run(sim)


def test_a_guide_of_a_tensor_medium(monkeypatch, add_on):
    """A Tidy3D mode source on a slab guide whose core has its axes turned by 20 degrees in the plane of
    the field: all the power goes forward."""
    td = pytest.importorskip("tidy3d")
    monkeypatch.setenv("OPENEM_SUBPIXEL", "extras")
    turn = np.deg2rad(20)
    r = np.array([[np.cos(turn), 0, -np.sin(turn)], [0, 1, 0], [np.sin(turn), 0, np.cos(turn)]])
    core = td.FullyAnisotropicMedium(permittivity=(r @ np.diag([6.0, 5.0, 4.0]) @ r.T).round(12).tolist())
    from openem.nb import backend
    pulse = td.GaussianPulse(freq0=F0, fwidth=1.5e13)
    sim = td.Simulation(
        size=(3, 2.4, 0), run_time=3e-13, grid_spec=td.GridSpec.uniform(dl=0.04), subpixel=False,
        structures=[td.Structure(geometry=td.Box(size=(td.inf, 0.4, td.inf)), medium=core)],
        boundary_spec=td.BoundarySpec.pml(x=True, y=True),
        sources=[td.ModeSource(center=(-0.8, 0, 0), size=(0, 2, td.inf), direction="+", source_time=pulse,
                               mode_spec=td.ModeSpec(num_modes=1, target_neff=2.3))],
        monitors=[td.FluxMonitor(center=(x, 0, 0), size=(0, 2, td.inf), freqs=[F0], name=n)
                  for n, x in (("back", -1.1), ("on", 0.8))])
    data = backend.run(sim)
    assert abs(data["back"].flux.values.item()) < 3e-3
    assert data["on"].flux.values.item() == pytest.approx(1.0, abs=0.02)


@pytest.mark.parametrize("averaging", ["own", "native", "extras"])
@pytest.mark.parametrize("sign", ["+", "-"])
def test_a_guide_at_an_angle(monkeypatch, request, averaging, sign):
    """A slab guide that crosses the planes of the source and of the monitor at 30 degrees: the mode
    leaves in one direction only and arrives as the mode. The backward mode of such a guide is not the
    forward one with H turned round. Both ways to give the lean, by the sign of the angle and by the
    azimuth, are the same."""
    lib = em
    if averaging != "own":
        lib = pytest.importorskip("tidy3d")
        monkeypatch.setenv("OPENEM_SUBPIXEL", averaging)
    if averaging == "extras":
        request.getfixturevalue("add_on")
    from openem.nb import backend
    s, theta = 1 if sign == "+" else -1, np.pi / 6
    t, w = -np.tan(theta), 0.2 / np.cos(theta)
    core = lib.PolySlab(vertices=[(-8, -8 * t - w), (8, 8 * t - w), (8, 8 * t + w), (-8, -8 * t + w)],
                        axis=2, slab_bounds=(-5, 5))
    leans = [lib.ModeSpec(num_modes=1, target_neff=2.2, angle_theta=theta, angle_phi=np.pi),
             lib.ModeSpec(num_modes=1, target_neff=2.2, angle_theta=-theta)]

    def on(x):
        return dict(center=(s * x, s * x * t, 0), size=(0, 2.4, em.inf))

    data = backend.run(lib.Simulation(
        size=(4.4, 4.4, 0), run_time=3e-13, grid_spec=lib.GridSpec.uniform(dl=0.04),
        structures=[lib.Structure(geometry=core, medium=lib.Medium(permittivity=6.0))],
        boundary_spec=lib.BoundarySpec.pml(x=True, y=True),
        sources=[lib.ModeSource(**on(-1), direction=sign, mode_spec=leans[0],
                                source_time=lib.GaussianPulse(freq0=F0, fwidth=1.5e13))],
        monitors=[lib.FluxMonitor(**on(-1.4), freqs=[F0], name="back")]
        + [lib.ModeMonitor(**on(1), freqs=[F0], mode_spec=spec, name=f"mode{n}")
           for n, spec in enumerate(leans[:1 if averaging == "extras" else 2])]))
    assert abs(data["back"].flux.values.item()) < 1e-3
    for name in [m.name for m in data.simulation.monitors][1:]:
        power = {d: abs(data[name].amps.sel(direction=d).values.item()) ** 2 for d in "+-"}
        assert power.pop(sign) == pytest.approx(1.0, abs=0.004)
        assert max(power.values()) < 5e-4
