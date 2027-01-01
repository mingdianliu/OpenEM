# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Making up for the slow wave on the grid (openem/scene/wavespeed.py): the phase of a plane wave along a
column, the far field of a dipole, and what is refused."""

import numpy as np
import pytest

pytest.importorskip("xarray")

import openem
import openem.em as em
from openem.scene import wavespeed

try:
    import tidy3d
    LIBRARIES = (em, tidy3d)
except ImportError:
    LIBRARIES = (em,)

F0 = em.C_0                                    # wavelength 1 um
FREQS = (0.95 * F0, F0, 1.05 * F0)
ON = {"openem": {wavespeed.COMPENSATE: True}}
WAY = 6.0


@pytest.fixture(params=LIBRARIES, ids=lambda lib: lib.__name__)
def lib(request):
    return request.param


@pytest.fixture(autouse=True)
def _solve_here(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")


def column(lib, attrs, index=1.0, uneven=False):
    """A plane wave along z through nothing but the background."""
    along = lib.UniformGrid(dl=0.08)
    if uneven:
        along = lib.CustomGrid(dl=tuple(0.04 * 1.0075 ** np.arange(125)))
    across = lib.UniformGrid(dl=0.08)
    planes = [lib.FieldMonitor(center=(0, 0, z), size=(0, 0, 0), freqs=FREQS, fields=("Ex",), name=name)
              for name, z in (("near", -WAY / 2), ("far", WAY / 2))]
    return lib.Simulation(
        size=(0.16, 0.16, 8), run_time=40 / F0, shutoff=1e-7, medium=lib.Medium(permittivity=index**2),
        grid_spec=lib.GridSpec(grid_x=across, grid_y=across, grid_z=along),
        boundary_spec=lib.BoundarySpec.pml(z=True),
        sources=[lib.PlaneWave(center=(0, 0, -3.5), size=(lib.inf, lib.inf, 0), direction="+",
                               source_time=lib.GaussianPulse(freq0=F0, fwidth=0.2 * F0))],
        monitors=[*planes, lib.FluxMonitor(center=(0, 0, 1), size=(lib.inf, lib.inf, 0), freqs=FREQS, name="power")],
        attrs=attrs)


def behind(sim) -> np.ndarray:
    """How far the phase between the two planes is from that of the true wave, radians."""
    data = openem.run(sim, verbose=False)
    near, far = (data[name].Ex for name in ("near", "far"))
    for values in (near, far, data["power"].flux):
        np.testing.assert_allclose(values.f.values, FREQS, rtol=0)
    assert data.simulation == sim
    np.testing.assert_allclose(data["power"].flux.values, data["power"].flux.values[1], rtol=2e-3)
    k = 2 * np.pi * np.array(FREQS) / em.C_0 * np.sqrt(sim.medium.permittivity)
    way = float(far.z.values[0] - near.z.values[0])
    return np.angle(far.values.ravel() / near.values.ravel() * np.exp(-1j * k * way))


@pytest.mark.parametrize("index, uneven", [(1.0, False), (1.3, False), (1.0, True)])
def test_the_phase_along_a_column(lib, index, uneven):
    without = behind(column(lib, {}, index, uneven))
    made_up = behind(column(lib, ON, index, uneven))
    assert np.all(without > 0.1)
    # with cells of several sizes the correction is that of the whole domain, not of the way between the planes
    assert np.all(np.abs(made_up) < (0.03 if uneven else 1e-3) * without)


def test_the_far_field_of_a_dipole(lib):
    """The waves go everywhere, so the correction is that of the average direction; the wavenumber of the
    projection is the true one."""
    def far(attrs):
        sim = lib.Simulation(
            size=(3, 3, 3), run_time=20 / F0, shutoff=1e-6, grid_spec=lib.GridSpec.uniform(dl=0.1),
            boundary_spec=lib.BoundarySpec.pml(x=True, y=True, z=True),
            sources=[lib.PointDipole(polarization="Ez", interpolate=False,
                                     source_time=lib.GaussianPulse(freq0=F0, fwidth=0.2 * F0))],
            monitors=[lib.FieldProjectionAngleMonitor(
                size=(2.4, 2.4, 2.4), freqs=FREQS, name="far", theta=list(np.linspace(0.3, np.pi - 0.3, 7)),
                phi=list(np.linspace(0, np.pi / 2, 4)), proj_distance=1e6)],
            attrs=attrs)
        at = [lines[np.argmin(np.abs(lines - c))] for lines, c in
              ((sim.grid.boundaries.x, 0), (sim.grid.boundaries.y, 0), (sim.grid.centers.z, 0))]
        data = openem.run(sim, verbose=False)["far"]
        np.testing.assert_allclose(data.Etheta.f.values, FREQS, rtol=0)
        theta, phi = np.meshgrid(data.Etheta.theta.values, data.Etheta.phi.values, indexing="ij")
        r = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=-1)
        k = 2 * np.pi * np.array(FREQS) / em.C_0
        got = data.Etheta.values[0] * np.exp(-1j * k * 1e6)
        true = 1j * k * em.ETA_0 / 4e6 / np.pi * -np.sin(theta)[..., None] * np.exp(-1j * k * (r @ at)[..., None])
        return np.sqrt((np.abs(got - true) ** 2).sum(axis=(0, 1)) / (np.abs(true) ** 2).sum(axis=(0, 1)))
    # at ten cells per wavelength the source and the faces of the projection have an error of their own
    assert np.all(far(ON) < 0.7 * far({}))


def test_nothing_changes_without_it(lib):
    sim = column(lib, {})
    assert wavespeed.for_the_solver(sim) is sim
    # nor when the scene is built from a copy, as for a medium the averaging does not take
    assert wavespeed.as_asked(sim, sim.updated_copy(subpixel=False), "the data") == "the data"


def test_what_it_does_not_work_with(lib):
    sim = column(lib, ON)
    with pytest.raises(NotImplementedError, match="openem.run only"):
        openem.scene.from_simulation(sim)
    for name, changes in {
        "background": {"medium": lib.Medium(permittivity=2, conductivity=1e-3)},
        "Bloch": {"boundary_spec": lib.BoundarySpec(
            x=lib.Boundary.bloch(0.1), y=lib.Boundary.periodic(), z=lib.Boundary.pml())},
        "ModeMonitor": {"monitors": [lib.ModeMonitor(size=(lib.inf, lib.inf, 0), freqs=FREQS, name="modes",
                                                     mode_spec=lib.ModeSpec(num_modes=1))]},
    }.items():
        with pytest.raises(NotImplementedError, match=name):
            openem.run(sim.updated_copy(**changes), verbose=False)
    ports = {"openem": {**ON["openem"], "ports": [{"name": "feed"}]}}
    with pytest.raises(NotImplementedError, match="ports"):
        openem.run(sim.updated_copy(attrs=ports), verbose=False)
