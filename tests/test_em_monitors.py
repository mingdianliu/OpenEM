# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""OpenEM's own monitors of beams, points, media and dipole emission, and its lens beam."""

import numpy as np
import pytest

import openem
from openem import em
from openem.cpml import C_0, ETA_0, MU_0

pytest.importorskip("xarray")
F0 = 2.0e14
PULSE = em.GaussianPulse(freq0=F0, fwidth=3e13)


@pytest.fixture(autouse=True)
def cpu(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")


def simulation(size, dl, **more):
    return em.Simulation(**{
        "size": size, "grid_spec": em.GridSpec.uniform(dl), "run_time": 1.2e-13,
        "boundary_spec": em.BoundarySpec.all_sides(em.PML(num_layers=8)), **more})


BEAMS = {"Gaussian": dict(waist_radius=1.3), "AstigmaticGaussian": dict(waist_sizes=(1.2, 1.6)),
         "ThinLens": dict(numerical_aperture=0.5, waist_distance=0.4)}


@pytest.mark.parametrize("kind, way", [("Gaussian", "-"), ("AstigmaticGaussian", "+"), ("ThinLens", "+")])
def test_a_beam_is_found_in_its_own_field(kind, way):
    ahead, plane = 0.8 if way == "+" else -0.8, dict(size=(em.inf, em.inf, 0))
    there = dict(BEAMS[kind], waist_distance=1.2) if kind == "ThinLens" else BEAMS[kind]
    source = getattr(em, kind + "Beam")(center=(0, 0, -ahead / 2), source_time=PULSE, direction=way,
                                        pol_angle=0.4, **plane, **BEAMS[kind])
    data = openem.run(simulation((7, 7, 2.2), 0.1, sources=[source], monitors=[
        getattr(em, kind + "OverlapMonitor")(center=(0, 0, ahead / 2), freqs=F0, name="b", pol_angle=0.4,
                                             store_fields_direction=way, **plane, **there),
        em.FluxMonitor(center=(0, 0, ahead / 2), freqs=F0, name="f", **plane)]))
    share = {d: abs(data["b"].amps.sel(direction=d).values.item()) ** 2 for d in "+-"}
    # the waist of the first two is taken to be at each of the planes: they widen little in between
    assert share[way] == pytest.approx(abs(data["f"].flux.values[0]), rel=0.02)
    assert share["-" if way == "+" else "+"] < 1e-3 and data["b"].Ex.sizes["f"] == 1


def test_points_and_media():
    at = np.random.default_rng(3).uniform(-0.3, 0.3, (9, 3)) + [0.1, 0.2, 0.3]
    sim = simulation((2, 2, 2), 0.05, medium=em.Medium(permittivity=2.0),
                     structures=[em.Structure(geometry=em.Box(center=(-0.8, 0, 0), size=(0.2, 1, 1)),
                                              medium=em.PMC)],
                     sources=[em.PointDipole(polarization="Ex", source_time=PULSE)], monitors=[
        em.PointCloudFieldMonitor(points=at, fields=("Ex", "Hz", "Dx"), name="c", freqs=F0),
        em.PointCloudPermittivityMonitor(points=at, name="e", freqs=F0),
        em.MediumMonitor(size=(1.8, 0, 0), name="m", freqs=F0),
        em.FieldMonitor(center=(0.1, 0.2, 0.3), size=(0.9, 0.9, 0.9), freqs=F0, name="v",
                        fields=("Ex", "Hz"), colocate=False)])
    data = openem.run(sim)
    assert np.allclose(data["e"].eps_yy.values, 2.0)
    assert np.allclose(data["c"].Dx.values, 2.0 * data["c"].Ex.values, rtol=1e-6)
    for name in ("Ex", "Hz"):
        field, got = getattr(data["v"], name), getattr(data["c"], name).values[:, 0]
        want = np.array([field.interp(x=p[0], y=p[1], z=p[2]).values.item() for p in at])
        assert np.abs(got - want).max() < 1e-4 * np.abs(want).max()
    mu = data["m"].mu_yy
    assert mu.sel(x=-0.8, method="nearest").values.ravel() == -1e8
    assert mu.sel(x=0.1, method="nearest").values.ravel() == 1
    assert data["m"].eps_xx.sel(x=0.1, method="nearest").values.ravel() == 2


def test_emission_of_a_dipole_in_a_medium():
    """Without a structure it is that of a dipole in the medium, broadside for one along the field."""
    n = 1.5
    wave = em.TFSF(size=(0.8, 0.8, 0.8), injection_axis=2, direction="-", source_time=PULSE)
    data = openem.run(simulation((1.6, 1.6, 1.6), 0.05, medium=em.Medium(permittivity=n ** 2),
                                 sources=[wave], monitors=[em.DipoleEmissionMonitor(
        points=[[0, 0, 0], [0.1, 0, 0.1]], position_weights=[1.0, 2.0], freqs=F0, name="d",
        store_position_indexes=[1])]))
    want = n * (2 * np.pi * F0) ** 4 * MU_0 / (32 * np.pi ** 2 * C_0) * 1e-12
    assert MU_0 ** 2 / ETA_0 == pytest.approx(MU_0 / C_0)
    u = data["d"].radiation_intensity.sel(f=F0)
    assert float(u.sel(dipole_axis="x")) == pytest.approx(3 * want, rel=0.01)
    assert float(u.sel(dipole_axis="y")) < 1e-3 * want
    alone = data["d"].radiation_intensity_at_positions.sel(index=1, dipole_axis="x")
    assert float(alone.values.item()) == pytest.approx(want, rel=0.01)


def test_what_is_refused():
    lens = dict(size=(1, 1, 0), direction="+", source_time=PULSE, numerical_aperture=0.3)
    for more, text in ((dict(fill_lens=False), "go together"),
                       (dict(fill_lens=False, lens_diameter=1, beam_diameter=2), "must not be above")):
        with pytest.raises(ValueError, match=text):
            em.ThinLensBeam(**lens, **more)
    with pytest.raises(ValueError, match="shape"):
        em.PointCloudFieldMonitor(points=[[0, 0]], freqs=F0, name="c")
    with pytest.raises(ValueError, match="for n points"):
        em.DipoleEmissionMonitor(points=[[0, 0, 0]], freqs=F0, name="c", position_weights=[1, 2])


@pytest.mark.parametrize("colocate", [False, True])
def test_a_grid_line_on_the_edge_of_a_monitor_is_inside(colocate):
    """However the line was rounded: every sample is the field at its own place."""
    edge, cell = 0.5, 0.05
    lines = np.arange(-25, 26) * cell
    lines[np.argmin(abs(lines + edge))] = -edge * (1 + 2e-15)
    lines[np.argmin(abs(lines - edge))] = edge * (1 + 2e-15)
    flat, end = em.Boundary.periodic(), em.Boundary.pml()
    sim = em.Simulation(
        size=(0, 0, lines[-1] - lines[0]), run_time=1.2e-13,
        grid_spec=em.GridSpec(grid_x=em.UniformGrid(dl=cell), grid_y=em.UniformGrid(dl=cell),
                              grid_z=em.CustomGridBoundaries(coords=lines)),
        boundary_spec=em.BoundarySpec(x=flat, y=flat, z=end),
        sources=[em.PlaneWave(center=(0, 0, -0.9), size=(em.inf, em.inf, 0), direction="+",
                              source_time=PULSE)],
        monitors=[em.FieldMonitor(name="line", size=(0, 0, 2 * edge), freqs=[F0], fields=["Ex"],
                                  colocate=colocate)])
    field = openem.run(sim, verbose=False)["line"].Ex
    z, phase = field.z.values, np.unwrap(np.angle(field.values.ravel()))
    wave = 2 * np.pi * F0 / em.C_0
    assert z[0] <= -edge + 1e-9 and z[-1] >= edge - 1e-9
    assert np.allclose(np.diff(phase) / np.diff(z), wave, rtol=0.01)
