# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""OpenEM's own simulation objects (:mod:`openem.em`).

The first part needs nothing but numpy: worked-out numbers for the grid, the time step, the pulse,
the shapes and the media, and what is refused. The second part holds the objects against those of
Tidy3D's client for the same description, and is skipped where that is not installed: the same grid
lines, time step, number of steps and pulse to the last bit, everything else to rounding.
"""

import dataclasses
import glob
import json
import math
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import openem.em as em

ROOT = pathlib.Path(__file__).resolve().parents[1]
PULSE = em.GaussianPulse(freq0=2e14, fwidth=2e13)


def simulation(**fields) -> em.Simulation:
    return em.Simulation(**{"size": (1, 1, 1), "run_time": 1e-13,
                            "grid_spec": em.GridSpec.uniform(dl=0.1), **fields})


def on_lines(x, size, center=0.0, **fields) -> np.ndarray:
    """The x lines of a simulation whose x axis is given lines ``x``, between electric walls."""
    spec = em.GridSpec(grid_x=em.CustomGridBoundaries(coords=x), grid_y=em.UniformGrid(dl=1),
                       grid_z=em.UniformGrid(dl=1))
    walls = em.BoundarySpec.all_sides(em.PECBoundary())
    return simulation(size=(size, 0, 0), center=(center, 0, 0), grid_spec=spec, boundary_spec=walls,
                      **fields).grid.boundaries.x


# --- worked-out numbers ----------------------------------------------------------------------

def test_importing_the_objects_loads_numpy_only():
    code = ("import sys, openem.em\n"
            "bad = [m for m in ('tidy3d', 'xarray', 'cupy', 'scipy') if m in sys.modules]\n"
            "assert not bad, bad\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr


def test_the_classes_of_the_results_are_all_there():
    pytest.importorskip("xarray")
    from openem.em import data
    assert set(data.__all__) == set(em._DATA)
    assert em.SimulationData is data.SimulationData
    with pytest.raises(AttributeError, match="no attribute 'Smatrix'"):
        em.Smatrix


def test_constants():
    assert em.C_0 == 299792458e6 and em.PEC_VAL == -1e8 and em.inf == math.inf
    assert em.EPSILON_0 * em.MU_0 * em.C_0 ** 2 == pytest.approx(1, rel=1e-15)
    assert em.ETA_0 == pytest.approx(376.730313668, rel=1e-11)


def test_lines_of_a_uniform_grid():
    """0.35 is not a whole number of 0.1: four cells of 0.0875. Twelve absorbing cells follow."""
    sim = simulation(size=(0.35, 1, 0), center=(1, 0, 2))
    x, y, z = sim.grid.boundaries.to_list
    assert sim.num_pml_layers == [[12, 12], [12, 12], [0, 0]]
    assert sim.grid.num_cells == [28, 34, 1]
    assert np.allclose(x[12:17], 0.825 + 0.0875 * np.arange(5), rtol=0, atol=1e-15)
    assert np.allclose(np.diff(x), 0.0875) and np.allclose(np.diff(y), 0.1)
    assert z.tolist() == [2.0, 2.1]
    assert sim.zero_dims == [2] and sim.bounds == ((0.825, -0.5, 2.0), (1.175, 0.5, 2.0))


@pytest.mark.parametrize("given, lines", [
    ([-0.5, -0.1, 0.5], [-0.5, -0.1, 0.5]),
    ([-0.7, -0.2, 0.1, 0.8], [-0.5, -0.2, 0.1, 0.4]),        # the outer two are left out
    ([-0.4, -0.2, 0.1, 0.3], [-0.4, -0.2, 0.1, 0.3, 0.5]),   # one more of 0.2 still fits
    ([-0.45, 0, 0.45], [-0.45, 0, 0.45]),
])
def test_given_lines_are_trimmed_and_continued(given, lines):
    assert np.allclose(on_lines(given, 1.0), lines, rtol=0, atol=1e-15)


def test_a_flat_axis_keeps_the_cell_it_lies_in():
    assert on_lines([-1, 0, 0.25, 2], 0.0, center=0.1).tolist() == [0, 0.25]
    assert on_lines([-1, 0, 0.25, 2], 0.0, center=0.25).tolist() == [0.25, 2]
    assert on_lines([-1, 0, 0.25, 2], 0.0, center=5).tolist() == [0.25, 2]


@pytest.mark.parametrize("given, lines", [
    ([-0.5, -0.2, 0.1, 0.5], [-0.4, 0, 0.4]),
    ([-0.5, -0.3, -0.05, 0.05, 0.2, 0.5], [-0.55, -0.25, -0.1, 0, 0.1, 0.25, 0.55]),
])
def test_symmetry_mirrors_the_upper_half(given, lines):
    assert np.allclose(on_lines(given, 1.0, symmetry=(1, 0, 0)), lines, rtol=0, atol=1e-15)


def test_time_step():
    c = em.C_0
    cube = 0.1 / math.sqrt(3) / c
    assert simulation().dt == pytest.approx(0.99 * cube, rel=1e-14)
    assert simulation(courant=0.5).dt == pytest.approx(0.5 * cube, rel=1e-14)
    # an axis of one cell does not count
    assert simulation(size=(1, 1, 0)).dt == pytest.approx(0.99 * 0.1 / math.sqrt(2) / c, rel=1e-14)
    box = em.Box(size=(0.2, 0.2, 0.2))
    pec = em.Structure(geometry=box, medium=em.PECMedium())
    lossy = em.Structure(geometry=box, medium=em.LossyMetalMedium(
        conductivity=58, frequency_range=(1e9, 2e9)))
    split = em.Structure(geometry=box, medium=em.AnisotropicMedium(
        xx=em.Medium(), yy=em.Medium(), zz=em.PECMedium()))
    # the conformal treatment of a perfect conductor gives up 0.3 of it
    for structures, subpixel, part in (((pec,), True, 0.7), ((split,), True, 0.7),
                                       ((lossy,), True, 1.0), ((lossy, pec), True, 0.7),
                                       ((pec,), False, 1.0),
                                       ((pec,), em.SubpixelSpec(pec=em.Staircasing()), 1.0),
                                       ((pec,), em.SubpixelSpec(
                                           pec=em.PECConformal(timestep_reduction=0.5)), 0.5)):
        sim = simulation(structures=structures, subpixel=subpixel)
        assert sim.dt == pytest.approx(0.99 * part * cube, rel=1e-14)
    sim = simulation()
    assert sim.num_time_steps == math.ceil(1e-13 / sim.dt) + 1 == sim.tmesh.size
    assert sim.tmesh[0] == 0 and sim.tmesh[-1] >= sim.run_time
    assert list(sim.steps) == sim.tmesh.tolist() and sim.steps[-1] == sim.tmesh[-1]


def test_gaussian_pulse():
    width = 1 / (2 * math.pi * 2e13)
    plain = PULSE.updated_copy(remove_dc_component=False, phase=0.3, amplitude=2.0)
    t = 5 * width + 1.7e-15
    want = 2j * np.exp(0.3j - 2j * np.pi * 2e14 * t - (1.7e-15 / width) ** 2 / 2)
    assert plain.amp_time(t) == pytest.approx(want, rel=1e-12)
    # with the static part removed the pulse is the time derivative over the peak frequency
    h = width * 1e-4
    slope = (plain.amp_time(t + h) - plain.amp_time(t - h)) / (2 * h)
    full = plain.updated_copy(remove_dc_component=True)
    assert full.amp_time(t) == pytest.approx(
        1j * slope / (2 * np.pi * full.peak_frequency), rel=1e-6)
    assert PULSE.end_time() == pytest.approx(15 * width)
    assert PULSE.frequency_range() == pytest.approx((1.2e14, 2.8e14))
    assert PULSE.updated_copy(fwidth=1e14).frequency_range() == pytest.approx((0, 6e14))
    low, high = PULSE.frequency_range_sigma(4)
    level = [f * math.exp(-(f - 2e14) ** 2 / (2 * 2e13 ** 2))
             for f in (low, high, PULSE.peak_frequency)]
    assert np.allclose(level[:2], level[2] * math.exp(-8), rtol=1e-9)


def test_spectrum_is_the_fourier_sum_of_the_real_part():
    dt = 5e-17
    times = dt * np.arange(3000)
    freqs = [1.9e14, 2e14, 2.3e14]
    got = PULSE.spectrum(times, freqs, dt)
    signal = PULSE.amp_time(times).real
    want = [np.sum(signal * np.exp(2j * np.pi * f * times)) * dt / math.sqrt(2 * math.pi)
            for f in freqs]
    assert np.allclose(got, want, rtol=1e-6)


def test_continuous_wave():
    wave = em.ContinuousWave(freq0=1e14, fwidth=1e13)
    width = 1 / (2 * math.pi * 1e13)
    assert wave.end_time() is None
    assert abs(wave.amp_time(5 * width)[0]) == pytest.approx(0.5)
    assert abs(wave.amp_time(50 * width)[0]) == pytest.approx(1)


def test_band_of_the_sources():
    assert simulation().frequency_range == (0.0, 0.0)
    sources = [em.PointDipole(polarization="Ex", source_time=em.GaussianPulse(freq0=f, fwidth=w))
               for f, w in ((1e14, 1e13), (2e14, 1e14))]
    assert simulation(sources=sources[:1]).frequency_range == pytest.approx(
        (61257354467131.125, 140834954847339.44), rel=1e-9)
    assert simulation(sources=sources).frequency_range == pytest.approx(
        (543299844874.14966, 625140423852129.1), rel=1e-7)


def test_boxes():
    box = em.Box.from_bounds((-1, 0, 2), (3, 0, 5))
    assert box == em.Box(center=(1, 0, 3.5), size=(4, 0, 3))
    assert box.bounds == ((-1, 0, 2), (3, 0, 5)) and box.zero_dims == [1]
    endless = em.Box.from_bounds((-em.inf, 0, 0), (em.inf, 1, 1))
    assert endless.center[0] == 0 and endless.size[0] == em.inf
    faces = em.FluxMonitor.surfaces(size=(2, 4, 6), center=(1, 2, 3), name="q", freqs=[2e14],
                                    exclude_surfaces=("y-",), normal_dir="+")
    assert [f.name for f in faces] == ["q_x-", "q_x+", "q_y+", "q_z-", "q_z+"]
    assert faces[0].center == (0, 2, 3) and faces[0].size == (0, 4, 6)
    assert [f.normal_dir for f in faces] == ["-", "+", "+", "-", "+"]


def test_round_shapes():
    ball = em.Sphere(center=(1, 0, 0), radius=5)
    assert ball.bounds == ((-4, -5, -5), (6, 5, 5))
    assert ball.inside([4, 4.01], [4, 4], [0, 0]).tolist() == [True, False]
    rod = em.Cylinder(center=(0, 1, 0), radius=5, length=2, axis=0)
    assert rod.bounds == ((-1, -4, -5), (1, 6, 5))
    assert rod.inside([1, 1.01, 1], [4, 4, 4], [4, 4, 4.01]).tolist() == [True, False, False]
    cone = em.Cylinder(radius=1, length=2, sidewall_angle=math.pi / 4, reference_plane="bottom")
    assert cone.radius_bottom == pytest.approx(1) and cone.radius_top == pytest.approx(-1)
    assert cone.inside([0.4, 0.4, 0], 0, [-0.5, -0.3, 0.1]).tolist() == [True, False, False]


def test_polygon_slabs():
    corners = [(0, 0), (0, 1), (2, 1), (2, 0)]         # clockwise, as given
    slab = em.PolySlab(vertices=corners, slab_bounds=(-1, 1), axis=1, dilation=0.1)
    assert np.allclose(slab.bounds, ((-0.1, -1, -0.1), (2.1, 1, 1.1)))
    # points on the edges and corners are inside
    x, z = np.array([-0.1, 2.1, 1.0, 1.0, 2.2]), np.array([-0.1, 1.1, 1.1, 0.5, 0.5])
    assert slab.inside(x, 0.0, z).tolist() == [True, True, True, True, False]
    assert slab.inside(x, 1.1, z).any() == np.False_
    # a slanted wall: the triangle shrinks by the height times the tangent on every side
    slope = 0.1
    wedge = em.PolySlab(vertices=[(0, 0), (3, 0), (0, 4)], slab_bounds=(0, 1),
                        sidewall_angle=math.atan(slope), reference_plane="bottom")
    assert np.allclose(wedge.base_polygon, [(0, 0), (3, 0), (0, 4)])
    # moved in by d, a corner at the angle a moves along the edges by d / tan(a / 2)
    assert np.allclose(wedge.top_polygon, [(slope, slope), (3 - 2 * slope, slope),
                                           (slope, 4 - 3 * slope)])
    inside = wedge.inside_meshgrid([0.05], [1.0], [0.0, 0.4, 0.6])
    assert inside[0, 0].tolist() == [True, True, False]


def test_combined_shapes():
    a, b = em.Box(size=(1, 1, 1)), em.Box(center=(0.5, 0, 0), size=(1, 2, 3))
    x = np.array([-0.2, 0.2, 0.8])
    for operation, held, bounds in (
            ("union", [1, 1, 1], ((-0.5, -1, -1.5), (1, 1, 1.5))),
            ("intersection", [0, 1, 0], ((0, -0.5, -0.5), (0.5, 0.5, 0.5))),
            ("difference", [1, 0, 0], a.bounds),
            ("symmetric_difference", [1, 0, 1], ((-0.5, -1, -1.5), (1, 1, 1.5)))):
        clip = em.ClipOperation(operation=operation, geometry_a=a, geometry_b=b)
        assert clip.bounds == bounds and clip.inside(x, 0, 0).tolist() == [bool(v) for v in held]
    assert em.GeometryGroup(geometries=[a, b]).bounds == ((-0.5, -1, -1.5), (1, 1, 1.5))
    turned = em.Transformed(geometry=em.Box(size=(2, 1, 1)), transform=(
        em.Transformed.translation(3, 0, 0) @ em.Transformed.rotation(math.pi / 2, 2)))
    assert np.allclose(turned.bounds, ((2.5, -1, -0.5), (3.5, 1, 0.5)))
    assert turned.inside(3, [0.9, 1.1], 0).tolist() == [True, False]
    third = em.Transformed.rotation(2 * math.pi / 3, (1, 1, 1))      # takes x to y to z
    assert np.allclose(third[:3, :3] @ [1, 2, 3], [3, 1, 2])


def test_media():
    f = np.array([1e9, 3e9])
    lossy = em.Medium(permittivity=2.3, conductivity=0.01)
    want = 2.3 + 1j * 0.01 / (2 * np.pi * f * em.EPSILON_0)
    assert np.allclose(lossy.eps_model(f), want, rtol=1e-15)
    assert lossy.eps_model(1e9) == pytest.approx(want[0]) and lossy.eps_model(None) == 2.3
    mixed = em.AnisotropicMedium(xx=lossy, yy=em.Medium(permittivity=4), zz=em.PECMedium())
    assert mixed.eps_diagonal(1e9) == (lossy.eps_model(1e9), 4, em.PEC_VAL)
    assert mixed.eps_comp(1, 1, 1e9) == 4 and mixed.eps_comp(0, 1, 1e9) == 0
    assert mixed.eps_model(None) == pytest.approx((2.3 + 4 + em.PEC_VAL) / 3)
    copper = em.LossyMetalMedium(conductivity=58, frequency_range=(1e9, 2e9))
    # sqrt(pi f mu / sigma) = 8.2502 milliohm for copper at 1 GHz
    assert copper.surface_impedance(1e9) == pytest.approx(8.2502e-3 * (1 - 1j), rel=1e-5)
    # a foil much thinner than the skin depth is a sheet of resistance 1 / (sigma t)
    foil = copper.updated_copy(thickness=0.01)
    assert foil.surface_impedance(1e9).real == pytest.approx(1 / (58 * 0.01), rel=1e-6)


def test_dispersive_media():
    f = np.array([1e14, 2e14, 3.7e14])
    w = 2 * np.pi * f
    # below its plasma frequency a metal has a negative permittivity: 1 - fp^2 / f^2 without loss
    metal = em.Drude(coeffs=[(2e15, 1e3)])
    assert np.allclose(metal.eps_model(f), 1 - (2e15 / f) ** 2, rtol=1e-9)
    # on resonance a Lorentz line is purely imaginary, i f0 / (2 d) of its strength
    line = em.Lorentz(eps_inf=2, coeffs=[(1.5, 2e14, 1e13)])
    assert line.eps_model(2e14) == pytest.approx(2 + 1.5j * 10)
    assert line.eps_model(1.0) == pytest.approx(3.5) and line.eps_model(None) == 2
    # at f t = 1 a Debye medium has lost half its strength
    assert em.Debye(coeffs=[(4, 5e-15)]).eps_model(2e14) == pytest.approx(1 + 2 + 2j)
    # fused silica at 1.55 um (I. H. Malitson, J. Opt. Soc. Am. 55, 1205 (1965)): n = 1.4440
    silica = em.Sellmeier(coeffs=[(0.6961663, 0.0684043 ** 2), (0.4079426, 0.1162414 ** 2),
                                  (0.8974794, 9.896161 ** 2)])
    assert math.sqrt(silica.eps_model(em.C_0 / 1.55).real) == pytest.approx(1.4440, abs=5e-5)
    a, c = -2e13 - 1e15j, 3e14 + 5e14j
    pairs = em.PoleResidue(eps_inf=1.5, poles=[(a, c)])
    want = 1.5 - c / (1j * w + a) - c.conjugate() / (1j * w + a.conjugate())
    assert np.allclose(pairs.eps_model(f), want, rtol=1e-14)
    overdamped = em.Lorentz(coeffs=[(0.5, 1e14, 2e14)])
    for medium in (metal, line, em.Debye(coeffs=[(4, 5e-15)]), silica, overdamped):
        assert np.allclose(medium.pole_residue.eps_model(f), medium.eps_model(f), rtol=1e-9)
        assert all(complex(pole).real <= 0 for pole, _ in medium.pole_residue.poles)
        assert medium.eps_diagonal(2e14) == (medium.eps_model(2e14),) * 3
    slope = em.Sellmeier.from_dispersion(n=1.5, freq=2e14, dn_dwvl=-0.02)
    n = [math.sqrt(slope.eps_model(em.C_0 / (em.C_0 / 2e14 + d)).real) for d in (-1e-4, 0, 1e-4)]
    assert n[1] == pytest.approx(1.5) and (n[2] - n[0]) / 2e-4 == pytest.approx(-0.02, rel=1e-6)
    glass = em.Medium.from_nk(n=1.5, k=0.1, freq=2e14, name="glass")
    assert glass.eps_model(2e14) == pytest.approx((1.5 + 0.1j) ** 2) and glass.name == "glass"
    # below 1 at infinite frequency the waves are faster than light, and so are the time steps
    thin = em.Structure(geometry=em.Box(size=(0.2, 0.2, 0.2)), medium=em.PoleResidue(eps_inf=0.25))
    assert simulation(structures=[thin]).dt == pytest.approx(0.5 * simulation().dt, rel=1e-14)


def test_a_medium_that_varies_in_space():
    pytest.importorskip("xarray")
    values = np.array([1.0, 2, 4]).reshape(3, 1, 1)
    data = em.SpatialDataArray(values, coords={"x": [-0.25, 0, 0.5], "y": [0], "z": [0]})
    steps = em.CustomMedium(permittivity=data)
    data.values[:] = 7                           # the medium keeps a copy
    lines = em.CustomMedium(permittivity=steps.permittivity, interp_method="linear",
                            conductivity=steps.permittivity)
    x = np.array([-1, -0.125, -0.1, 0.125, 0.25, 0.3, 2])
    # halfway between two positions the lower one holds
    assert steps.eps_on_grid(x, [0], [3], None)[:, 0, 0].real.tolist() == [1, 1, 2, 2, 2, 4, 4]
    got = lines.eps_on_grid(x, [0], [3], 1e14)[:, 0, 0]
    assert np.allclose(got.real, [1, 1.5, 1.6, 2.5, 3, 3.2, 4], rtol=1e-15)
    assert np.allclose(got.imag, got.real / (2 * np.pi * 1e14 * em.EPSILON_0), rtol=1e-15)
    assert steps.eps_model(1e14) == pytest.approx(7 / 3) and steps.eps_diagonal(1e14) == (4,) * 3
    sim = simulation(size=(1, 0, 0), structures=[em.Structure(
        geometry=em.Box(size=(0.6, 1, 1)), medium=steps)], grid_spec=em.GridSpec.uniform(0.25),
        boundary_spec=em.BoundarySpec.all_sides(em.Periodic()))
    along_x = sim.epsilon(em.Box(size=(em.inf,) * 3), "Ey")[:, 0, 0]
    assert along_x.real.tolist() == [1, 1, 2, 2]             # x = -0.5, -0.25, 0, 0.25


def test_permittivity_on_the_grid():
    """The last structure holds; each direction has its own entry; a face counts as inside."""
    split = em.AnisotropicMedium(xx=em.Medium(permittivity=2), yy=em.Medium(permittivity=4),
                                 zz=em.Medium(permittivity=9))
    sim = simulation(
        size=(1, 1, 1), boundary_spec=em.BoundarySpec.all_sides(em.Periodic()),
        grid_spec=em.GridSpec.uniform(dl=0.25), structures=[
            em.Structure(geometry=em.Box.from_bounds((-5, -5, -5), (0, 5, 5)), medium=split),
            em.Structure(geometry=em.Box.from_bounds((-0.25, -5, -5), (0, 5, 5)),
                         medium=em.PECMedium())])
    whole = em.Box(size=(em.inf,) * 3)
    along_x = {k: sim.epsilon(whole, k)[:, 0, 0].real.tolist() for k in ("Ex", "Ey", "Hy", "centers")}
    pec = em.PEC_VAL
    assert along_x["Ex"] == [2, pec, 1, 1]          # x = -0.375, -0.125, 0.125, 0.375
    assert along_x["Ey"] == [4, pec, pec, 1]        # x = -0.5, -0.25, 0, 0.25
    assert along_x["Hy"] == [5, pec, 1, 1]
    assert along_x["centers"] == [5, pec, 1, 1]
    part = sim.epsilon(em.Box(size=(0.1, 0.1, 0)), "Ez", 1e14)
    assert part.shape == (2, 2, 1) and part.dtype == np.complex128


def test_lines_placed_automatically():
    """In air the cells may take a tenth of 1.5 um, in the slab of index 2 half of that; its faces
    and, with a mirror, the middle of the domain carry a line."""
    slab = em.Structure(geometry=em.Box(center=(0.2, 0, 0), size=(0.4, em.inf, em.inf)),
                        medium=em.Medium(permittivity=4))
    walls = em.BoundarySpec.all_sides(em.PECBoundary())
    sim = simulation(size=(4, 1, 0), structures=[slab], boundary_spec=walls,
                     grid_spec=em.GridSpec.auto(min_steps_per_wvl=10, wavelength=1.5))
    x, y, z = sim.grid.boundaries.to_list
    middle = (x[1:] + x[:-1]) / 2
    within = (middle > 0) & (middle < 0.4)
    assert np.min(np.abs(x)) < 1e-12 and np.min(np.abs(x - 0.4)) < 1e-12
    assert np.max(np.diff(x)) <= 0.15 * (1 + 1e-9)
    assert np.max(np.diff(x)[within]) <= 0.075 * (1 + 1e-9)
    ratio = np.diff(x)[1:] / np.diff(x)[:-1]
    assert np.max(np.maximum(ratio, 1 / ratio)) < 1.5
    assert x[0] == -2 and x[-1] == 2 and z.size == 2 and z[1] - z[0] == pytest.approx(0.15)
    # the same lines given one by one make the same grid
    again = sim.updated_copy(grid_spec=em.GridSpec.from_grid(sim.grid))
    assert np.array_equal(again.grid.boundaries.x, x) and np.array_equal(again.grid.boundaries.z, z)
    # one axis may be made automatically and another given; the pulse says for which wavelength
    source = em.PointDipole(polarization="Ez", source_time=em.GaussianPulse(
        freq0=em.C_0 / 1.5, fwidth=1e13))
    part = sim.updated_copy(sources=[source], symmetry=(1, 0, 0), structures=[], grid_spec=em.GridSpec(
        grid_x=em.AutoGrid(min_steps_per_wvl=10), grid_y=em.UniformGrid(dl=0.2),
        grid_z=em.UniformGrid(dl=0.2)))
    lines = part.grid.boundaries.x
    assert np.array_equal(lines, -lines[::-1]) and 0 in lines and part.grid.num_cells[1] == 5
    with pytest.raises(ValueError, match="needs GridSpec.wavelength"):
        simulation(grid_spec=em.GridSpec.auto()).grid


def test_frequencies_of_a_profile():
    """The three zeros of the Chebyshev polynomial 4 x^3 - 3 x over the band at exp(-9 / 8)."""
    plane = {"size": (1, 1, 0), "direction": "+", "source_time": PULSE}
    assert em.ModeSource(**plane).frequency_grid.tolist() == [2e14]
    low, high = PULSE.frequency_range_sigma(1.5)
    want = (low + high) / 2 + (high - low) / 2 * np.array([-1, 0, 1]) * math.sqrt(0.75)
    assert np.allclose(em.ModeSource(num_freqs=3, **plane).frequency_grid, want, rtol=1e-15)


def beam(**fields) -> em.GaussianBeam:
    return em.GaussianBeam(**{"size": (9, 9, 0), "direction": "+", "source_time": PULSE,
                              "waist_radius": 3.0, **fields})


def test_field_of_a_gaussian_beam():
    from openem.scene.beams import gaussian_beam_field
    k = 2 * np.pi * 2e14 / em.C_0 * 1.5
    far = k * 9 / 2                              # the Rayleigh range of the waist
    field = gaussian_beam_field(beam(), 1.5, 2e14, [0, 3], [0], [0, far])
    e = field["Ex"][:, 0, :]
    assert np.allclose(e[:, 0], [1, math.exp(-1)]) and not np.any(field["Ey"])
    # one Rayleigh range on: wider by sqrt(2) in both directions and 45 degrees late
    assert np.allclose(e[0, 1], np.exp(1j * (k * far - np.pi / 4)) / math.sqrt(2))
    assert abs(e[1, 1] / e[0, 1]) == pytest.approx(math.exp(-0.5))
    assert np.allclose(field["Hy"], field["Ex"] * 1.5 / em.ETA_0)
    # the waist is below the plane for either direction of travel: "-" runs into it
    for direction, late in (("+", 1), ("-", -1)):
        source = beam(direction=direction, waist_distance=far, center=(1, 2, 3))
        field = gaussian_beam_field(source, 1.5, 2e14, [1, 4], [2], [3])["Ex"][:, 0, 0]
        assert np.allclose(field, [1, np.exp((-1 + 1j * late) / 2)])
    # an elliptic beam: one waist in the plane of incidence, the other one across it
    source = em.AstigmaticGaussianBeam(size=(9, 0, 9), direction="+", source_time=PULSE,
                                       waist_sizes=(3, 5), pol_angle=np.pi / 2)
    field = gaussian_beam_field(source, 1.0, 2e14, [0, 3], [0], [0, 5])["Ez"][:, 0]
    assert np.allclose(np.abs(field), [[1, math.exp(-1)], [math.exp(-1), math.exp(-2)]])


def test_positions_on_the_yee_grid():
    grid = em.Grid(boundaries=em.Coords(x=(0, 1, 3), y=(0, 2, 4), z=(0, 1, 2)))
    assert grid.sizes.x.tolist() == [1, 2] and grid.num_cells == [2, 2, 2]
    assert grid["Ex"].x.tolist() == [0.5, 2] and grid["Ex"].y.tolist() == [0, 2]
    assert grid.yee.H.x.x.tolist() == [0, 1] and grid.yee.H.x.y.tolist() == [1, 3]
    assert grid.yee.grid_dict["Hz"].z.tolist() == [0, 1]
    with pytest.raises(KeyError, match="no positions 'Dx'"):
        grid["Dx"]


def test_parts_of_the_grid():
    spec = em.GridSpec(grid_x=em.CustomGridBoundaries(coords=[0, 1, 3, 6, 10]),
                       grid_y=em.UniformGrid(dl=1), grid_z=em.UniformGrid(dl=1))
    walls, repeat = em.PECBoundary(), em.Periodic()

    def lines(low, high, side=walls, monitor=False, **fields):
        sim = simulation(size=(10, 6, 6), center=(5, 3, 3), grid_spec=spec,
                         boundary_spec=em.BoundarySpec.all_sides(side))
        if monitor:
            box = em.FieldMonitor(center=((low + high) / 2, 3, 3), size=(high - low, 0, 6),
                                  freqs=[1e14], name="m", **fields)
            part = sim.discretize_monitor(box)
            assert part.boundaries.y.tolist() == [3, 3]
        else:
            part = sim.discretize(em.Box.from_bounds((low, 0, 0), (high, 6, 6)), **fields)
        return part.boundaries.x.tolist()

    assert lines(1.5, 3.5) == [1, 3, 6] and lines(1, 3) == [1, 3, 6]
    assert lines(1.5, 3.5, extend=True) == [0, 1, 3, 6, 10]
    assert lines(2.5, 3.5, extend=True) == [1, 3, 6, 10]
    # beyond the ends: the mirror image, or the other end of a periodic domain
    assert lines(0, 10, monitor=True, colocate=False) == [-1, 0, 1, 3, 6, 10, 14]
    assert lines(0, 10, repeat, monitor=True, colocate=False) == [-4, 0, 1, 3, 6, 10, 11]
    assert lines(1.5, 2.5, monitor=True) == [1, 3, 6]


def test_steps_a_time_monitor_records():
    t = 0.1 * np.arange(11)

    def steps(**fields):
        return em.FieldTimeMonitor(size=(0, 0, 0), name="m", **fields).time_inds(t)

    assert steps() == (0, 11) and steps(start=0.25, stop=0.55) == (3, 6)
    assert steps(start=0.32, stop=0.38) == (3, 4) and steps(start=0.02, stop=0.03) == (0, 1)
    assert steps(start=3) == (11, 11)
    assert em.FluxTimeMonitor(size=(1, 1, 0), name="m", interval=4).num_steps(t) == 3


def test_bloch_boundary_of_a_source():
    """A wave at 30 degrees in a medium of index 2 has sin(30) * 2 wavelengths per wavelength."""
    wave = em.PlaneWave(size=(em.inf, em.inf, 0), direction="-", source_time=PULSE,
                        angle_theta=math.pi / 6, angle_phi=math.pi / 2)
    length = 3 * em.C_0 / 2e14
    across = em.Boundary.bloch_from_source(source=wave, domain_size=length, axis=1,
                                           medium=em.Medium(permittivity=4))
    assert across.minus.bloch_vec == pytest.approx(-3) and across.plus == across.minus
    along = em.Boundary.bloch_from_source(source=wave, domain_size=length, axis=0)
    assert along.minus.bloch_vec == pytest.approx(0, abs=1e-15)


def test_directions_of_the_orders():
    monitor = em.DiffractionMonitor(size=(em.inf, em.inf, 0), freqs=2e14, name="d")
    assert monitor.freqs == (2e14,) and monitor.normal_dir == "+" and not monitor.colocate
    for axis in range(3):
        u = [0.3, 0.4]
        u.insert(axis, math.sqrt(0.75))
        theta, phi = monitor.kspace_2_sph(0.3, 0.4, axis)
        r_hat = (math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta))
        assert np.allclose(r_hat, u)
        assert np.allclose(monitor.car_2_sph_field(*u, theta, phi), (1, 0, 0))
    assert np.isnan(monitor.kspace_2_sph(0.9, 0.9, 0)[0])


def test_boundaries():
    spec = em.BoundarySpec.pml(x=True)
    assert spec["x"] == em.Boundary.pml() and spec.y == em.Boundary.periodic()
    assert spec.to_list[0] == [em.PML(), em.PML()]
    assert em.PML().parameters.kappa_min == 1 and not hasattr(em.Absorber().parameters, "kappa_min")
    sides = em.Boundary(minus=em.PECBoundary(), plus=em.StablePML(num_layers=7))
    assert simulation(boundary_spec=em.BoundarySpec(z=sides)).num_pml_layers[2] == [0, 7]


def every_kind() -> em.Simulation:
    """A simulation with one object of each kind that needs nothing but numpy."""
    a, b = em.Box(size=(0.3, 0.3, 0.3)), em.Sphere(radius=0.2)
    shapes = [a, b, em.Cylinder(radius=0.1, length=em.inf),
              em.PolySlab(vertices=[(0, 0), (0.1, 0), (0, 0.1)], slab_bounds=(0, 0.1)),
              em.GeometryGroup(geometries=[a, b]),
              em.ClipOperation(operation="difference", geometry_a=a, geometry_b=b),
              em.Transformed(geometry=a, transform=em.Transformed.rotation(0.1, 0)), b]
    media = [em.Medium(permittivity=2, name="glass", attrs={"note": ["a", 1]}), em.PECMedium(),
             em.LossyMetalMedium(conductivity=58, frequency_range=(1e14, 2e14), thickness=0.1),
             em.AnisotropicMedium(xx=em.Medium(), yy=em.Medium(permittivity=1 / 0.3),
                                  zz=em.Drude(coeffs=[(2e15, 1e13)])),
             em.PoleResidue(eps_inf=2, poles=[(-1e13 - 1e15 / 3 * 1j, 2e14j), (0, 1e14)]),
             em.Lorentz(coeffs=[(1, 2e14, 1e13)]), em.Debye(coeffs=[(1, 1e-14)]),
             em.Sellmeier(coeffs=[(1.1, 0.01)])]
    plane = {"size": (0.5, 0.5, 0)}
    wide = {"size": (em.inf, em.inf, 0)}
    return simulation(
        structures=[em.Structure(geometry=g, medium=m) for g, m in zip(shapes, media)],
        sources=[em.PointDipole(polarization="Hx", source_time=PULSE),
                 em.UniformCurrentSource(polarization="Ez", source_time=PULSE, **plane),
                 em.PlaneWave(direction="+", source_time=em.ContinuousWave(
                     freq0=1e14, fwidth=1e13), **wide),
                 em.ModeSource(direction="-", source_time=PULSE, num_freqs=5, mode_index=1,
                               mode_spec=em.ModeSpec(num_modes=2, group_index_step=True), **plane),
                 em.TFSF(direction="+", injection_axis=0, size=(0.2, 0.2, em.inf), source_time=PULSE),
                 em.GaussianBeam(direction="+", source_time=PULSE, angle_theta=0.1, **plane),
                 em.AstigmaticGaussianBeam(direction="+", source_time=PULSE, **plane)],
        monitors=[em.FluxMonitor(name="a", freqs=[1e14], **plane),
                  em.FieldMonitor(name="b", freqs=[1e14], fields=["Ex"], **plane,
                                  apodization=em.ApodizationSpec(start=1e-14, width=1e-15)),
                  em.FluxTimeMonitor(name="c", **plane), em.FieldTimeMonitor(name="d", **plane),
                  em.DiffractionMonitor(name="e", freqs=[1e14], **wide),
                  em.PermittivityMonitor(name="f", freqs=[1e14], **plane),
                  em.ModeMonitor(name="g", freqs=[1e14], **plane,
                                 mode_spec=em.ModeSpec(bend_radius=-5, bend_axis=1)),
                  em.ModeSolverMonitor(name="h", freqs=[1e14], direction="-", **plane)],
        boundary_spec=em.BoundarySpec(x=em.Boundary.bloch(0.1), y=em.Boundary.absorber(),
                                      z=em.Boundary(minus=em.PMCBoundary(), plus=em.StablePML())),
        grid_spec=em.GridSpec(grid_x=em.UniformGrid(dl=0.1), grid_z=em.UniformGrid(dl=0.1),
                              grid_y=em.CustomGridBoundaries(coords=np.linspace(-0.5, 0.5, 7) ** 3)),
        subpixel=em.SubpixelSpec(dielectric=em.VolumetricAveraging()), attrs={"by": "test"})


def newer_kinds() -> em.Simulation:
    """The same with the objects that :func:`every_kind` leaves out."""
    box, wave = em.Box(size=(0.3, 0.2, 0.1)), {"size": (em.inf, em.inf, 0), "direction": "+"}
    plane, freqs = {"size": (0.5, 0.5, 0)}, {"freqs": [1e14]}
    swing = em.ModulationSpec(permittivity=em.SpaceTimeModulation(
        time_modulation=em.ContinuousWaveTimeModulation(freq0=1e12, amplitude=0.1),
        space_modulation=em.SpaceModulation(amplitude=0.5, phase=0.1)))
    turned = em.RotationAroundAxis(axis=(0, 1, 1), angle=0.3)
    structures = [
        (box.rotated(0.2, 1), em.Medium(permittivity=2, modulation_spec=swing)),
        (em.GeometryArray(geometry=box, offsets=[(0, 0, 0), (0.1, 0, 0)]),
         em.FullyAnisotropicMedium.from_diagonal(
             xx=em.Medium(permittivity=2), yy=em.Medium(permittivity=3), zz=em.Medium(), rotation=turned)),
        (em.TriangleMesh.from_vertices_faces(
            [(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1)], [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)]),
         em.Medium()),
        (em.Box(size=(0.3, 0.3, 0)), em.Medium2D(ss=em.Medium(conductivity=1e-3), tt=em.Drude(
            coeffs=[(2e14, 1e12)]))),
        (em.Box(size=(0.3, 0, 0.3)), em.PEC2D),
        (em.Box(size=(0, 0.3, 0.3)), em.Graphene(mu_c=0.4, temp=300, gamma=0.004).medium)]
    pulses = [em.BroadbandPulse(freq_range=(1e14, 5e14)), em.BasebandGaussianPulse(twidth=1e-14),
              em.BasebandRectangularPulse(twidth=1e-13, rise_time=1e-14), em.BasebandStep(rise_time=1e-14)]
    where = {"theta": [0, 0.1], "phi": [0.2]}
    layer = em.LayerRefinementSpec(axis=2, size=(em.inf, em.inf, 0.1), corner_finder=em.CornerFinderSpec(),
                                   bounds_refinement=em.GridRefinement(dl=0.01))
    network = em.RLCNetwork(resistance=50, capacitance=1e-15)
    element = {"size": (0.2, 0.1, 0), "voltage_axis": 0}
    return simulation(
        run_time=em.RunTimeSpec(quality_factor=10),
        structures=[em.Structure(geometry=g, medium=m, priority=i) for i, (g, m) in enumerate(structures)],
        sources=[*(em.PointDipole(polarization="Ex", source_time=p) for p in pulses),
                 em.PlaneWave(source_time=PULSE, angular_spec=em.FixedInPlaneKSpec(), **wave),
                 em.PlaneWave(source_time=PULSE, angular_spec=em.FixedAngleSpec(), **wave)],
        monitors=[em.FieldProjectionAngleMonitor(name="a", **where, **plane, **freqs),
                  em.FieldProjectionCartesianMonitor(name="b", x=[1], y=[2, 3], proj_axis=2, proj_distance=9,
                                                     **plane, **freqs),
                  em.FieldProjectionKSpaceMonitor(name="c", ux=[0], uy=[0.1], proj_axis=2, **plane, **freqs),
                  em.DirectivityMonitor(name="d", size=(0.4, 0.4, 0.4), **where, **freqs),
                  em.ModeMonitor(name="e", **plane, **freqs, mode_spec=em.ModeSpec(
                      num_modes=2, sort_spec=em.ModeSortSpec(sort_key="k_eff"),
                      interp_spec=em.ModeInterpSpec.cheb(num_points=4)))],
        lumped_elements=[
            em.LumpedResistor(name="a", resistance=50, **element),
            em.LinearLumpedElement(name="b", network=network, dist_type="off", **element),
            em.LinearLumpedElement(name="c", network=em.AdmittanceNetwork(a=(1, 2), b=(3, 4)), **element),
            em.CoaxialLumpedResistor(name="d", resistance=50, outer_diameter=0.3, inner_diameter=0.1,
                                     normal_axis=0)],
        grid_spec=em.GridSpec(
            grid_x=em.AutoGrid(min_steps_per_sim_size=12), grid_y=em.QuasiUniformGrid(dl=0.05),
            grid_z=em.CustomGrid(dl=(0.05,) * 24), wavelength=2, snapping_points=[(0.1, None, None)],
            layer_refinement_specs=[layer], override_structures=[
                em.MeshOverrideStructure(geometry=box, dl=(0.01, None, None), enforce=True)]))


def test_ready_made_and_made_from_a_simulation():
    assert em.PEC == em.PECMedium() and em.PEC.eps_model(1e9) == em.PEC_VAL
    solver = em.ModeSolver(simulation=simulation(), plane=em.Box(size=(0, 1, 1)), freqs=2e14,
                           mode_spec=em.ModeSpec(num_modes=2), direction="-")
    assert solver.freqs == (2e14,) and solver.monitor.mode_spec.num_modes == 2
    assert solver.monitor.size == (0, 1, 1) and solver.monitor.direction == "-"
    assert em.Component.from_dict(json.loads(solver.json())) == solver
    with pytest.raises(ValueError, match="must be a plane"):
        solver.updated_copy(plane=em.Box(size=(1, 1, 1)))


def test_text_holds_the_newer_kinds():
    sim = newer_kinds()
    back = em.Simulation.from_dict(json.loads(sim.json()))
    assert back == sim and back.json() == sim.json() and hash(back) == hash(sim)
    for ours, theirs in zip(back.grid.boundaries.to_list, sim.grid.boundaries.to_list):
        assert np.array_equal(ours, theirs)


def test_text_and_file_hold_everything(tmp_path):
    sim = every_kind()
    sim.to_file(tmp_path / "sim.json")
    back = em.Simulation.from_file(tmp_path / "sim.json")
    assert back == sim and back.json() == sim.json() and hash(back) == hash(sim)
    assert back.structures[0].medium.attrs == {"note": ["a", 1]}
    assert np.array_equal(back.grid.boundaries.y, sim.grid.boundaries.y)
    with pytest.raises(ValueError, match=r"end the name 'sim.hdf5' in \.json"):
        sim.to_file(tmp_path / "sim.hdf5")


def test_text_and_file_hold_arrays(tmp_path):
    pytest.importorskip("xarray")
    rng = np.random.default_rng(2)
    at = {"x": rng.random(3).cumsum() / 9, "y": [0.0], "z": [0.0, 1 / 3]}
    eps = em.SpatialDataArray(1 + rng.random((3, 1, 2)), coords=at)
    sim = simulation(
        structures=[em.Structure(geometry=em.Box(size=(1, 1, 1)), medium=em.CustomMedium(
            permittivity=eps, conductivity=eps / 7, interp_method="linear"))],
        sources=[custom_current(em, rng)])
    sim.to_file(tmp_path / "sim.json")
    back = em.Simulation.from_file(tmp_path / "sim.json")
    assert back == sim and back.json() == sim.json() and hash(back) == hash(sim)
    got, want = (s.structures[0].medium.permittivity for s in (back, sim))
    assert np.array_equal(got.values, want.values) and np.array_equal(got.x, want.x)
    got, want = (s.sources[0].current_dataset.Ey for s in (back, sim))
    assert np.array_equal(got.values, want.values) and got.dims == ("x", "y", "z", "f")
    assert back.sources[0].current_dataset.Hx is None
    other = sim.structures[0].medium.updated_copy(permittivity=eps + 1e-15)
    assert other != sim.structures[0].medium and other.json() != sim.structures[0].medium.json()


def custom_current(lib, rng):
    """A sheet of currents along y with values and positions drawn from ``rng``."""
    import xarray as xr
    array = xr.DataArray if lib is em else lib.ScalarFieldDataArray
    values = rng.normal(size=(4, 5, 1, 1)) + 1j * rng.normal(size=(4, 5, 1, 1))
    at = {"x": np.linspace(-0.3, 0.3, 4), "y": np.linspace(-0.2, 0.3, 5), "z": [0.0], "f": [2e14]}
    data = array(values, coords=at, dims=tuple(at)) if lib is em else array(values, coords=at)
    return lib.CustomCurrentSource(
        size=(0.6, 0.5, 0), source_time=lib.GaussianPulse(freq0=2e14, fwidth=2e13),
        current_dataset=lib.FieldDataset(Ey=data))


def test_copies_and_comparison():
    sim = every_kind()
    other = sim.updated_copy(run_time=2e-13)
    assert other.run_time == 2e-13 and sim.run_time == 1e-13 and other != sim
    assert other.json() != sim.json() and other.updated_copy(run_time=1e-13) == sim
    assert em.Medium(permittivity=2) == em.Medium(permittivity=2.0)
    assert em.Medium() != em.PECMedium() and len({em.Medium(), em.Medium(permittivity=1)}) == 1
    nearly = em.Medium(permittivity=np.nextafter(2.0, 3))
    assert nearly != em.Medium(permittivity=2) and nearly.json() != em.Medium(permittivity=2).json()
    assert repr(em.Box(size=(1, 2, 3))) == "Box(size=(1.0, 2.0, 3.0))"
    with pytest.raises(dataclasses.FrozenInstanceError):
        sim.run_time = 1.0
    with pytest.raises(TypeError):
        sim.updated_copy(runtime=1.0)
    assert [m.eps_model(None).real for m in sim.scene.mediums][:2] == [1, 2]


def test_medium_of_a_monitor():
    half = em.Structure(geometry=em.Box(center=(-0.25, 0, 0), size=(0.5, 1, 1)),
                        medium=em.Medium(permittivity=3))
    rest = em.Structure(geometry=em.Box(center=(0.25, 0, 0), size=(0.2, 1, 1)),
                        medium=em.Medium(permittivity=5))

    def medium(center, size, structures=(half,)):
        return simulation(structures=structures).monitor_medium(em.FluxMonitor(
            center=center, size=size, freqs=[1e14], name="m")).permittivity

    assert medium((-0.3, 0, 0), (0.1, 0.1, 0)) == 3 and medium((0.2, 0, 0), (0.1, 0.1, 0)) == 1
    with pytest.raises(ValueError, match="meets 2 media"):
        medium((0, 0, 0), (1, 1, 0), (half, rest))


@pytest.mark.parametrize("make, message", [
    (lambda: em.Box(size=(1, -1, 1)), "Box.size must not be negative"),
    (lambda: em.Box(size=(1, 1)), "Box.size must have 3 entries, not 2"),
    (lambda: em.Box(center=(0, 0, math.nan), size=(1, 1, 1)), "Box.center must be a number"),
    (lambda: em.Box.from_bounds((0, 0, 0), (em.inf, 1, 1)), "finite position well outside"),
    (lambda: em.Sphere(radius=em.inf), "Sphere.radius must be finite"),
    (lambda: em.Cylinder(radius=1, length=em.inf, sidewall_angle=0.1), "needs a finite length"),
    (lambda: em.Cylinder(radius=1, length=1, axis=3), "axis must be one of 0, 1, 2"),
    (lambda: em.PolySlab(vertices=[(0, 0), (1, 1), (1, 0), (0, 1)], slab_bounds=(0, 1)),
     "crosses itself"),
    (lambda: em.PolySlab(vertices=[(0, 0), (1, 1), (2, 2)], slab_bounds=(0, 1)), "no area"),
    (lambda: em.PolySlab(vertices=[(0, 0), (1, 0), (0, 1)], slab_bounds=(1, 0)), "lower to the upper"),
    (lambda: em.PolySlab(vertices=[(0, 0), (1, 0), (1, 1), (0, 1)], slab_bounds=(0, 1),
                         dilation=-0.6), "vanish or cross"),
    (lambda: em.PolySlab(vertices=[(0, 0), (1, 0), (1, 1), (0, 1)], slab_bounds=(0, 1),
                         sidewall_angle=0.9), "vanish or cross"),
    (lambda: em.Medium(permittivity=0.5), "must be at least 1"),
    (lambda: em.Medium(conductivity=-1), "must not be negative"),
    (lambda: em.LossyMetalMedium(conductivity=58, frequency_range=(2, 1)), "lower to the higher"),
    (lambda: em.GaussianPulse(freq0=0, fwidth=1), "freq0 must be larger than 0"),
    (lambda: em.GaussianPulse(freq0=1, fwidth=1, offset=1), "at least 2.5"),
    (lambda: em.PlaneWave(size=(1, 1, 1), direction="+", source_time=PULSE), "must be a plane"),
    (lambda: em.PointDipole(polarization="Jx", source_time=PULSE), "polarization must be one of"),
    (lambda: em.FieldMonitor(size=(1, 1, 0), name="m", freqs=[]), "at least 1 entries"),
    (lambda: em.FieldMonitor(size=(1, 1, 0), name="", freqs=[1]), "text that is not empty"),
    (lambda: em.FluxMonitor(size=(1, 0, 0), name="m", freqs=[1]), "must be a plane or a box"),
    (lambda: em.DiffractionMonitor(size=(1, 1, 0), name="m", freqs=[1]), "size em.inf"),
    (lambda: em.FieldTimeMonitor(size=(1, 1, 0), name="m", start=2, stop=1), "before its start"),
    (lambda: em.Boundary(minus=em.PML(), plus=em.Periodic()), "both sides of an axis"),
    (lambda: em.PML(num_layers=0), "at least 1"),
    (lambda: em.CustomGridBoundaries(coords=[0, 0, 1]), "in increasing order"),
    (lambda: em.PoleResidue(poles=[(1e13, 1)]), "real part of a pole must not be positive"),
    (lambda: em.PoleResidue(eps_inf=0), "eps_inf must be larger than 0"),
    (lambda: em.Lorentz(coeffs=[(1, 2e14, 2e14)]), "must differ from its frequency"),
    (lambda: em.Lorentz(coeffs=[(1, 2e14)]), "groups of 3 numbers"),
    (lambda: em.Drude(coeffs=[(1e15, 0)]), "coeffs must be larger than 0"),
    (lambda: em.Sellmeier.from_dispersion(n=1.5, freq=2e14, dn_dwvl=0), "dn_dwvl below 0"),
    (lambda: em.Medium.from_nk(n=0.2, k=3, freq=2e14), "such as Drude or PoleResidue"),
    (lambda: em.CustomMedium(permittivity=np.ones((1, 1, 1))), "data with the axes x, y, z"),
    (lambda: em.ModeSource(size=(1, 1, 1), direction="+", source_time=PULSE), "must be a plane"),
    (lambda: em.ModeSource(size=(1, 1, 0), direction="+", source_time=PULSE, mode_index=1),
     "mode_index"),
    (lambda: em.ModeSource(size=(1, 1, 0), direction="+", source_time=PULSE, num_freqs=21),
     "must not be above 20"),
    (lambda: em.ModeSpec(num_modes=0), "at least 1"),
    (lambda: em.ModeSpec(bend_radius=5), "needs a bend_axis"),
    (lambda: em.ModeSpec(angle_theta=1.6), "between -pi/2 and pi/2"),
    (lambda: em.ModeMonitor(size=(1, 1, 1), name="m", freqs=[1]), "must be a plane"),
    (lambda: em.ModeSolverMonitor(size=(1, 0, 0), name="m", freqs=[1]), "must be a plane"),
    (lambda: em.TFSF(size=(1, 1, 0), direction="+", injection_axis=2, source_time=PULSE),
     "a box with a volume"),
    (lambda: em.GaussianBeam(size=(1, 1, 0), direction="+", source_time=PULSE, waist_radius=0),
     "waist_radius must be larger than 0"),
    (lambda: em.AutoGrid(min_steps_per_wvl=3), "at least 6"),
    (lambda: em.AutoGrid(max_scale=2), "at least 1.2 and below 2"),
    (lambda: simulation(courant=1.1), "must not be above 1"),
    (lambda: simulation(structures=[em.Box(size=(1, 1, 1))]), "must be a Structure of openem.em"),
    (lambda: simulation(sources=[em.PointDipole(center=(2, 0, 0), polarization="Ex",
                                                source_time=PULSE)]), "outside the simulation"),
    (lambda: simulation(monitors=[em.FluxMonitor(size=(1, 1, 0), name="m", freqs=[1])] * 2),
     "names of the monitors must differ"),
    (lambda: simulation(normalize_index=1, sources=[em.PointDipole(
        polarization="Ex", source_time=PULSE)]), "only 1 sources"),
    (lambda: simulation(symmetry=(1, 0, 0), boundary_spec=em.BoundarySpec(
        x=em.Boundary.bloch(0.1))), "not a Bloch boundary"),
    (lambda: on_lines([5, 6], 1.0), "two at least are needed"),
])
def test_what_makes_no_sense_is_refused(make, message):
    with pytest.raises(ValueError, match=message):
        make()


# --- the same as Tidy3D's objects ------------------------------------------------------------

#: One in this many of the descriptions written by the models of the evaluation is compared here
EVERY = 40


def to_tidy3d(obj):
    """The object of Tidy3D with the same class name and the same fields."""
    import tidy3d as td
    if isinstance(obj, (tuple, list)):
        return tuple(map(to_tidy3d, obj))
    if type(obj).__name__ == "DataArray":
        kind = td.SpatialDataArray if obj.dims == ("x", "y", "z") else td.ScalarFieldDataArray
        return kind(obj.values, coords={d: obj.coords[d].values for d in obj.dims})
    if not isinstance(obj, em.Component):
        return obj
    fields = {f.name: to_tidy3d(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, em.PointDipole):
        del fields["size"]                       # not an argument there
    if isinstance(obj, em.ModeSpec):
        del fields["precision"]                  # "auto" depends on what is installed there
        assert fields.pop("turned_pair") is None             # Tidy3D has no such field
    if isinstance(obj, em.ModeSource):
        assert not fields.pop("closed_rim")                  # nor here
    if isinstance(obj, (em.PML, em.StablePML)):
        assert fields.pop("loss") == 0.0         # nor here
    for name in ("permeability", "magnetic_conductivity"):
        fields.pop(name, None)                   # no medium has one there, and none here has another
    return getattr(td, type(obj).__name__)(**fields)


def descriptions():
    """``(label, function that gives a description)`` of everything the repository describes."""
    sys.path.insert(0, str(ROOT))
    from evaluation import tasks
    from validation import periodic, published, report, run
    seen = set()
    for plan in (report.PLAN, published.PLAN, periodic.PLAN):
        for label, case, options in plan:
            key = json.dumps([case, options], sort_keys=True, default=str)
            if key not in seen:
                seen.add(key)
                yield label, lambda case=case, options=options: run.describe(case, **options)
    for task in tasks.TASKS:
        yield task["id"], task["reference"]


def written_descriptions():
    """The descriptions the models of the evaluation wrote."""
    for path in sorted(glob.glob(str(ROOT / "evaluation" / "results" / "*.jsonl"))):
        with open(path, encoding="utf-8") as lines:
            for i, line in enumerate(lines):
                found = json.loads(line).get("description")
                if found:
                    yield f"{pathlib.Path(path).stem}:{i}", lambda found=found: found


def deviation(got, want, each=False) -> float:
    """Largest difference relative to the largest value, or to the value itself with ``each``."""
    got, want = np.asarray(got), np.asarray(want)
    assert got.shape == want.shape
    scale = np.abs(want) if each else np.max(np.abs(want), initial=0.0)
    return float(np.max(np.abs(got - want) / np.where(scale == 0, 1, scale), initial=0.0))


def differences(sim) -> dict:
    """Asserts what has to be equal between ``sim`` and the simulation of Tidy3D made of the same
    fields, and returns the largest relative deviation of what only has to be close."""
    import tidy3d as td
    ref = to_tidy3d(sim)
    worst = dict.fromkeys(("band", "spectrum", "permittivity", "polygon"), 0.0)

    def close(kind, got, want):
        worst[kind] = max(worst[kind], deviation(got, want, each=kind == "permittivity"))

    for a, b in zip(sim.grid.boundaries.to_list, ref.grid.boundaries.to_list):
        assert np.array_equal(a, b)
    assert sim.dt == ref.dt and sim.num_time_steps == ref.num_time_steps
    assert [list(n) for n in sim.num_pml_layers] == [list(n) for n in ref.num_pml_layers]
    assert np.array_equal(sim.bounds, ref.bounds)
    assert sim.zero_dims == list(ref.zero_dims)
    close("band", sim.frequency_range, ref.frequency_range)

    steps = sim.dt * np.arange(0, sim.num_time_steps, max(1, sim.num_time_steps // 2000))
    freqs = np.linspace(*sim.frequency_range, 5) if sim.sources else np.linspace(1e9, 2e9, 5)
    for own, other in {s.source_time: r.source_time
                       for s, r in zip(sim.sources, ref.sources)}.items():
        for t in (steps, steps + sim.dt / 2):
            assert np.array_equal(own.amp_time(t), other.amp_time(t))
        close("spectrum", own.spectrum(steps, freqs, sim.dt), other.spectrum(steps, freqs, sim.dt))

    for own, other in zip(sim.scene.mediums, ref.scene.mediums, strict=True):
        if freqs[0] > 0:
            close("permittivity", own.eps_model(freqs), other.eps_model(freqs))
            close("permittivity", own.eps_diagonal(freqs[1]), other.eps_diagonal(freqs[1]))

    rng = np.random.default_rng(1)
    low, high = map(np.array, sim.bounds)
    for own, other in zip(sim.structures, ref.structures):
        own, other = own.geometry, other.geometry
        close("polygon", np.clip(own.bounds, -1e9, 1e9), np.clip(other.bounds, -1e9, 1e9))
        ends = np.clip(own.bounds, low - 1, high + 1)
        margin = 0.1 * (ends[1] - ends[0]) + 1e-6
        points = rng.uniform(ends[0] - margin, ends[1] + margin, (300, 3)).T
        assert np.array_equal(own.inside(*points), other.inside(*points))

    for own, other in zip(sim.monitors, ref.monitors):
        for a, b in zip(sim.discretize_monitor(own).boundaries.to_list,
                        ref.discretize_monitor(other).boundaries.to_list):
            assert np.array_equal(a, b)
        for a, b in zip(sim.discretize(own).boundaries.to_list,
                        ref.discretize(other).boundaries.to_list):
            assert np.array_equal(a, b)
        if isinstance(own, (em.FieldTimeMonitor, em.FluxTimeMonitor)):
            assert tuple(own.time_inds(sim.tmesh)) == tuple(other.time_inds(ref.tmesh))
        elif len(own.freqs) > 1:
            assert np.array_equal(own.freqs, other.freqs)

    if math.prod(sim.grid.num_cells) < 2e5:
        td.config.simulation.use_local_subpixel = False
        whole = em.Box(size=(em.inf,) * 3)
        for key in ("Ex", "Ez", "centers"):
            want = ref.epsilon(to_tidy3d(whole), key, float(freqs[2]))
            close("permittivity", sim.epsilon(whole, key, float(freqs[2])), want.values)
    return worst


#: What is only close: how close. The permittivity on the grid comes in single precision there
CLOSE = {"band": 1e-7, "spectrum": 1e-9, "permittivity": 1e-7, "polygon": 1e-14}


def check_all(cases) -> tuple[int, dict]:
    """Compare every simulation of ``cases``; the number of them and the largest deviations. A
    validation case that is not made from a description is passed over."""
    from openem import spec
    count, worst = 0, dict.fromkeys(CLOSE, 0.0)
    for label, describe in cases:
        try:
            sim = spec.build(describe()).sim
        except spec.SpecError:
            continue                             # one the format itself refuses
        except KeyError as err:
            if "no such case" in str(err):
                continue
            raise
        try:
            found = differences(sim)
        except Exception as err:
            raise AssertionError(f"{label}: {type(err).__name__}: {err}") from err
        assert all(found[k] <= CLOSE[k] for k in CLOSE), (label, found)
        count, worst = count + 1, {k: max(worst[k], found[k]) for k in CLOSE}
    return count, worst


@pytest.fixture
def quiet_tidy3d():
    td = pytest.importorskip("tidy3d")
    td.config.logging.level = "ERROR"
    return td


def test_the_descriptions_of_the_repository_give_the_same_simulation(quiet_tidy3d):
    count, _ = check_all(descriptions())
    assert count > 200


def test_descriptions_written_by_models_give_the_same_simulation(quiet_tidy3d):
    count, _ = check_all(list(written_descriptions())[::EVERY])
    assert count > 30


def test_dispersive_media_are_the_same(quiet_tidy3d):
    """Permittivity, poles and time step of media drawn at random."""
    rng = np.random.default_rng(3)

    def power(low, high):
        return float(10 ** rng.uniform(low, high))

    f = np.logspace(12, 15.5, 7)
    for _ in range(30):
        strength, eps_inf = float(rng.uniform(0, 3)), float(rng.uniform(0.1, 3))
        for own in (
                em.Lorentz(eps_inf=eps_inf, coeffs=[(strength, power(13, 15), power(11, 15.6))]),
                em.Drude(eps_inf=eps_inf, coeffs=[(power(13, 15), power(11, 15.6))] * 2),
                em.Debye(eps_inf=eps_inf, coeffs=[(strength, power(-16, -12))]),
                em.Sellmeier(coeffs=[(strength, power(-3, 2))]),
                em.PoleResidue(eps_inf=eps_inf, poles=[
                    (complex(-power(12, 15), power(12, 16)), power(12, 16) * np.exp(1j * strength))]),
                em.Sellmeier.from_dispersion(1.2 + strength, power(14, 15), -power(-4, -1)),
                em.Medium.from_nk(1.5 + strength, power(-3, -0.5), power(14, 15))):
            other = to_tidy3d(own)
            assert np.allclose(own.eps_model(f), other.eps_model(f), rtol=1e-10, atol=0)
            if isinstance(own, em.DispersiveMedium):
                assert np.allclose(own.pole_residue.poles, other.pole_residue.poles, rtol=1e-14,
                                   atol=0)
            pec = em.Structure(geometry=em.Box(size=(0.1, 0.1, 0.1)), medium=em.PECMedium())
            differences(simulation(medium=own, structures=[pec]))
    for args in ((1.5, 2e14, -0.02), (3.4, 1e14, -0.3)):
        got = em.Sellmeier.from_dispersion(*args).coeffs
        assert np.allclose(got, quiet_tidy3d.Sellmeier.from_dispersion(*args).coeffs, rtol=1e-13)
    got, want = (lib.Medium.from_nk(1.5, 0.1, 2e14) for lib in (em, quiet_tidy3d))
    assert got.permittivity == pytest.approx(want.permittivity, rel=1e-15)
    assert got.conductivity == pytest.approx(want.conductivity, rel=1e-15)


def test_custom_media_are_the_same(quiet_tidy3d):
    rng = np.random.default_rng(4)
    for i in range(24):
        cells = rng.integers(1, 5, 3)
        # every other time on the grid lines and halfway between them, where two are equally near
        at = {d: np.sort(rng.choice(np.arange(-6, 7), n, replace=False)) * 0.1 if i % 2
              else np.sort(rng.uniform(-0.45, 0.45, n)) for d, n in zip("xyz", cells)}
        medium = em.CustomMedium(
            permittivity=em.SpatialDataArray(1 + 5 * rng.random(cells), coords=at),
            conductivity=em.SpatialDataArray(rng.random(cells) / 100, coords=at),
            interp_method="linear" if i % 4 < 2 else "nearest")
        found = differences(simulation(
            boundary_spec=em.BoundarySpec.all_sides(em.Periodic()), structures=[em.Structure(
                geometry=em.Box(size=(0.8, 0.9, 0.7)), medium=medium)]))
        assert found["permittivity"] < CLOSE["permittivity"]


def test_the_planes_of_modes_and_beams_are_the_same(quiet_tidy3d):
    """Grid under the monitors, and the frequencies at which a source works out its profile."""
    rng = np.random.default_rng(5)
    for axis in (0, 1, 2) * 4:
        size, center = rng.uniform(0.1, 0.7, 3), rng.uniform(-0.1, 0.1, 3)
        size[axis] = 0
        plane = {"size": size, "center": center}
        spec = em.ModeSpec(num_modes=3, target_neff=2.0, num_pml=(1, 0), filter_pol="te",
                           bend_radius=-5.0, bend_axis=0, group_index_step=True)
        sources = [em.ModeSource(direction="-", mode_spec=spec, mode_index=2, num_freqs=n,
                                 source_time=em.GaussianPulse(freq0=2e14, fwidth=w), **plane)
                   for n, w in ((1, 2e13), (4, 2e13), (7, 1e14), (20, 5e12))]
        monitors = [cls(name=f"{cls.__name__}{colocate}", freqs=[1e14, 2e14], mode_spec=spec,
                        colocate=colocate, **plane)
                    for cls in (em.ModeMonitor, em.ModeSolverMonitor) for colocate in (True, False)]
        sim = simulation(sources=sources, monitors=monitors)
        differences(sim)
        for own in sources:
            assert np.allclose(own.frequency_grid, to_tidy3d(own).frequency_grid, rtol=1e-7, atol=0)


@pytest.mark.parametrize("fields", [
    {}, {"waist_distance": 5.0}, {"waist_distance": 5.0, "direction": "-", "pol_angle": 0.4},
    {"angle_theta": 0.3, "angle_phi": 0.5, "waist_distance": -4.0},
    {"angle_theta": -0.2, "angle_phi": 2.5, "waist_distance": 6.0, "direction": "-"},
    {"waist_sizes": (2.0, 1.5), "waist_distances": (4.0, -2.0)},
    {"waist_sizes": (2.0, 1.5), "waist_distances": (4.0, -2.0), "angle_theta": 0.2,
     "angle_phi": 1.0, "pol_angle": 0.7, "direction": "-"}])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_gaussian_beams_are_the_same(quiet_tidy3d, axis, fields):
    """All six components on a plane, up to the one factor that gives the beam its watt."""
    td = quiet_tidy3d
    from openem.scene.beams import gaussian_beam_field
    size = [12.0, 12.0]
    size.insert(axis, 0.0)
    name = "AstigmaticGaussianBeam" if "waist_sizes" in fields else "GaussianBeam"
    plane = {"size": size, "center": (0.3, -0.2, 0.5), "direction": "+",
             **({} if "waist_sizes" in fields else {"waist_radius": 2.0}), **fields}
    want = getattr(td, name + "Profile")(freqs=[2e14], resolution=41, background_medium=td.Medium(
        permittivity=2.25), **plane).field_data
    at = [want.Ex.coords[a].values for a in "xyz"]
    got = gaussian_beam_field(getattr(em, name)(source_time=PULSE, **plane), 1.5, 2e14, *at)
    own = np.array([got[c] for c in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")])
    other = np.array([getattr(want, c).values[..., 0]
                      for c in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")])
    own[3:], other[3:] = own[3:] * em.ETA_0, other[3:] * em.ETA_0
    factor = np.vdot(own, other) / np.vdot(own, own)
    assert abs(factor.imag) < 1e-10 * abs(factor)
    assert np.max(np.abs(own * factor - other)) < 1e-11 * np.max(np.abs(other))


def scene_arrays(sim, folder) -> dict:
    """Every array of the scene the solver is given for ``sim``."""
    from openem import serialize
    from openem.scene import build
    path = folder / f"{type(sim).__module__.split('.')[0]}.npz"
    serialize.save(build.from_simulation(sim), path)
    with np.load(path, allow_pickle=False) as found:
        return {k: found[k] for k in found.files}


def scenes():
    """Functions that give a simulation with the media and sources that no description
    can ask for, as parameters of a test."""
    dipole = em.PointDipole(polarization="Ez", source_time=PULSE)
    monitor = em.FieldMonitor(size=(1, 1, 0), name="f", freqs=[1.8e14, 2e14])
    block = em.Box(size=(0.43, 0.37, 0.51))
    line = em.Lorentz(eps_inf=2, coeffs=[(1, 3e14, 1e13)])
    media = {"poles": em.PoleResidue(eps_inf=2, poles=[(-1e13 - 1e15j, 2e14j), (-3e13, 1e14)]),
             "lorentz": line, "overdamped": em.Lorentz(eps_inf=2, coeffs=[(1, 1e14, 3e14)]),
             "drude": em.Drude(eps_inf=1.5, coeffs=[(1e15, 1e13)]),
             "debye": em.Debye(eps_inf=2, coeffs=[(1, 1e-15)]),
             "sellmeier": em.Sellmeier(coeffs=[(1.1, 0.01)]),
             "anisotropic": em.AnisotropicMedium(xx=em.Medium(permittivity=2), yy=line,
                                                 zz=em.Medium(permittivity=3))}

    def filled(medium, subpixel):
        return simulation(structures=[em.Structure(geometry=block, medium=medium)],
                          sources=[dipole], monitors=[monitor], subpixel=subpixel)

    for name, medium in media.items():
        for subpixel in (True, False):
            yield pytest.param(lambda m=medium, s=subpixel: filled(m, s), id=f"{name}, {subpixel}")

    def varying(method):
        rng = np.random.default_rng(6)
        at = {"x": [-0.3, 0, 0.3], "y": [-0.2, 0.2], "z": [-0.3, 0.1]}
        eps, sigma = (em.SpatialDataArray(rng.random((3, 2, 2)), coords=at) for _ in range(2))
        return filled(em.CustomMedium(permittivity=1 + eps, conductivity=sigma / 100,
                                      interp_method=method), False)

    for method in ("nearest", "linear"):
        yield pytest.param(lambda method=method: varying(method), id=f"varying, {method}")
    yield pytest.param(lambda: simulation(
        sources=[custom_current(em, np.random.default_rng(7))], monitors=[monitor]),
        id="given currents")
    for axis in range(3):
        for name, angles in (("straight", {"pol_angle": 0.6, "direction": "-"}), ("tilted", {
                "pol_angle": 0.2, "direction": "+", "angle_theta": 0.3, "angle_phi": 0.4})):
            source = em.TFSF(size=(1, 1, 1), injection_axis=axis, source_time=PULSE, **angles)
            yield pytest.param(lambda source=source: simulation(
                size=(2, 2, 2), grid_spec=em.GridSpec.uniform(dl=0.05), monitors=[monitor],
                sources=[source], structures=[em.Structure(
                    geometry=em.Sphere(radius=0.3), medium=em.Medium(permittivity=4))]),
                id=f"box of waves, {name} along {'xyz'[axis]}")


@pytest.mark.parametrize("make", scenes())
def test_the_solver_is_given_the_same_scene(quiet_tidy3d, make, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    sim = make()
    own, other = (scene_arrays(s, tmp_path) for s in (sim, to_tidy3d(sim)))
    assert set(own) == set(other)
    for key, got in own.items():
        want = other[key]
        assert got.shape == want.shape and got.dtype == want.dtype, key
        if key.endswith(("_column_origin", "_column_drive")):
            continue               # the phase of the wave, which starts half a cell apart
        if got.dtype.kind in "fc":
            assert deviation(got, want) < 1e-11, key
        else:
            assert np.array_equal(got, want), key
