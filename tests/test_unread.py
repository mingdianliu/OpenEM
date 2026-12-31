# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Settings that were once passed over without a word are refused, reported or acted on."""
import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

from openem import scene                       # noqa: E402
from openem.scene import modes, unread         # noqa: E402

F0 = 2e14
PULSE = td.GaussianPulse(freq0=F0, fwidth=2e13)
BLOCK = td.Box(center=(-0.05, 0, 0), size=(0.31, 0.33, 0.3))


def simulation(medium=td.Medium(permittivity=4), **changes):
    fields = dict(
        size=(1.2, 1.2, 1.2), grid_spec=td.GridSpec.uniform(dl=0.05), run_time=1e-13,
        structures=[td.Structure(geometry=BLOCK, medium=medium)],
        sources=[td.PointDipole(center=(-0.4, 0, 0), polarization="Ez", source_time=PULSE)],
        monitors=[td.FluxMonitor(center=(0.4, 0, 0), size=(0, 0.5, 0.5), freqs=[F0], name="m")],
        boundary_spec=td.BoundarySpec.all_sides(td.PML()), subpixel=False)
    return td.Simulation(**{**fields, **changes})


def oblique(**changes):
    wave = td.PlaneWave(center=(0, 0, -0.4), size=(td.inf, td.inf, 0), direction="+",
                        source_time=PULSE, **changes)
    return simulation(
        sources=[wave], monitors=[],
        boundary_spec=td.BoundarySpec(x=td.Boundary.periodic(), y=td.Boundary.periodic(),
                                      z=td.Boundary.pml()))


def test_internal_absorbers_are_taken():
    plane = td.InternalAbsorber(center=(0.3, 0, 0), size=(0, 0.6, 0.6), direction="-",
                                boundary_spec=td.ABCBoundary(permittivity=1))
    (one,) = scene.from_simulation(simulation(internal_absorbers=[plane])).one_way
    assert one.axis == 0 and one.way == -1


def test_a_fixed_angle_is_taken():
    assert scene.from_simulation(oblique(angular_spec=td.FixedAngleSpec())).tilt is None
    assert scene.from_simulation(oblique(angle_theta=0.3, angular_spec=td.FixedAngleSpec())).tilt


@pytest.mark.parametrize("spec, column", [(td.FixedAngleSpec(), False),
                                          (td.FixedInPlaneKSpec(), True)])
def test_a_box_goes_by_its_angular_spec(spec, column):
    box = td.TFSF(size=(0.7, 0.7, 0.7), injection_axis=2, direction="+", source_time=PULSE,
                  angle_theta=0.3, angular_spec=spec)
    source = scene.from_simulation(simulation(sources=[box], monitors=[])).tfsf_sources[0]
    assert (source.column is not None) == column and (source.k_hat is None) == column


def test_a_lossy_metal_without_surface_impedance_is_refused():
    metal = td.LossyMetalMedium(conductivity=58, frequency_range=(1e14, 3e14))
    with pytest.raises(NotImplementedError, match="lossy_metal=Staircasing"):
        scene.from_simulation(simulation(
            metal, subpixel=td.SubpixelSpec(lossy_metal=td.Staircasing())))


def test_a_penetrable_metal_is_a_conductive_medium():
    metal = td.LossyMetalMedium(conductivity=0.02, frequency_range=(1e14, 3e14), penetrable=True)
    got = scene.from_simulation(simulation(metal))
    want = scene.from_simulation(simulation(td.Medium(permittivity=1, conductivity=0.02)))
    assert got.pec_ex is None and got.sigma_ex.max() == pytest.approx(2e4)
    for name in ("eps_ex", "eps_ey", "eps_ez", "sigma_ex", "sigma_ey", "sigma_ez"):
        np.testing.assert_array_equal(getattr(got, name), getattr(want, name))


def test_settings_of_numerics_are_reported_once(capsys):
    unread._SAID.clear()
    for _ in range(2):
        scene.from_simulation(simulation(precision="double"))
    assert capsys.readouterr().out.count("precision='double'") == 1


@pytest.mark.parametrize("subpixel", [False, True])
def test_a_lumped_resistor_is_a_conductivity(subpixel):
    """Its sheet reduces to a medium whose only pole is a pure conductivity."""
    lumped = td.LumpedResistor(center=(0, 0.4, 0), size=(0.2, 0, 0.2), voltage_axis=2,
                               resistance=50, name="r")
    sc = scene.from_simulation(simulation(lumped_elements=[lumped], subpixel=subpixel))
    assert not sc.any_dispersion
    i, j, k = np.nonzero(sc.sigma_ez > 1)       # in S/m; the rest is rounding
    dx, dy, dz = (axis.dl for axis in sc.grid.axes)
    # layers in series along z, the edges of a layer in parallel
    layers = [np.sum((sc.sigma_ez[i, j, k] * dx[i] * dy[j])[k == n]) / dz[n] for n in np.unique(k)]
    assert np.sum(1 / np.array(layers)) == pytest.approx(50, rel=1e-3)


def guide(monitor, conductivity=0.002):
    core = td.Structure(geometry=td.Box(size=(td.inf, 0.5, 0.22)),
                        medium=td.Medium(permittivity=12, conductivity=conductivity))
    return simulation(size=(1, 2, 1.6), structures=[core], monitors=[monitor])


def mode_monitor(**changes):
    return td.ModeMonitor(size=(0, 1.6, 1.2), freqs=[0.95 * F0, F0, 1.05 * F0], name="a", **changes)


def test_modes_solved_at_fewer_frequencies_come_back_at_all():
    spec = td.ModeSpec(num_modes=1, sort_spec=td.ModeSortSpec(track_freq="central"),
                       interp_spec=td.ModeInterpSpec.uniform(num_points=2, reduce_data=True))
    monitor = mode_monitor(mode_spec=spec)
    index = modes.mode_solver_data(guide(monitor), monitor).n_complex
    assert index.shape == (3, 1) and np.all(np.diff(index.real.values[:, 0]) > 0)


def test_a_mode_measures_itself_as_one_in_either_product():
    monitor = mode_monitor()
    data = modes.mode_solver_data(guide(monitor, conductivity=0), monitor)
    names = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
    field = td.FieldData(
        monitor=modes.plane_monitor(monitor), grid_expanded=data.grid_expanded,
        symmetry=data.symmetry, symmetry_center=data.symmetry_center,
        **{n: td.ScalarFieldDataArray(getattr(data, n).isel(mode_index=0, drop=True)) for n in names})
    usual, other = (modes.amplitudes(data, field, conjugate=c) for c in (True, False))
    # the profiles carry a correction for the grid that a recorded field does not need: 2 % here
    np.testing.assert_allclose(usual["+"], 1, atol=3e-2)
    for direction in "+-":
        np.testing.assert_allclose(other[direction], usual[direction], atol=1e-3)


@pytest.mark.parametrize("direction", ["+", "-"])
def test_mode_profiles_are_kept_when_asked_for(direction):
    monitor = mode_monitor(store_fields_direction=direction)
    sim = guide(monitor)
    data = modes.mode_solver_data(sim, monitor)
    kept = modes.stored_profiles(sim, monitor, data)
    assert kept["Ey"].shape == data.Ey.shape
    sign = 1 if direction == "+" else -1
    power = np.real(kept["Ey"] * np.conj(kept["Hz"])).sum() - np.real(kept["Ez"] * np.conj(kept["Hy"])).sum()
    assert np.sign(float(power)) == sign
    assert modes.stored_profiles(sim, mode_monitor(), data) == {}
