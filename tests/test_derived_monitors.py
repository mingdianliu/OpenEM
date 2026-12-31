# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Monitors whose data are worked out from recorded fields: beams, clouds of points, media, dipole
emission, and the power out of a box in time."""
import numpy as np
import pytest

td = pytest.importorskip("tidy3d")
td.config.logging.level = "ERROR"

import openem  # noqa: E402
from openem.cpml import C_0, MU_0  # noqa: E402

F0 = 2.0e14
PULSE = td.GaussianPulse(freq0=F0, fwidth=3e13)


@pytest.fixture(autouse=True)
def _on_the_cpu(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")


def simulation(size, dl, **kw):
    kw.setdefault("boundary_spec", td.BoundarySpec.all_sides(td.PML(num_layers=8)))
    kw.setdefault("run_time", 1.2e-13)
    return td.Simulation(size=size, grid_spec=td.GridSpec.uniform(dl), **kw)


def cloud(at):
    at = np.asarray(at, dtype=float)
    return td.PointDataArray(at, coords={"index": np.arange(len(at)), "axis": [0, 1, 2]})


BEAMS = {
    "Gaussian": dict(waist_radius=1.3, waist_distance=1.0),
    "AstigmaticGaussian": dict(waist_sizes=(1.2, 1.6), waist_distances=(1.0, -0.5)),
    "ThinLens": dict(numerical_aperture=0.5, waist_distance=0.6)}


@pytest.mark.parametrize("kind", list(BEAMS))
@pytest.mark.parametrize("way", ["+", "-"])
def test_a_beam_is_found_in_its_own_field(kind, way):
    """The monitor stands ahead of the source and asks for the beam as it is there."""
    ahead = 0.8 if way == "+" else -0.8
    angles = dict(angle_theta=0.15, angle_phi=0.3, pol_angle=0.4)
    source = getattr(td, kind + "Beam")(center=(0, 0, -ahead / 2), size=(td.inf, td.inf, 0),
                                        source_time=PULSE, direction=way, **angles, **BEAMS[kind])
    # the same beam seen from a point of its axis further on
    k_hat = np.array(source._dir_vector)
    step = ahead / k_hat[2]
    onward = 1.0 if way == "+" else -1.0
    names = [n for n in ("waist_distance", "waist_distances") if n in BEAMS[kind]]
    moved = {n: tuple(np.atleast_1d(BEAMS[kind][n]) + onward * step) for n in names}
    moved = {n: v[0] if n == "waist_distance" else v for n, v in moved.items()}
    center = np.array(source.center) + step * k_hat
    monitor = getattr(td, kind + "OverlapMonitor")(
        center=tuple(center), size=(td.inf, td.inf, 0), freqs=[F0], name="b",
        store_fields_direction="+", **angles, **{**BEAMS[kind], **moved})
    sim = simulation((7, 7, 2.2), 0.1, sources=[source], monitors=[
        monitor, td.FluxMonitor(center=tuple(center), size=(td.inf, td.inf, 0), freqs=[F0], name="f")])
    data = openem.run(sim)
    amps = data["b"].amps
    share = {d: float(np.abs(amps.sel(direction=d).values).item()) ** 2 for d in "+-"}
    assert share[way] == pytest.approx(abs(float(data["f"].flux.values[0])), rel=0.02)
    assert share["-" if way == "+" else "+"] < 1e-3
    # A Gaussian beam has no phase at its centre, so that of the amplitude is the way between the two
    # centres less what a beam loses round its waist; the beam of a lens has none at its focus.
    k, late = 2 * np.pi * F0 / C_0 * 1e-6, 0.0
    if kind != "ThinLens":
        waists = np.broadcast_to(BEAMS[kind].get("waist_sizes", BEAMS[kind].get("waist_radius")), 2)
        away = onward * np.broadcast_to(BEAMS[kind][names[0]], 2)
        length = k * waists ** 2 / 2
        late = k * step - 0.5 * np.sum(np.arctan((away + step) / length) - np.arctan(away / length))
    assert abs(np.angle(amps.sel(direction=way).values.item() * np.exp(-1j * late))) < 0.03
    assert data["b"].Ex.sizes["f"] == 1


def test_the_field_at_scattered_points():
    """Two clouds of one simulation: the points of a cloud lie far apart, and the field there is
    that of an ordinary monitor at each of them. D is E times the permittivity."""
    rng = np.random.default_rng(3)
    at = np.concatenate([rng.uniform(-0.2, 0.2, (12, 3)) + [0.5, 0.5, 0.5],
                         rng.uniform(-0.2, 0.2, (12, 3)) - [0.5, 0.5, 0.4]])
    probes = [td.FieldMonitor(center=tuple(p), size=(0, 0, 0), freqs=[F0, 1.1 * F0], name=f"p{i}",
                              colocate=False) for i, p in enumerate(at[::6])]
    names = ("Ex", "Hz", "Dx")
    sim = simulation((2, 2, 2), 0.05, medium=td.Medium(permittivity=2.0),
                     sources=[td.PointDipole(polarization="Ex", source_time=PULSE)],
                     monitors=[td.PointCloudFieldMonitor(points=cloud(at), fields=names, name="c",
                                                         freqs=[F0, 1.1 * F0]),
                               td.PointCloudPermittivityMonitor(points=cloud(at), freqs=[F0],
                                                                name="e")])
    data = openem.run(sim)
    from openem.scene import derived
    assert len(derived.boxes(sim, "c", at)) > 1
    assert np.allclose(data["e"].eps_yy.values, 2.0)
    assert np.allclose(data["c"].Dx.values, 2.0 * data["c"].Ex.values, rtol=1e-6)
    # against the whole volume, interpolated the same way
    whole = openem.run(sim.updated_copy(monitors=[td.FieldMonitor(
        size=(1.8, 1.8, 1.8), freqs=[F0, 1.1 * F0], name="v", fields=("Ex", "Hz"), colocate=False)]))
    for name in ("Ex", "Hz"):
        field = getattr(whole["v"], name)
        for i, p in enumerate(at):
            want = field.interp(x=p[0], y=p[1], z=p[2]).values
            got = getattr(data["c"], name).values[i]
            assert np.abs(got - want).max() < 1e-4 * np.abs(want).max()
    assert probes                                        # kept for the message of a failure


def test_points_at_the_end_of_a_period():
    """Between the last place of a component and the end of the period lies the first one of the
    next period."""
    at = [[0.0, 0.0, 0.3], [0.349, 0.0, 0.3], [-0.349, -0.349, 0.3]]
    sides = td.Boundary.periodic()
    sim = simulation((0.7, 0.7, 2.0), 0.05, sources=[td.PlaneWave(
        size=(td.inf, td.inf, 0), center=(0, 0, -0.5), source_time=PULSE, direction="+")],
        boundary_spec=td.BoundarySpec(x=sides, y=sides, z=td.Boundary.pml()),
        monitors=[td.PointCloudFieldMonitor(points=cloud(at), fields=("Ex",), name="c", freqs=[F0])])
    e = openem.run(sim)["c"].Ex.values[:, 0]
    assert np.abs(e - e[0]).max() < 1e-5 * abs(e[0]) and abs(e[0]) > 1


def test_media_at_the_places_of_the_components():
    sim = simulation((1.0, 1.0, 1.0), 0.05, sources=[td.PointDipole(polarization="Ex",
                                                                     source_time=PULSE)],
                     run_time=1e-15,
                     structures=[td.Structure(geometry=td.Box(center=(0.3, 0, 0), size=(0.2, 1, 1)),
                                              medium=td.Medium(permittivity=3.0, conductivity=0.1)),
                                 td.Structure(geometry=td.Box(center=(-0.3, 0, 0), size=(0.2, 1, 1)),
                                              medium=td.PMC)],
                     monitors=[td.MediumMonitor(size=(0.8, 0.4, 0), freqs=[F0, 1.2 * F0], name="m"),
                               td.PermittivityMonitor(size=(0.8, 0.4, 0), freqs=[F0, 1.2 * F0],
                                                      name="e"),
                               td.PermittivityMonitor(size=(0.8, 0.4, 0), freqs=[F0], name="thin",
                                                      interval_space=(3, 2, 1))])
    data = openem.run(sim)
    for a in ("xx", "yy", "zz"):
        assert np.array_equal(getattr(data["m"], "eps_" + a).values,
                              getattr(data["e"], "eps_" + a).values)
    mu = data["m"].mu_yy
    assert np.all(mu.sel(x=-0.3, method="nearest").values == -1e8)
    assert np.all(mu.sel(x=0.1, method="nearest").values == 1)
    full, thin = data["e"].eps_zz, data["thin"].eps_zz
    assert np.array_equal(thin.x.values[:-1], full.x.values[::3][:thin.x.size - 1])
    assert np.array_equal(thin.isel(f=0).values, full.isel(f=0).sel(x=thin.x, y=thin.y).values)


@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_emission_of_a_dipole_in_a_bare_medium(theta):
    """The power that a dipole sends out, from the plane waves of all directions, is Larmor's."""
    index, phi, pol = 1.5, 0.4, 0.3
    wave = td.TFSF(size=(0.8, 0.8, 0.8), source_time=PULSE, direction="-", angle_theta=theta,
                   angle_phi=phi, pol_angle=pol, injection_axis=2,
                   angular_spec=td.FixedAngleSpec())
    at = [[0, 0, 0], [0.1, -0.13, 0.2], [0.15, 0.1, -0.1]]
    monitor = td.DipoleEmissionMonitor(points=cloud(at), freqs=[0.95 * F0, F0], name="u",
                                       position_weights=[1.0, 2.0, 0.5], store_position_indexes=(1,))
    sim = simulation((1.6, 1.6, 1.6), 0.04, sources=[wave], monitors=[monitor],
                     medium=td.Medium(permittivity=index ** 2))
    data = openem.run(sim)["u"]
    freqs = np.array([0.95 * F0, F0])
    total = index * (2 * np.pi * freqs) ** 4 * MU_0 / (12 * np.pi * C_0) * 1e-12
    along = np.array(wave._pol_vector)                       # sin^2 of the angle to the dipole
    want = total / (8 * np.pi / 3) * along[:, None] ** 2
    got = data.radiation_intensity.values
    assert np.abs(got[:, 1] - 3.5 * want[:, 1]).max() < 0.02 * 3.5 * want[:, 1].max()
    if theta == 0.0:
        assert np.abs(got - 3.5 * want).max() < 0.02 * 3.5 * want.max()
    one = data.radiation_intensity_at_positions
    assert list(one.index.values) == [1] and np.abs(one.values[0, :, 1] - want[:, 1]).max() < 0.02 * want.max()


def test_thin_lens_of_an_own_object_and_of_tidy3d():
    """The two ways of working out the field of a lens agree, at an angle, with a shifted focus and
    a pupil that is lit unevenly."""
    from types import SimpleNamespace
    from openem.scene import beams
    for direction in "+-":
        for axis in (2, 1):
            size = [6.0, 6.0, 6.0]
            size[axis] = 0.0
            lens = td.ThinLensProfile(
                center=(0.1, 0, 0.2), size=size, resolution=10, freqs=[F0], numerical_aperture=0.7,
                waist_distance=0.8, fill_lens=False, lens_diameter=2.0, beam_diameter=1.5,
                lens_offset=(0.2, -0.3), angle_theta=0.2, angle_phi=0.5, pol_angle=0.6,
                direction=direction, num_plane_waves=101)
            at = [np.linspace(-1.5, 1.5, 7), np.linspace(-1, 2, 7), np.linspace(-1, 1, 6)]
            at[axis] = np.array([float(lens.center[axis])])
            theirs = lens._beam_fields_on_component_grid(
                **{a: v.astype(complex) for a, v in zip("xyz", at)}, background_n=np.array([1.3]))
            own = SimpleNamespace(**{k: getattr(lens, k) for k in (
                "center", "size", "numerical_aperture", "waist_distance", "fill_lens",
                "lens_diameter", "beam_diameter", "lens_offset", "num_plane_waves", "angle_theta",
                "angle_phi", "pol_angle", "direction")})
            ours = beams.thin_lens_field(own, 1.3, F0, *at, direction=direction)
            a = np.stack([np.asarray(theirs[c]).reshape(ours["Ex"].shape) for c in ("Ex", "Ey", "Ez")])
            b = np.stack([ours[c] for c in ("Ex", "Ey", "Ez")])
            ratio = np.vdot(b, a) / np.vdot(b, b)
            assert np.abs(a - ratio * b).max() < 5e-3 * np.abs(a).max(), (direction, axis)


def test_power_out_of_a_box_in_time():
    """Of a box around the source it is the sum over the six faces, and its integral over time the
    one over frequencies; a face that is left out is missing."""
    box = dict(size=(0.8, 0.8, 0.8))
    faces = [td.FluxTimeMonitor(center=tuple(0.4 * s if a == b else 0.0 for b in range(3)),
                                size=tuple(0.0 if a == b else 0.8 for b in range(3)),
                                normal_dir="+" if s > 0 else "-", name=f"{'xyz'[a]}{'+' if s > 0 else '-'}")
             for a in range(3) for s in (1, -1)]
    sim = simulation((1.6, 1.6, 1.6), 0.05, sources=[td.PointDipole(polarization="Ez",
                                                                    source_time=PULSE)],
                     monitors=[*faces, td.FluxTimeMonitor(**box, name="all"),
                               td.FluxTimeMonitor(**box, name="open", exclude_surfaces=("z+", "x-"))])
    data = openem.run(sim)
    parts = {f.name: data[f.name].flux.values for f in faces}
    assert np.allclose(data["all"].flux.values, sum(parts.values()), atol=1e-6 * data["all"].flux.max())
    assert np.allclose(data["open"].flux.values, sum(v for k, v in parts.items() if k not in ("z+", "x-")),
                       atol=1e-6 * data["all"].flux.max())
    assert data["all"].flux.values.sum() > 0
