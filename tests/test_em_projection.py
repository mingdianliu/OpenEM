# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The field at a distance for simulations made of :mod:`openem.em`: the exact field of a dipole on
the faces of a box, projected, against the exact field of the dipole there, and against the client's
projector."""

import numpy as np
import pytest
from scipy import special

pytest.importorskip("xarray")

import openem.em as em
from openem.scene import projection

try:
    import tidy3d
    LIBRARIES = (em, tidy3d)
except ImportError:
    LIBRARIES = (em,)

F0 = 2e14
INDEX = 1.5
K, ETA = 2 * np.pi * F0 / em.C_0 * INDEX, em.ETA_0 / INDEX
AT, MOMENT = (0.1, -0.05, 0.15), (1, 0.5j, 2)
BOX = dict(center=(0, 0, 0), size=(1, 1.2, 1.4), freqs=[F0], name="far")


def dipole(points) -> tuple:
    """E and H of a current element ``MOMENT`` (A um) at ``AT``."""
    away = np.asarray(points) - AT
    r = np.linalg.norm(away, axis=-1)[..., None]
    n, u = away / r, 1 / (K * r)
    p = np.array(MOMENT, dtype=complex)
    green = np.exp(1j * K * r) / (4 * np.pi * r)
    e = (
        1j
        * K
        * ETA
        * green
        * ((1 + 1j * u - u**2) * p + (-1 - 3j * u + 3 * u**2) * n * np.sum(n * p, axis=-1, keepdims=True))
    )
    return e, (1j * K - 1 / r) * green * np.cross(n, np.broadcast_to(p, n.shape))


def simulation(lib):
    return lib.Simulation(
        size=(2, 2, 2),
        medium=lib.Medium(permittivity=INDEX**2),
        grid_spec=lib.GridSpec.uniform(dl=0.02),
        run_time=1e-13,
        sources=[lib.PointDipole(polarization="Ez", source_time=lib.GaussianPulse(freq0=F0, fwidth=2e13))],
    )


def projected(lib, monitor, sim=None, field=dipole):
    """What a run returns for ``monitor`` when the recorded fields are those of the dipole."""
    sim = sim or simulation(lib)
    faces, data = projection.surface_monitors(monitor, sim), []
    for face, _, _ in faces:
        at = projection.colocation_points(sim, face)
        at = {a: c[:1] if sim.size["xyz".index(a)] == 0 else c for a, c in at.items()}
        fields = field(np.stack(np.meshgrid(*at.values(), indexing="ij"), axis=-1))
        named = {
            f"{f}{a}": lib.ScalarFieldDataArray(values[..., i, None], coords={**at, "f": [F0]})
            for f, values in zip("EH", fields)
            for i, a in enumerate("xyz")
        }
        extra = (
            {}
            if lib is em
            else dict(symmetry=(0, 0, 0), symmetry_center=(0, 0, 0), grid_expanded=sim.discretize(face))
        )
        data.append(lib.FieldData(monitor=face, **extra, **named))
    return projection.project(sim, monitor, faces, data)


def monitors(lib, far, theta=(0, 0.3, 1.0, 2.0)):
    """One of each kind, at a distance of a few wavelengths."""
    common = {**BOX, "far_field_approx": far}
    yield lib.FieldProjectionAngleMonitor(theta=list(theta), phi=[0, 0.5, 4.0], proj_distance=3, **common)
    for axis, distance in ((0, 5), (1, -5), (2, 5)):
        yield lib.FieldProjectionCartesianMonitor(
            x=[-2, 0, 3], y=[-1, 1.5], proj_axis=axis, proj_distance=distance, **common
        )
        yield lib.FieldProjectionKSpaceMonitor(
            ux=[-0.5, 0, 0.8], uy=[0, 0.3, 0.9], proj_axis=axis, proj_distance=3, **common
        )


def points_of(monitor) -> np.ndarray:
    _, r, theta, phi = monitor.observation
    return r[..., None] * np.stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=-1
    )


def test_the_field_near_a_box_is_that_of_the_dipole_in_it():
    for monitor in monitors(em, far=False):
        got = projected(em, monitor).fields_cartesian
        for field, exact in zip("EH", dipole(points_of(monitor))):
            goes = np.isfinite(exact)
            for i, a in enumerate("xyz"):
                off = np.abs(got[field + a].values[..., 0] - exact[..., i])[goes[..., i]]
                assert off.max() < 3e-3 * np.abs(exact[goes]).max(), (type(monitor).__name__, field + a)
            assert np.all(np.isnan(got[field + "x"].values[..., 0]) == ~goes[..., 0])


def test_the_far_field_of_a_dipole():
    theta, phi = np.linspace(0, np.pi, 61), np.linspace(0, 2 * np.pi, 73)
    monitor = em.DirectivityMonitor(theta=theta, phi=phi, **BOX)
    data = projected(em, monitor)
    exact = dipole(points_of(monitor))[0]
    got = data.fields_cartesian
    for i, a in enumerate("xyz"):
        assert np.abs(got["E" + a].values[..., 0] - exact[..., i]).max() < 3e-3 * np.abs(exact).max()
    # |I l|^2 eta k^2 / (12 pi) is the power that an element of current radiates
    power = np.sum(np.abs(MOMENT) ** 2) * ETA * K**2 / (12 * np.pi)
    assert float(data.flux[0]) == pytest.approx(power, rel=3e-3)
    assert float(data.flux_from_projected_fields()[0]) == pytest.approx(power, rel=5e-3)
    n = points_of(monitor) / 1e6
    p = np.array(MOMENT, dtype=complex)
    pattern = 1.5 * np.sum(np.abs(np.cross(n, p)) ** 2, axis=-1) / np.sum(np.abs(p) ** 2)
    np.testing.assert_allclose(data.directivity.values[..., 0], pattern, atol=1e-2)
    both = data.partial_directivity(pol_basis="circular")
    np.testing.assert_allclose((both.Dleft + both.Dright).values, data.directivity.values, rtol=1e-12)
    near = data.renormalize_fields(1e5)
    np.testing.assert_allclose(near.power.values, 100 * data.power.values, rtol=1e-12)
    assert near.Etheta.r.values == [1e5]


def test_handedness():
    """A dipole that turns from x to y radiates right-handed waves along +z, left-handed ones along
    -z, and linear ones across."""
    global MOMENT
    kept, MOMENT = MOMENT, (1, 1j, 0)  # cos(wt) x + sin(wt) y
    try:
        data = projected(em, em.DirectivityMonitor(theta=[0, np.pi / 2, np.pi], phi=[0.0], **BOX))
    finally:
        MOMENT = kept
    right, left = (np.abs(v.values.squeeze()) for v in (data.right_polarization, data.left_polarization))
    assert left[0] < 1e-2 * right[0] and right[2] < 1e-2 * left[2]
    ratio = data.axial_ratio.values.squeeze()
    assert ratio[0] < 1.03 and ratio[2] < 1.03 and ratio[1] > 50


def test_what_a_projection_refuses():
    angle = dict(theta=[0.0], phi=[0.0])
    with pytest.raises(ValueError, match="window_size is for a plane"):
        em.FieldProjectionAngleMonitor(window_size=(0.1, 0), **angle, **BOX)
    with pytest.raises(ValueError, match="between -1 and 1"):
        em.FieldProjectionKSpaceMonitor(ux=[1.1], uy=[0], proj_axis=2, **BOX)
    with pytest.raises(NotImplementedError, match="set proj_distance in the monitor"):
        projected(
            em, em.FieldProjectionAngleMonitor(far_field_approx=False, proj_distance=3, **angle, **BOX)
        ).renormalize_fields(5)
    flat = simulation(em).updated_copy(size=(0, 2, 0))
    with pytest.raises(NotImplementedError, match="plane waves"):
        projection.project(flat, em.FieldProjectionAngleMonitor(**angle, **BOX), [], [])


def line(points) -> tuple:
    """E and H of a line along y of current elements ``MOMENT`` (A) through ``AT``, from its vector
    potential by differences."""
    from scipy.special import hankel1

    p, step = np.array(MOMENT, dtype=complex), 1e-3
    points = np.asarray(points, dtype=float)

    def potential(at):
        away = (at - AT)[..., [0, 2]]
        return 0.25j * hankel1(0, K * np.linalg.norm(away, axis=-1))[..., None] * p

    unit = np.eye(3) * step

    def divergence(at):
        return sum((potential(at + unit[a]) - potential(at - unit[a]))[..., a] for a in range(3)) / (2 * step)

    e = 1j * K * ETA * (potential(points) + np.stack([
        divergence(points + unit[a]) - divergence(points - unit[a]) for a in range(3)], axis=-1) / (2 * step * K ** 2))
    slope = [(potential(points + unit[a]) - potential(points - unit[a])) / (2 * step) for a in range(3)]
    return e, np.stack([slope[1][..., 2] - slope[2][..., 1], slope[2][..., 0] - slope[0][..., 2],
                        slope[0][..., 1] - slope[1][..., 0]], axis=-1)


def test_cylindrical_waves():
    """A simulation without a size along y: at 3 um the exact field, far away the asymptotic one, and
    the client's of it."""
    def flat(lib):
        return simulation(lib).updated_copy(size=(2, 0, 2))

    box = {**BOX, "size": (1, em.inf, 1.4)}
    theta = [0.3, 1.0, 2.0]
    for far, distance in ((False, 3.0), (True, 3e4)):
        out = []
        for lib in LIBRARIES if far else (em,):               # the client has the far one only
            monitor = lib.FieldProjectionAngleMonitor(theta=theta, phi=[0, np.pi], proj_distance=distance,
                                                      far_field_approx=far, **box)
            out.append(projected(lib, monitor, flat(lib), line))
            if lib is em:
                at = points_of(monitor)
        want = line(at)
        th, ph = np.meshgrid(theta, [0, np.pi], indexing="ij")
        basis = {"theta": np.stack([np.cos(th) * np.cos(ph), 0 * th, -np.sin(th)], -1),
                 "phi": np.stack([-np.sin(ph), np.cos(ph), 0 * ph], -1)}
        for field, exact, scale in zip("EH", want, (1.0, 1.0 / ETA)):
            size = scale * np.abs(want[0]).max()
            for name, unit in basis.items():
                ref = np.sum(exact.reshape(*th.shape, 3) * unit, axis=-1)
                for result, off in zip(out, (0.003, 0.05)):
                    got = getattr(result, field + name).values.reshape(th.shape)
                    assert np.abs(got - ref).max() < off * size, (far, field, name)


def scattered(points, radius=0.3) -> tuple:
    """E and H that a conducting cylinder along z sends back of a wave of 1 V/um towards +x with its electric
    field along z."""
    n = np.arange(-20, 21)
    x, y = points[..., 0, None], points[..., 1, None]
    r, turn = np.hypot(x, y), np.exp(1j * n * np.arctan2(y, x))
    part = -(1j ** n) * special.jv(n, K * radius) / special.hankel1(n, K * radius) * turn
    ez = np.sum(part * special.hankel1(n, K * r), axis=-1)
    # i k eta H = curl E
    around = -np.sum(part * K * special.h1vp(n, K * r), axis=-1) / (1j * K * ETA)
    out = np.sum(1j * n * part * special.hankel1(n, K * r), axis=-1) / (1j * K * ETA * r[..., 0])
    c, s, none = (x / r)[..., 0], (y / r)[..., 0], 0 * ez
    return np.stack([none, none, ez], -1), np.stack([out * c - around * s, out * s + around * c, none], -1)


def test_the_scattering_width_of_a_cylinder():
    """In a simulation without a size along z the radar cross section is a width, ``2 pi r |Es|^2 / |Ei|^2``,
    and the directivity the power per angle over its mean; both against the series of the cylinder."""
    phi, n, a = np.linspace(0, 2 * np.pi, 73), np.arange(-20, 21), K * 0.3
    flat = simulation(em).updated_copy(size=(2, 2, 0))
    box = {**BOX, "size": (1, 1.2, em.inf)}
    near, far = (projected(em, em.DirectivityMonitor(theta=[np.pi / 2], phi=phi, proj_distance=d, **box),
                           flat, scattered) for d in (1e4, 4e4))
    part = special.jv(n, a) / special.hankel1(n, a)
    want = 4 / K * np.abs(np.exp(1j * np.multiply.outer(phi, n)) @ part) ** 2
    lit = 1 / (2 * ETA)                                                    # W/um^2
    for data in (near, far):                                               # a width does not fall with r
        got = data.radar_cross_section.values[0, 0, :, 0] / lit
        np.testing.assert_allclose(got, want, rtol=0.01)
        np.testing.assert_allclose(data.directivity.values[0, 0, :, 0], want / want[:-1].mean(), rtol=0.01)
    assert near.flux.item() == pytest.approx(want[:-1].mean() * lit, rel=0.01)
    np.testing.assert_allclose(near.renormalize_fields(4e4).Etheta.values, far.Etheta.values, rtol=1e-6)
    with pytest.raises(NotImplementedError, match="FluxMonitor"):
        near.flux_from_projected_fields()


def test_the_client_projects_the_same():
    """The client thins the recorded fields to ten points per wavelength before it integrates, which
    leaves it up to 3 % from the exact field at these distances. The direction along z is left out:
    without the far-field approximation the client's components there do not follow phi."""
    td = pytest.importorskip("tidy3d")
    td.config.logging.level = "ERROR"
    for far in (True, False):
        for a, b in zip(monitors(em, far, (0.3, 1.0, 2.0)), monitors(td, far, (0.3, 1.0, 2.0))):
            ours, theirs = projected(em, a), projected(td, b)
            size = max(np.nanmax(np.abs(ours.Etheta.values)), np.nanmax(np.abs(ours.Ephi.values)))
            for name in ("Etheta", "Ephi", "Hphi", "Htheta"):
                x, y = getattr(ours, name), getattr(theirs, name)
                assert x.dims == y.dims
                scale = size if name[0] == "E" else size / ETA
                np.testing.assert_allclose(
                    x.values, y.values, atol=0.03 * scale, rtol=0, err_msg=f"{type(a)} {name}"
                )
    plane = dict(center=(0, 0, 0.5), size=(1.6, 1.4, 0), window_size=(0.4, 0.7), freqs=[F0], name="far")
    for sign in "+-":
        a, b = (
            projected(
                lib,
                lib.FieldProjectionKSpaceMonitor(
                    ux=[-0.5, 0, 0.8], uy=[0, 0.3], proj_axis=2, normal_dir=sign, **plane
                ),
            )
            for lib in (em, td)
        )
        size = np.nanmax(np.abs(a.Etheta.values))
        np.testing.assert_allclose(a.Etheta.values, b.Etheta.values, atol=0.03 * size, rtol=0)


def test_numbers_that_follow_from_a_projection():
    """The same fields give the same numbers in both libraries."""
    td = pytest.importorskip("tidy3d")
    td.config.logging.level = "ERROR"
    angles = dict(theta=np.linspace(0, np.pi, 21), phi=np.linspace(0, 2 * np.pi, 31))
    theirs = projected(td, td.DirectivityMonitor(**angles, **BOX))
    lines = [getattr(theirs, name) for name in projection.COMPONENTS]
    ours = em.DirectivityData(
        em.DirectivityMonitor(**angles, **BOX),
        *lines,
        medium=em.Medium(permittivity=INDEX**2),
        flux=theirs.flux,
    )

    def same(a, b, name):
        b = b.transpose(*a.dims)
        np.testing.assert_allclose(
            np.asarray(a.values), np.asarray(b.values), rtol=1e-9, atol=1e-25, err_msg=name
        )

    for name in (
        "power",
        "radar_cross_section",
        "directivity",
        "radiation_intensity",
        "left_polarization",
        "right_polarization",
        "axial_ratio",
        "radiated_power",
    ):
        same(getattr(ours, name), getattr(theirs, name), name)
    same(ours.flux_from_projected_fields(), theirs.flux_from_projected_fields(), "flux")
    fed = td.FreqDataArray([100.0], coords={"f": [F0]})
    same(ours.calc_gain(fed), theirs.calc_gain(fed), "gain")
    for tilt, basis in ((None, "linear"), (0.3, "linear"), (None, "circular")):
        for a, b in (
            (ours.partial_directivity(basis, tilt), theirs.partial_directivity(basis, tilt)),
            (ours.partial_radiation_intensity(basis, tilt), theirs.partial_radiation_intensity(basis, tilt)),
            (ours.calc_partial_gain(fed, basis, tilt), theirs.calc_partial_gain(fed, basis, tilt)),
        ):
            assert set(a.data_vars) == set(b.data_vars)
            for name in a.data_vars:
                same(a[name], b[name], name)
    for a, b in (
        (ours.fields_cartesian, theirs.fields_cartesian),
        (ours.fields_circular_polarization, theirs.fields_circular_polarization),
        (ours.fields_linear_polarization_tilted(0.3), theirs.fields_linear_polarization_tilted(0.3)),
    ):
        for name in a.data_vars:
            same(a[name], b[name], name)
    for axis, sign in ((0, 1), (1, -1), (2, 1)):  # across y the client counts the power towards -y
        flat = dict(x=np.linspace(-3, 3, 13), y=np.linspace(-2, 2, 9), proj_axis=axis, proj_distance=4, **BOX)
        theirs = projected(td, td.FieldProjectionCartesianMonitor(**flat))
        ours = em.FieldProjectionCartesianData(
            em.FieldProjectionCartesianMonitor(**flat),
            *(getattr(theirs, name) for name in projection.COMPONENTS),
            medium=em.Medium(permittivity=INDEX**2),
        )
        assert ours.flux.item() > 0
        assert ours.flux.item() == pytest.approx(sign * theirs.flux.item(), rel=1e-9)
