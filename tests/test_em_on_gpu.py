# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Whole runs of simulations made with :mod:`openem.em`, against exact answers (needs a GPU)."""

import numpy as np
import pytest

pytest.importorskip("cupy")
pytest.importorskip("xarray")
special = pytest.importorskip("scipy.special")

import openem  # noqa: E402
import openem.em as em  # noqa: E402


@pytest.fixture(autouse=True)
def _own_files(monkeypatch, tmp_path):
    from openem.nb import backend

    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)


def _through(structures, freqs, dl) -> em.SimulationData:
    """A wave along z with its field along x, through layers without an end in x and y: the flux and
    the field behind them. The middle is on a grid line: the domain is a trifle shorter than an even
    number of cells, because rounding above it would add a cell."""
    f0 = float(np.mean(freqs))
    reach = np.ceil(1.5 * em.C_0 / f0 / dl) * dl
    side = em.Boundary.periodic()
    behind = (0, 0, 0.7 * reach)
    return openem.run(
        em.Simulation(
            size=(2 * dl, 2 * dl, 2 * reach - 1e-6 * dl),
            run_time=60 / f0,
            structures=structures,
            grid_spec=em.GridSpec.uniform(dl=dl),
            boundary_spec=em.BoundarySpec(x=side, y=side, z=em.Boundary.pml()),
            sources=[
                em.PlaneWave(
                    center=(0, 0, -0.7 * reach),
                    size=(em.inf, em.inf, 0),
                    direction="+",
                    source_time=em.GaussianPulse(freq0=f0, fwidth=f0 / 5),
                )
            ],
            monitors=[
                em.FluxMonitor(name="flux", center=behind, size=(em.inf, em.inf, 0), freqs=freqs),
                em.FieldMonitor(name="field", center=behind, size=(0, 0, 0), freqs=freqs),
            ],
            shutoff=1e-7,
        ),
        verbose=False,
    )


def _transmitted(structures, freqs, dl) -> tuple[np.ndarray, np.ndarray]:
    """Power through the layers over that without them, and the two fields over the one without."""
    data, empty = (_through(s, freqs, dl) for s in (structures, []))
    power = data["flux"].flux.values / empty["flux"].flux.values
    alone = empty["field"].Ex.values.squeeze()
    return power, np.stack([getattr(data["field"], n).values.squeeze() / alone for n in ("Ex", "Ey")])


def _sheet(medium) -> em.Structure:
    return em.Structure(geometry=em.Box(size=(em.inf, em.inf, 0)), medium=medium)


def test_a_graphene_sheet():
    """A sheet with the surface conductivity s passes 1 / (1 + eta0 s / 2) of the field."""
    freqs = np.linspace(20e12, 40e12, 5)
    sheet = em.Graphene(mu_c=0.4, temp=300, gamma=0.004, scaling=6)
    power, field = _transmitted([_sheet(sheet.medium)], freqs, dl=0.2)
    exact = 1 / (1 + em.ETA_0 * sheet.numerical_conductivity(freqs) / 2)
    assert np.abs(exact[0]) ** 2 < 0.9
    np.testing.assert_allclose(field[0], exact, atol=5e-3)
    np.testing.assert_allclose(power, np.abs(exact) ** 2, atol=5e-3)


@pytest.mark.parametrize(
    "values",
    [
        dict(resistance=200),
        dict(resistance=100, inductance=5e-9),
        dict(inductance=5e-9),
        dict(resistance=100, inductance=5e-9, capacitance=1e-13),
        dict(resistance=300, inductance=5e-9, capacitance=2e-13, network_topology="parallel"),
    ],
    ids=["R", "RL", "L", "RLC", "R || L || C"],
)
def test_a_sheet_of_lumped_elements(values):
    """The same for squares of a network, one of which has the admittance of a square of the sheet."""
    freqs = np.linspace(4e9, 8e9, 5)
    network = em.RLCNetwork(**values)
    _, field = _transmitted([_sheet(em.Medium2D(ss=network._sheet(1.0), tt=em.Medium()))], freqs, dl=1e3)
    exact = 1 / (1 + em.ETA_0 * network._admittance(freqs) / 2)
    np.testing.assert_allclose(field[0], exact, atol=1e-2)


def _slab(n: float, thickness: float, freqs) -> np.ndarray:
    """The field behind a slab of the index ``n`` over that without it."""
    k = 2 * np.pi * freqs / em.C_0
    r = (1 - n) / (1 + n)
    phase = np.exp(1j * k * n * thickness)
    return (1 - r**2) * phase / (1 - (r * phase) ** 2) * np.exp(-1j * k * thickness)


@pytest.mark.parametrize("turn", ["about z", "about y"])
def test_a_turned_uniaxial_slab(turn):
    """Turned about the way of the wave, both waves of the crystal go through it; turned about y, a
    single one with ``1 / n^2 = cos^2 / no^2 + sin^2 / ne^2`` for the angle between the axis and z."""
    freqs, dl = np.linspace(1.8e14, 2.2e14, 5), 0.02
    ordinary, extraordinary, thickness, angle = 1.5, 2.0, 40 * dl, 0.6
    if turn == "about z":
        axis, first, last = 2, extraordinary, ordinary
    else:
        axis, first, last = 1, ordinary, extraordinary
    medium = em.FullyAnisotropicMedium.from_diagonal(
        xx=em.Medium(permittivity=first**2),
        yy=em.Medium(permittivity=ordinary**2),
        zz=em.Medium(permittivity=last**2),
        rotation=em.RotationAroundAxis(axis=axis, angle=angle),
    )
    # its faces lie in the middle of cells, so that as many lines are in it as it is thick
    slab = em.Structure(
        geometry=em.Box(center=(0, 0, dl / 2), size=(em.inf, em.inf, thickness)), medium=medium
    )
    _, field = _transmitted([slab], freqs, dl)
    if turn == "about z":
        along, across = (_slab(n, thickness, freqs) for n in (extraordinary, ordinary))
        exact = [
            np.cos(angle) ** 2 * along + np.sin(angle) ** 2 * across,
            np.sin(angle) * np.cos(angle) * (along - across),
        ]
        assert np.abs(exact[1]).min() > 0.2
    else:
        n = (np.cos(angle) ** 2 / ordinary**2 + np.sin(angle) ** 2 / extraordinary**2) ** -0.5
        exact = [_slab(n, thickness, freqs), np.zeros(5)]
    np.testing.assert_allclose(field, exact, atol=1e-2)


def test_the_far_field_of_a_dipole():
    """Its pattern is sin^2, 1.5 times the mean at the equator, and the power is what the box sees."""
    freqs = [2e14]
    theta, phi = np.linspace(0, np.pi, 37), np.linspace(0, 2 * np.pi, 25)
    box = dict(size=(1.6, 1.6, 1.6), freqs=freqs)
    data = openem.run(
        em.Simulation(
            size=(2.4, 2.4, 2.4),
            run_time=2e-13,
            grid_spec=em.GridSpec.uniform(dl=0.05),
            boundary_spec=em.BoundarySpec.all_sides(em.PML()),
            sources=[
                em.PointDipole(polarization="Ez", source_time=em.GaussianPulse(freq0=2e14, fwidth=4e13))
            ],
            monitors=[
                em.DirectivityMonitor(name="far", theta=theta, phi=phi, **box),
                em.FluxMonitor(name="near", **box),
            ],
        ),
        verbose=False,
    )
    far = data["far"]
    pattern = far.directivity.squeeze().transpose("theta", "phi").values
    np.testing.assert_allclose(pattern, 1.5 * np.sin(theta)[:, None] ** 2 * np.ones(phi.size), atol=0.03)
    power = far.power.squeeze().transpose("theta", "phi").values
    ring = np.trapezoid(power[:, :-1].mean(axis=1) * 2 * np.pi * np.sin(theta), theta)
    whole = ring * far.monitor.proj_distance**2
    assert whole == pytest.approx(float(data["near"].flux.values.squeeze()), rel=0.01)


def _ball(radius: float, times: int) -> em.TriangleMesh:
    """An icosahedron whose faces are cut into four ``times`` times, as large as the sphere."""
    g = (1 + 5**0.5) / 2
    points = np.array(
        [(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g)]
        + [(0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)]
    )
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2)]
    faces += [(10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5)]
    faces += [(2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    t = points[np.array(faces)]
    for _ in range(times):
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        t = np.concatenate(
            [np.stack(v, axis=1) for v in ((a, a + b, a + c), (a + b, b, b + c), (a + c, b + c, c))]
            + [np.stack([a + b, b + c, a + c], axis=1)]
        )
        t /= np.linalg.norm(t, axis=-1, keepdims=True)
    t /= np.linalg.norm(t, axis=-1, keepdims=True)
    volume = np.abs(np.sum(np.linalg.det(t))) / 6
    return em.TriangleMesh.from_triangles(t * radius * (4 * np.pi / 3 / volume) ** (1 / 3))


def _mie(n: float, radius: float, freqs) -> np.ndarray:
    """The scattering cross-section (um^2) of a sphere of the index ``n``."""
    x = 2 * np.pi * np.asarray(freqs) / em.C_0 * radius
    order = np.arange(1, 21)[:, None]

    def ricatti(z):
        j, y = special.spherical_jn(order, z), special.spherical_yn(order, z)
        dj, dy = (f(order, z, derivative=True) for f in (special.spherical_jn, special.spherical_yn))
        return z * j, j + z * dj, z * (j + 1j * y), j + 1j * y + z * (dj + 1j * dy)

    psi, dpsi, xi, dxi = ricatti(x)
    inner, dinner, _, _ = ricatti(n * x)
    a = (n * inner * dpsi - psi * dinner) / (n * inner * dxi - xi * dinner)
    b = (inner * dpsi - n * psi * dinner) / (inner * dxi - n * xi * dinner)
    return 2 * np.pi * (radius / x) ** 2 * np.sum((2 * order + 1) * (abs(a) ** 2 + abs(b) ** 2), axis=0)


def test_a_sphere_of_triangles_scatters_as_the_exact_one():
    freqs, radius, index = np.linspace(1.7e14, 2.3e14, 5), 0.5, 2.0

    def scattered(shape):
        return (
            openem.run(
                em.Simulation(
                    size=(2.2, 2.2, 2.2),
                    run_time=4e-13,
                    grid_spec=em.GridSpec.uniform(dl=0.025),
                    structures=[em.Structure(geometry=shape, medium=em.Medium(permittivity=index**2))],
                    boundary_spec=em.BoundarySpec.all_sides(em.PML()),
                    sources=[
                        em.TFSF(
                            size=(1.4, 1.4, 1.4),
                            injection_axis=2,
                            direction="+",
                            source_time=em.GaussianPulse(freq0=2e14, fwidth=4e13),
                        )
                    ],
                    monitors=[em.FluxMonitor(name="out", size=(1.8, 1.8, 1.8), freqs=freqs)],
                ),
                verbose=False,
            )["out"].flux.values
        )

    exact = _mie(index, radius, freqs)
    ball, sphere = scattered(_ball(radius, 3)), scattered(em.Sphere(radius=radius))
    np.testing.assert_allclose(ball, sphere, rtol=1e-2)
    np.testing.assert_allclose(ball, exact, rtol=2e-2)
