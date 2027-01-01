# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The media of :mod:`openem.em` beyond the plain ones: full tensors, sheets, graphene, media that
swing in time or vary in space. The first part holds them against formulas, the second against the
same objects of Tidy3D's client; the scenes made of them are compared in ``test_own_scenes.py``."""

import warnings

import numpy as np
import pytest

import openem.em as em
from openem.em import graphene
from openem.nb import backend

PULSE = em.GaussianPulse(freq0=2e14, fwidth=2e13)
F = np.array([1e14, 2e14, 3.3e14])


def simulation(**fields) -> em.Simulation:
    return em.Simulation(
        **{
            "size": (1, 1, 1),
            "run_time": 1e-13,
            "grid_spec": em.GridSpec.uniform(dl=0.1),
            "sources": [em.PointDipole(polarization="Ex", source_time=PULSE)],
            **fields,
        }
    )


def pattern(lib, low, high, seed, kind=float):
    values = np.random.default_rng(seed).uniform(low, high, (3, 2, 2)).astype(kind)
    return lib.SpatialDataArray(values, coords=dict(x=[0, 0.4, 1.0], y=[0, 0.7], z=[0, 1.0]))


# --- formulas --------------------------------------------------------------------------------


def test_a_turned_crystal():
    ordinary, extra = em.Medium(permittivity=2.25), em.Medium(permittivity=2.89, conductivity=0.02)
    turned = em.FullyAnisotropicMedium.from_diagonal(
        xx=ordinary, yy=ordinary, zz=extra, rotation=em.RotationAroundAxis(axis=1, angle=np.pi / 6)
    )
    # the optic axis goes from z towards x
    n = np.array([0.5, 0, np.sqrt(3) / 2])
    np.testing.assert_allclose(turned.permittivity, 2.25 * np.eye(3) + 0.64 * np.outer(n, n), atol=1e-15)
    np.testing.assert_allclose(turned.conductivity, 0.02 * np.outer(n, n), atol=1e-16)
    assert turned.eps_comp(0, 2, 2e14).real == pytest.approx(0.64 * 0.5 * np.sqrt(3) / 2)
    np.testing.assert_allclose(sorted(e.real for e in turned.eps_diagonal(None)), [2.25, 2.25, 2.89])
    assert turned.eps_model(None) == pytest.approx((2 * 2.25 + 2.89) / 3)


@pytest.mark.parametrize(
    "fields, message",
    [
        (dict(permittivity=[[2, 0.5, 0], [0.4, 2, 0], [0, 0, 1]]), "must be symmetric"),
        (dict(permittivity=[[2, 1.5, 0], [1.5, 2, 0], [0, 0, 1]]), "at least 1"),
        (
            dict(permittivity=[[2, 0.5, 0], [0.5, 2, 0], [0, 0, 1]], conductivity=np.diag([1, 0, 0])),
            "principal axes",
        ),
        (dict(permittivity=2 * np.eye(3), conductivity=np.diag([0, -1, 0])), "allow_gain"),
        (dict(permittivity=np.eye(2)), "3 x 3"),
    ],
)
def test_tensors_that_are_refused(fields, message):
    with pytest.raises(ValueError, match=message):
        em.FullyAnisotropicMedium(**fields)


def test_gain_must_be_asked_for():
    for make in (
        lambda **kw: em.Medium(conductivity=-1, **kw),
        lambda **kw: em.Lorentz(coeffs=[(-1, 2e14, 1e13)], **kw),
        lambda **kw: em.Debye(coeffs=[(-1, 1e-14)], **kw),
        lambda **kw: em.Sellmeier(coeffs=[(-1, 0.1)], **kw),
    ):
        with pytest.raises(ValueError, match="allow_gain=True"):
            make()
        assert make(allow_gain=True).allow_gain


def test_a_medium_from_its_index():
    for n, k, kind in ((1.5, 0.1, em.Medium), (0.2, 3.0, em.Drude), (0.05, 11.0, em.Drude),
                       (0.2, 0.0, em.Lorentz), (0.0, 3.0, em.Lorentz), (1e-4, 3.0, em.Lorentz)):
        medium = em.medium_from_nk(n=n, k=k, freq=2e14)
        assert isinstance(medium, kind)
        assert medium.eps_model(2e14) == pytest.approx(complex(n, k) ** 2, rel=1e-9)
        if kind is not em.Medium:            # below 1 it goes as that of free charges, all over the band
            for other in (1.5e14, 2.5e14):
                assert medium.eps_model(other) - 1 == pytest.approx(
                    (medium.eps_model(2e14) - 1) * (2e14 / other) ** 2, rel=0.1)
    gain = em.medium_from_nk(n=0.2, k=-3.0, freq=2e14, allow_gain=True)
    assert gain.eps_model(2e14) == pytest.approx(complex(0.2, -3) ** 2, rel=1e-9)
    with pytest.raises(ValueError, match="free charges"):
        em.Drude.from_nk(n=1.5, k=0.1, freq=2e14)


@pytest.mark.parametrize("loss", [1e-3, 1e-6, 1e-9, 1e-12])
def test_a_metal_with_next_to_no_loss(loss, monkeypatch):
    """What a film of a Drude metal lets through, down to losses for which the two parts that the
    metal is stepped with, a conductivity and a slow pole, are a million times their sum."""
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    f0, thick, cell = em.C_0 / 0.75, 0.02, 0.001
    metal = em.Drude(eps_inf=1.0, coeffs=[(np.sqrt(21) * f0, loss * f0)])
    lines = np.concatenate([np.arange(-400, 0) * cell, np.arange(0, 421) * cell])
    flux = {}
    for name, there in (("film", True), ("empty", False)):
        sim = em.Simulation(
            size=(0, 0, lines[-1] - lines[0]), center=(0, 0, (lines[-1] + lines[0]) / 2), run_time=2e-13,
            grid_spec=em.GridSpec(grid_x=em.UniformGrid(dl=cell), grid_y=em.UniformGrid(dl=cell),
                                  grid_z=em.CustomGridBoundaries(coords=lines)),
            boundary_spec=em.BoundarySpec(x=em.Boundary.periodic(), y=em.Boundary.periodic(),
                                          z=em.Boundary.pml(num_layers=40)),
            subpixel=em.SubpixelSpec(metal=em.VolumetricAveraging()),
            structures=[em.Structure(geometry=em.Box.from_bounds((-1, -1, 0), (1, 1, thick)),
                                     medium=metal)] * there,
            sources=[em.PlaneWave(center=(0, 0, -0.3), size=(em.inf, em.inf, 0), direction="+",
                                  source_time=em.GaussianPulse(freq0=f0, fwidth=0.1 * f0))],
            monitors=[em.FluxMonitor(name="on", center=(0, 0, 0.2), size=(em.inf, em.inf, 0), freqs=[f0])])
        flux[name] = float(backend.openem_run(sim, verbose=False)["on"].flux.values[0])
    n = np.sqrt(complex(np.ravel(metal.eps_model(f0))[0]))
    turn, step = np.exp(2j * np.pi * n * thick / 0.75), (1 - n) / (1 + n)
    exact = abs((1 - step ** 2) * turn / (1 - step ** 2 * turn ** 2)) ** 2
    assert flux["film"] / flux["empty"] == pytest.approx(exact, rel=2e-3)


def test_a_lossy_body_keeps_its_averaging():
    """Where its surface cuts a cell, the mean conductivity across the surface varies with frequency. The
    cell takes that of the reference frequency, and the rest of the grid stays as it is."""
    from openem.scene import media
    metal = em.Medium(permittivity=3.0, conductivity=2 * np.pi * 2e14 * 8.8541878128e-18 * 4)   # eps = 3 + 4i
    sim = simulation(size=(0.5, 0.5, 1), structures=[em.Structure(
        geometry=em.Box(center=(0, 0, 0.5), size=(em.inf, em.inf, 0.94)), medium=metal)])
    eps, sigma = media.eps_and_sigma(sim, "Ez", 2e14, 1e14)
    lower = np.argmin(np.abs(sim.grid.yee.E.z.z - 0.05))             # the body begins at .03 in the cell 0 to .1
    empty = 0.6 ** 3 / 2                                  # of two pyramids base to base (openem.raster.Volumes)
    mean = 1 / (empty + (1 - empty) / (3 + 4j))
    found = eps[2, 2, lower] + 1j * sigma[2, 2, lower] / (2 * np.pi * 2e14 * 8.8541878128e-12)
    assert found == pytest.approx(mean, rel=1e-3)


def test_a_band_that_the_sources_leave():
    fused = em.Medium(permittivity=2, frequency_range=(1.9e14, 2.1e14), name="fused")
    ball = em.Structure(geometry=em.Sphere(radius=0.2), medium=fused)
    with pytest.warns(UserWarning, match="outside the frequency_range .* of the medium fused"):
        simulation(structures=[ball])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        simulation(structures=[ball.updated_copy(medium=fused.updated_copy(frequency_range=(1e13, 1e15)))])


def test_a_layer_as_a_sheet_and_back():
    glass = em.Medium(permittivity=3, conductivity=0.5)
    flat = em.Medium2D.from_medium(glass, thickness=0.1)
    assert flat.ss.eps_model(2e14) - 1 == pytest.approx(0.1 * (glass.eps_model(2e14) - 1))
    assert flat.to_medium(0.1).permittivity == pytest.approx(3)
    assert flat.to_medium(0.1).conductivity == pytest.approx(0.5)
    layer = flat.volumetric_equivalent(
        axis=2,
        adjacent_media=(em.Medium(permittivity=2), em.Medium(permittivity=5)),
        adjacent_dls=(0.05, 0.03),
    )
    # half a cell of either neighbour, and the susceptibility of the sheet over 0.04 um
    expected = (0.05 * 2 + 0.03 * 5) / 0.08 + (flat.ss.eps_model(2e14) - 1) / 0.04
    assert layer.eps_diagonal(2e14)[:2] == pytest.approx((expected, expected))
    assert layer.zz == em.Medium(permittivity=5)


def test_a_sheet_takes_the_place_it_has_on_the_grid():
    lines = [-0.5, -0.3, -0.12, 0.0, 0.05, 0.2, 0.36, 0.5]
    spec = em.GridSpec(
        grid_x=em.UniformGrid(dl=0.1),
        grid_y=em.UniformGrid(dl=0.1),
        grid_z=em.CustomGridBoundaries(coords=lines),
    )
    under = em.Structure(
        geometry=em.Box.from_bounds((0.03, -5, -5), (5, 5, 0.5)), medium=em.Medium(permittivity=4)
    )
    film = em.Structure(
        geometry=em.Box(center=(0, 0, 0.02), size=(0.5, 0.5, 0)),
        medium=em.Medium2D(ss=em.Medium(conductivity=1e-3), tt=em.Medium(conductivity=2e-3)),
    )
    sim = simulation(grid_spec=spec, structures=[under, film])
    first, left, right = sim.volumetric_structures
    assert first == under
    for part, eps in ((left, 1), (right, 4)):  # the film is taken apart at x = 0.03
        assert part.geometry.bounds[0][2] == part.geometry.bounds[1][2] == 0.0
        assert part.medium.xx.eps_model(None) == pytest.approx(eps)
        assert part.medium.xx.eps_model(2e14).imag == pytest.approx(
            1e-3 / 0.085 / (2 * np.pi * 2e14 * em.EPSILON_0)
        )
    sample = sim.epsilon_on_grid(sim.discretize(em.Box(size=(0.6, 0, 0))), "Ex", 2e14)[:, 0, :]
    assert np.sum(sample.imag > 0) == 5  # the x components between -0.25 and 0.25
    # alone in empty space it keeps its shape, and a sheet of the same plane goes over it
    assert simulation(structures=[film]).volumetric_structures[0].geometry == em.Box(size=(0.5, 0.5, 0))
    assert em.Component.from_dict(right.to_dict()) == right


def test_sheets_that_are_refused():
    glass = em.Medium2D(ss=em.Medium(conductivity=1), tt=em.Medium())
    with pytest.raises(ValueError, match="flat shape"):
        em.Structure(geometry=em.Box(size=(1, 1, 0.1)), medium=glass)
    with pytest.raises(ValueError, match="both be perfect conductors"):
        em.Medium2D(ss=em.PECMedium(), tt=em.Medium())
    with pytest.raises(ValueError, match="at least 1 at infinite frequency"):
        em.Medium2D(ss=em.PoleResidue(eps_inf=0.5), tt=em.Medium())
    plane = em.Structure(geometry=em.Box(center=(0, 0, 0.5), size=(1, 1, 0)), medium=glass)
    with pytest.raises(ValueError, match="upper end of the grid along z"):
        simulation(
            structures=[plane], boundary_spec=em.BoundarySpec.all_sides(em.PECBoundary())
        ).volumetric_structures
    with pytest.raises(ValueError, match="more than one cell along z"):
        simulation(
            size=(1, 1, 0), structures=[plane.updated_copy(geometry=em.Box(size=(1, 1, 0)))]
        ).volumetric_structures


def test_a_sheet_may_be_without_an_end():
    sheet = em.Structure(geometry=em.Box(size=(em.inf, em.inf, 0)), medium=em.PEC2D)
    kept = simulation(structures=[sheet]).volumetric_structures
    assert len(kept) == 1
    with pytest.raises(ValueError, match="flat shape"):
        em.Structure(geometry=em.Box(size=(em.inf, em.inf, 1)), medium=em.PEC2D)


def test_a_perfect_sheet_shortens_the_time_step():
    flat = em.Structure(geometry=em.Box(size=(0.5, 0.5, 0)), medium=em.PEC2D)
    assert simulation(structures=[flat]).dt == pytest.approx(0.7 * simulation().dt)


def test_conductivity_of_graphene():
    layer = em.Graphene(mu_c=0.4, temp=300, gamma=0.002)
    e, hbar = graphene.Q_E, graphene.HBAR
    universal = e**2 / (4 * hbar)
    # far above twice the chemical potential it absorbs pi times the fine-structure constant
    assert layer.interband_conductivity(6e14).real == pytest.approx(universal, rel=1e-4)
    # far below only the carriers count: e^2 mu / (pi hbar^2) / (2 G - i w)
    omega, rate = 2 * np.pi * 1e12, 2 * 0.002 * e / hbar
    carriers = e**2 * 0.4 * e / (np.pi * hbar**2) / (rate - 1j * omega)
    assert layer.numerical_conductivity(1e12) == pytest.approx(carriers, rel=1e-4)
    # at zero temperature the interband term is
    # (e^2 / 4 hbar) [step + (i / pi) ln |(2 mu - hw) / (2 mu + hw)|]
    cold = em.Graphene(mu_c=0.4, temp=1, gamma=0.002)
    for f in (5e13, 1.5e14, 3e14):
        x = hbar * 2 * np.pi * f / (0.8 * e)
        expected = universal * ((x > 1) + 1j / np.pi * np.log(abs((1 - x) / (1 + x))))
        assert cold.interband_conductivity(f) == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize(
    "mu_c, temp, error",
    [
        (0.0, 300, 2e-4),
        (0.2, 300, 1e-4),
        (0.4, 300, 1e-4),
        (1.0, 300, 1e-4),
        (0.4, 77, 1e-3),
        (1.5, 30, 2e-2),
    ],
)
def test_the_poles_of_graphene(mu_c, temp, error):
    layer = em.Graphene(mu_c=mu_c, temp=temp, scaling=2)
    f = np.linspace(1e12, 1e15, 700)
    poles = layer.medium.ss
    sigma = -2j * np.pi * f * em.EPSILON_0 * (poles.eps_model(f) - 1)
    universal = 2 * graphene.Q_E**2 / (4 * graphene.HBAR)
    assert np.max(np.abs(sigma - layer.numerical_conductivity(f))) < error * universal
    # it gives no power back at any frequency
    f = np.geomspace(1e9, 1e17, 5000)
    fitted = layer.interband_pole_residue
    assert np.min((-2j * np.pi * f * (fitted.eps_model(f) - 1)).real) >= -1e-7 * universal / em.EPSILON_0
    assert all(a.real <= 0 for a, _ in poles.poles)


def test_a_swinging_permittivity():
    def medium(strength, eps=1.25):
        return em.Medium(
            permittivity=eps,
            modulation_spec=em.ModulationSpec(
                permittivity=em.SpaceTimeModulation(
                    space_modulation=em.SpaceModulation(amplitude=0.5),
                    time_modulation=em.ContinuousWaveTimeModulation(freq0=1e12, amplitude=strength),
                )
            ),
        )

    assert medium(1.0).n_cfl == pytest.approx(np.sqrt(0.75))
    assert medium(1.0, eps=4).n_cfl == 1.0
    assert not em.ModulationSpec().applied_modulation and medium(1.0).modulation_spec.applied_modulation
    wave = em.ContinuousWaveTimeModulation(freq0=1e12, amplitude=2, phase=0.3)
    assert wave.amp_time(1e-13) == pytest.approx(2 * np.exp(1j * (0.3 - 0.2 * np.pi)))
    with pytest.raises(ValueError, match="must stay above 0"):
        medium(3.0)


def test_dispersive_media_that_vary_in_space():
    pytest.importorskip("xarray")
    eps, de, f0, d = (pattern(em, *r) for r in ((1, 3, 1), (0, 2, 2), (3e14, 4e14, 3), (1e13, 2e13, 4)))
    medium = em.CustomLorentz(eps_inf=eps, coeffs=[(de, f0, d)])
    at = em.Coords(x=[0.05, 0.9], y=[0.1], z=[0.8])
    got = medium.eps_comp_on_grid(1, 1, 2e14, at)[:, 0, 0]
    for value, i in zip(got, (0, 2)):  # the nearest set of numbers, as one medium
        one = em.Lorentz(eps_inf=float(eps[i, 0, 1]), coeffs=[tuple(float(v[i, 0, 1]) for v in (de, f0, d))])
        assert value == pytest.approx(one.eps_model(2e14), rel=1e-13)
        assert medium.pole_residue.eps_comp_on_grid(1, 1, 2e14, at)[(0, 1)[i > 0], 0, 0] == pytest.approx(
            value
        )
    assert not np.any(medium.eps_comp_on_grid(0, 1, 2e14, at))
    copy = em.Component.from_dict(medium.to_dict())
    assert copy == medium and hash(copy) == hash(medium) and copy.json() == medium.json()
    with pytest.raises(ValueError, match="at the same positions"):
        em.CustomLorentz(eps_inf=eps, coeffs=[(de, f0, d.assign_coords(x=[0, 0.5, 1.0]))])


def test_every_medium_survives_its_text():
    turned = em.FullyAnisotropicMedium.from_diagonal(
        xx=em.Medium(permittivity=2),
        yy=em.Medium(permittivity=3),
        zz=em.Medium(permittivity=4),
        rotation=em.RotationAroundAxis(axis=(1, 2, 3), angle=0.3),
    )
    swing = em.ModulationSpec(
        permittivity=em.SpaceTimeModulation(
            time_modulation=em.ContinuousWaveTimeModulation(freq0=1e12, amplitude=0.1)
        )
    )
    for obj in (
        turned,
        em.PEC2D,
        em.Graphene(mu_c=0.3),
        em.Graphene(mu_c=0.3).medium,
        em.Medium(permittivity=2, modulation_spec=swing, frequency_range=(1e14, 2e14)),
        em.LossyMetalMedium(conductivity=58, frequency_range=(1e9, 2e9), penetrable=True),
    ):
        copy = em.Component.from_dict(obj.to_dict())
        assert copy == obj and copy.json() == obj.json() and hash(copy) == hash(obj)


# --- against the client ----------------------------------------------------------------------


@pytest.fixture
def td():
    module = pytest.importorskip("tidy3d")
    module.config.logging.level = "ERROR"
    return module


def _tensor(lib):
    return lib.FullyAnisotropicMedium.from_diagonal(
        xx=lib.Medium(permittivity=2, conductivity=0.01),
        yy=lib.Medium(permittivity=5),
        zz=lib.Medium(permittivity=7, conductivity=0.03),
        rotation=lib.RotationAroundAxis(axis=(1, 2, 0.5), angle=0.7),
    )


def test_tensors_are_the_same(td):
    a, b = _tensor(em), _tensor(td)
    np.testing.assert_allclose(a.permittivity, b.permittivity, rtol=1e-13)
    np.testing.assert_allclose(a.conductivity, b.conductivity, rtol=1e-12)
    for i in range(3):
        for j in range(3):
            assert a.eps_comp(i, j, 2e14) == pytest.approx(b.eps_comp(i, j, 2e14), rel=1e-12)
    assert a.eps_model(2e14) == pytest.approx(b.eps_model(2e14), rel=1e-13)


def test_sheets_are_the_same(td):
    def neighbours(lib):
        return (
            lib.Medium(permittivity=2, conductivity=0.01),
            lib.AnisotropicMedium(
                xx=lib.Medium(permittivity=2),
                zz=lib.Medium(permittivity=4),
                yy=lib.Drude(eps_inf=3, coeffs=[(1e14, 1e13)]),
            ),
        )

    def layers(lib):
        yield lib.Medium2D.from_medium(lib.Medium(permittivity=3, conductivity=0.5), thickness=0.1)
        yield lib.Medium2D.from_dispersive_medium(
            lib.Lorentz(eps_inf=2, coeffs=[(1, 3e14, 1e13)]), thickness=0.1
        )
        yield lib.Medium2D.from_anisotropic_medium(neighbours(lib)[1], axis=0, thickness=0.2)

    for a, b in zip(layers(em), layers(td)):
        assert a.eps_diagonal(2e14) == pytest.approx(b.eps_diagonal(2e14), rel=1e-13)
        assert a.to_pole_residue(0.07).eps_model(2e14) == pytest.approx(
            b.to_pole_residue(0.07).eps_model(2e14), rel=1e-13
        )
        for axis in range(3):
            volumes = [
                m.volumetric_equivalent(axis=axis, adjacent_media=neighbours(lib), adjacent_dls=(0.05, 0.03))
                for m, lib in ((a, em), (b, td))
            ]
            assert volumes[0].eps_diagonal(2e14) == pytest.approx(volumes[1].eps_diagonal(2e14), rel=1e-13)


def test_graphene_is_the_same_but_for_the_fit(td):
    """The formula is the same: the two sets of numbers differ by less than 5 % of the universal
    conductivity, by the accuracy of the client's integral. Its poles are up to 28 % of it off."""
    f = np.linspace(1e12, 6e14, 100)
    universal = graphene.Q_E**2 / (4 * graphene.HBAR)
    for mu_c, temp, gamma in ((0.2, 300, 0.00041), (0.4, 300, 0.002), (0.5, 77, 0.01)):
        a, b = (lib.Graphene(mu_c=mu_c, temp=temp, gamma=gamma) for lib in (em, td))
        np.testing.assert_allclose(a.intraband_drude.coeffs, b.intraband_drude.coeffs, rtol=1e-8)
        assert np.max(np.abs(a.numerical_conductivity(f) - b.numerical_conductivity(f))) < 0.05 * universal


def test_media_that_vary_in_space_are_the_same(td):
    def media(lib, how):
        eps = pattern(lib, 1, 3, 1)
        one, two, small = pattern(lib, 0, 2, 2), pattern(lib, 3e14, 4e14, 3), pattern(lib, 1e13, 2e13, 4)
        kw = {"interp_method": how}
        yield lib.CustomLorentz(eps_inf=eps, coeffs=[(one, two, small)], **kw)
        yield lib.CustomLorentz(eps_inf=eps, coeffs=[(one, two, pattern(lib, 5e14, 6e14, 4))], **kw)
        yield lib.CustomDrude(eps_inf=eps, coeffs=[(two, small)], **kw)
        yield lib.CustomDebye(eps_inf=eps, coeffs=[(one, pattern(lib, 1e-15, 2e-15, 3))], **kw)
        yield lib.CustomSellmeier(coeffs=[(one, pattern(lib, 0.01, 0.02, 3))], **kw)
        yield lib.CustomAnisotropicMedium(
            **{
                a: lib.CustomMedium(permittivity=pattern(lib, 1, 3, s))
                for a, s in (("xx", 1), ("yy", 4), ("zz", 5))
            },
            **kw,
        )

    at = dict(x=np.linspace(-0.2, 1.2, 8), y=np.linspace(-0.1, 0.9, 5), z=np.linspace(0, 1, 3))
    for how in ("nearest", "linear"):
        for a, b in zip(media(em, how), media(td, how)):
            assert a.eps_model(2e14) == pytest.approx(b.eps_model(2e14), rel=1e-12)
            assert a.eps_diagonal(2e14) == pytest.approx(b.eps_diagonal(2e14), rel=1e-12)
            np.testing.assert_allclose(
                a.eps_comp_on_grid(1, 1, 2e14, em.Coords(**at)),
                b.eps_comp_on_grid(1, 1, 2e14, td.Coords(**at)),
                rtol=1e-12,
            )


def test_rough_metals_are_the_same(td):
    """The factor on the resistance is the one of the literature, and the whole impedance the client's."""
    freqs, metal = np.array([1e9, 1e10, 5e10]), dict(conductivity=58, frequency_range=(1e9, 5e10))
    skin = 1e6 / np.sqrt(np.pi * freqs * 4e-7 * np.pi * 58e6)
    smooth = em.LossyMetalMedium(**metal).surface_impedance(freqs)

    def rough(lib):
        return [lib.HammerstadSurfaceRoughness(rq=0.5, roughness_factor=2.2),
                lib.HuraySurfaceRoughness(relative_area=1.1, coeffs=[(0.3, 0.4), (0.2, 0.9)]),
                lib.HuraySurfaceRoughness.from_cannonball_huray(0.6)]

    want = [1 + 1.2 * 2 / np.pi * np.arctan(1.4 * 0.5 ** 2 / skin ** 2)] + [
        area + 1.5 * sum(f / (1 + skin / r + skin ** 2 / (2 * r ** 2)) for f, r in balls)
        for area, balls in ((1.1, [(0.3, 0.4), (0.2, 0.9)]), (1, [(14 * np.pi / 9, 0.6)]))]
    for a, b, factor in zip(rough(em), rough(td), want):
        ours = em.LossyMetalMedium(roughness=a, **metal)
        np.testing.assert_allclose(ours.surface_impedance(freqs).real / smooth.real, factor, rtol=1e-6)
        for thickness in (None, 0.7):
            np.testing.assert_allclose(
                em.LossyMetalMedium(roughness=a, thickness=thickness, **metal).surface_impedance(freqs),
                td.LossyMetalMedium(roughness=b, thickness=thickness, **metal).surface_impedance(freqs),
                rtol=1e-6)
        assert em.Component.from_dict(ours.to_dict()) == ours
