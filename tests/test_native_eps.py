# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""OpenEM's own subpixel-averaged permittivity for a ``td.Simulation`` (no add-on package)."""

import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

from openem import mixing  # noqa: E402
from openem.scene import geometry, media, subpixel  # noqa: E402

F0 = 2e14
LO, HI = (-0.33, -0.27, -0.41), (0.38, 0.22, 0.36)


@pytest.fixture(autouse=True)
def _native(monkeypatch):
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    monkeypatch.setattr(media, "EPS_CACHE_DIR", None)
    prev = td.config.simulation.use_local_subpixel
    subpixel.set_local_subpixel(True)
    yield
    td.config.simulation.use_local_subpixel = prev


def _sim(structures, subpixel_spec=True, medium=None, periodic=True, grid=None, run_time=1e-13,
         **kw):
    bc = td.BoundarySpec.all_sides(td.Periodic() if periodic else td.PML())
    return td.Simulation(
        size=(1.6, 1.6, 1.6), grid_spec=grid or td.GridSpec.uniform(dl=0.1), run_time=run_time,
        structures=structures, boundary_spec=bc, medium=medium or td.Medium(permittivity=1.0),
        sources=[td.PointDipole(center=(0, 0, 0), polarization="Ex",
                                source_time=td.GaussianPulse(freq0=F0, fwidth=F0 / 10))],
        subpixel=subpixel_spec, **kw)


def _box(medium=None):
    return td.Structure(geometry=td.Box.from_bounds(LO, HI),
                        medium=medium or td.Medium(permittivity=4.0))


def _at(sim, eps, key, point):
    coords = sim.grid[key]
    idx = tuple(int(np.argmin(np.abs(np.asarray(getattr(coords, a)) - point[i])))
                for i, a in enumerate("xyz"))
    return eps[idx]


def test_the_switch(monkeypatch, capsys):
    assert subpixel.averaging() == "native"
    monkeypatch.setattr(subpixel, "_NOTED", False)
    assert subpixel.set_local_subpixel(True) is None
    assert td.config.simulation.use_local_subpixel is False
    assert "subpixel averaging by OpenEM itself (OPENEM_SUBPIXEL=native)" in capsys.readouterr().out
    subpixel.set_local_subpixel(True)
    assert capsys.readouterr().out == ""              # said once per process
    monkeypatch.setenv("OPENEM_SUBPIXEL", "extras")
    assert subpixel.averaging() == "extras"
    monkeypatch.setenv("OPENEM_SUBPIXEL", "auto")
    feats = subpixel._extras_features()
    want = "extras" if feats is not None and "local_subpixel" in feats else "native"
    assert subpixel.averaging() == want
    monkeypatch.setenv("OPENEM_SUBPIXEL", "something")
    with pytest.raises(ValueError, match="OPENEM_SUBPIXEL"):
        subpixel.averaging()


def test_shapes_of():
    s = geometry.shapes_of(td.Box.from_bounds(LO, HI))
    assert len(s) == 1 and type(s[0]) is mixing.Box
    np.testing.assert_allclose(s[0].lo, LO)
    s = geometry.shapes_of(td.Sphere(center=(0.1, 0.2, 0.3), radius=0.4))
    assert type(s[0]) is mixing.Sphere and s[0].radius == 0.4
    s = geometry.shapes_of(td.Cylinder(center=(0.1, 0.2, 0.3), radius=0.4, length=1.0, axis=1))
    assert type(s[0]) is mixing.Cylinder and (s[0].lo_w, s[0].hi_w) == (-0.3, 0.7)
    tri = [(0, 0), (1, 0), (0, 1)]
    s = geometry.shapes_of(td.PolySlab(vertices=tri, axis=0, slab_bounds=(-0.2, 0.3)))
    assert type(s[0]) is mixing.Prism and s[0].axis == 0
    s = geometry.shapes_of(td.PolySlab(vertices=tri, axis=2, slab_bounds=(-0.2, 0.3),
                                       sidewall_angle=0.2))
    assert type(s[0]) is mixing.SlantedPrism and (s[0].lo_w, s[0].hi_w) == (-0.2, 0.3)
    # a cone has no dedicated routine: sampled through the geometry's own inside()
    s = geometry.shapes_of(td.Cylinder(center=(0, 0, 0), radius=0.4, length=0.6, axis=2,
                                       sidewall_angle=0.2))
    assert type(s[0]) is mixing.Sampled
    group = td.GeometryGroup(geometries=[td.Box.from_bounds(LO, HI),
                                         td.Sphere(center=(0, 0, 0), radius=0.2)])
    assert [type(x) for x in geometry.shapes_of(group)] == [mixing.Box, mixing.Sphere]
    # an infinite box keeps its infinite bounds
    s = geometry.shapes_of(td.Box(center=(0, 0, -1), size=(td.inf, td.inf, 2)))
    assert np.isinf(s[0].lo[0]) and s[0].hi[2] == 0.0


OUTLINE = [(-0.6, -0.5), (0.5, -0.4), (0.55, 0.1), (0.1, 0.1), (0.1, 0.55), (-0.6, 0.55)]


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("plane", ["bottom", "middle", "top"])
def test_slanted_side_walls_are_those_of_tidy3d(axis, plane):
    """A polygon slab with slanted walls holds the points Tidy3D says it does, by itself and as
    part of another geometry."""
    slab = td.PolySlab(vertices=OUTLINE, axis=axis, slab_bounds=(-0.37, 0.41), dilation=0.03,
                       sidewall_angle=0.21 if plane != "middle" else -0.17, reference_plane=plane)
    hole = td.Cylinder(center=(-0.2, -0.2, -0.2), radius=0.2, length=5, axis=axis)
    grid = [np.linspace(-0.71, 0.73, 25), np.linspace(-0.74, 0.7, 24), np.linspace(-0.72, 0.69, 23)]
    mesh = np.meshgrid(*grid, indexing="ij")
    want = np.asarray(slab.inside(*mesh), dtype=bool)
    (shape,) = geometry.shapes_of(slab)
    np.testing.assert_array_equal(shape.inside(*mesh), want)
    flat = [m.ravel() for m in mesh]                   # what Tidy3D's own function refuses
    np.testing.assert_array_equal(shape.inside(*flat), want.ravel())
    (shape,) = geometry.shapes_of(slab - hole)
    assert type(shape) is mixing.Sampled
    np.testing.assert_array_equal(shape.inside(*flat), (want & ~hole.inside(*mesh)).ravel())
    (shape,) = geometry.shapes_of(td.GeometryGroup(geometries=[slab, hole]) * hole)
    np.testing.assert_array_equal(shape.inside(*flat), hole.inside(*flat))
    # moved by a matrix: the same points, moved along
    (shape,) = geometry.shapes_of(td.Transformed(geometry=slab, transform=td.Transformed.rotation(
        0.4, (axis + 1) % 3)))
    turn = np.asarray(td.Transformed.rotation(0.4, (axis + 1) % 3))[:3, :3]
    np.testing.assert_array_equal(shape.inside(*(turn @ np.stack(flat))), want.ravel())
    array = td.GeometryArray(geometry=slab, offsets=[(0, 0, 0), (0.0, 2.0, 0.0)])
    (shape,) = geometry.shapes_of(array)
    np.testing.assert_array_equal(shape.inside(flat[0], flat[1] + 2.0, flat[2]), want.ravel())


def test_a_slab_whose_edges_vanish_on_the_way_up():
    """Tidy3D splits such a slab into several, one on top of the other; an edge of a part can be
    a point at its end."""
    from tidy3d.plugins.polyslab import ComplexPolySlab
    whole = ComplexPolySlab(vertices=[(0, 0), (1, 0), (1, 1), (0, 1), (0, 0.9), (0, 0.11)], axis=2,
                            slab_bounds=(0, 0.45), sidewall_angle=0.785, reference_plane="bottom")
    shapes = geometry.shapes_of(whole.to_structure(td.Medium(permittivity=4.0)).geometry)
    assert len(shapes) > 1 and all(type(s) is mixing.SlantedPrism for s in shapes)
    edges = [np.linspace(-0.2, 1.2, 29), np.linspace(-0.2, 1.2, 29), np.linspace(-0.2, 0.7, 19)]
    total = 0.0
    for axis in range(3):
        lat = mixing.Lattice(edges, axis)
        m = mixing.mix(lat, [mixing.Layer(s, 1) for s in shapes])
        vol = lat.volumes(*(i.ravel() for i in np.indices(lat.shape))).volume
        part = np.where(m.top.ravel() == 1, 1.0, 0.0)
        part[m.cells] = m.frac[:, 1]
        total += float(np.sum(vol * part))
    t = 0.45 * np.tan(0.785)
    assert total == pytest.approx(0.45 * (1 + (1 - 2 * t) ** 2 + 4 * (1 - t) ** 2) / 6, rel=2e-3)


def test_arcs_of_a_polygon_are_kept():
    """A square with two half circles in place of two sides: a stadium."""
    slab = td.PolySlab(vertices=[(-0.3, -0.2), (0.3, -0.2), (0.3, 0.2), (-0.3, 0.2)], axis=2,
                       slab_bounds=(-0.3, 0.3), bulges=[0, 1, 0, 1])
    (shape,) = geometry.shapes_of(slab)
    area = 0.6 * 0.4 + np.pi * 0.2 ** 2
    from openem import raster
    assert raster.polygon_rect_area(shape.vertices, -9, 9, -9, 9) == pytest.approx(area, rel=1e-4)
    assert bool(shape.inside(np.array([0.45]), np.array([0.0]), np.array([0.0]))[0])


def test_slanted_side_walls_next_to_other_shapes():
    """A ridge with slanted walls on a slab, under a cladding: the permittivity of every cell
    lies between those of its media, and the scene is built with averaging."""
    ridge = td.PolySlab(vertices=[(-5, -0.25), (5, -0.25), (5, 0.25), (-5, 0.25)], axis=2,
                        slab_bounds=(-0.13, 0.21), sidewall_angle=0.17, reference_plane="bottom")
    core, box = td.Medium(permittivity=12.0), td.Medium(permittivity=2.1)
    sim = _sim([td.Structure(geometry=td.Box.from_bounds((-9, -9, -9), (9, 9, -0.13)), medium=box),
                td.Structure(geometry=ridge, medium=core)], periodic=False)
    for key in ("Ex", "Ey", "Ez"):
        eps = np.real(media.epsilon_complex(sim, key, F0))
        assert eps.min() >= 1.0 and eps.max() <= 12.0 + 1e-12
        assert np.count_nonzero((eps > 2.2) & (eps < 11.9)) > 50
        # the ridge runs through the absorbing layers along x
        np.testing.assert_allclose(eps, np.broadcast_to(eps[8:9], eps.shape), rtol=2e-2)
    from openem.scene import from_simulation
    scene = from_simulation(sim)
    np.testing.assert_array_equal(scene.eps_ey, np.real(media.epsilon_complex(sim, "Ey", F0)))


def test_box_values_match_the_reference_solver():
    """The same cells and numbers as in tests/test_mixing.py, through the Tidy3D entry."""
    sim = _sim([_box()])
    ex = np.real(media.epsilon_complex(sim, "Ex", F0))
    assert ex.shape == (16, 16, 16)
    assert _at(sim, ex, "Ex", (-0.35, 0, 0)) == pytest.approx(1.088139, abs=2e-6)
    assert _at(sim, ex, "Ex", (+0.35, 0, 0)) == pytest.approx(3.649634, abs=2e-6)
    assert _at(sim, ex, "Ex", (0.05, 0, -0.4)) == pytest.approx(2.944, abs=1e-9)
    ez = np.real(media.epsilon_complex(sim, "Ez", F0))
    assert _at(sim, ez, "Ez", (0, 0, 0.35)) == pytest.approx(2.262442, abs=2e-6)
    # with subpixel off the query is tidy3d's own point sampling, whatever the switch says
    stair = _sim([_box()], subpixel_spec=False)
    with subpixel.local_subpixel(False):
        e0 = np.real(media.epsilon_complex(stair, "Ex", F0))
    assert set(np.unique(e0)) == {1.0, 4.0}
    assert np.count_nonzero(ex != e0) > 100


def test_media_values_per_component_and_frequency():
    aniso = td.AnisotropicMedium(xx=td.Medium(permittivity=2.0), yy=td.Medium(permittivity=3.0),
                                 zz=td.Medium(permittivity=5.0))
    lossy = td.Medium(permittivity=3.0, conductivity=0.05)
    sim = _sim([_box(aniso)])
    for key, want in (("Ex", 2.0), ("Ey", 3.0), ("Ez", 5.0)):
        eps = media.epsilon_complex(sim, key, F0)
        assert _at(sim, eps, key, (0.0, 0.0, 0.0)) == want
        assert _at(sim, eps, key, (0.7, 0.7, 0.7)) == 1.0
    sim = _sim([_box(lossy)])
    e1 = media.epsilon_complex(sim, "Ex", F0)
    e2 = media.epsilon_complex(sim, "Ex", 2 * F0)
    inside = _at(sim, e1, "Ex", (0.05, 0, 0))
    assert inside == pytest.approx(complex(lossy.eps_model(F0)))
    assert _at(sim, e2, "Ex", (0.05, 0, 0)) == pytest.approx(complex(lossy.eps_model(2 * F0)))
    # an interface cell: the harmonic mean of the complex values
    f = 1 - 4 * 0.2 ** 3
    assert _at(sim, e1, "Ex", (0.35, 0, 0)) == pytest.approx(1 / (f / inside + 1 - f))


def test_metals_are_staircased():
    gold = td.material_library["Au"]["JohnsonChristy1972"]
    assert np.real(gold.eps_model(F0)) < 1
    sim = _sim([td.Structure(geometry=td.Sphere(center=(0, 0, 0), radius=0.37), medium=gold)],
               medium=td.Medium(permittivity=2.1))
    eps = media.epsilon_complex(sim, "Ey", F0)
    with subpixel.local_subpixel(False):
        stair = media.epsilon_complex(sim.updated_copy(subpixel=False), "Ey", F0)
    np.testing.assert_allclose(eps, stair)
    # a perfect conductor too (the scene builder removes it before asking, but a direct query
    # must not average it)
    sim = _sim([td.Structure(geometry=td.Box.from_bounds(LO, HI), medium=td.PECMedium())])
    eps = media.epsilon_complex(sim, "Ex", F0)
    assert len(np.unique(eps)) == 2


def test_a_cell_that_holds_a_metal_is_not_averaged():
    """A film of gold on glass with a hole of air through both: where the gold meets glass or air
    inside a cell, the cell takes one of them whole. (The two means have no meaning for a
    permittivity with a negative real part; mixing them gave values outside both media.)"""
    gold = td.material_library["Au"]["JohnsonChristy1972"]
    sim = _sim([
        td.Structure(geometry=td.Box.from_bounds((-0.8, -0.8, -0.8), (0.8, 0.8, -0.13)),
                     medium=td.Medium(permittivity=2.25)),
        td.Structure(geometry=td.Box.from_bounds((-0.8, -0.8, -0.13), (0.8, 0.8, 0.12)), medium=gold),
        td.Structure(geometry=td.Cylinder(center=(0.02, 0.01, 0), radius=0.33, length=0.6, axis=2),
                     medium=td.Medium(permittivity=1.0))])
    metal = complex(gold.eps_model(F0))
    for key in ("Ex", "Ey", "Ez"):
        eps = media.epsilon_complex(sim, key, F0)
        with subpixel.local_subpixel(False):
            sampled = media.epsilon_complex(sim.updated_copy(subpixel=False), key, F0)
        is_metal = np.isclose(eps, metal)
        np.testing.assert_array_equal(is_metal, np.isclose(sampled, metal))
        rest = eps[~is_metal]
        assert np.all(rest.imag == 0) and rest.real.min() >= 1 and rest.real.max() <= 2.25 + 1e-12
        # the wall of the hole in the glass, away from the film, is averaged as before
        assert np.count_nonzero((rest.real > 1.001) & (rest.real < 2.249)) > 20
    # a metal as the background: nothing is averaged
    sim = _sim([_box(td.Medium(permittivity=2.25))], medium=gold)
    eps = media.epsilon_complex(sim, "Ex", F0)
    with subpixel.local_subpixel(False):
        sampled = media.epsilon_complex(sim.updated_copy(subpixel=False), "Ex", F0)
    np.testing.assert_allclose(eps, sampled)


def _resonant_slab(source_freq):
    """A Lorentz slab whose upper face (z = 0.275) lies between grid lines. The resonance is at
    41.8 THz: the real part of the permittivity is positive below it and negative above."""
    lorentz = td.Lorentz(eps_inf=3.0,
                         coeffs=((1.0958877712259605, 41821047891000.0, 29979245800.0),))
    sim = td.Simulation(
        size=(0.4, 0.4, 2.4), grid_spec=td.GridSpec.uniform(dl=0.1), run_time=1e-13,
        structures=[td.Structure(geometry=td.Box(center=(0, 0, 0), size=(td.inf, td.inf, 0.55)),
                                 medium=lorentz)],
        sources=[td.PointDipole(center=(0, 0, 0.9), polarization="Ez",
                                source_time=td.GaussianPulse(freq0=source_freq,
                                                             fwidth=source_freq / 10))],
        boundary_spec=td.BoundarySpec.all_sides(td.Periodic()), subpixel=True)
    return sim, lorentz


def test_a_metal_is_judged_at_the_frequency_asked_for():
    """Below its resonance the slab is a dielectric and is averaged; above it, and so a metal, it
    is staircased. What decides is the frequency of the query and not that of the source, as
    measured on the reference solver's client."""
    for source_freq in (42.42e12, 36e12):          # above and below the resonance: no difference
        sim, lorentz = _resonant_slab(source_freq)
        for freq in (36e12, None):                 # None: infinite frequency, where eps is 3
            inside = complex(lorentz.eps_model(freq))
            assert inside.real > 1
            # the face cuts the Ez edge at 3/4 of its length, and the volume of the Ex edge at 1/4
            f = 1 - 4 * 0.25 ** 3
            ez = _at(sim, media.epsilon_complex(sim, "Ez", freq), "Ez", (0, 0, 0.25))
            assert ez == pytest.approx(1 / (f / inside + 1 - f))
            f = 3 * 0.25 ** 2 - 2 * 0.25 ** 3
            ex = _at(sim, media.epsilon_complex(sim, "Ex", freq), "Ex", (0, 0, 0.30))
            assert ex == pytest.approx(f * inside + 1 - f)
        for freq in (42.42e12, 45e12):
            inside = complex(lorentz.eps_model(freq))
            assert inside.real < 1
            ez = _at(sim, media.epsilon_complex(sim, "Ez", freq), "Ez", (0, 0, 0.25))
            assert ez == pytest.approx(inside)
            assert _at(sim, media.epsilon_complex(sim, "Ex", freq), "Ex", (0, 0, 0.30)) == 1.0


def test_the_names_of_media_do_not_matter():
    """Two media that differ only in their name are one medium, to the last bit (as two, the
    fractions in a cell that holds three materials would be summed in another order)."""
    def build(upper_glass):
        glass = td.Medium(permittivity=2.25, name="glass_a")
        return _sim([
            td.Structure(geometry=td.Box.from_bounds((-0.8, -0.8, -0.8), (0.8, 0.8, -0.23)),
                         medium=glass),
            td.Structure(geometry=td.Sphere(center=(0.03, 0.01, 0.02), radius=0.31),
                         medium=td.Medium(permittivity=6.0)),
            td.Structure(geometry=td.Box.from_bounds((-0.8, -0.8, 0.17), (0.8, 0.8, 0.44)),
                         medium=upper_glass or glass)])

    one, two = build(None), build(td.Medium(permittivity=2.25, name="glass_b"))
    assert geometry._media(one)[1] == geometry._media(two)[1] == [1, 2, 1]
    for key in ("Ex", "Ey", "Ez"):
        np.testing.assert_array_equal(media.epsilon_complex(two, key, F0),
                                      media.epsilon_complex(one, key, F0))


def test_subpixel_spec_variants():
    sim = _sim([_box()], subpixel_spec=td.SubpixelSpec())
    ex = np.real(media.epsilon_complex(sim, "Ex", F0))
    assert _at(sim, ex, "Ex", (-0.35, 0, 0)) == pytest.approx(1.088139, abs=2e-6)
    sim = _sim([_box()], subpixel_spec=td.SubpixelSpec(dielectric=td.Staircasing()))
    assert set(np.unique(np.real(media.epsilon_complex(sim, "Ex", F0)))) == {1.0, 4.0}
    sim = _sim([_box()], subpixel_spec=td.SubpixelSpec(dielectric=td.ContourPathAveraging()))
    np.testing.assert_array_equal(np.real(media.epsilon_complex(sim, "Ex", F0)), ex)


def test_the_mean_over_the_volume_for_metals():
    """Of a metal film between z = -0.23 and 0.32 (cells of 0.1): the components along its surfaces take
    the mean over their volume, those across it the medium at their position; without
    ``staircase_normal_component`` the mean as well. On a ball the first are those at least 60 degrees
    from the normal."""
    metal = td.Drude(eps_inf=1.0, coeffs=[(8e14, 1e13)])
    film = td.Structure(geometry=td.Box.from_bounds((-9, -9, -0.23), (9, 9, 0.32)), medium=metal)
    inside = complex(metal.eps_model(F0))

    def eps(spec, key, structure=film):
        return media.epsilon_complex(_sim([structure], subpixel_spec=spec), key, F0)

    steps, along, all_of_it = (td.SubpixelSpec(metal=m) for m in (
        td.Staircasing(), td.VolumetricAveraging(), td.VolumetricAveraging(staircase_normal_component=False)))
    assert set(np.unique(eps(steps, "Ex"))) == {1.0, inside}
    ex = eps(along, "Ex")[8, 8]
    share = np.real((ex - 1) / (inside - 1))
    assert np.sum(share) * 0.1 == pytest.approx(0.55, abs=0.02) and np.sum((share > 0) & (share < 1)) == 2
    np.testing.assert_array_equal(eps(along, "Ez"), eps(steps, "Ez"))
    np.testing.assert_array_equal(eps(along, "Ex"), eps(all_of_it, "Ex"))
    assert np.sum(np.real((eps(all_of_it, "Ez")[8, 8] - 1) / (inside - 1))) * 0.1 == pytest.approx(0.55, abs=0.04)
    ball = td.Structure(geometry=td.Sphere(center=(0.03, 0.01, 0.02), radius=0.5), medium=metal)
    one, two, three = (eps(s, "Ez", ball) for s in (steps, along, all_of_it))
    averaged = np.argwhere(~np.isin(two, [1.0, inside]))
    assert np.all(two[tuple(averaged.T)] == three[tuple(averaged.T)]) and len(averaged) > 100
    assert np.count_nonzero(np.isin(two, [1.0, inside]) & (two != three)) > 100 and np.any(one != two)


def test_periodic_axis_and_pml_follow_the_reference_solver():
    """The numbers are what the reference solver returns for these simulations."""
    # a substrate through the bottom of a periodic box: the first z line is half air
    sub = td.Structure(geometry=td.Box.from_bounds((-9, -9, -9), (9, 9, -0.213)),
                       medium=td.Medium(permittivity=2.1))
    ex = np.real(media.epsilon_complex(_sim([sub]), "Ex", F0))
    np.testing.assert_allclose(ex[5, 5, :3], [1.55, 2.1, 2.1])
    # a box that ends 1.8 cells before a PML is extruded through it; before an adiabatic
    # absorber it is not
    box = td.Structure(geometry=td.Box.from_bounds((0.25, -9, -9), (0.62, 9, 9)),
                       medium=td.Medium(permittivity=4.0))
    pml = td.BoundarySpec.all_sides(td.PML(num_layers=3))
    sim = _sim([box], periodic=False).updated_copy(boundary_spec=pml)
    assert geometry.clip_lines(sim) == ((5, 17),) * 3
    ex = np.real(media.epsilon_complex(sim, "Ex", F0))[:, 11, 11]
    np.testing.assert_allclose(ex[13:], [1.6] + [4.0] * 8)
    ey = np.real(media.epsilon_complex(sim, "Ey", F0))[:, 11, 11]
    np.testing.assert_allclose(ey[13:], [1.0] + [4.0] * 8)
    absorber = td.BoundarySpec.all_sides(td.Absorber(num_layers=3))
    sim = sim.updated_copy(boundary_spec=absorber)
    assert geometry.clip_lines(sim) == ((None, None),) * 3
    ex = np.real(media.epsilon_complex(sim, "Ex", F0))[:, 11, 11]
    np.testing.assert_allclose(ex[18:], 1.0)
    off = td.BoundarySpec.all_sides(td.PML(num_layers=3, extrude_structures=False))
    assert geometry.clip_lines(sim.updated_copy(boundary_spec=off)) == ((None, None),) * 3


def _ramp(**kw):
    """A medium whose permittivity is 2 + 5 (x + 0.4) as far as the box of ``_box`` goes."""
    x = np.array([-0.5, 0.5])
    values = np.broadcast_to(np.array([1.5, 6.5])[:, None, None], (2, 2, 2))
    return td.CustomMedium(permittivity=td.SpatialDataArray(values, coords={"x": x, "y": x, "z": x}),
                           interp_method="linear", **kw)


def test_a_medium_that_varies_in_space_is_averaged_with_its_local_value():
    """With its flag set, the surface cells hold the two means of the value at the position of the
    component and the medium outside, with the fractions a uniform medium has there."""
    sim, plain = _sim([_box(_ramp(subpixel=True))]), _sim([_box(td.Medium(permittivity=3.0))])
    for key in ("Ex", "Ey", "Ez"):
        eps = np.real(media.epsilon_complex(sim, key, F0))
        at = sim.grid[key]
        inside = 2.0 + 5.0 * (np.clip(at.x, LO[0], HI[0]) + 0.4)       # the box ends there
        mix, _ = geometry.mix_of(plain, key, F0, "plain")
        frac = np.where(mix.top == 1, 1.0, 0.0)
        frac.reshape(-1)[mix.cells] = mix.frac[:, 1]
        beta = np.zeros(eps.shape)
        beta.reshape(-1)[mix.cells] = mix.beta
        local = np.broadcast_to(inside[:, None, None], eps.shape)
        want = ((1 - beta) * (frac * local + 1 - frac)
                + beta / np.where(frac > 0, frac / np.clip(local, 0.1, None) + 1 - frac, 1.0))
        np.testing.assert_allclose(eps, want, rtol=1e-12)
        assert mix.cells.size > 100 and np.ptp(eps[frac == 1]) > 2


@pytest.mark.parametrize("averaged", [False, True])
def test_the_media_of_openem_that_vary_in_space(averaged):
    """The same block and slab written with openem.em have the same permittivity."""
    from openem import em

    x = np.array([-0.5, 0.5])
    values = np.broadcast_to(np.array([1.5, 6.5])[:, None, None], (2, 2, 2))

    def build(lib):
        data = lib.SpatialDataArray(values, coords={"x": x, "y": x, "z": x})
        medium = lib.CustomMedium(permittivity=data, interp_method="linear", subpixel=averaged)
        parts = [(lib.Box.from_bounds((-9, -9, 0.53), (9, 9, 0.67)), lib.Medium(permittivity=4.0)),
                 (lib.Box.from_bounds(LO, HI), medium)]
        return lib.Simulation(
            size=(1.2, 1.2, 1.6), run_time=1e-14, grid_spec=lib.GridSpec.uniform(dl=0.05),
            structures=[lib.Structure(geometry=g, medium=m) for g, m in parts],
            boundary_spec=lib.BoundarySpec.all_sides(lib.Periodic()))

    for key in ("Ex", "Ey", "Ez"):
        a, b = (np.real(media.epsilon_complex(build(lib), key, F0)) for lib in (td, em))
        np.testing.assert_allclose(b, a, rtol=1e-12)
        assert np.unique(np.round(a, 6)).size > 12


def test_a_medium_that_varies_in_space_leaves_the_other_surfaces_averaged():
    """Without its flag (Tidy3D's default) such a medium is given to the components that lie in it
    and to no other; the slab beside it is averaged as if it were alone."""
    slab = td.Structure(geometry=td.Box.from_bounds((-9, -9, 0.53), (9, 9, 0.67)),
                        medium=td.Medium(permittivity=4.0))
    sim = _sim([slab, _box(_ramp())])
    for key in ("Ex", "Ey", "Ez"):
        eps = np.real(media.epsilon_complex(sim, key, F0))
        at = sim.grid[key]
        x, y, z = np.meshgrid(at.x, at.y, at.z, indexing="ij")
        inside = np.asarray(_box().geometry.inside(x, y, z))
        np.testing.assert_allclose(eps[inside], 2.0 + 5.0 * (x[inside] + 0.4), rtol=1e-12)
        alone = np.real(media.epsilon_complex(_sim([slab]), key, F0))
        np.testing.assert_array_equal(eps[~inside], alone[~inside])
        assert ((alone > 1.01) & (alone < 3.99)).any()
    # as the background it fills whatever no structure covers
    eps = np.real(media.epsilon_complex(_sim([_box()], medium=_ramp()), "Ey", F0))
    assert _at(sim, eps, "Ey", (0.45, 0.45, 0.45)) == pytest.approx(2.0 + 5.0 * 0.8)
    assert _at(sim, eps, "Ey", (0.0, 0.0, 0.0)) == pytest.approx(4.0)


def test_a_2d_material_is_given_to_the_field_components_on_its_sheet(monkeypatch):
    """A ``Medium2D`` sheet has no thickness, so a volume average sees nothing of it. Tidy3D puts
    a volume medium on a grid plane in its place; the in-plane components that lie on that plane
    take it and the normal component does not. The numbers: the permittivity equals the one of
    that medium (which is what Tidy3D's own point sampling gives), and the sheet guides a mode
    with the effective index the add-on's averaging leads to (1.9290928)."""
    from openem import scene as scene_mod

    monkeypatch.setenv("OPENEM_MODE_CACHE", "0")
    f0, dl = 2.0e14, 0.05
    sheet = td.Medium2D.from_dispersive_medium(
        td.Lorentz(eps_inf=1.0, coeffs=((30.0, 2.0 * f0, 0.01 * f0),)), thickness=0.02)
    sim = td.Simulation(
        size=(6.0, 4.0, 0.0), grid_spec=td.GridSpec.uniform(dl=dl), run_time=4e-13,
        structures=[td.Structure(geometry=td.Box(center=(0, 0, 0), size=(td.inf, 0, td.inf)),
                                 medium=sheet)],
        sources=[td.ModeSource(center=(-2.0, 0, 0), size=(0, td.inf, td.inf), direction="+",
                               mode_spec=td.ModeSpec(num_modes=1), mode_index=0,
                               source_time=td.GaussianPulse(freq0=f0, fwidth=0.1 * f0))],
        boundary_spec=td.BoundarySpec(x=td.Boundary.pml(), y=td.Boundary.pml(),
                                      z=td.Boundary.periodic()),
        subpixel=True)
    equivalent = sim.volumetric_structures[0].medium
    row = int(np.argmin(np.abs(np.asarray(sim.grid["Ex"].y))))         # the sheet is at y = 0
    for key, axis in (("Ex", 0), ("Ez", 2)):
        eps = media.epsilon_complex(sim, key, f0)
        want = complex(equivalent.eps_comp(axis, axis, f0))
        assert abs(want) > 10                                          # a strong sheet, not air
        np.testing.assert_allclose(eps[:, row, 0], want, rtol=1e-12)
        rest = np.delete(eps, row, axis=1)
        np.testing.assert_allclose(rest, 1.0, rtol=0, atol=1e-12)
        # the same as tidy3d's own point sampling of its volume medium
        point = sim.updated_copy(subpixel=False)
        np.testing.assert_allclose(eps, media.epsilon_complex(point, key, f0), rtol=1e-6)
    np.testing.assert_allclose(media.epsilon_complex(sim, "Ey", f0), 1.0, rtol=0, atol=1e-12)

    sc = scene_mod.from_simulation(sim)
    assert sc.mode_sources[0].n_eff.real == pytest.approx(1.9290928, rel=1e-6)
    assert sc.dispersion is not None and sc.dispersion.n_entry == 2 * eps.shape[0]
    assert sorted(set(np.unique(sc.dispersion.comp).tolist())) == [0, 2]


def _from_tables(sc, comp, freq):
    """ε of one component at every cell, from what the time stepping works with: ε_∞, σ and the
    poles, and in a mixed cell both of its branches. The recursion of a pole is the trapezoidal
    rule, which gives at ``freq`` the value of the model at ``tan(π·freq·Δt)/(πΔt)``: returns
    ``(ε, that frequency)``."""
    from openem import cpml

    z = np.exp(-2j * np.pi * freq * sc.dt)
    at = np.tan(np.pi * freq * sc.dt) / (np.pi * sc.dt)
    eps = np.array(getattr(sc, f"eps_e{'xyz'[comp]}"), dtype=np.complex128).ravel()
    sigma = getattr(sc, f"sigma_e{'xyz'[comp]}")
    if sigma is not None:
        eps += 1j * np.ravel(sigma) / (2 * np.pi * at * cpml.EPSILON_0)

    def total(am1, b, ofs, pair):
        a = am1 + 1.0
        part = b * (1 + z) / (z - a)
        if pair:
            part = part + np.conj(b) * (1 + z) / (z - np.conj(a))
        return np.array([part[lo:hi].sum() for lo, hi in zip(ofs[:-1], ofs[1:])])

    d, m = sc.dispersion, sc.dispersion_mix
    here = d.comp == comp
    eps[d.cell[here]] += total(d.am1, d.b, d.pole_ofs, True)[here]
    if m is not None:
        here = m.comp == comp
        arith = m.eps_inf + total(m.pa, m.pb, m.p_ofs, True)
        harm = 1.0 / (m.zeta_inf + total(m.qa, m.qb, m.q_ofs, False))
        eps[m.cell[here]] = ((1 - m.beta) * arith + m.beta * harm)[here]
    return eps, at


def test_dispersive_media_get_the_averaged_permittivity():
    """The tables of a scene with a dispersive ball, a lossy box that cuts into it and glass give
    the averaged permittivity over the band: exactly where a cell holds one medium, where its
    permittivity is the arithmetic mean and where it is a mixed cell, and within the tolerance of
    the fit elsewhere. Some of the mixed cells hold three media."""
    from openem import scene as scene_mod
    from openem.scene import weights

    ball = td.Lorentz(eps_inf=2.0, coeffs=[(3.0, 1.7 * F0, 0.15 * F0)])
    sim = _sim([
        td.Structure(geometry=td.Box.from_bounds((-2, -2, -2), (2, 2, -0.12)),
                     medium=td.Medium(permittivity=2.1)),
        td.Structure(geometry=td.Sphere(center=(0.03, -0.02, 0.05), radius=0.47), medium=ball),
        td.Structure(geometry=td.Box.from_bounds((0.11, -0.3, -0.31), (0.7, 0.24, 0.33)),
                     medium=td.Medium(permittivity=6.0, conductivity=0.02))],
        monitors=[td.FieldMonitor(size=(0, 0, 0), freqs=[0.7 * F0, F0, 1.4 * F0], name="f")])
    sc = scene_mod.from_simulation(sim)
    mixed, fitted, three = 0, 0, 0
    for comp, key in enumerate(("Ex", "Ey", "Ez")):
        mediums = weights.media_columns(sim, comp)
        freqs = weights.fit_frequencies(sim, len(mediums))
        mix, _ = geometry.mix_of(sim, key, F0, media.mix_key(sim))
        w, cells, mask, _ = weights.decompose_full(sim, key, freqs, mediums)
        three += int(((cells["frac"] > 0).sum(axis=1) > 2).sum())
        exact = np.ones(mask.size, dtype=bool)
        exact[mix.cells[mix.beta > 0]] = False
        exact |= mask.ravel()
        mixed, fitted = mixed + int(mask.sum()), fitted + int((~exact).sum())
        for freq in (0.7 * F0, F0, 1.4 * F0):
            got, at = _from_tables(sc, comp, freq)
            want = media.epsilon_complex(sim, key, at).ravel()
            off = np.abs(got - want) / np.abs(want).max()
            assert off[exact].max() < 1e-9
            assert off.max() < 2 * weights.FIT_RTOL
    assert mixed > 100 and fitted > 10 and three > 10, (mixed, fitted, three)


def test_a_medium_that_varies_in_space_beside_a_dispersive_one():
    """Its cells get their own permittivity, and the surface of the dispersive ball stays
    averaged; two such media with the same mean do not get mixed up."""
    from openem import scene as scene_mod

    ball = td.Lorentz(eps_inf=2.0, coeffs=[(3.0, 1.7 * F0, 0.15 * F0)])
    x = np.array([-0.5, 0.5])
    down = np.broadcast_to(np.array([6.5, 1.5])[:, None, None], (2, 2, 2))
    down = td.CustomMedium(permittivity=td.SpatialDataArray(down, coords={"x": x, "y": x, "z": x}),
                           interp_method="linear")
    sim = _sim([
        td.Structure(geometry=td.Sphere(center=(0.03, -0.02, 0.05), radius=0.47), medium=ball),
        td.Structure(geometry=td.Box(center=(0, 0, 0.6), size=(0.7, 0.7, 0.2)), medium=_ramp()),
        td.Structure(geometry=td.Box(center=(0, 0, -0.6), size=(0.7, 0.7, 0.2)), medium=down)],
        monitors=[td.FieldMonitor(size=(0, 0, 0), freqs=[0.7 * F0, F0, 1.4 * F0], name="f")])
    sc = scene_mod.from_simulation(sim)
    assert sc.dispersion_mix is not None
    for comp, key in enumerate(("Ex", "Ey", "Ez")):
        for freq in (0.7 * F0, 1.4 * F0):
            got, at = _from_tables(sc, comp, freq)
            want = media.epsilon_complex(sim, key, at)
            assert (np.abs(got - want.ravel()) / np.abs(want).max()).max() < 4e-4
        assert np.ptp(np.real(want)[4:12, 8, 2]) > 2 and np.ptp(np.real(want)[4:12, 8, 13]) > 2
    lossy = _ramp(conductivity=_ramp().permittivity.copy(data=np.full((2, 2, 2), 0.01)))
    both = sim.updated_copy(structures=[sim.structures[0], sim.structures[1].updated_copy(medium=lossy)])
    with pytest.raises(NotImplementedError, match="subpixel"):
        scene_mod.from_simulation(both)


def test_a_narrow_band_needs_no_mixed_cells():
    """Over a narrow band far from the resonance every cell can be written with weights of the
    arithmetic mean, and is, because an ordinary cell takes less work in every step."""
    from openem import scene as scene_mod

    slow = td.Sellmeier(coeffs=[(1.1, 0.006), (0.4, 0.02)])
    sim = _sim([td.Structure(geometry=td.Sphere(center=(0, 0, 0), radius=0.47), medium=slow)],
               monitors=[td.FieldMonitor(size=(0, 0, 0), freqs=[F0], name="f")])
    sc = scene_mod.from_simulation(sim)
    assert sc.dispersion_mix is None
    for comp, key in enumerate(("Ex", "Ey", "Ez")):
        got, at = _from_tables(sc, comp, F0)
        want = media.epsilon_complex(sim, key, at).ravel()
        assert (np.abs(got - want) / np.abs(want)).max() < 2e-4


def test_only_the_values_of_tidy3d_are_kept_on_disk(monkeypatch, tmp_path):
    """OpenEM's own averaging answers from the fractions in memory: a file of the same name must
    neither be written nor be read, because it would hold the values of another averaging."""
    monkeypatch.setattr(media, "EPS_CACHE_DIR", tmp_path)
    sim = _sim([_box()])
    own = media.epsilon_complex(sim, "Ex", F0)
    assert not list(tmp_path.iterdir())
    np.savez_compressed(tmp_path / f"{media._eps_cache_key(sim, 'Ex', F0)}.npz", eps=np.zeros(1))
    assert np.array_equal(media.epsilon_complex(sim, "Ex", F0), own)

    stair = sim.updated_copy(subpixel=False)
    with media.local_subpixel(False):
        want = media.epsilon_complex(stair, "Ex", F0)
        (tmp_path / f"{media._eps_cache_key(stair, 'Ex', F0)}.npz").stat()
        assert np.array_equal(media.epsilon_complex(stair, "Ex", F0), want)


def test_the_fractions_belong_to_one_grid_and_one_set_of_boundaries():
    """What identifies the fractions in memory: the frequency does not matter, the boundaries do,
    because a periodic axis changes the volume on its first grid line."""
    sim = _sim([_box()])
    key = media.mix_key(sim)
    assert key == media.mix_key(sim.updated_copy(monitors=[]))
    walls = sim.updated_copy(boundary_spec=td.BoundarySpec.all_sides(td.PECBoundary()))
    assert walls.grid == sim.grid and key != media.mix_key(walls)
    assert key != media.mix_key(_sim([_box()], grid=td.GridSpec.uniform(dl=0.08)))


def test_the_flag_of_a_varying_medium_counts_when_its_data_are_constant():
    """The first design of an optimization often has one value everywhere: its surface is treated
    like that of any other design."""
    x = np.array([-0.5, 0.5])
    data = td.SpatialDataArray(np.full((2, 2, 2), 3.0), coords={"x": x, "y": x, "z": x})
    rough = td.CustomMedium(permittivity=data)
    assert rough.is_spatially_uniform and not rough.subpixel
    plain = np.real(media.epsilon_complex(_sim([_box(td.Medium(permittivity=3.0))]), "Ex", F0))
    for medium, same in ((rough, False), (rough.updated_copy(subpixel=True), True)):
        eps = np.real(media.epsilon_complex(_sim([_box(medium)]), "Ex", F0))
        assert set(np.unique(eps)) == {1.0, 3.0} if not same else np.array_equal(eps, plain)


def test_the_same_values_at_other_places_are_another_medium():
    """The positions of the data of a medium that varies in space are part of what identifies it:
    moved by a tenth of a micrometre, the same values give another permittivity."""
    def ramp(shift):
        data = _ramp().permittivity
        return td.CustomMedium(permittivity=td.SpatialDataArray(data.values, coords={
            "x": data.x.values + shift, "y": data.y.values, "z": data.z.values}),
            interp_method="linear")

    here, there = _sim([_box(ramp(0.0))]), _sim([_box(ramp(0.1))])
    assert media.mix_key(here) != media.mix_key(there)
    a, b = (np.real(media.epsilon_complex(sim, "Ey", F0)) for sim in (here, there))
    at = here.grid["Ey"]
    middle = _box().geometry.inside(*np.meshgrid(at.x, at.y, at.z, indexing="ij"))
    np.testing.assert_allclose((a - b)[middle], 0.5, rtol=1e-9)


def test_the_mode_solver_sees_the_same_permittivity(monkeypatch, tmp_path):
    """A strip waveguide 4.4 cells thick: staircasing makes the core too thick and the effective
    index 8% too high. The local mode solver has to see the averaged permittivity the time
    stepping uses, and its cache must keep the two apart."""
    from openem.scene import modes

    monkeypatch.setenv("OPENEM_MODE_CACHE_DIR", str(tmp_path))
    f0 = 1.934e14

    def waveguide(subpixel_spec):
        plane = dict(size=(0, 1.8, 1.4))
        return td.Simulation(
            size=(0.4, 2.4, 2.0), grid_spec=td.GridSpec.uniform(dl=0.05), run_time=1e-13,
            structures=[td.Structure(geometry=td.Box(center=(0, 0, 0), size=(td.inf, 0.5, 0.22)),
                                     medium=td.Medium(permittivity=12.1))],
            sources=[td.ModeSource(center=(-0.1, 0, 0), **plane, direction="+", mode_index=0,
                                   mode_spec=td.ModeSpec(num_modes=1),
                                   source_time=td.GaussianPulse(freq0=f0, fwidth=0.1 * f0))],
            monitors=[td.ModeMonitor(center=(0.1, 0, 0), **plane, freqs=[f0], name="m",
                                     mode_spec=td.ModeSpec(num_modes=1))],
            boundary_spec=td.BoundarySpec.all_sides(td.PML(num_layers=8)),
            subpixel=subpixel_spec)

    def n_eff(sim):
        subpixel.set_local_subpixel(bool(sim.subpixel))
        data = modes.mode_solver_data(sim, sim.monitors[0])
        return float(np.real(np.asarray(data.n_eff.values)).ravel()[0])

    averaged, staircased = waveguide(True), waveguide(False)
    assert modes.averaging_tag(averaged) == "|" + geometry.VERSION
    assert modes.averaging_tag(staircased) == ""
    # 2.3900 with the reference solver's averaging on this grid, 2.379 on a grid twice as fine
    assert n_eff(averaged) == pytest.approx(2.3884, abs=2e-3)
    assert n_eff(staircased) == pytest.approx(2.5775, abs=2e-3)
    assert n_eff(averaged) == pytest.approx(2.3884, abs=2e-3)          # read back from the cache
    assert len(list(tmp_path.glob("*.hdf5"))) == 2

    # with the add-on's averaging the key is the one it always was
    from tidy3d.plugins.mode import ModeSolver
    solver = ModeSolver(simulation=averaged, plane=td.Box(center=(0.1, 0, 0), size=(0, 1.8, 1.4)),
                        mode_spec=td.ModeSpec(num_modes=1), freqs=[f0])
    own = modes.mode_cache_key(solver)
    monkeypatch.setenv("OPENEM_SUBPIXEL", "extras")
    assert modes.averaging_tag(averaged) == "" and modes.mode_cache_key(solver) != own


@pytest.mark.parametrize("medium", [
    td.Medium(permittivity=4.0),
    td.Medium(permittivity=4.0, conductivity=0.3),
    td.AnisotropicMedium(xx=td.Medium(permittivity=4.0), yy=td.Medium(permittivity=5.0),
                         zz=td.Medium(permittivity=6.0)),
    td.Lorentz(eps_inf=2.0, coeffs=[(1.5, 4e14, 1e13)]),
], ids=["plain", "lossy", "anisotropic", "dispersive"])
def test_what_the_mode_solver_is_given(monkeypatch, medium):
    """The mode solver works with nine components of the permittivity. The six off the diagonal are
    zero unless a medium is a full tensor, and only then is tidy3d asked for them."""
    from openem.scene import modes
    from tidy3d.plugins.mode import ModeSolver

    sim = _sim([_box(medium)])
    solver = ModeSolver(simulation=sim, plane=td.Box(center=(0.04, 0, 0), size=(0, 1.2, 1.2)),
                        mode_spec=td.ModeSpec(num_modes=1), freqs=[F0])
    with modes.own_eps():
        given = solver._get_epsilon(F0)
        monkeypatch.setattr(modes, "_tensorial", lambda sim: True)
        asked = solver._get_epsilon(F0)
    assert given.shape == asked.shape and np.array_equal(given, asked)
    assert np.abs(given[[1, 2, 3, 5, 6, 7]]).max() == 0 < np.abs(given[[0, 4, 8]]).min()
    monkeypatch.undo()
    tensor = td.FullyAnisotropicMedium(permittivity=[[4, 0.2, 0], [0.2, 4, 0], [0, 0, 4]])
    assert modes._tensorial(_sim([_box(tensor)])) and not modes._tensorial(sim)


def test_permittivity_inside_a_box_and_its_slope():
    """What a shape gradient differences: the averaged permittivity of a perturbed copy inside a
    box. Moving one face of a block changes the cells that face cuts, at the rate the profile of
    the averaging volume gives (:mod:`openem.raster`)."""
    dl, eps_in = 0.1, 4.0
    lo, hi = np.array(LO), np.array(HI)

    def block(x_hi):
        return _sim([td.Structure(geometry=td.Box.from_bounds(tuple(lo), (x_hi, hi[1], hi[2])),
                                  medium=td.Medium(permittivity=eps_in))])

    sim = block(hi[0])
    box = td.Box.from_bounds((0.05, -0.45, -0.55), (0.65, 0.45, 0.55))
    for key in ("Ex", "Ey", "Ez"):
        values, coords = media.epsilon_in_box(sim, box, key, F0)
        reference = sim.epsilon(box, coord_key=key, freq=F0)      # point sampled: same positions
        for got, axis in zip(coords, "xyz"):
            assert np.allclose(got, np.asarray(reference.coords[axis].values), atol=1e-12)
        index = media.grid_indices(sim, sim.discretize(box), key)
        assert np.array_equal(values, media.epsilon_complex(sim, key, F0)[np.ix_(*index)])
        assert values.shape == np.asarray(reference.values).shape

    # The face x = 0.38 is 0.8 of the way through the volume of Ex at x = 0.35 (the field crosses
    # the face: the filled fraction is 1 - 4 (1 - t)^3 and the mean is harmonic), and 0.3 of the
    # way through the volumes of Ey and Ez at x = 0.4 (the field lies in the face: 3 t^2 - 2 t^3
    # and an arithmetic mean).
    h = 1e-3 * dl
    for key, x_node, slope_of_fraction, harmonic in (("Ex", 0.35, 12 * 0.2 ** 2, True),
                                                     ("Ey", 0.40, 6 * 0.3 * 0.7, False),
                                                     ("Ez", 0.40, 6 * 0.3 * 0.7, False)):
        plus, coords = media.epsilon_in_box(block(hi[0] + h), box, key, F0)
        minus, _ = media.epsilon_in_box(block(hi[0] - h), box, key, F0)
        slope = np.real(plus - minus) / (2 * h)
        changed = np.abs(slope) > 1e-6
        assert np.all(np.abs(coords[0][np.any(changed, axis=(1, 2))] - hi[0]) < dl)
        i = int(np.argmin(np.abs(coords[0] - x_node)))
        inner = np.ix_([i], np.abs(coords[1]) < 0.12, np.abs(coords[2]) < 0.22)
        eps_here = np.real(media.epsilon_in_box(sim, box, key, F0)[0])[inner]
        # d(eps)/d(face position), with d(fraction)/d(position) = slope_of_fraction / dl
        rate = slope_of_fraction / dl
        want = eps_here ** 2 * (1.0 - 1.0 / eps_in) * rate if harmonic else (eps_in - 1.0) * rate
        assert slope[inner].size >= 6
        assert np.allclose(slope[inner], want, rtol=2e-3)


def test_scene_builds_without_the_add_on():
    """The whole scene builder on a small simulation: averaged permittivity, PEC kept as a mask."""
    from openem import scene

    sim = _sim([td.Structure(geometry=td.Box.from_bounds((-9, -9, -9), (9, 9, -0.213)),
                             medium=td.Medium(permittivity=2.1)),
                td.Structure(geometry=td.Box.from_bounds((-0.33, -0.27, -0.213), (0.38, 0.22, 0.2)),
                             medium=td.Medium(permittivity=12.0)),
                td.Structure(geometry=td.Box.from_bounds((-0.25, -0.25, 0.25), (0.25, 0.25, 0.35)),
                             medium=td.PECMedium())],
               periodic=False, run_time=1e-12,
               monitors=[td.FieldMonitor(center=(0, 0, 0), size=(td.inf, td.inf, 0), freqs=[F0],
                                         name="f")])
    sc = scene.from_simulation(sim)
    ex = sc.eps_ex
    assert ex.shape == tuple(sim.grid.num_cells)
    values = np.unique(np.round(ex, 9))
    assert values.min() >= 1.0 and values.max() <= 12.0 and len(values) > 5
    assert sc.pec_ex is not None and sc.pec_ex.size > 0
    # under the ridge the substrate meets the silicon: no air in between
    k = int(np.argmin(np.abs(np.asarray(sim.grid.boundaries.z) + 0.2)))
    i = int(np.argmin(np.abs(np.asarray(sim.grid.centers.x) - 0.05)))
    j = int(np.argmin(np.abs(np.asarray(sim.grid.boundaries.y))))
    assert 2.1 < ex[i, j, k] < 12.0


def test_agrees_with_the_add_on_where_one_flat_face_cuts_a_cell(monkeypatch, add_on):
    sim = _sim([_box()])
    own = [np.real(media.epsilon_complex(sim, k, F0)) for k in ("Ex", "Ey", "Ez")]
    monkeypatch.setenv("OPENEM_SUBPIXEL", "extras")
    subpixel.set_local_subpixel(True)
    ref = [np.real(media.epsilon_complex(sim, k, F0)) for k in ("Ex", "Ey", "Ez")]
    for key, a, b in zip(("Ex", "Ey", "Ez"), own, ref):
        d = np.abs(a - b)
        # most interface cells are cut by one face and are identical; the rest sit within a cell
        # of an edge of the box, where the add-on switches to a coarser rule
        averaged = (a != 1) & (a != 4)
        assert np.count_nonzero(d[averaged] < 1e-5) > 0.55 * np.count_nonzero(averaged)
        assert abs(a.sum() - b.sum()) < 0.01 * a.sum()
    # the cells quoted in the other tests are among the identical ones
    assert _at(sim, ref[0], "Ex", (-0.35, 0, 0)) == pytest.approx(_at(sim, own[0], "Ex",
                                                                      (-0.35, 0, 0)), abs=2e-6)
