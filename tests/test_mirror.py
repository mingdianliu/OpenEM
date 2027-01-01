# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Structures given on one side of a symmetry plane only (``openem.scene.mirror``): the scene is that
of the whole structure, whatever stands on the lower side is ignored, and a simulation that is
symmetric already is left alone."""

from __future__ import annotations

import numpy as np
import pytest

from openem import em
from openem import scene as scene_mod
from openem.scene import mirror

F0 = 3e14


@pytest.fixture(params=["openem", "tidy3d"])
def lib(request, monkeypatch):
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    return em if request.param == "openem" else pytest.importorskip("tidy3d")


def _sim(lib, structures, symmetry=(1, -1, 0), center=(0.0, 0.0, 0.0)):
    pml = lib.Boundary.pml(num_layers=4)
    return lib.Simulation(
        center=center, size=(1.6, 1.2, 0.8), grid_spec=lib.GridSpec.uniform(dl=0.05),
        structures=structures, symmetry=symmetry, run_time=1e-14,
        sources=[lib.PlaneWave(
            center=(center[0], center[1], center[2] - 0.3), size=(lib.inf, lib.inf, 0), direction="+",
            source_time=lib.GaussianPulse(freq0=F0, fwidth=F0 / 10))],
        boundary_spec=lib.BoundarySpec(x=pml, y=pml, z=pml))


def _tables(sim):
    sc = scene_mod.from_simulation(sim)
    return sc, [sc.eps_ex, sc.eps_ey, sc.eps_ez]


def _same(a, b, rtol=1e-6):
    for u, v in zip(a, b):
        np.testing.assert_allclose(u, v, rtol=rtol)


def test_a_quarter_of_the_structure_is_enough(lib):
    """Shapes of every simple kind in the quarter above both planes, one of them on a plane and in a
    group, give the scene of all four quarters written out."""
    glass, silicon = lib.Medium(permittivity=2.25), lib.Medium(permittivity=12.0)
    at = (0.1, -0.2, 0.0)

    def shapes(sx, sy):
        x, y = at[0] + sx * 0.4, at[1] + sy * 0.32
        corners = np.array([(0.0, 0.0), (0.21, 0.02), (0.1, 0.17)]) * (sx, sy) + (at[0] + sx * 0.12,
                                                                                at[1] + sy * 0.08)
        return [lib.Structure(geometry=lib.Cylinder(center=(x, y, 0.02), radius=0.13, length=0.3),
                              medium=silicon),
                lib.Structure(geometry=lib.PolySlab(vertices=corners, slab_bounds=(-0.13, 0.12)),
                              medium=glass),
                lib.Structure(geometry=lib.Box(center=(x, at[1] + sy * 0.13, 0.27), size=(0.11, 0.13, 0.12)),
                              medium=glass)]

    base = lib.Structure(geometry=lib.GeometryGroup(geometries=[
        lib.Box(center=(at[0], at[1], -0.3), size=(lib.inf, lib.inf, 0.1)),
        lib.Cylinder(center=(at[0], at[1] + 0.4, 0.3), radius=0.07, length=0.1)]), medium=glass)
    rod = lib.Structure(geometry=lib.Cylinder(center=(at[0], at[1] - 0.4, 0.3), radius=0.07, length=0.1),
                        medium=glass)
    quarter = _sim(lib, [base, *shapes(1, 1)], center=at)
    whole = _sim(lib, [base, rod] + [st for i in range(3) for sx in (1, -1) for sy in (1, -1)
                                     for st in [shapes(sx, sy)[i]]], center=at)
    assert mirror.complete(whole) is whole and mirror.complete(quarter) is not quarter
    done = mirror.complete(quarter)
    assert mirror.complete(done) is done
    _same(_tables(quarter)[1], _tables(whole)[1])
    # and without the planes a quarter is a quarter
    alone = _tables(_sim(lib, [base, *shapes(1, 1)], symmetry=(0, 0, 0), center=at))[1]
    assert np.abs(alone[0] - _tables(whole)[1][0]).max() > 1


def test_what_lies_on_the_lower_side_does_not_count(lib):
    """A box that reaches over the plane counts with its upper part and the image of it, a shape
    below the plane not at all."""
    med = lib.Medium(permittivity=4.0)

    def box(lo, hi):
        return lib.Structure(geometry=lib.Box.from_bounds((lo, -0.2, -0.2), (hi, 0.2, 0.2)), medium=med)

    ball = lib.Structure(geometry=lib.Sphere(center=(-0.5, 0, 0), radius=0.2), medium=med)
    got = _tables(_sim(lib, [box(-0.7, 0.33), ball], symmetry=(1, 0, 0)))[1]
    _same(got, _tables(_sim(lib, [box(-0.33, 0.33)], symmetry=(1, 0, 0)))[1])
    # a triangle over the plane: its upper half and the image of that
    tri = np.array([(-0.5, -0.4), (0.4, -0.4), (0.4, 0.4)])
    slab = lib.Structure(geometry=lib.PolySlab(vertices=tri, slab_bounds=(-0.2, 0.2)), medium=med)
    ex = _tables(_sim(lib, [slab], symmetry=(1, 0, 0)))[1][0]
    n = ex.shape[0]
    np.testing.assert_allclose(ex, ex[::-1], atol=0.15)          # its surface cells are sampled
    free = _tables(_sim(lib, [slab], symmetry=(0, 0, 0)))[1][0]
    np.testing.assert_allclose(ex[n // 2 + 1:], free[n // 2 + 1:], atol=0.08)
    assert np.abs(ex[:n // 2] - free[:n // 2]).max() > 1


def test_slanted_walls_and_the_axis_of_the_shape(lib):
    """The image of a cone or of a slab with slanted walls about a plane across its axis stands on
    its head."""
    plane = mirror._Plane(2, 0.1, 1e-9)
    cone = lib.Cylinder(center=(0, 0, 0.5), radius=0.2, length=0.4, sidewall_angle=0.2,
                        reference_plane="bottom")
    slab = lib.PolySlab(vertices=[(-0.2, -0.2), (0.2, -0.2), (0.2, 0.3)], slab_bounds=(0.3, 0.7),
                        sidewall_angle=0.2, reference_plane="top")
    rng = np.random.default_rng(1)
    x, y, z = rng.uniform(-0.4, 0.4, (2, 1, 400)).tolist() + [rng.uniform(0.25, 0.75, (1, 400)).tolist()]
    x, y, z = (np.array(v)[0] for v in (x, y, z))
    from openem.scene.geometry import _inside
    for shape in (cone, slab):
        here = np.asarray(_inside(shape)(x, y, z))
        there = np.asarray(_inside(plane.image(shape))(x, y, 0.2 - z))
        assert here.any() and not here.all() and np.array_equal(here, there)
        assert plane.same(shape, plane.image(plane.image(shape)))


def test_half_of_a_design_of_pixels(lib):
    """A medium that varies in space, given over the upper half, against the unfolded one."""
    rng = np.random.default_rng(3)
    eps = 1 + 5 * rng.random((8, 6, 1))
    x, y = -0.4 + 0.1 * (np.arange(8) + 0.5), 0.1 * (np.arange(6) + 0.5)

    def design(values, y, lo):
        data = lib.SpatialDataArray(values, coords={"x": x, "y": y, "z": [0.0]})
        return lib.Structure(geometry=lib.Box.from_bounds((-0.4, lo, -0.1), (0.4, 0.6, 0.1)),
                             medium=lib.CustomMedium(permittivity=data))

    half = _sim(lib, [design(eps, y, 0.0)], symmetry=(0, -1, 0))
    both = np.concatenate([eps[:, ::-1], eps], axis=1)
    whole = _sim(lib, [design(both, np.concatenate([-y[::-1], y]), -0.6)], symmetry=(0, -1, 0))
    assert mirror.complete(whole) is whole
    a, b = _tables(half)[1], _tables(whole)[1]
    # the pixel edges are grid lines here: leave out the positions on them, where either pixel does
    np.testing.assert_allclose(a[1][::2, :, :][:, 1:], b[1][::2, :, :][:, 1:], rtol=1e-9)
    assert np.ptp(a[1]) > 3


@pytest.mark.parametrize("sign", (1, -1))
def test_uniform_cells_that_reach_beyond_the_domain_stay(lib, sign):
    """Half of the domain is 15.5 cells long here, so that the grid under a symmetry plane ends half
    a cell outside the domain. Bodies that are completed or taken out must not cost it those cells."""
    half = lib.Structure(geometry=lib.Box.from_bounds((-0.3, 0.1, -0.2), (0.3, 0.45, 0.2)),
                         medium=lib.Medium(permittivity=4.0))
    metal = lib.Structure(geometry=lib.Box(center=(0, 0.6, 0), size=(0.2, 0.2, 0.2)),
                          medium=lib.PECMedium())
    sim = lib.Simulation(
        size=(1.0, 3.1, 1.0), run_time=1e-13, structures=[half, metal], symmetry=(0, sign, 0),
        grid_spec=lib.GridSpec(grid_x=lib.UniformGrid(dl=0.1), grid_y=lib.UniformGrid(dl=0.1),
                               grid_z=lib.UniformGrid(dl=0.1)),
        boundary_spec=lib.BoundarySpec.all_sides(lib.PML()),
        sources=[lib.PointDipole(center=(0, 0, 0.35), polarization="Ex" if sign > 0 else "Ey",
                                 source_time=lib.GaussianPulse(freq0=F0, fwidth=F0 / 10))])
    lines = np.asarray(sim.grid.boundaries.y)
    layers = sim.num_pml_layers[1][1]
    assert lines[-1 - layers] > 1.55 + 0.04                # the case at hand
    whole = mirror.complete(sim)
    assert len(whole.structures) == 2 and whole is not sim
    np.testing.assert_array_equal(np.asarray(whole.grid.boundaries.y), lines)
    scene = scene_mod.from_simulation(sim)                 # takes the metal out as well
    np.testing.assert_allclose(np.asarray(scene.grid.y.edges) * 1e6, lines, rtol=1e-12, atol=1e-12)
