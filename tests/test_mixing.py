# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Subpixel averaging of a stack of shapes: visible fractions, the weight of the harmonic mean,
and the effective permittivity."""

import numpy as np
import pytest

from openem import mixing, raster
from openem.mixing import (Box, Cylinder, Lattice, Layer, Prism, Sampled, SlantedPrism, Sphere,
                           mix)

EDGES = [np.linspace(-0.8, 0.8, 17)] * 3                     # 16 cells of 0.1 per axis
LO, HI = np.array([-0.33, -0.27, -0.41]), np.array([0.38, 0.22, 0.36])


def _eps(layers, axis, values, edges=EDGES, **kw):
    lat = Lattice(edges, axis, **kw)
    m = mix(lat, layers)
    return lat, m, np.real(m.epsilon(values))


def _at(lat, eps, point):
    idx = tuple(int(np.argmin(np.abs(lat.coord[d] - point[d]))) for d in range(3))
    return eps[idx]


def test_lattice_positions_and_windows():
    lat = Lattice(EDGES, 0)
    assert lat.shape == (16, 16, 16)
    np.testing.assert_allclose(lat.coord[0][:2], [-0.75, -0.65])          # centres along x
    np.testing.assert_allclose(lat.coord[1][:2], [-0.8, -0.7])            # grid lines along y
    win = lat.window(LO, HI)
    # along x the cells [-0.4, -0.3] .. [0.3, 0.4]; along y the lines -0.3 .. 0.2 (+- half a cell)
    assert (win[0].start, win[0].stop) == (4, 12)
    np.testing.assert_allclose(lat.coord[1][win[1]], np.linspace(-0.3, 0.2, 6), atol=1e-12)
    vol = lat.volumes([4], [5], [6])
    np.testing.assert_allclose(vol.center, [[-0.35, -0.3, -0.2]], atol=1e-12)
    np.testing.assert_allclose(vol.volume, [0.1 ** 3 / 3])


def test_one_flat_face_reproduces_the_reference_solver():
    """Cells cut by one face of an off-grid box. The numbers are what the reference solver's
    subpixel averaging returns for this box (eps 4 in eps 1, 0.1 grid)."""
    layers = [Layer(Box(LO, HI), 1)]
    lat, m, ex = _eps(layers, 0, [1.0, 4.0])
    assert m.sampled == 0
    # a face normal to the component: harmonic mean
    assert _at(lat, ex, (-0.35, 0.0, 0.0)) == pytest.approx(1.088139, abs=2e-6)
    assert _at(lat, ex, (+0.35, 0.0, 0.0)) == pytest.approx(3.649634, abs=2e-6)
    # a face parallel to it: arithmetic mean
    assert _at(lat, ex, (0.05, -0.3, 0.0)) == pytest.approx(1.312, abs=1e-9)
    assert _at(lat, ex, (0.05, +0.2, 0.0)) == pytest.approx(3.352, abs=1e-9)
    assert _at(lat, ex, (0.05, 0.0, -0.4)) == pytest.approx(2.944, abs=1e-9)
    assert _at(lat, ex, (0.05, 0.0, +0.4)) == pytest.approx(1.084, abs=1e-9)
    lat, _, ey = _eps(layers, 1, [1.0, 4.0])
    assert _at(lat, ey, (-0.3, 0.05, 0.0)) == pytest.approx(3.687999, abs=2e-6)
    assert _at(lat, ey, (+0.4, 0.05, 0.0)) == pytest.approx(1.648, abs=1e-9)
    assert _at(lat, ey, (0.0, -0.25, 0.0)) == pytest.approx(3.021147, abs=2e-6)
    assert _at(lat, ey, (0.0, +0.25, 0.0)) == pytest.approx(1.024590, abs=2e-6)
    lat, _, ez = _eps(layers, 2, [1.0, 4.0])
    assert _at(lat, ez, (0.0, 0.0, -0.45)) == pytest.approx(1.003009, abs=2e-6)
    assert _at(lat, ez, (0.0, 0.0, +0.35)) == pytest.approx(2.262442, abs=2e-6)
    # far from the surface nothing is mixed
    assert _at(lat, ez, (0.0, 0.0, 0.05)) == 4.0 and _at(lat, ez, (0.7, 0.7, 0.75)) == 1.0


@pytest.mark.parametrize("shape, volume", [
    (Box(LO, HI), float(np.prod(HI - LO))),
    (Sphere([0.013, -0.021, 0.034], 0.47), 4 / 3 * np.pi * 0.47 ** 3),
    (Cylinder([0.013, -0.021, 0.0], 0.47, 2, -0.41, 0.36), np.pi * 0.47 ** 2 * 0.77),
    (Cylinder([0.0, 0.013, -0.021], 0.3, 0, -0.33, 0.38), np.pi * 0.3 ** 2 * 0.71),
    (Prism([[-0.4, -0.3], [0.45, -0.2], [0.1, 0.5]], 1, -0.27, 0.22),
     0.5 * abs((0.85) * (0.8) - (0.5) * (0.1)) * 0.49),
])
def test_the_three_components_together_hold_the_whole_shape(shape, volume):
    """The volumes of the three components fill space, so the fractions add up to the volume of
    the shape."""
    total = 0.0
    for axis in range(3):
        lat = Lattice(EDGES, axis)
        m = mix(lat, [Layer(shape, 1)])
        assert m.sampled == 0
        cell_volume = 0.1 ** 3 / 3
        total += cell_volume * (np.count_nonzero(m.top == 1) + m.frac[:, 1].sum())
        assert np.all((m.frac > 0) | (m.frac == 0)) and np.allclose(m.frac.sum(axis=1), 1.0)
        assert np.all(m.top.reshape(-1)[m.cells] == 0)         # mixed cells sit on the background
    # a box is exact; curved and slanted walls go through a 16-point quadrature per cell
    assert total == pytest.approx(volume, rel=1e-9 if isinstance(shape, Box) else 1e-4)


def test_weight_of_the_harmonic_mean():
    # a sphere: the squared direction cosine of the radius, per component
    c = np.array([0.013, -0.021, 0.034])
    for axis in range(3):
        lat = Lattice(EDGES, axis)
        m = mix(lat, [Layer(Sphere(c, 0.47), 1)])
        idx = np.unravel_index(m.cells, lat.shape)
        pos = np.stack([lat.coord[d][idx[d]] for d in range(3)], axis=1) - c
        np.testing.assert_allclose(m.beta, pos[:, axis] ** 2 / np.sum(pos ** 2, axis=1))
    # a box: 0 or 1 away from the edges, in between along them
    lat = Lattice(EDGES, 0)
    m = mix(lat, [Layer(Box(LO, HI), 1)])
    assert np.count_nonzero(m.beta == 1.0) > 20 and np.count_nonzero(m.beta == 0.0) > 100
    between = (m.beta > 0) & (m.beta < 1)
    assert 0 < np.count_nonzero(between) < 0.4 * m.beta.size
    # the wall of a cylinder along z has no z component; its caps have nothing else
    lat = Lattice(EDGES, 2)
    m = mix(lat, [Layer(Cylinder([0.0, 0.0, 0.0], 0.47, 2, -0.41, 0.36), 1)])
    idx = np.unravel_index(m.cells, lat.shape)
    radius = np.hypot(lat.coord[0][idx[0]], lat.coord[1][idx[1]])
    assert np.all(m.beta[radius < 0.3] == 1.0)                  # caps: Ez is perpendicular
    wall = np.abs(lat.coord[2][idx[2]]) < 0.2
    assert np.all(m.beta[wall] == 0.0)                          # wall: Ez is parallel


def test_stacked_layers_leave_no_background():
    """Two boxes that share a face inside a cell: exact fractions, and none of the background."""
    z0 = 0.013                                                   # between the lines 0.0 and 0.1
    layers = [Layer(Box([-9, -9, -9], [9, 9, z0]), 1), Layer(Box([-9, -9, z0], [9, 9, 9]), 2)]
    for axis in range(3):
        lat = Lattice(EDGES, axis)
        m = mix(lat, layers)
        assert m.sampled == 0
        np.testing.assert_allclose(m.frac[:, 0], 0.0, atol=1e-12)
        eps = np.real(m.epsilon([1.0, 2.0, 12.0]))
        k = np.unravel_index(m.cells, lat.shape)[2]
        zc = lat.coord[2][k]
        if axis == 2:      # cell centre 0.05, cut at 0.013 along the component: harmonic
            t = (z0 - 0.0) / 0.1
            f1 = 4 * t ** 3
            np.testing.assert_allclose(zc, 0.05)
            np.testing.assert_allclose(eps.reshape(-1)[m.cells], 1 / (f1 / 2 + (1 - f1) / 12))
        else:              # line 0.0, cut 0.013 above it: arithmetic
            t = (z0 + 0.05) / 0.1
            f1 = 3 * t ** 2 - 2 * t ** 3
            np.testing.assert_allclose(zc, 0.0, atol=1e-12)
            np.testing.assert_allclose(eps.reshape(-1)[m.cells], f1 * 2 + (1 - f1) * 12)
    # the same stack written as overlapping boxes: the later one covers the earlier one
    over = [Layer(Box([-9, -9, -9], [9, 9, 9]), 1), Layer(Box([-9, -9, z0], [9, 9, 9]), 2)]
    for axis in range(3):
        lat = Lattice(EDGES, axis)
        np.testing.assert_allclose(mix(lat, over).epsilon([1.0, 2.0, 12.0]),
                                   mix(lat, layers).epsilon([1.0, 2.0, 12.0]), rtol=1e-12)


def test_painter_order():
    big, small = Box([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]), Box([-0.23, -0.23, -0.23], [0.23, 0.23, 0.23])
    lat = Lattice(EDGES, 1)
    under = mix(lat, [Layer(small, 2), Layer(big, 1)]).epsilon([1.0, 4.0, 9.0])
    alone = mix(lat, [Layer(big, 1)]).epsilon([1.0, 4.0])
    np.testing.assert_array_equal(under, alone)                 # the small box is covered
    over = mix(lat, [Layer(big, 1), Layer(small, 2)]).epsilon([1.0, 4.0, 9.0])
    assert _at(lat, np.real(over), (0.0, 0.05, 0.0)) == 9.0
    assert _at(lat, np.real(over), (0.4, 0.05, 0.0)) == 4.0
    # a cell on the surface of the small box mixes 9 with 4, not with the background
    v = _at(lat, np.real(over), (0.2, 0.05, 0.0))
    assert 4.0 < v < 9.0


def _brute(lat, cell, layers, values, k=200000, seed=0):
    """Monte Carlo over the volume of one cell: per-medium fractions with the painter's rule."""
    rng = np.random.default_rng(seed)
    idx = np.unravel_index(cell, lat.shape)
    vol = lat.volumes([idx[0]], [idx[1]], [idx[2]])
    a = vol.axis
    u, v = raster.transverse(a)
    t = rng.uniform(-1, 1, size=k)
    s = 1 - np.abs(t)
    pu = rng.uniform(-vol.minus[0, 0], vol.plus[0, 0], size=k)
    pv = rng.uniform(-vol.minus[0, 1], vol.plus[0, 1], size=k)
    keep = (pu >= -vol.minus[0, 0] * s) & (pu <= vol.plus[0, 0] * s) \
        & (pv >= -vol.minus[0, 1] * s) & (pv <= vol.plus[0, 1] * s)
    p = np.empty((int(keep.sum()), 3))
    p[:, a] = vol.center[0, a] + vol.half_a[0] * t[keep]
    p[:, u] = vol.center[0, u] + pu[keep]
    p[:, v] = vol.center[0, v] + pv[keep]
    seen = np.zeros(len(p), dtype=int)
    for layer in layers:
        seen[layer.shape.inside(p[:, 0], p[:, 1], p[:, 2])] = layer.medium
    return np.bincount(seen, minlength=len(values)) / len(p)


def test_fractions_against_sampling_for_every_kind_of_cell():
    """A sphere half sunk into a substrate, a box on top and a prism through all of it: cells cut
    by one shape, by several boxes, and by a curved surface together with something else."""
    layers = [Layer(Box([-9, -9, -9], [9, 9, -0.113]), 1),
              Layer(Sphere([0.02, -0.03, -0.1], 0.33), 2),
              Layer(Box([-0.21, -0.37, 0.18], [0.44, 0.29, 0.41]), 3),
              Layer(Prism([[-0.55, -0.5], [-0.2, -0.45], [-0.3, 0.1]], 2, -0.31, 0.27), 4)]
    values = np.array([1.0, 2.1, 12.0, 4.0, 6.5])
    rng = np.random.default_rng(1)
    for axis in range(3):
        lat = Lattice(EDGES, axis)
        m = mix(lat, layers)
        assert m.sampled > 0 and m.sampled < 0.2 * m.cells.size
        np.testing.assert_allclose(m.frac.sum(axis=1), 1.0)
        nmix = np.count_nonzero(m.frac > 1e-9, axis=1)
        picks = np.concatenate([rng.choice(np.flatnonzero(nmix == 2), 12, replace=False),
                                rng.choice(np.flatnonzero(nmix >= 3), 12, replace=False)])
        for row in picks:
            ref = _brute(lat, m.cells[row], layers, values, seed=int(row))
            np.testing.assert_allclose(m.frac[row], ref, atol=0.03)
        # exactly computed cells are much closer than that
        exact_rows = rng.choice(np.flatnonzero(nmix == 2), 40, replace=False)
        err = [np.abs(m.frac[r] - _brute(lat, m.cells[r], layers, values, seed=int(r))).max()
               for r in exact_rows]
        assert np.median(err) < 3e-3


def test_sampled_shape_agrees_with_the_exact_one():
    box = Box(LO, HI)
    generic = Sampled(box.inside, LO, HI)
    for axis in range(3):
        lat = Lattice(EDGES, axis)
        exact = np.real(mix(lat, [Layer(box, 1)]).epsilon([1.0, 4.0]))
        approx = np.real(mix(lat, [Layer(generic, 1)]).epsilon([1.0, 4.0]))
        # the same cells are pure, and the mixed ones agree to the accuracy of the sampling
        diff = np.abs(exact - approx)
        assert diff.max() < 0.3 and np.count_nonzero(diff > 0.1) < 0.07 * np.count_nonzero(diff)
        assert abs(exact.sum() - approx.sum()) < 0.01 * (exact.sum() - exact.size)


def test_a_sampled_ring_has_the_permittivity_of_two_discs():
    """A curved wall meets the cells at every angle. The ring as one sampled shape against the ring
    as a disc with a smaller one on top, whose cells are computed exactly."""
    edges = [np.linspace(-1.1, 1.1, 56), np.linspace(-1.1, 1.1, 61), np.linspace(-0.2, 0.2, 9)]
    outer, inner = Cylinder([0, 0, 0], 1.0, 2, -9, 9), Cylinder([0, 0, 0], 0.6, 2, -9, 9)
    ring = Sampled(lambda x, y, z: outer.inside(x, y, z) & ~inner.inside(x, y, z), [-1, -1, -9], [1, 1, 9])
    for axis in range(3):
        lat = Lattice(edges, axis)
        exact = mix(lat, [Layer(outer, 1), Layer(inner, 2)])
        want = exact.epsilon([2.0, 12.0, 2.0]).real
        off = (mix(lat, [Layer(ring, 1)]).epsilon([2.0, 12.0]).real - want).reshape(-1)[exact.cells]
        assert abs(off.mean()) < 0.05 and off.std() < 0.3, (axis, off.mean(), off.std())


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("cut", [0.0, 0.03, 0.05])
def test_a_body_drawn_in_pieces_has_the_averages_of_the_whole_one(axis, cut):
    """The face between two pieces of one medium is no interface, whether the pieces touch or
    overlap, on a grid line or inside a cell. (What is left is in cells that hold a part of one piece
    only: the face at the end of a box counts a little there, 0.015 at most, in a whole box too.)"""
    lat = Lattice(EDGES, axis)
    values = [1.0, 2.0, 12.0]
    under = Layer(Box([-9, -9, -9], [9, 9, LO[2]]), 1)
    want = mix(lat, [under, Layer(Box(LO, HI), 2)]).epsilon(values).real
    for more in (0.0, 0.02):
        left, right = Box(LO, [cut + more, *HI[1:]]), Box([cut, *LO[1:]], HI)
        got = mix(lat, [under, Layer(left, 2), Layer(right, 2)]).epsilon(values).real
        assert np.abs(got - want).max() < 0.02, more
    # a taper, whose pieces do not make up a box: the joined body is sampled
    def taper(x0, x1):
        half = [0.3 - 0.2 * x for x in (x0, x1)]
        return Prism([[x0, -half[0]], [x1, -half[1]], [x1, half[1]], [x0, half[0]]], 2, -0.3, 0.3)

    whole = mix(lat, [Layer(taper(-0.6, 0.6), 1)]).epsilon([1.0, 12.0]).real
    parts = mix(lat, [Layer(taper(-0.6, cut), 1), Layer(taper(cut, 0.6), 1)]).epsilon([1.0, 12.0]).real
    assert np.abs(parts - whole).max() < 0.2


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_an_inner_corner_of_two_boxes_follows_their_faces(axis):
    """The cells at the inner corner of a cross of two boxes: as many sample points have it, and without
    a jump when a face moves, which the slope of a result with the size of a box needs."""
    lat = Lattice(EDGES, axis)

    def cross(x):
        return [Layer(Box([-9, -0.25, -0.3], [9, 0.25, 0.3]), 1),
                Layer(Box([-x, -0.6, -0.3], [x, 0.6, 0.3]), 1)]

    def eps(x):
        return mix(lat, cross(x)).epsilon([1.0, 12.0]).real

    shapes = [layer.shape for layer in cross(0.4)]
    both = Sampled(lambda x, y, z: shapes[0].inside(x, y, z) | shapes[1].inside(x, y, z), [-9] * 3, [9] * 3)
    want = mix(lat, [Layer(both, 1)]).epsilon([1.0, 12.0]).real
    alone, sampled = (mix(lat, [Layer(shape, 1)]).epsilon([1.0, 12.0]).real
                      for shape in (shapes[0], Sampled(shapes[0].inside, [-9] * 3, [9] * 3)))
    assert np.abs(eps(0.4) - want).max() < 3 * max(np.abs(alone - sampled).max(), 0.1)      # as for one box
    assert abs((eps(0.4) - want).sum()) < 6e-3 * (want - 1).sum()
    steps = np.array([np.abs(eps(x + 1e-5) - eps(x)).max() for x in np.linspace(0.3, 0.5, 41)])
    assert steps.max() < 0.02                       # 11 times the share of a cell that a face passes


def test_staircased_media_and_volumetric_mean():
    lat = Lattice(EDGES, 0)
    box = Box(LO, HI)
    x, y, z = np.meshgrid(*lat.coord, indexing="ij")
    in_box = box.inside(x, y, z)
    m = mix(lat, [Layer(box, 1)], staircased=[1])
    assert m.cells.size == 0
    np.testing.assert_array_equal(m.top == 1, in_box)
    # a staircased shape on top of an averaged one: no cell mixes the two
    ball = Sphere([0, 0, 0], 0.6)
    m = mix(lat, [Layer(ball, 1), Layer(box, 2)], staircased=[2])
    eps = m.epsilon([1.0, 4.0, -20 + 1j])
    assert np.all(eps[in_box] == -20 + 1j)
    assert np.all(np.imag(eps[~in_box]) == 0) and np.all(np.real(eps[~in_box]) >= 1)
    assert m.cells.size > 0                               # the sphere against the background
    # an averaged shape on top of a staircased one: the cells its surface cuts inside the other
    # take what lies at the position of the field component
    m = mix(lat, [Layer(box, 1), Layer(Sphere([0.3, 0.2, 0.3], 0.31), 2)], staircased=[1])
    eps = m.epsilon([1.0, -20 + 1j, 4.0])
    in_ball = Sphere([0.3, 0.2, 0.3], 0.31).inside(x, y, z)
    assert np.all(eps[in_box & ~in_ball] == -20 + 1j) and np.all(np.imag(eps[in_ball]) == 0)
    held = np.imag(eps) != 0
    np.testing.assert_array_equal(held, in_box & ~in_ball)
    # a staircased background
    m = mix(lat, [Layer(ball, 1)], staircased=[0])
    assert m.cells.size == 0
    np.testing.assert_array_equal(m.top == 1, ball.inside(x, y, z))
    # a sheet has no volume, and still takes the positions that lie on it
    z0 = lat.coord[2][9]                                  # a grid line, inside the slab below
    sheet = Box([-0.33, -0.27, z0], [0.38, 0.22, z0])
    m = mix(lat, [Layer(Box([-9, -9, -9], [9, 9, 0.13]), 1), Layer(sheet, 2)], staircased=[2])
    on_sheet = sheet.inside(x, y, z)
    assert on_sheet.any()
    np.testing.assert_array_equal(m.top == 2, on_sheet)
    assert not np.isin(np.flatnonzero(on_sheet), m.cells).any()
    # arithmetic mean everywhere
    m = mix(lat, [Layer(box, 1)])
    vol = np.real(m.epsilon([1.0, 4.0], volumetric=True))
    np.testing.assert_allclose(vol.reshape(-1)[m.cells], 1 + 3 * m.frac[:, 1])
    assert np.all(vol >= np.real(m.epsilon([1.0, 4.0])) - 1e-12)


def _bodies(z0, z1):
    square = [(-0.33, -0.27), (0.38, -0.27), (0.38, 0.22), (-0.33, 0.22)]
    yield Box([-0.33, -0.27, z0], [0.38, 0.22, z1])
    yield Cylinder([0.0, 0.0, 0.0], 0.45, 2, z0, z1)
    yield Prism(np.array(square), 2, z0, z1)
    yield SlantedPrism(np.array(square), 0.9 * np.array(square), 2, z0, z1)


@pytest.mark.parametrize("below, above", [(0, 0), (-2e-16, 3e-14), (3e-14, -2e-16), (2e-14, 2e-14),
                                          (-2e-14, -2e-14)])
def test_a_grid_line_that_misses_a_face_by_rounding_lies_on_it(below, above):
    # a staircased body holds the field components on its faces, whichever way the grid line was rounded
    lines = EDGES[2].copy()
    z0, z1 = lines[4], lines[11]
    lines[4], lines[11] = z0 + below, z1 + above
    for axis in (0, 1):
        for body in _bodies(z0, z1):
            m = mix(Lattice([EDGES[0], EDGES[1], lines], axis), [Layer(body, 1)], staircased=[1])
            held = np.flatnonzero((m.top == 1).any(axis=(0, 1)))
            np.testing.assert_array_equal(held, np.arange(4, 12), err_msg=type(body).__name__)


def test_two_staircased_bodies_that_share_a_face_leave_it_to_the_later_one():
    lines = EDGES[2].copy()
    lines[8] += 1e-14
    low, high = Box([-9, -9, -0.41], [9, 9, EDGES[2][8]]), Box([-9, -9, EDGES[2][8]], [9, 9, 0.41])
    for order, there in (((low, high), 2), ((high, low), 2)):
        layers = [Layer(body, k + 1) for k, body in enumerate(order)]
        m = mix(Lattice([EDGES[0], EDGES[1], lines], 0), layers, staircased=[1, 2])
        assert np.all(m.top[:, :, 8] == there)


def test_the_straight_walls_of_a_prism_are_flat_faces():
    prism = Prism([(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, 3.0), (0.0, 3.0)], 2, 0.0, 1.0)
    on = np.array([(0.0, 1.5), (2.0, 0.5), (1.5, 1.0), (1.0, 2.0), (0.5, 3.0), (0.5, 0.0), (1.0, 1.0)])
    out = np.array([(1.0, 0.0), (-1.0, 0.0), (0.0, -1.0), (-1.0, 0.0), (0.0, -1.0), (0.0, 1.0), (-1.0, -1.0)])
    for off, held in ((0.0, True), (1e-14, True), (-1e-14, True), (1e-3, True), (-1e-3, False)):
        p, q = (on + off * out).T                       # to the inner side, and to the outer one
        assert (prism.holds(p, q, np.full(p.shape, 0.5)) == held).all()
    p, q = (on - 1e-14 * out).T
    assert not prism.inside(p, q, np.full(p.shape, 0.5)).any()      # the averaging goes by the numbers
    round_ = Cylinder((0.0, 0.0, 0.0), 1.0, 2, 0.0, 1.0)
    assert not round_.holds(1.0 + 1e-12, 0.0, 0.5)


def test_points_on_the_edges_of_a_polygon():
    angle = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    ring = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    middle, normal = (ring + np.roll(ring, -1, axis=0)) / 2, np.stack([np.cos(angle), np.sin(angle)], axis=1)
    for off, on in ((0.0, True), (0.9e-9, True), (-0.9e-9, True), (3e-9, False), (-3e-9, False)):
        p, q = (middle + off * normal).T
        assert (raster.polygon_on_edge(ring, p, q, 1e-9) == on).all()
    p, q = np.random.default_rng(0).uniform(-1.2, 1.2, (2, 5000))
    assert not raster.polygon_on_edge(ring, p, q, 1e-9).any()
    assert raster.polygon_on_edge(ring, p[:0], q[:0], 1e-9).shape == (0,)


def test_an_edge_that_only_passes_near_a_position_adds_no_cell():
    """The distance is that to the edge itself, not to the line through it, and only positions on
    the edge count."""
    turned = np.array([(-0.31, -0.42), (0.52, -0.17), (0.27, 0.66), (-0.56, 0.41)]) + 0.0037
    angle = np.linspace(0, 2 * np.pi, 3000, endpoint=False)
    ring = 0.4999 * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    x, y = np.meshgrid(np.linspace(-1, 1, 201), np.linspace(-1, 1, 201), indexing="ij")
    for vertices in (turned, ring):
        prism = Prism(vertices, 2, 0.0, 1.0)
        np.testing.assert_array_equal(prism.holds(x, y, 0.5), prism.inside(x, y, 0.5))
    # on the continuation of an edge, at any distance from its end but the margin
    square = Prism([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], 2, 0.0, 1.0)
    beyond = np.array([1e-6, 0.1, 1.0, -1e-6 - 1, -1.1])
    assert not square.holds(1 + beyond, 1.0, 0.5).any()
    assert not square.holds(1.0, 1 + beyond, 0.5).any()
    # a slanted edge through grid positions: those on it, and no other, are gained
    diamond = Prism([(-0.5, 0.0), (0.0, -0.5), (0.5, 0.0), (0.0, 0.5)], 2, 0.0, 1.0)
    gained = diamond.holds(x, y, 0.5) & ~diamond.inside(x, y, 0.5)
    assert gained.any() and np.abs(np.abs(x) + np.abs(y) - 0.5)[gained].max() < 1e-9
    assert diamond.holds(x, y, 0.5).sum() == (np.abs(x) + np.abs(y) < 0.5 + 1e-9).sum()


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_shape_that_cannot_be_seen_does_not_count(monkeypatch, axis):
    # rings drawn as discs one on top of the other: all of them end in the planes z = -0.41 and 0.36
    radii = np.array([0.75, 0.6, 0.45, 0.3, 0.15])
    discs = [Layer(Cylinder([0.0, 0.0, 0.0], r, 2, LO[2], HI[2]), 1 + k % 2) for k, r in enumerate(radii)]
    lat = Lattice(EDGES, axis)
    m = mix(lat, discs)
    monkeypatch.setattr(mixing, "_hidden", lambda lat, layers, shape, index, over: over < -9)
    every = mix(lat, discs)
    # the fractions are those of the whole stack, or computed where they were sampled (against
    # 64^3 points in a cell: off by at most 0.00040 there, and by 0.00044 before)
    np.testing.assert_array_equal(m.cells, every.cells)
    np.testing.assert_allclose(m.frac, every.frac, atol=1e-3)
    assert m.sampled < every.sampled
    # where only two of the discs can be seen, these two alone make the same normal
    x, y, _ = np.meshgrid(*lat.coord, indexing="ij")
    r = np.hypot(x, y).reshape(-1)[m.cells]
    worst = 0.0
    for k in range(4):
        two = (r < radii[k] - 0.1) & (r > (radii[k + 2] + 0.1 if k < 3 else -1.0))
        alone = mix(lat, discs[k:k + 2], 3)
        at = np.searchsorted(alone.cells, m.cells[two])
        np.testing.assert_array_equal(alone.cells[at], m.cells[two])
        np.testing.assert_allclose(m.beta[two], alone.beta[at], atol=1e-3)
        worst = max(worst, np.abs(every.beta[two] - alone.beta[at]).max())
    assert worst > 0.1                                       # the hidden discs turned it


def test_complex_values_and_periodic_lattice():
    lat = Lattice(EDGES, 2, periodic=(True, True, False))
    m = mix(lat, [Layer(Box([-9, -9, -0.123], [9, 9, 0.277]), 1)])
    eps = m.epsilon([1.0, 4.0 + 0.5j])
    assert eps.dtype == np.complex128 and eps.shape == (16, 16, 16)
    # a slab: the value depends on z only
    assert np.allclose(eps, eps[:1, :1, :])
    # non-uniform grid, first line of a non-periodic axis: the volume reaches a mirror cell
    edges = [np.array([0.0, 0.1, 0.3, 0.6]), np.array([0.0, 0.2, 0.4]), np.array([0.0, 0.5, 1.0])]
    lat = Lattice(edges, 0)
    np.testing.assert_allclose(lat.minus[1], [0.1, 0.1])
    lat = Lattice(edges, 0, periodic=(False, True, False))
    np.testing.assert_allclose(lat.minus[1], [0.1, 0.1])
    lat = Lattice(edges, 1, periodic=(True, False, False))
    np.testing.assert_allclose(lat.minus[0], [0.15, 0.05, 0.1])
    np.testing.assert_allclose(lat.plus[0], [0.05, 0.1, 0.15])


def test_many_boxes_in_one_cell_and_thin_layers():
    # five thin layers inside the volume around the line z = 0: more boxes than the exact path
    # takes, so the cell is sampled. Flat layers across the volume are what 512 points do worst: over many
    # such stacks the share of one medium is 1.7 per cent off (rms), at most 6
    z = np.linspace(-0.04, 0.04, 6)
    layers = [Layer(Box([-9, -9, z[i]], [9, 9, z[i + 1]]), 1 + i % 2) for i in range(5)]
    lat = Lattice(EDGES, 0)
    m = mix(lat, layers)
    assert m.sampled == 16 * 16
    np.testing.assert_allclose(m.frac.sum(axis=1), 1.0)

    def cdf(zz):                                   # share of the volume around the line 0 below zz
        t = np.clip((zz + 0.05) / 0.1, 0, 1)
        return 3 * t ** 2 - 2 * t ** 3
    want1 = cdf(z[1]) - cdf(z[0]) + cdf(z[3]) - cdf(z[2]) + cdf(z[5]) - cdf(z[4])
    want2 = cdf(z[2]) - cdf(z[1]) + cdf(z[4]) - cdf(z[3])
    np.testing.assert_allclose(m.frac, np.tile([1 - want1 - want2, want1, want2], (256, 1)),
                               atol=0.06)
    # three of them: exact
    m = mix(lat, layers[:3])
    assert m.sampled == 0
    want1 = cdf(z[1]) - cdf(z[0]) + cdf(z[3]) - cdf(z[2])
    want2 = cdf(z[2]) - cdf(z[1])
    np.testing.assert_allclose(m.frac, np.tile([1 - want1 - want2, want1, want2], (256, 1)),
                               atol=1e-12)
    assert mixing.MAX_BOXES == 4


# ---------------------------------------------------------------------------------------------
# The ends of the grid: a periodic axis, and geometry frozen towards an absorbing layer
# ---------------------------------------------------------------------------------------------

EDGES16 = [np.linspace(-0.8, 0.8, 17)] * 3


def _real_eps(lat, layers, values):
    return np.real(mixing.mix(lat, layers).epsilon(values))


def test_slices_of_shapes():
    box = mixing.Box((-1, -2, -3), (1, 2, 3))
    (cut,) = box.sliced(0, 0.5)
    assert np.isinf(cut.lo[0]) and np.isinf(cut.hi[0]) and cut.hi[1] == 2
    assert box.sliced(0, 1.5) == []
    (cyl,) = mixing.Sphere((0.1, 0.2, 0.3), 0.5).sliced(2, 0.6)
    assert type(cyl) is mixing.Cylinder and cyl.axis == 2
    assert cyl.radius == pytest.approx(0.4) and np.isinf(cyl.hi_w)
    assert mixing.Sphere((0.1, 0.2, 0.3), 0.5).sliced(2, 0.9) == []
    rod = mixing.Cylinder((0.1, 0.2, 0.0), 0.5, 2, -1.0, 1.0)
    (same,) = rod.sliced(2, 0.3)
    assert type(same) is mixing.Cylinder and np.isinf(same.lo_w) and same.radius == 0.5
    assert rod.sliced(2, 1.3) == []
    (strip,) = rod.sliced(0, 0.4)                        # 0.3 off the axis: half width 0.4
    assert type(strip) is mixing.Box
    np.testing.assert_allclose([strip.lo[1], strip.hi[1]], [-0.2, 0.6])
    assert (strip.lo[2], strip.hi[2]) == (-1.0, 1.0) and np.isinf(strip.lo[0])
    # an L-shaped polygon: the line p = 0.5 crosses it once, the line q = 0.5 once
    ell = mixing.Prism([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)], 2, -1.0, 1.0)
    (piece,) = ell.sliced(0, 0.5)
    np.testing.assert_allclose([piece.lo[1], piece.hi[1]], [0.0, 2.0])
    (piece,) = ell.sliced(0, 1.5)
    np.testing.assert_allclose([piece.lo[1], piece.hi[1]], [0.0, 1.0])
    # a comb: the line q = 1.5 crosses two teeth
    comb = mixing.Prism([(0, 0), (3, 0), (3, 2), (2, 2), (2, 1), (1, 1), (1, 2), (0, 2)], 2,
                        -1.0, 1.0)
    teeth = comb.sliced(1, 1.5)
    assert [(t.lo[0], t.hi[0]) for t in teeth] == [(0.0, 1.0), (2.0, 3.0)]
    (inf,) = comb.sliced(2, 0.0)
    assert type(inf) is mixing.Prism and np.isinf(inf.hi_w)
    ball = mixing.Sampled(lambda x, y, z: x * x + y * y + z * z <= 0.25, (-0.5,) * 3, (0.5,) * 3)
    (tube,) = ball.sliced(1, 0.3)
    x = np.array([0.0, 0.39, 0.41])
    np.testing.assert_array_equal(tube.inside(x, 7.0 + 0 * x, 0 * x), [True, True, False])


def test_frozen_geometry_changes_nothing_for_a_shape_that_runs_straight_through():
    layers = [mixing.Layer(mixing.Box((-9, -9, -9), (9, 9, -0.213)), 1),
              mixing.Layer(mixing.Box((-9, -0.237, -0.213), (9, 0.237, 0.107)), 2),
              mixing.Layer(mixing.Cylinder((0.0, 0.31, 0.42), 0.17, 0, -9, 9), 3)]
    values = [1.0, 2.1, 12.0, 4.0]
    for axis in range(3):
        plain = mixing.mix(mixing.Lattice(EDGES16, axis), layers)
        held = mixing.mix(mixing.Lattice(EDGES16, axis, clip=((4, 12), None, None)[:1]
                                         + ((None, None), (None, None))), layers)
        np.testing.assert_allclose(held.epsilon(values), plain.epsilon(values), rtol=1e-12)
        assert held.cells.size == plain.cells.size


def test_a_shape_that_ends_near_the_layer_is_extruded_through_it():
    clip = ((None, 14), (None, None), (None, None))      # frozen above the line x = 0.6
    values = [1.0, 4.0]
    for hi, extruded in ((0.62, True), (0.57, False)):
        layers = [mixing.Layer(mixing.Box((0.25, -9, -9), (hi, 9, 9)), 1)]
        ex = _real_eps(mixing.Lattice(EDGES16, 0, clip=clip), layers, values)[:, 8, 8]
        ey = _real_eps(mixing.Lattice(EDGES16, 1, clip=clip), layers, values)[:, 8, 8]
        np.testing.assert_allclose(ex[:10], 1.0)
        assert ex[10] == pytest.approx(1.6)              # the face at 0.25 cuts the cell in half
        np.testing.assert_allclose(ex[11:13], 4.0)
        if extruded:                                      # the box is there at x = 0.6
            np.testing.assert_allclose(ex[13:], 4.0)
            np.testing.assert_allclose(ey[11:], 4.0)
        else:                                             # it ends before: nothing to extrude
            assert ex[13] == pytest.approx(1 / ((1 - 4 * 0.3 ** 3) / 4 + 4 * 0.3 ** 3))
            np.testing.assert_allclose(ex[14:], 1.0)
            assert ey[14] == pytest.approx(1 + 3 * (3 * 0.2 ** 2 - 2 * 0.2 ** 3))
            np.testing.assert_allclose(ey[15:], 1.0)
    # the low side, and a shape that lies in the frozen part only: it disappears
    clip = ((2, None), (None, None), (None, None))       # frozen below the line x = -0.6
    layers = [mixing.Layer(mixing.Box((-0.62, -9, -9), (-0.25, 9, 9)), 1),
              mixing.Layer(mixing.Box((-0.79, 0.2, -9), (-0.65, 0.5, 9)), 1)]
    ex = _real_eps(mixing.Lattice(EDGES16, 0, clip=clip), layers, values)
    np.testing.assert_allclose(ex[:5, 8, 8], 4.0)
    np.testing.assert_allclose(ex[:2, 11, 8], 4.0)       # the first box, extruded, is there too
    layers = layers[1:]
    np.testing.assert_allclose(_real_eps(mixing.Lattice(EDGES16, 0, clip=clip), layers, values), 1.0)


def test_a_sphere_is_extruded_as_a_cylinder():
    clip = ((None, 14), (None, None), (None, None))      # frozen above x = 0.6
    values = [1.0, 4.0]
    ball = [mixing.Layer(mixing.Sphere((0.7, 0.0, 0.0), 0.33), 1)]
    rod = [mixing.Layer(mixing.Cylinder((0.0, 0.0, 0.0), np.sqrt(0.33 ** 2 - 0.1 ** 2), 0,
                                        -9, 9), 1)]
    for axis in range(3):
        got = _real_eps(mixing.Lattice(EDGES16, axis, clip=clip), ball, values)
        want = _real_eps(mixing.Lattice(EDGES16, axis), rod, values)
        first = 14 if axis == 0 else 15                  # the line x = 0.6 itself is half and half
        np.testing.assert_allclose(got[first:], want[first:], rtol=1e-9)
        true = _real_eps(mixing.Lattice(EDGES16, axis), ball, values)
        np.testing.assert_allclose(got[:13], true[:13], rtol=1e-12)
        if axis != 0:                                     # the seam: half the ball, half the rod
            mid = got[14]
            assert np.all(mid >= np.minimum(true[14], want[14]) - 0.35)
            assert np.all(mid <= np.maximum(true[14], want[14]) + 0.35)


def test_two_frozen_axes_meet_in_a_corner():
    clip = ((None, 14), (None, 13), (None, None))        # above x = 0.6 and above y = 0.5
    layers = [mixing.Layer(mixing.Box((0.25, 0.35, -9), (0.95, 0.95, 9)), 1)]
    ez = _real_eps(mixing.Lattice(EDGES16, 2, clip=clip), layers, [1.0, 4.0])[:, :, 3]
    np.testing.assert_allclose(ez[11:, 12:], 4.0)        # through both layers and their corner
    np.testing.assert_allclose(ez[:10, :], 1.0)
    np.testing.assert_allclose(ez[:, :11], 1.0)


def test_periodic_axis_wraps_the_first_grid_line():
    # a substrate through the bottom of a periodic box: on the first z line the lower half of the
    # volume is the air at the top of the domain
    sub = [mixing.Layer(mixing.Box((-9, -9, -9), (9, 9, -0.213)), 1)]
    per = (True, True, True)
    ex = _real_eps(mixing.Lattice(EDGES16, 0, per), sub, [1.0, 2.1])
    np.testing.assert_allclose(ex[:, :, 0], 1.55)        # parallel to the plane: arithmetic mean
    np.testing.assert_allclose(ex[:, :, 1:5], 2.1)
    ez = _real_eps(mixing.Lattice(EDGES16, 2, per), sub, [1.0, 2.1])
    np.testing.assert_allclose(ez[:, :, :5], 2.1)        # its volume ends on the boundary
    # the part of a box beyond the far side is not brought back in, but the first line sees the
    # part before it
    side = [mixing.Layer(mixing.Box((0.5, -0.3, -0.3), (0.9, 0.3, 0.3)), 1)]
    ey = _real_eps(mixing.Lattice(EDGES16, 1, per), side, [1.0, 4.0])
    np.testing.assert_allclose(ey[0, 5:11, 6:11], 2.5)   # half filled, parallel
    np.testing.assert_allclose(ey[0, 5:11, 5], 1.75)     # and half again by the face z = -0.3
    np.testing.assert_allclose(ey[1, :, :], 1.0)
    np.testing.assert_allclose(ey[-1, 5:11, 6:11], 4.0)
    ex = _real_eps(mixing.Lattice(EDGES16, 0, per), side, [1.0, 4.0])
    np.testing.assert_allclose(ex[0], 1.0)
    # without the periodic flag nothing is wrapped
    ey = _real_eps(mixing.Lattice(EDGES16, 1), side, [1.0, 4.0])
    np.testing.assert_allclose(ey[0], 1.0)
    # a shape that is the same on both sides of the boundary: no seam shows
    through = [mixing.Layer(mixing.Box((-9, -0.237, -0.213), (9, 0.237, 0.107)), 1)]
    for axis in range(3):
        a = _real_eps(mixing.Lattice(EDGES16, axis, per), through, [1.0, 12.0])
        b = _real_eps(mixing.Lattice(EDGES16, axis), through, [1.0, 12.0])
        np.testing.assert_allclose(a, b, rtol=1e-12)


def test_a_staircased_medium_on_a_seam_follows_the_component_position():
    per = (True, True, True)
    metal = [mixing.Layer(mixing.Box((0.5, -0.3, -0.3), (0.9, 0.3, 0.3)), 1)]
    for axis in range(3):
        top = mixing.mix(mixing.Lattice(EDGES16, axis, per), metal, staircased=[1])
        assert top.cells.size == 0                       # nothing is averaged
        plain = mixing.mix(mixing.Lattice(EDGES16, axis), metal, staircased=[1])
        np.testing.assert_array_equal(top.top, plain.top)
        lat = mixing.Lattice(EDGES16, axis)
        x, y, z = np.meshgrid(*lat.coord, indexing="ij")
        np.testing.assert_array_equal(plain.top == 1, metal[0].shape.holds(x, y, z))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_covered_metal_keeps_no_cell_from_being_averaged(axis):
    """A metal box under a larger body: the surface of a ball in that body is averaged as without it."""
    metal, cover, ball = Box([-0.5] * 3, [0.5] * 3), Box([-0.7] * 3, [0.7] * 3), Sphere([0.0, 0.1, 0.0], 0.33)
    lat = Lattice(EDGES16, axis)
    covered = mix(lat, [Layer(metal, 1), Layer(cover, 2), Layer(ball, 3)], staircased=[1])
    without = mix(lat, [Layer(cover, 2), Layer(ball, 3)], n_media=4)
    np.testing.assert_array_equal(covered.cells, without.cells)
    np.testing.assert_allclose(covered.frac, without.frac, atol=1e-12)
    np.testing.assert_allclose(covered.epsilon([1.0, -20 + 1j, 2.0, 9.0]),
                               without.epsilon([1.0, 1.0, 2.0, 9.0]))
    assert (covered.frac[:, 3] > 0).sum() > 100


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_polygon_with_straight_walls_is_as_exact_as_a_box(axis):
    """A rectangle drawn as a polygon. Where one wall or one end cuts a volume the numbers are
    those of the box; along its edges the quadrature shows, and at its corners the two weigh the
    three faces a little differently."""
    lo, hi = np.array([-0.437, -0.262, -0.313]), np.array([0.381, 0.455, 0.229])
    edges = [np.linspace(-0.8, 0.8, 17)] * 3
    lat = Lattice(edges, axis)
    box = mix(lat, [Layer(Box(lo, hi), 1)]).epsilon([1.0, 4.0]).real
    # how many of the three pairs of faces pass within a cell of each component
    near = np.zeros(lat.shape, dtype=int)
    for d in range(3):
        c = lat.coord[d]
        hit = np.minimum(np.abs(c - lo[d]), np.abs(c - hi[d])) < 0.11
        near += hit.reshape([-1 if k == d else 1 for k in range(3)])
    for w in range(3):
        p, q = mixing.transverse(w)
        verts = [(lo[p], lo[q]), (hi[p], lo[q]), (hi[p], hi[q]), (lo[p], hi[q])]
        got = mix(lat, [Layer(Prism(verts, w, lo[w], hi[w]), 1)]).epsilon([1.0, 4.0]).real
        diff = np.abs(got - box)
        assert diff[near <= 1].max() < 1e-6
        assert diff[near == 2].max() < 2e-3
        assert diff.max() < 0.1


def test_a_polygon_with_many_edges_is_the_disc_it_follows():
    ang = np.linspace(0, 2 * np.pi, 1441)[:-1]
    circle = np.stack([0.013 + 0.47 * np.cos(ang), -0.021 + 0.47 * np.sin(ang)], axis=1)
    edges = [np.linspace(-0.8, 0.8, 33)] * 3
    for axis in range(3):
        lat = Lattice(edges, axis)
        poly = mix(lat, [Layer(Prism(circle, 2, -0.31, 0.27), 1)]).epsilon([1.0, 4.0]).real
        disc = mix(lat, [Layer(Cylinder((0.013, -0.021, 0.0), 0.47, 2, -0.31, 0.27), 1)]).epsilon(
            [1.0, 4.0]).real
        assert np.abs(poly - disc).max() < 1e-2
        assert poly.sum() == pytest.approx(disc.sum(), rel=2e-5)


def test_an_extruded_shape_is_looked_up_once_per_column():
    prism = Prism([[-0.4, -0.3], [0.45, -0.2], [0.1, 0.5]], 1, -0.27, 0.22)
    x = np.linspace(-0.6, 0.6, 9)
    grid = prism.inside(x[:, None, None], x[None, :, None], x[None, None, :])
    assert grid.shape == (9, 9, 9)
    xx, yy, zz = np.meshgrid(x, x, x, indexing="ij")
    np.testing.assert_array_equal(grid, prism.inside(xx.ravel(), yy.ravel(), zz.ravel()).reshape(9, 9, 9))
    assert grid.any() and not grid.all()


def _slanted(axis, lo_w=-0.33, hi_w=0.41, shift=0.11):
    """An L with a slanted edge whose walls lean by ``shift`` over the height."""
    low = np.array([[-0.6, -0.5], [0.5, -0.4], [0.55, 0.1], [0.1, 0.1], [0.1, 0.55], [-0.6, 0.55]])
    before, after = low - np.roll(low, 1, axis=0), np.roll(low, -1, axis=0) - low
    n1, n2 = (np.stack([d[:, 1], -d[:, 0]], axis=1) / np.hypot(d[:, 0], d[:, 1])[:, None]
              for d in (before, after))
    miter = n1 + n2
    high = low - 2.0 * shift * miter / np.sum(miter * miter, axis=1)[:, None]
    return SlantedPrism(low, high, axis, lo_w, hi_w)


@pytest.mark.parametrize("w", [0, 1, 2])
@pytest.mark.parametrize("shift", [0.11, -0.07])
def test_a_polygon_with_slanted_walls(w, shift):
    """Fractions and directions of every cell, against sampling; the volume of the three
    components together, against the closed form."""
    shape = _slanted(w, shift=shift)
    p, q = mixing.transverse(w)
    layers = [Layer(shape, 1)]
    volume = 0.0
    for axis in range(3):
        lat = Lattice(EDGES, axis)
        m = mix(lat, layers)
        assert m.sampled == 0
        filled = np.zeros(lat.size)
        filled[m.cells] = m.frac[:, 1]
        filled[m.top.ravel() == 1] = 1.0
        filled = filled.reshape(lat.shape)
        volume += filled.sum() * 0.1 ** 3 / 3
        rng = np.random.default_rng(axis)
        for row in rng.choice(m.cells.size, 40, replace=False):
            ref = _brute(lat, m.cells[row], layers, np.ones(2), k=60000, seed=int(row))
            assert abs(m.frac[row, 1] - ref[1]) < 1.2e-2
        # the pure cells are what they seem
        x, y, z = np.meshgrid(*lat.coord, indexing="ij")
        pure = np.ones(lat.size, dtype=bool)
        pure[m.cells] = False
        np.testing.assert_array_equal(m.top.ravel()[pure], shape.inside(x, y, z).ravel()[pure])
        # half way up, on the wall at the low end of p: its normal leans by the slant
        at = [0, 0, 0]
        at[p], at[q], at[w] = -0.6 + 0.5 * shift, 0.0, 0.04
        idx = tuple(int(np.argmin(np.abs(lat.coord[d] - at[d]))) for d in range(3))
        row = np.flatnonzero(m.cells == np.ravel_multi_index(idx, lat.shape))
        lean = np.array([0.74, 0.0, shift]) / np.hypot(0.74, shift)
        want = dict(zip((p, q, w), lean ** 2))[axis]
        assert row.size == 1 and m.beta[row[0]] == pytest.approx(want, abs=1e-12)
    areas = [raster.polygon_rect_area(shape.walls.outline(h), -9, 9, -9, 9)
             for h in (-0.33, 0.04, 0.41)]
    assert volume == pytest.approx((areas[0] + 4 * areas[1] + areas[2]) / 6 * 0.74, rel=2e-4)


def test_a_slant_that_hardly_leans_is_a_straight_wall():
    for w in range(3):
        slanted = _slanted(w, shift=1e-9)
        straight = Prism(slanted.walls.low, w, -0.33, 0.41)
        for axis in range(3):
            lat = Lattice(EDGES, axis)
            eps = [np.real(mix(lat, [Layer(shape, 1)]).epsilon([1.0, 12.0]))
                   for shape in (slanted, straight)]
            assert np.abs(eps[0] - eps[1]).max() < 2e-2


def test_points_inside_a_slanted_polygon():
    shape = _slanted(1)
    x = np.linspace(-0.7, 0.7, 29)
    grid = shape.inside(x[:, None, None], x[None, :, None], x[None, None, :])
    assert grid.shape == (29, 29, 29)
    xx, yy, zz = np.meshgrid(x, x, x, indexing="ij")
    np.testing.assert_array_equal(grid, shape.inside(xx.ravel(), yy.ravel(), zz.ravel())
                                  .reshape(grid.shape))
    for k, h in enumerate(x):
        want = np.zeros((29, 29), dtype=bool)
        if -0.33 <= h <= 0.41:
            want = raster.polygon_contains(shape.walls.outline(h), xx[:, 0, :], zz[:, 0, :])
        np.testing.assert_array_equal(grid[:, k, :], want)


def test_slices_of_a_slanted_polygon():
    """Every cross-section is a set of straight prisms that hold the same points."""
    rng = np.random.default_rng(3)
    for w in range(3):
        shape = _slanted(w)
        for d in range(3):
            for value in (-0.51, 0.02, 0.07, 0.3, 0.52):
                pieces = shape.sliced(d, value)
                pts = rng.uniform(-0.7, 0.7, (3, 4000))
                held = np.zeros(4000, dtype=int)
                for piece in pieces:
                    assert type(piece) is Prism and piece.axis == d
                    held += piece.inside(*pts)
                assert held.max(initial=0) <= 1
                pts[d] = value
                np.testing.assert_array_equal(held > 0, shape.inside(*pts))
    assert _slanted(2).sliced(2, 0.5) == []


def test_a_slanted_shape_that_runs_through_an_absorbing_layer():
    """A waveguide with leaning walls along x: frozen towards the layer it is the same."""
    low = np.array([[-9, -0.31], [9, -0.31], [9, 0.29], [-9, 0.29]])
    high = np.array([[-9, -0.21], [9, -0.21], [9, 0.19], [-9, 0.19]])
    layers = [Layer(Box((-9, -9, -9), (9, 9, -0.213)), 1),
              Layer(SlantedPrism(low, high, 2, -0.213, 0.107), 2)]
    values = [1.0, 2.1, 12.0]
    for axis in range(3):
        plain = mix(Lattice(EDGES, axis), layers)
        held = mix(Lattice(EDGES, axis, clip=((4, 12), (None, None), (None, None))), layers)
        np.testing.assert_allclose(held.epsilon(values), plain.epsilon(values), atol=5e-2)
        assert held.cells.size == plain.cells.size
        # and the polygon frozen along its own axis stands straight above the frozen line
        top = mix(Lattice(EDGES, axis, clip=((None, None), (None, None), (None, 9))),
                  [Layer(SlantedPrism(low, high, 2, -0.213, 9.0), 1)]).epsilon([1.0, 4.0]).real
        above = top[:, :, 11:]
        np.testing.assert_allclose(above, np.broadcast_to(above[:, :, :1], above.shape), rtol=1e-12)


def test_a_slanted_metal_takes_the_cells_whose_component_it_holds():
    shape = _slanted(2)
    for axis in range(3):
        lat = Lattice(EDGES, axis)
        m = mix(lat, [Layer(shape, 1)], staircased=[1])
        assert m.cells.size == 0
        x, y, z = np.meshgrid(*lat.coord, indexing="ij")
        np.testing.assert_array_equal(m.top == 1, shape.inside(x, y, z))


def test_a_cell_does_not_depend_on_the_others():
    """Cells with other bodies in them are worked out together: a part of the grid gives the same values."""
    rng = np.random.default_rng(5)
    layers = [Layer(Sphere(c, 0.2) if k % 3 else Box(c - 0.15, c + 0.17), 1 + k // 40)
              for k, c in enumerate(rng.uniform(-0.8, 0.8, (80, 3)))]
    lines = np.linspace(-1, 1, 25)
    for axis in range(3):
        whole = mix(Lattice([lines] * 3, axis), layers).epsilon([1.0, 2.0, 5.0])
        part = mix(Lattice([lines[6:]] * 3, axis), layers).epsilon([1.0, 2.0, 5.0])
        assert np.abs(whole[8:-1, 8:-1, 8:-1] - part[2:-1, 2:-1, 2:-1]).max() < 1e-12
