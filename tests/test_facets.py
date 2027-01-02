# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The averaging of a body inside a surface of triangles against the same body drawn otherwise."""

import numpy as np
import pytest

from openem.em import TriangleMesh
from openem.em.triangles import by_square
from openem.facets import Facets
from openem.mixing import Box, Lattice, Layer, Prism, Sampled, mix
from openem.scene.mirror import _Plane

EDGES = [np.linspace(-0.8, 0.8, 17)] * 3
VALUES = [1.0, 12.0]


def _prism(outline, low, high):
    """The surface of an upright prism over a convex outline."""
    a = np.array(outline, dtype=float)
    b = np.roll(a, -1, axis=0)
    corners = [(a, low), (b, low), (b, high)], [(a, low), (b, high), (a, high)]
    fan = a[:1].repeat(len(a) - 2, 0), a[1:-1], a[2:]
    faces = [*corners, [(p, low) for p in fan[::-1]], [(p, high) for p in fan]]      # seen from outside
    return TriangleMesh.from_triangles(np.concatenate(
        [np.stack([np.column_stack([p, np.full(len(p), z)]) for p, z in face], 1) for face in faces]))


def _turned(degrees):
    """A cube turned about two axes."""
    a, b = np.radians(degrees), np.radians(0.6 * degrees)
    turn = (np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            @ np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]))
    cube = _prism([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]], -.5, .5).triangles
    return TriangleMesh.from_triangles(cube @ turn.T)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_box_of_triangles_is_the_box(axis):
    """Cells at a face are exact; cells at an edge of the box are sampled."""
    lo, hi = [-0.33, -0.27, -0.41], [0.38, 0.22, 0.4]          # the last face lies on a grid line
    lat = Lattice(EDGES, axis)
    mesh = _prism([lo[:2], [hi[0], lo[1]], hi[:2], [lo[0], hi[1]]], lo[2], hi[2])
    want, got = mix(lat, [Layer(Box(lo, hi), 1)]), mix(lat, [Layer(Facets(mesh), 1)])
    a, b = want.epsilon(VALUES).real, got.epsilon(VALUES).real
    faces = np.zeros(lat.shape, dtype=int)
    for d in range(3):
        low, high = lat.span(d)
        shape = [1, 1, 1]
        shape[d] = -1
        faces += sum((low < v - 1e-12) & (high > v + 1e-12) for v in (lo[d], hi[d])).reshape(shape)
    assert np.abs(a - b)[faces == 1].max() < 1e-9
    assert np.abs(a - b)[faces > 1].max() < 1.3 and abs((a - b).sum()) < 0.01 * (a - 1).sum()


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_polygon_of_triangles_is_the_prism(axis):
    """Most cells at the walls see one facet and are exact in both; those at an edge are sampled here."""
    angle = 2 * np.pi * np.arange(5) / 5 + 0.2
    outline = np.column_stack([0.6 * np.cos(angle), 0.5 * np.sin(angle)])
    lat = Lattice(EDGES, axis)
    exact = mix(lat, [Layer(Prism(outline, 2, -0.33, 0.27), 1)])
    a = exact.epsilon(VALUES).real
    b = mix(lat, [Layer(Facets(_prism(outline, -0.33, 0.27)), 1)]).epsilon(VALUES).real
    off = np.abs(a - b).reshape(-1)[exact.cells]
    assert np.mean(off < 1e-5) > 0.6 and off.max() < 2, (np.mean(off < 1e-5), off.max())
    assert abs((a - b).sum()) < 0.01 * (a - 1).sum()


@pytest.mark.parametrize("degrees", [0.0, 10.0, 33.0])
def test_a_turned_cube_has_its_volume_and_the_sampled_values(degrees):
    """The volumes of the three components fill space. Against the same cube as a body that can only say
    whether a point is inside, the two permittivities differ by chance, not on the mean."""
    cube, total = _turned(degrees), 0.0
    for axis in range(3):
        lat = Lattice(EDGES, axis)
        got = mix(lat, [Layer(Facets(cube), 1)])
        total += 0.1 ** 3 / 3 * (np.count_nonzero(got.top == 1) + got.frac[:, 1].sum())
        points = mix(lat, [Layer(Sampled(cube.inside, *cube.bounds), 1)])
        off = (got.epsilon(VALUES).real - points.epsilon(VALUES).real).reshape(-1)[got.cells]
        assert abs(off.mean()) < 0.1, (axis, off.mean())
    assert total == pytest.approx(1.0, rel=2e-3)


@pytest.mark.parametrize("axis, at", [(0, 0.0), (1, 0.07), (2, -0.5), (2, -0.03)])
def test_a_mirror_closes_the_half_of_a_body(axis, at):
    """What a symmetry plane leaves of a body, with its image, is one closed body."""
    cube = _turned(33.0) if at != -0.5 else _turned(0.0)          # the cube's face lies in the mirror
    plane = _Plane(axis, at, 1e-9)
    whole = plane.parts(cube)
    assert len(whole) == (2 if at == -0.5 else 1)
    points = np.random.default_rng(2).uniform(-1.2, 1.2, (3, 20000))
    upper = points.copy()
    upper[axis] = at + np.abs(points[axis] - at)
    assert np.array_equal(np.any([g.inside(*points) for g in whole], axis=0), cube.inside(*upper))


def test_a_face_in_the_mirror_goes_when_the_body_goes_on_behind_it():
    """One surface with two parts: the mirror cuts one of them, and the other stands on it."""
    a = _prism([[-.6, -.3], [-.1, -.3], [-.1, .3], [-.6, .3]], -0.5, 0.3)
    b = _prism([[.1, -.3], [.6, -.3], [.6, .3], [.1, .3]], 0.0, 0.4)
    both = TriangleMesh.from_triangles(np.concatenate([a.triangles, b.triangles]))
    whole, = _Plane(2, 0.0, 1e-9).parts(both)
    assert not np.any(np.all(whole.triangles[..., 2] == 0, axis=1))
    x = np.array([-.3, .3, .3, 0.0])
    assert np.array_equal(whole.inside(x, 0 * x, np.array([-.2, 0.0, -.39, 0.0])), [True, True, True, False])
    assert np.array_equal(whole.inside(x, 0 * x, np.array([-.4, .41, -.41, 0.1])), [False] * 4)


def test_what_two_bodies_in_one_surface_share_is_inside():
    """A sphere and a cone that were not united before they were written to one file are one body."""
    square = lambda c, w: [[c - w, -w], [c + w, -w], [c + w, w], [c - w, w]]  # noqa: E731
    a, b = _prism(square(-.13, .32), -.5, .41), _prism(square(.2, .27), -.3, .6)
    drawn = TriangleMesh.from_triangles(np.concatenate([a.triangles, b.triangles]))
    points = np.random.default_rng(3).uniform(-0.7, 0.7, (3, 20000))
    assert np.array_equal(drawn.inside(*points), a.inside(*points) | b.inside(*points))
    for axis in range(3):
        lat = Lattice(EDGES, axis)
        one = mix(lat, [Layer(Facets(drawn), 1)]).epsilon(VALUES).real
        two = mix(lat, [Layer(Facets(a), 1), Layer(Facets(b), 1)]).epsilon(VALUES).real
        assert np.abs(one - two).max() < 0.8 and abs((one - two).sum()) < 1e-3 * (two - 1).sum()
    # a cavity: its corners run the other way round
    cube = _turned(0).triangles
    hollow = TriangleMesh.from_triangles(np.concatenate([cube, 0.5 * cube[:, ::-1]]))
    assert np.array_equal(hollow.inside(np.array([0.0, 0.3, 0.6]), 0.1, 0.1), [False, True, False])
    assert np.array_equal(hollow.encloses(np.array([0.0, 0.3, 0.6]), 0.1, 0.1), [False, True, False])


def test_one_point_says_it_for_a_piece_between_the_planes(monkeypatch):
    """Cells in which facets meet have what all their sample points say (1/512 each: one that lies on a
    face, as in the last two, may go either way)."""
    from openem import facets
    slab = _prism([[-.5, -.5], [.6, -.2], [.1, .4], [-.3, .45]], -.3, .35)
    for body, limit in ((_turned(33.0), 1e-12), (slab, 0.002), (_turned(0.0), 0.002)):
        for axis in range(3):
            lat = Lattice(EDGES, axis)
            quick = mix(lat, [Layer(Facets(body), 1)])
            with monkeypatch.context() as m:
                m.setattr(facets, "CLOUD", 10_000)
                every = mix(lat, [Layer(Facets(body), 1)])
            assert np.array_equal(quick.cells, every.cells)
            assert np.abs(quick.frac - every.frac).max() < limit


@pytest.mark.parametrize("d, value", [(0, 0.11), (1, -0.2), (2, 0.05)])
def test_a_section_without_end_is_that_of_the_body(d, value):
    """Into an absorbing layer a body goes on with the cross-section it has in front of it."""
    hole = 0.5 * _turned(20.0).triangles[:, ::-1]
    for body in (_turned(33.0), TriangleMesh.from_triangles(np.concatenate([_turned(20.0).triangles, hole]))):
        piece, = Facets(body).sliced(d, value)
        points = np.random.default_rng(4).uniform(-0.9, 0.9, (3, 5000))
        there = points.copy()
        there[d] = value
        far = points.copy()
        far[d] *= 1e3
        assert np.array_equal(piece.inside(*far), body.inside(*there))
        across = (d + 1) % 3
        both, there[across] = piece.sliced(across, 0.04)[0], 0.04
        assert np.array_equal(both.inside(*far), body.inside(*there))
        old = Sampled(body.inside, *body.bounds).sliced(d, value)[0]
        for axis in range(3):
            lat = Lattice(EDGES, axis)
            new = mix(lat, [Layer(piece, 1)]).epsilon(VALUES).real
            off = new - mix(lat, [Layer(old, 1)]).epsilon(VALUES).real
            assert abs(off.sum()) < 0.01 * (new - 1).sum() and np.abs(off).max() < 2.5
            assert np.ptp(new, axis=d).max() < 1e-12
    assert Facets(_turned(0.0)).sliced(d, 0.7) == []


def test_the_sample_points_of_cells_give_what_single_points_give():
    """Shapes that meet in a cell are sampled; a mesh asks one point for each piece of the cell."""
    rng = np.random.default_rng(6)
    for body in (_turned(33.0), _prism([[-.5, -.5], [.6, -.2], [.1, .4], [-.3, .45]], -.3, .35)):
        shape = Facets(body)
        for spread in (0.03, 0.2, 3.0):                       # a cell, a large one, one around the body
            points = rng.uniform(-0.6, 0.6, (300, 1, 3)) + spread * rng.uniform(-0.5, 0.5, (300, 200, 3))
            x, y, z = np.moveaxis(points, -1, 0)
            assert np.array_equal(shape.inside(x, y, z), body.inside(x, y, z))
        assert shape.inside(*np.zeros((3, 0, 200))).shape == (0, 200)


def test_cells_at_one_flat_face_only():
    lat = Lattice([np.linspace(-0.2, 0.2, 5), np.linspace(-0.2, 0.2, 5), np.linspace(0.3, 0.7, 5)], 0)
    got = mix(lat, [Layer(Facets(_turned(0.0)), 1)])
    want = mix(lat, [Layer(Box([-.5] * 3, [.5] * 3), 1)])
    assert np.allclose(got.epsilon(VALUES), want.epsilon(VALUES), rtol=0, atol=1e-9)


def test_one_ray_finds_the_same_points():
    cube, points = _turned(33.0), np.random.default_rng(0).uniform(-0.9, 0.9, (3, 20000))
    assert np.array_equal(cube.encloses(*points), cube.inside(*points))
    lines = [np.sort(p[:40]) for p in points]
    assert np.array_equal(cube.inside_meshgrid(*lines, once=True), cube.inside_meshgrid(*lines))


def _fan(turns, n=60):
    """A cone of long narrow triangles, cut by a slanted plane. Their corners run one way round, or not."""
    at = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rim = np.stack([np.cos(at), 0.8 * np.sin(at), 0.9 + 0.3 * np.cos(at)], axis=1)
    beside, tip, top = np.roll(rim, -1, axis=0), np.zeros((n, 3)), np.tile([0, 0, 0.9], (n, 1))
    lid = (rim, beside, top) if turns else (beside, rim, top)
    return TriangleMesh.from_triangles(np.concatenate([np.stack(t, axis=1)
                                                       for t in ((beside, rim, tip), lid)]))


@pytest.mark.parametrize("body", [_turned(0.0), _turned(33.0), _fan(True), _fan(False)],
                         ids=["cube", "turned cube", "cone", "unordered cone"])
def test_a_point_away_from_the_surface_takes_one_ray(body):
    """The same answers as with all rays for every point, where a step across them matters as well: on the
    triangles, their edges and corners, and a little beside these."""
    rng, t = np.random.default_rng(0), body.triangles
    share = rng.dirichlet(np.ones(3), (40, len(t)))
    share[10:20, :, 0], share[20:30] = 0.0, np.eye(3)[rng.integers(0, 3, (10, len(t)))]
    share /= share.sum(axis=2, keepdims=True)
    points = np.einsum("nti,tid->ntd", share, t).reshape(-1, 3)
    size = np.ptp(t.reshape(-1, 3), axis=0).max()
    beside = [points + size * off * rng.uniform(-1, 1, points.shape) for off in (0, 1e-12, 1e-9, 3e-9, 1e-6)]
    at = np.concatenate([*beside, rng.uniform(*np.array(body.bounds), (20000, 3))]).T
    assert np.array_equal(body.inside(*at), body._near_inside(*at))
    away = at[:, -20000:]
    doubtful = np.zeros(20000, dtype=bool)
    list(body._crossings(*away[:2], doubtful))
    assert doubtful.mean() < 0.01


def test_a_square_lists_the_triangles_that_reach_into_it():
    """Long triangles across the squares: each is listed wherever one of its points is, and hardly anywhere
    else."""
    rng, n = np.random.default_rng(0), 40
    start, along = rng.uniform(5, 35, (200, 1, 2)), rng.normal(0, 8, (200, 1, 2))
    corners = np.clip(start + along * [[-1], [1], [1]] + rng.normal(0, 0.05, (200, 3, 2)), 0, n)
    first, listed = by_square(corners, n)
    share = rng.dirichlet(np.ones(3), (20000, len(corners)))
    place = np.minimum(np.einsum("nti,tid->ntd", share, corners).astype(int), n - 1)
    reached = np.unique((place[..., 0] * n + place[..., 1]) * len(corners) + np.arange(len(corners)))
    found = np.repeat(np.arange(n * n), np.diff(first)) * len(corners) + listed
    assert len(np.unique(found)) == len(found) and np.all(np.isin(reached, found))
    assert len(found) < 1.1 * len(reached)


def test_a_mesh_of_tidy3d_is_read_as_ours():
    td = pytest.importorskip("tidy3d")
    pytest.importorskip("trimesh")      # Tidy3D needs it for its meshes and does not install it
    from openem.scene.geometry import _inside, shapes_of
    cube = _turned(20.0)
    theirs = td.TriangleMesh.from_triangles(cube.triangles)
    shape, = shapes_of(theirs)
    assert isinstance(shape, Facets)
    points = np.random.default_rng(1).uniform(-0.9, 0.9, (3, 5000))
    assert np.array_equal(shape.inside(*points), cube.inside(*points))
    for moved, back in ((theirs.translated(0.1, 0, 0), [0.1, 0, 0]), (theirs.scaled(1, 1, -1), [0, 0, 0])):
        flip = np.array([[1], [1], [-1 if moved.transform[2, 2] < 0 else 1]])
        there = points * flip + np.array(back)[:, None]
        assert isinstance(shapes_of(moved)[0], Facets)
        assert np.array_equal(_inside(moved)(*there), cube.inside(*points))
    # a surface with a hole does not enclose a body: the points are left to Tidy3D's function
    td.config.logging.level = "ERROR"
    assert not isinstance(shapes_of(td.TriangleMesh.from_triangles(cube.triangles[1:]))[0], Facets)
