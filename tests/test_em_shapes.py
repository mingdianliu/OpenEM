# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The shapes of :mod:`openem.em` that are made of others or of triangles, and which structure holds
where several overlap."""

import numpy as np
import pytest

import openem.em as em

RNG = np.random.default_rng(7)
SQUARE = [(0, 0), (1, 0), (1, 1), (0, 1)]


def ball(count, radius=1.0, center=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Triangles with their corners on a sphere: ``count`` bands from pole to pole."""
    th, ph = np.linspace(0, np.pi, count + 1), np.linspace(0, 2 * np.pi, 2 * count + 1)
    ph[-1] = 0.0
    r = np.stack(
        [
            np.sin(th)[:, None] * np.cos(ph),
            np.sin(th)[:, None] * np.sin(ph),
            np.broadcast_to(np.cos(th)[:, None], (count + 1, 2 * count + 1)),
        ],
        axis=-1,
    )
    r[0], r[-1] = (0, 0, 1), (0, 0, -1)
    r = np.asarray(center) + radius * r
    a, b, c, d = r[:-1, :-1], r[1:, :-1], r[1:, 1:], r[:-1, 1:]
    return np.concatenate(
        [
            np.stack([a, b, c], axis=-2)[:-1].reshape(-1, 3, 3),
            np.stack([a, c, d], axis=-2)[1:].reshape(-1, 3, 3),
        ]
    )


def cube() -> em.TriangleMesh:
    """The unit cube, with its triangles turned at random."""
    corners = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    faces = [
        (0, 1, 3),
        (0, 3, 2),
        (4, 6, 7),
        (4, 7, 5),
        (0, 4, 5),
        (0, 5, 1),
        (2, 3, 7),
        (2, 7, 6),
        (0, 2, 6),
        (0, 6, 4),
        (1, 5, 7),
        (1, 7, 3),
    ]
    return em.TriangleMesh.from_vertices_faces(
        corners, [f[:: 1 if i % 3 else -1] for i, f in enumerate(faces)]
    )


def test_points_far_from_a_polygon():
    """Only points in the rectangle around a polygon are held against its edges. The answer is that of the
    test of every point, on corners and edges, beside them by a rounding error, and for axes of any shape."""
    from openem.em import geometry

    turn = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    for center, size in (((0, 0), 1.0), ((1e4, -3e3), 0.1)):
        corners = np.stack([np.cos(turn), np.sin(turn)], axis=1) * size * [1, 0.3] + center
        slab = em.PolySlab(vertices=corners, slab_bounds=(-1, 1), axis=2)
        edge = (corners + np.roll(corners, 1, axis=0)) / 2
        far = RNG.uniform(-3, 3, (20_000, 2)) * size + center
        sides = np.array([[corners[:, d].min(), corners[:, d].max()] for d in (0, 1)])
        rim = np.stack(np.meshgrid(*sides), axis=-1).reshape(-1, 2)
        x, y = np.concatenate([corners, edge, far, rim] + [q * (1 + s * 2e-16) for q in (corners, edge, rim)
                                                            for s in (-4, -1, 1, 4)]).T
        z = RNG.choice([-2.0, -1.0, 0.0, 1.0], x.size)
        # points in two dimensions are held against one edge after the other
        every = geometry._in_polygon(x[None], y[None], *slab.reference_polygon.T)[0]
        for some in (slice(None), slice(0, None, 100), slice(200)):       # many and few points in a row
            got = geometry._in_polygon(x[some], y[some], *slab.reference_polygon.T)
            np.testing.assert_array_equal(got, every[some])
        every &= np.abs(z) <= 1
        np.testing.assert_array_equal(slab.inside(x, y, z), every)
        assert 0.05 < every.mean() < 0.9
        x, y, z = x[:400, None, None], y[None, 300:600, None], np.array([-2.0, 0.0])
        every = geometry._in_polygon(x, y, *slab.reference_polygon.T) & (np.abs(z) <= 1)
        np.testing.assert_array_equal(slab.inside(x, y, z), every)


def test_edges_that_are_arcs():
    q = RNG.uniform(-0.6, 1.6, (100_000, 2))
    held = em.PolySlab(vertices=SQUARE, slab_bounds=(-1, 1), bulges=[0.5, 0, 0, 0]).inside(
        *q.T, np.zeros(len(q))
    )
    # a bulge of 1/2 on an edge of length 1 is an arc that reaches 1/4 out, of radius 5/8
    square = np.all((q >= 0) & (q <= 1), axis=1)
    arc = (q[:, 0] - 0.5) ** 2 + (q[:, 1] - 0.375) ** 2 <= 0.625**2
    assert np.mean(held != (square | (arc & (q[:, 1] < 0)))) < 1e-4
    inward = em.PolySlab(vertices=SQUARE, slab_bounds=(-1, 1), bulges=[-0.5, 0, 0, 0]).inside(
        *q.T, np.zeros(len(q))
    )
    arc = (q[:, 0] - 0.5) ** 2 + (q[:, 1] + 0.375) ** 2 <= 0.625**2
    assert np.mean(inward != (square & ~arc)) < 1e-4
    # half circles on two sides of a rectangle: a racetrack, whichever way round it is drawn
    a = em.PolySlab(vertices=[(-1, -1), (1, -1), (1, 1), (-1, 1)], slab_bounds=(0, 1), bulges=[0, 1, 0, 1])
    b = em.PolySlab(vertices=[(-1, 1), (1, 1), (1, -1), (-1, -1)], slab_bounds=(0, 1), bulges=[0, -1, 0, -1])
    np.testing.assert_allclose(a.bounds, ((-2, -1, 0), (2, 1, 1)), atol=4e-5)
    np.testing.assert_allclose(b.bounds, a.bounds, atol=1e-12)
    v = a.reference_polygon
    area = 0.5 * np.sum(v[:, 0] * np.roll(v[:, 1], -1) - np.roll(v[:, 0], -1) * v[:, 1])
    assert area == pytest.approx(4 + np.pi, rel=1e-4)
    with pytest.raises(NotImplementedError, match="draw the arcs"):
        a.updated_copy(dilation=0.1)
    with pytest.raises(ValueError, match="one entry for each"):
        a.updated_copy(bulges=[1, 1])


def test_shapes_after_a_turn_and_in_a_mirror():
    box = em.Box(center=(1, 2, 3), size=(1, 2, 3))
    np.testing.assert_allclose(box.translated(1, -1, 0).bounds, ((1.5, 0, 1.5), (2.5, 2, 4.5)))
    np.testing.assert_allclose(box.scaled(2, 1, 1).bounds, ((1, 1, 1.5), (3, 3, 4.5)))
    np.testing.assert_allclose(box.rotated(np.pi / 2, 2).bounds, ((-3, 0.5, 1.5), (-1, 1.5, 4.5)), atol=1e-14)
    np.testing.assert_allclose(box.reflected((1, 0, 0)).bounds, ((-1.5, 1, 1.5), (-0.5, 3, 4.5)))
    mirror = em.Transformed.reflection((1, 2, 2))
    np.testing.assert_allclose(mirror @ mirror, np.eye(4), atol=1e-15)
    np.testing.assert_allclose(mirror[:3, :3] @ (1, 2, 2), (-1, -2, -2))
    assert em.Transformed.preserves_axis(em.Transformed.rotation(0.3, 2), 2)
    assert not em.Transformed.preserves_axis(em.Transformed.rotation(0.3, 0), 2)
    turn = em.RotationAroundAxis(axis=(0, 0, 2), angle=np.pi / 2)
    np.testing.assert_allclose(turn.rotate_vector([1, 0, 0]), (0, 1, 0), atol=1e-15)
    np.testing.assert_allclose(turn.rotate_tensor(np.diag([1, 2, 3])), np.diag([2, 1, 3]), atol=1e-15)


def test_copies_of_a_shape():
    q = RNG.uniform(-1, 3, (3, 20_000))
    row = em.Sphere(radius=0.4).array(offsets=[(0, 0, 0), (2, 0, 1)])
    one, two = em.Sphere(radius=0.4), em.Sphere(center=(2, 0, 1), radius=0.4)
    assert row.num_geometries == 2
    np.testing.assert_array_equal(row.inside(*q), one.inside(*q) | two.inside(*q))
    np.testing.assert_allclose(row.bounds, ((-0.4, -0.4, -0.4), (2.4, 0.4, 1.4)))
    box = em.Box(center=(1, 0, 0), size=(1, 0.2, 0.2))
    turns = [em.Transformed.rotation(a, 2) for a in (0, np.pi / 2)]
    star = box.array(offsets=[(0, 0, 0), (0, 1, 0)], transforms=turns)  # turned, then moved
    np.testing.assert_allclose(star.bounds, ((-0.1, -0.1, -0.1), (1.5, 2.5, 0.1)), atol=1e-15)
    with pytest.raises(ValueError, match="without a shift"):
        box.array(transforms=[em.Transformed.translation(1, 0, 0)])
    with pytest.raises(ValueError, match="1 offsets for 2 transforms"):
        box.array(offsets=[(0, 0, 0)], transforms=turns)


def test_a_ball_of_triangles():
    mesh = em.TriangleMesh.from_triangles(ball(40))
    q = RNG.uniform(-1.1, 1.1, (3, 50_000))
    held, r = mesh.inside(*q), np.sqrt(np.sum(q**2, axis=0))
    assert not np.any(held & (r > 1)) and np.all(held[r < np.cos(np.pi / 40)])
    lines = [np.linspace(-1.1, 1.1, n) for n in (23, 24, 25)]
    np.testing.assert_array_equal(
        mesh.inside_meshgrid(*lines), mesh.inside(*np.meshgrid(*lines, indexing="ij"))
    )
    centers = mesh.triangles.mean(axis=1)
    assert np.min(np.sum(mesh.normals * centers, axis=1)) > 0.99
    assert mesh.bounds == ((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))


def test_a_cube_of_triangles_is_a_box():
    """Points on the faces, the edges and the corners are inside, as they are for a box."""
    lines = np.linspace(-0.5, 1.5, 9)
    box = em.Box(center=(0.5, 0.5, 0.5), size=(1, 1, 1))
    np.testing.assert_array_equal(
        cube().inside_meshgrid(lines, lines, lines), box.inside_meshgrid(lines, lines, lines)
    )
    out = cube().triangles.mean(axis=1) - 0.5
    np.testing.assert_allclose(cube().normals, np.where(np.abs(out) == 0.5, 2 * out, 0), atol=1e-15)


@pytest.mark.parametrize("binary", [True, False])
def test_surfaces_in_a_file(tmp_path, binary):
    cube().to_stl(tmp_path / "cube.stl", binary=binary)
    back = em.TriangleMesh.from_stl(tmp_path / "cube.stl", scale=2, origin=(1, 0, 0))
    assert back.bounds == ((1, 0, 0), (3, 2, 2))
    across = np.cross(
        back.triangles[:, 1] - back.triangles[:, 0], back.triangles[:, 2] - back.triangles[:, 0]
    )
    assert np.all(np.sum(across * back.normals, axis=1) > 0)  # counterclockwise from outside


def test_a_file_of_two_solids(tmp_path):
    cube().to_stl(tmp_path / "one.stl", binary=False)
    text = (tmp_path / "one.stl").read_text()
    (tmp_path / "two.stl").write_text(text + text.replace("1.0", "0.5"))
    both = em.TriangleMesh.from_stl(tmp_path / "two.stl")
    assert [g.bounds[1] for g in both.geometries] == [(1, 1, 1), (0.5, 0.5, 0.5)]
    assert em.TriangleMesh.from_stl(tmp_path / "two.stl", solid_index=1).bounds[1] == (0.5, 0.5, 0.5)
    (tmp_path / "bad.stl").write_bytes(b"nothing of the kind")
    with pytest.raises(ValueError, match="not an STL file"):
        em.TriangleMesh.from_stl(tmp_path / "bad.stl")


def test_a_surface_with_a_hole_is_refused():
    with pytest.raises(ValueError, match="3 edges of the surface have no triangle on one side"):
        em.TriangleMesh.from_triangles(cube().triangles[:-1])


def test_every_shape_survives_its_text():
    for shape in (
        cube(),
        em.Sphere(radius=1).array(offsets=[(0, 0, 0), (1, 1, 1)]),
        em.Box(size=(1, 1, 1)).array(transforms=[em.Transformed.rotation(0.1, 1)]),
        em.PolySlab(vertices=SQUARE, slab_bounds=(0, 1), bulges=[0.1, 0, 0, -0.1]),
    ):
        copy = em.Component.from_dict(shape.to_dict())
        assert copy == shape and hash(copy) == hash(shape) and copy.json() == shape.json()


def test_which_structure_holds():
    def block(eps, **fields):
        medium = em.PECMedium() if eps is None else em.Medium(permittivity=eps)
        return em.Structure(geometry=em.Box(size=(0.5, 0.5, 0.5)), medium=medium, **fields)

    def held(*structures, mode="equal"):
        sim = em.Simulation(
            size=(1, 1, 1),
            run_time=1e-13,
            grid_spec=em.GridSpec.uniform(dl=0.1),
            structures=structures,
            structure_priority_mode=mode,
        )
        return sim.epsilon(em.Box(size=(0, 0, 0)), "centers")[0, 0, 0].real

    assert held(block(2), block(3)) == 3
    assert held(block(2, priority=1), block(3)) == 2
    assert held(block(2), block(3, priority=-1)) == 2
    assert held(block(None), block(3)) == 3
    assert held(block(None), block(3), mode="conductor") == em.PEC_VAL
    assert held(block(None), block(3, priority=101), mode="conductor") == 3
    copper = em.LossyMetalMedium(conductivity=58, frequency_range=(1e9, 2e9))
    metal = block(1).updated_copy(medium=copper)
    order = em.Scene(
        structures=[block(None), metal, block(3, priority=90), block(4)], structure_priority_mode="conductor"
    ).sorted_structures
    assert [type(s.medium).__name__ for s in order] == ["Medium", "LossyMetalMedium", "Medium", "PECMedium"]
