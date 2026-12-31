# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A body that is not averaged holds the field components on its flat faces, whichever way the
grid lines there were rounded."""

import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

from openem.scene import geometry  # noqa: E402

F0 = td.C_0 / 1.0
DL = 0.05
GLASS, OTHER = td.Medium(permittivity=2.25), td.Medium(permittivity=6.0)
METAL = td.Drude(eps_inf=1.0, coeffs=[(3 * F0, 0.05 * F0)])
VARYING = td.CustomMedium(permittivity=td.SpatialDataArray(
    np.full((2, 2, 2), 3.0), coords={a: [-1.0, 1.0] for a in "xyz"}))
ROUNDING = [0.0, 1e-15, -1e-15, 2e-14, -2e-14]
PAIRS = [(a, b) for a in ROUNDING[:1] + ROUNDING[3:] for b in ROUNDING[:3]]


def _eps(axis, *bodies, subpixel=True):
    """Permittivity of the three components for slabs ``(low, high, medium)`` across ``axis``, given
    by the numbers of the grid lines on their faces and how far the faces are off these lines."""
    structures = []
    for (low, off_low), (high, off_high), medium in bodies:
        lo, hi = [-td.inf] * 3, [td.inf] * 3
        lo[axis], hi[axis] = low * DL + off_low, high * DL + off_high
        structures.append(td.Structure(geometry=td.Box.from_bounds(lo, hi), medium=medium))
    size = [4 * DL] * 3
    size[axis] = 20 * DL
    sim = td.Simulation(size=size, grid_spec=td.GridSpec.uniform(dl=DL), run_time=1e-13,
                        structures=structures, subpixel=subpixel,
                        boundary_spec=td.BoundarySpec.all_sides(td.Periodic()))
    key = repr((axis, bodies, subpixel))
    return {c: np.asarray(geometry.epsilon(sim, c, F0, key)) for c in ("Ex", "Ey", "Ez")}, sim


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("medium, subpixel", [(GLASS, False), (METAL, True), (METAL, False), (VARYING, True)],
                         ids=["dielectric in steps", "metal", "metal in steps", "varying"])
def test_rounding_does_not_move_a_face(axis, medium, subpixel):
    lines, _ = _eps(axis, ((-4, 0.0), (5, 0.0), medium), subpixel=subpixel)
    for low in ROUNDING:
        for high in ROUNDING:
            eps, sim = _eps(axis, ((-4, low), (5, high), medium), subpixel=subpixel)
            for c in eps:
                np.testing.assert_array_equal(eps[c], lines[c], err_msg=f"{c} {low} {high}")
    # the components along the slab: on the ten lines from one face to the other, both counted
    inside = np.moveaxis(eps["E" + "xyz"[(axis + 1) % 3]], axis, 0)[:, 0, 0] != 1
    at = np.asarray(getattr(sim.grid.boundaries, "xyz"[axis]))[:-1][inside]
    np.testing.assert_allclose(at, DL * np.arange(-4, 6), atol=1e-12)
    # the component across it: in the nine cells between the faces
    assert (np.moveaxis(eps["E" + "xyz"[axis]], axis, 0)[:, 0, 0] != 1).sum() == 9


def _film(axis, kind, low, high, hole=True):
    """A film across ``axis`` between the numbers of two grid lines, each ``(line, how far off it)``,
    with a hole in the middle that is cut by a geometry of the given kind."""
    lo, hi = [-td.inf] * 3, [td.inf] * 3
    lo[axis], hi[axis] = low[0] * DL + low[1], high[0] * DL + high[1]
    body = td.Box.from_bounds(lo, hi)
    if not hole:
        return body
    if kind == "Box":
        cut = td.Box(center=(0, 0, 0), size=[2 if d == axis else 0.26 for d in range(3)])
    elif kind == "Cylinder":
        cut = td.Cylinder(center=(0, 0, 0), radius=0.13, length=2, axis=axis)
    else:
        cut = td.PolySlab(vertices=[(-0.13, -0.13), (0.13, -0.13), (0.13, 0.13), (-0.13, 0.13)],
                          axis=axis, slab_bounds=(-1, 1))
    return td.ClipOperation(operation="difference", geometry_a=body, geometry_b=cut)


def _eps_of(key, *bodies):
    """Permittivity of the three components for bodies ``(geometry, medium)``, the scene, and where
    the component is outside the hole of :func:`_film` across ``axis = key[0]``."""
    sim = td.Simulation(size=(1, 1, 1), grid_spec=td.GridSpec.uniform(dl=DL), run_time=1e-13,
                        structures=[td.Structure(geometry=g, medium=m) for g, m in bodies],
                        boundary_spec=td.BoundarySpec.all_sides(td.Periodic()))
    eps, away = {}, {}
    for c in ("Ex", "Ey", "Ez"):
        eps[c] = np.asarray(geometry.epsilon(sim, c, F0, repr(key)))
        at = [np.asarray(getattr(getattr(sim.grid.yee.E, c[1]), a)) for a in "xyz"]
        r = [np.abs(v) for v in np.meshgrid(*at, indexing="ij")]
        away[c] = np.maximum(*(r[d] for d in range(3) if d != key[0])) > 0.13 + 1.1 * DL
        assert away[c].any()
    return eps, away


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("kind", ["Box", "Cylinder", "PolySlab"])
def test_a_metal_film_with_a_hole_holds_its_faces_as_a_plain_one(axis, kind):
    plain, away = _eps_of((axis, kind, "plain"), (_film(axis, kind, (-4, 0.0), (5, 0.0), False), METAL))
    for low, high in PAIRS:
        cut, _ = _eps_of((axis, kind, low, high), (_film(axis, kind, (-4, low), (5, high)), METAL))
        for c in cut:
            np.testing.assert_array_equal(cut[c][away[c]], plain[c][away[c]], err_msg=f"{c} {low} {high}")
    assert (np.abs(cut["Ex"] - plain["Ex"]) > 1).any()               # there is a hole


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("medium, subpixel", [(GLASS, False), (METAL, True), (VARYING, True)],
                         ids=["dielectric in steps", "metal", "varying"])
def test_the_side_walls_of_a_prism_hold_their_lines_as_a_box_does(axis, medium, subpixel):
    def eps_of(body, key):
        sim = td.Simulation(size=(1, 1, 1), grid_spec=td.GridSpec.uniform(dl=DL), run_time=1e-13,
                            structures=[td.Structure(geometry=body, medium=medium)], subpixel=subpixel,
                            boundary_spec=td.BoundarySpec.all_sides(td.Periodic()))
        return [np.asarray(geometry.epsilon(sim, c, F0, repr((axis, key)))) for c in ("Ex", "Ey", "Ez")]

    lo, hi = np.array([-4, -3, -5]) * DL, np.array([5, 3, 4]) * DL
    box = eps_of(td.Box.from_bounds(lo, hi), "box")
    p, q = [d for d in range(3) if d != axis]
    for off in ROUNDING:
        a, b, c, d = lo[p] + off, hi[p] - off, lo[q] - off, hi[q] + off
        prism = td.PolySlab(vertices=[(a, c), (b, c), (b, d), (a, d)], axis=axis,
                            slab_bounds=(lo[axis], hi[axis]))
        for ours, plain in zip(eps_of(prism, off), box):
            np.testing.assert_array_equal(ours, plain, err_msg=str(off))


@pytest.mark.parametrize("vertices", [
    [(-4, 0), (0, -4), (4, 0), (0, 4)], [(-4, -4), (4, -4), (4, 0), (0, 0), (0, 4), (-4, 4)],
    [(-4, -2), (4, -4), (4, 4), (-4, 2)]], ids=["diamond", "L", "taper"])
def test_the_points_on_a_wall_are_those_that_tidy3d_counts(vertices):
    body = td.PolySlab(vertices=np.array(vertices) * DL, axis=2, slab_bounds=(-1, 1))
    x, y = np.meshgrid(np.arange(-12, 13) * DL / 2, np.arange(-12, 13) * DL / 2, indexing="ij")
    z = np.zeros(x.shape)
    for off in ROUNDING:
        held = geometry._inside(body, faces=True)(x + off, y - off, z)
        np.testing.assert_array_equal(held, body.inside(x, y, z))
    assert held.sum() > geometry.shapes_of(body)[0].inside(x, y, z).sum()


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("first, second", [(METAL, VARYING), (VARYING, METAL)],
                         ids=["metal first", "metal last"])
def test_the_wall_that_two_prisms_share_belongs_to_the_later_one(axis, first, second):
    p, q = [d for d in range(3) if d != axis]

    def slab(low, high, medium):                                    # across p, from line to line
        vertices = [(low, -4 * DL), (high, -4 * DL), (high, 4 * DL), (low, 4 * DL)]
        return td.Structure(geometry=td.PolySlab(vertices=vertices, axis=axis, slab_bounds=(-1, 1)),
                            medium=medium)

    def along(*structures):                                         # the component along the wall, across it
        sim = td.Simulation(size=(1, 1, 1), grid_spec=td.GridSpec.uniform(dl=DL), run_time=1e-13,
                            structures=structures, boundary_spec=td.BoundarySpec.all_sides(td.Periodic()))
        eps = np.asarray(geometry.epsilon(sim, "E" + "xyz"[axis], F0, repr((axis, structures))))
        return np.moveaxis(eps, (p, q), (0, 1))[:, 10, 3]           # q = 0, on the lines of p

    alone = along(slab(-6 * DL, 6 * DL, second))[10]
    assert alone != along(slab(-6 * DL, 6 * DL, first))[10]
    for off, off2 in ((0.0, 0.0), (2e-14, 1e-15), (-2e-14, -1e-15)):
        assert along(slab(-6 * DL, off, first), slab(off2, 6 * DL, second))[10] == alone
        assert along(slab(off, 6 * DL, first), slab(-6 * DL, off2, second))[10] == alone


@pytest.mark.parametrize("shape", ["cone", "turned", "cone in a clip"])
@pytest.mark.parametrize("extrude", [False, True])
def test_a_metal_of_any_shape_has_the_positions_inside_it(shape, extrude):
    """Shapes that only Tidy3D's own function knows, which wants points in arrays of equal shape."""
    cone = td.Cylinder(center=(0.01, 0, 0), radius=0.3, length=0.63, axis=2, sidewall_angle=0.2)
    body = {"cone": cone, "turned": td.Box(size=(0.6, 0.43, 2)).rotated(0.4, axis=2),
            "cone in a clip": cone - td.Box(size=(0.17, 0.17, td.inf))}[shape]
    sides = td.PML(num_layers=6) if extrude else td.Periodic()
    sim = td.Simulation(size=(1, 1, 1), grid_spec=td.GridSpec.uniform(dl=DL), run_time=1e-13,
                        structures=[td.Structure(geometry=body, medium=METAL)],
                        boundary_spec=td.BoundarySpec.all_sides(sides))
    for c in ("Ex", "Ey", "Ez"):
        eps = np.asarray(geometry.epsilon(sim, c, F0, repr((shape, extrude))))
        at = np.meshgrid(*(np.asarray(getattr(getattr(sim.grid.yee.E, c[1]), a)) for a in "xyz"),
                         indexing="ij")
        inside = body.inside(*at)
        assert inside.any()
        np.testing.assert_array_equal(eps.real < 0, inside)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_the_line_between_two_films_with_holes_belongs_to_the_later_one(axis):
    def pair(low, high, hole):
        return _eps_of((axis, low, high, hole, "pair"),
                       (_film(axis, "Cylinder", (-4, 0.0), (1, low), hole), METAL),
                       (_film(axis, "Cylinder", (1, high), (5, 0.0), hole), GLASS))

    plain, away = pair(0.0, 0.0, False)
    for low, high in PAIRS:
        cut, _ = pair(low, high, True)
        for c in cut:                           # the free face of the glass is averaged from 512 points
            np.testing.assert_allclose(cut[c][away[c]], plain[c][away[c]], atol=0.02)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("kind", ["Box", "Cylinder", "PolySlab"])
def test_an_averaged_film_with_a_hole_does_not_ask_for_its_faces(axis, kind, monkeypatch):
    films = [_film(axis, kind, (-4, low), (5, high)) for low, high in PAIRS]
    now = [_eps_of((axis, kind, n, "now"), (film, GLASS))[0] for n, film in enumerate(films)]
    inside = geometry._inside
    monkeypatch.setattr(geometry, "_inside", lambda shape, faces=False: inside(shape))
    for n, film in enumerate(films):
        plain, _ = _eps_of((axis, kind, n, "without"), (film, GLASS))
        for c in plain:
            np.testing.assert_array_equal(now[n][c], plain[c], err_msg=f"{c} {n}")


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("first, second, subpixel", [(GLASS, OTHER, False), (OTHER, GLASS, False),
                                                     (METAL, GLASS, True), (GLASS, METAL, True),
                                                     (METAL, VARYING, True)])
def test_the_line_between_two_bodies_belongs_to_the_later_one(axis, first, second, subpixel):
    along = "E" + "xyz"[(axis + 1) % 3]
    whole, sim = _eps(axis, ((-9, 0.0), (9, 0.0), second), subpixel=subpixel)
    middle = int(np.argmin(np.abs(np.asarray(getattr(sim.grid.boundaries, "xyz"[axis])))))
    for off in ROUNDING:
        for off2 in ROUNDING:
            below = _eps(axis, ((-6, 0.0), (0, off), first), ((0, off2), (6, 0.0), second), subpixel=subpixel)
            above = _eps(axis, ((0, off), (6, 0.0), first), ((-6, 0.0), (0, off2), second), subpixel=subpixel)
            for eps, _ in (below, above):
                here, there = (np.moveaxis(e[along], axis, 0)[middle, 0, 0] for e in (eps, whole))
                assert here == there


def test_perfect_conductors_follow_their_own_rule(monkeypatch):
    # the components of a perfect conductor are found by asking beside them, not by this margin
    from openem import mixing
    from openem.scene.media import conducting, pec_point_sample_sim
    lo, hi = (-4 * DL - 2e-14, -3 * DL, -5 * DL + 1e-15), (5 * DL, 3 * DL + 2e-14, 4 * DL)
    sim = td.Simulation(size=(1, 1, 1), grid_spec=td.GridSpec.uniform(dl=DL), run_time=1e-13,
                        structures=[td.Structure(geometry=td.Box.from_bounds(lo, hi), medium=td.PEC)])
    copy = pec_point_sample_sim(sim)
    prism = td.PolySlab(vertices=[lo[:2], (hi[0], lo[1]), hi[:2], (lo[0], hi[1])], axis=2,
                        slab_bounds=(lo[2], hi[2]))
    walls = pec_point_sample_sim(sim.updated_copy(structures=[td.Structure(geometry=prism, medium=td.PEC)]))
    found = {}
    for margin in (0.0, mixing.ON_FACE):
        monkeypatch.setattr(mixing, "ON_FACE", margin)
        found[margin] = [conducting(copy, c) for c in ("Ex", "Ey", "Ez")]
        for a, c in zip(found[margin], ("Ex", "Ey", "Ez")):
            np.testing.assert_array_equal(conducting(walls, c), a)
    assert [int(f.sum()) for f in found[0.0]] == [9 * 7 * 10, 10 * 6 * 10, 10 * 7 * 9]
    for a, b in zip(*found.values()):
        np.testing.assert_array_equal(a, b)
