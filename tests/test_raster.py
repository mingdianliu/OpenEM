# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Volume fractions over the averaging volume of a field component, against brute-force sampling
and against the closed forms of a single face."""

import dataclasses

import numpy as np
import pytest

from openem import raster
from openem.raster import Volumes


def _random_volumes(rng, n, axis, uniform=False):
    center = rng.uniform(-1, 1, size=(n, 3))
    half_a = rng.uniform(0.05, 0.2, size=n)
    minus = rng.uniform(0.05, 0.2, size=(n, 2))
    plus = minus.copy() if uniform else rng.uniform(0.05, 0.2, size=(n, 2))
    return Volumes(axis, center, half_a, minus, plus)


def _brute(vol, inside, k=120000, seed=0):
    """Monte Carlo fraction: uniform points in the bounding box, kept when inside the bipyramid."""
    rng = np.random.default_rng(seed)
    a = vol.axis
    u, v = raster.transverse(a)
    out = np.empty(vol.n)
    for i in range(vol.n):
        t = rng.uniform(-1, 1, size=k)                     # along the edge, in half lengths
        s = 1 - np.abs(t)
        pu = rng.uniform(-vol.minus[i, 0], vol.plus[i, 0], size=k)
        pv = rng.uniform(-vol.minus[i, 1], vol.plus[i, 1], size=k)
        keep = (pu >= -vol.minus[i, 0] * s) & (pu <= vol.plus[i, 0] * s) \
            & (pv >= -vol.minus[i, 1] * s) & (pv <= vol.plus[i, 1] * s)
        p = np.empty((int(keep.sum()), 3))
        p[:, a] = vol.center[i, a] + vol.half_a[i] * t[keep]
        p[:, u] = vol.center[i, u] + pu[keep]
        p[:, v] = vol.center[i, v] + pv[keep]
        out[i] = np.mean(inside(p[:, 0], p[:, 1], p[:, 2]))
    return out


def test_volume_and_bounds():
    rng = np.random.default_rng(1)
    vol = _random_volumes(rng, 5, axis=1)
    lo, hi = vol.bounds()
    np.testing.assert_allclose(hi[:, 1] - lo[:, 1], 2 * vol.half_a)
    np.testing.assert_allclose(vol.volume, (hi - lo).prod(axis=1) / 3.0)
    # the whole space, and nothing
    np.testing.assert_allclose(raster.box_fraction(vol, [-np.inf] * 3, [np.inf] * 3), 1.0)
    np.testing.assert_allclose(raster.box_fraction(vol, [5, 5, 5], [6, 6, 6]), 0.0)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_single_face_closed_forms(axis):
    """A half space bounded by a plane normal to the edge fills the volume as 4 t^3 (t < 1/2), one
    bounded by a plane parallel to it as 3 t^2 - 2 t^3: the two profiles of the bipyramid."""
    n = 41
    t = np.linspace(0, 1, n)
    h = 0.1
    vol = Volumes(axis, np.zeros((n, 3)), np.full(n, h), np.full((n, 2), h), np.full((n, 2), h))
    u, v = raster.transverse(axis)
    for d, want in ((axis, np.where(t < 0.5, 4 * t ** 3, 1 - 4 * (1 - t) ** 3)),
                    (u, 3 * t ** 2 - 2 * t ** 3), (v, 3 * t ** 2 - 2 * t ** 3)):
        got = np.empty(n)
        for i in range(n):                       # the half space below -h + 2 h t along axis d
            hi = [np.inf] * 3
            hi[d] = -h + 2 * h * t[i]
            got[i] = raster.box_fraction(vol.take(slice(i, i + 1)), [-np.inf] * 3, hi)[0]
        np.testing.assert_allclose(got, want, atol=1e-12)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_box_fraction_against_sampling(axis):
    rng = np.random.default_rng(10 + axis)
    vol = _random_volumes(rng, 12, axis)
    lo_v, hi_v = vol.bounds()
    for i in range(vol.n):
        # a box with faces placed inside the volume's bounding box, so edges and corners occur
        c = rng.uniform(lo_v[i], hi_v[i])
        size = rng.uniform(0.02, 0.5, size=3)
        lo, hi = c - size * rng.uniform(0, 1, 3), c + size * rng.uniform(0, 1, 3)
        one = vol.take(slice(i, i + 1))
        got = raster.box_fraction(one, lo, hi)[0]
        ref = _brute(one, lambda x, y, z: (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1])
                     & (y <= hi[1]) & (z >= lo[2]) & (z <= hi[2]), seed=i)[0]
        assert abs(got - ref) < 6e-3, (i, got, ref)


def test_box_fractions_are_additive():
    """Two boxes that share a face fill exactly what their union fills."""
    rng = np.random.default_rng(3)
    for axis in range(3):
        vol = _random_volumes(rng, 200, axis)
        split = 0.03
        for d in range(3):
            lo1, hi1 = [-9.0] * 3, [9.0] * 3
            lo2, hi2 = [-9.0] * 3, [9.0] * 3
            hi1[d] = split
            lo2[d] = split
            total = raster.box_fraction(vol, lo1, hi1) + raster.box_fraction(vol, lo2, hi2)
            np.testing.assert_allclose(total, 1.0, atol=1e-12)


def test_disc_rect_area():
    # whole disc, half disc, quarter disc, a rectangle well inside, nothing
    r = 0.7
    assert raster.disc_rect_area(0.1, -0.2, r, -5, 5, -5, 5) == pytest.approx(np.pi * r * r)
    assert raster.disc_rect_area(0.1, -0.2, r, 0.1, 5, -5, 5) == pytest.approx(np.pi * r * r / 2)
    assert raster.disc_rect_area(0.1, -0.2, r, 0.1, 5, -0.2, 5) == pytest.approx(np.pi * r * r / 4)
    assert raster.disc_rect_area(0, 0, r, -0.1, 0.2, -0.3, 0.1) == pytest.approx(0.3 * 0.4)
    assert raster.disc_rect_area(0, 0, r, 2, 3, 2, 3) == 0.0
    # against sampling, for rectangles cut by the arc
    rng = np.random.default_rng(5)
    for _ in range(30):
        y1, z1 = rng.uniform(-1, 1, 2)
        y2, z2 = y1 + rng.uniform(0.05, 1.0), z1 + rng.uniform(0.05, 1.0)
        p = rng.uniform([y1, z1], [y2, z2], size=(400000, 2))
        ref = np.mean(p[:, 0] ** 2 + p[:, 1] ** 2 <= r * r) * (y2 - y1) * (z2 - z1)
        assert raster.disc_rect_area(0, 0, r, y1, y2, z1, z2) == pytest.approx(ref, abs=2e-3)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_sphere_and_cylinder_against_sampling(axis):
    rng = np.random.default_rng(20 + axis)
    vol = _random_volumes(rng, 10, axis)
    for i in range(vol.n):
        one = vol.take(slice(i, i + 1))
        c = one.center[0] + rng.uniform(-0.25, 0.25, 3)
        radius = rng.uniform(0.1, 0.5)
        got = raster.sphere_fraction(one, c, radius)[0]
        ref = _brute(one, lambda x, y, z: (x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2
                     <= radius ** 2, seed=i)[0]
        assert abs(got - ref) < 6e-3, ("sphere", i, got, ref)
        for w in range(3):
            lo_w, hi_w = c[w] - rng.uniform(0.02, 0.3), c[w] + rng.uniform(0.02, 0.3)
            p, q = raster.transverse(w)
            got = raster.cylinder_fraction(one, c, radius, w, lo_w, hi_w)[0]

            def inside(x, y, z, w=w, p=p, q=q, lo_w=lo_w, hi_w=hi_w):
                r3 = (x, y, z)
                return ((r3[p] - c[p]) ** 2 + (r3[q] - c[q]) ** 2 <= radius ** 2) \
                    & (r3[w] >= lo_w) & (r3[w] <= hi_w)
            ref = _brute(one, inside, seed=100 + i)[0]
            assert abs(got - ref) < 6e-3, ("cylinder", axis, w, i, got, ref)


def test_halfspace_fraction_is_exact():
    rng = np.random.default_rng(8)
    for axis in range(3):
        vol = _random_volumes(rng, 40, axis)
        # axis-aligned planes: the box routine is the reference
        for d in range(3):
            cut = rng.uniform(-0.1, 0.1, size=vol.n)
            nrm = np.zeros(3)
            nrm[d] = 1.0
            got = raster.halfspace_fraction(vol, nrm, cut)
            want = np.array([raster.box_fraction(vol.take(slice(i, i + 1)), [-np.inf] * 3,
                                                 [np.inf if k != d else vol.center[i, d] + cut[i]
                                                  for k in range(3)])[0] for i in range(vol.n)])
            np.testing.assert_allclose(got, want, atol=2e-6)
        # oblique planes: sampling is the reference
        nrm = rng.normal(size=(vol.n, 3))
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        cut = rng.uniform(-0.05, 0.05, size=vol.n)
        got = raster.halfspace_fraction(vol, nrm, cut)
        for i in range(0, vol.n, 5):
            one = vol.take(slice(i, i + 1))
            ref = _brute(one, lambda x, y, z, i=i: (x - vol.center[i, 0]) * nrm[i, 0]
                         + (y - vol.center[i, 1]) * nrm[i, 1]
                         + (z - vol.center[i, 2]) * nrm[i, 2] <= cut[i], seed=i)[0]
            assert abs(got[i] - ref) < 6e-3, (axis, i, got[i], ref)


def test_a_plane_along_a_diagonal_of_the_base():
    """A wall at 45 degrees on a grid of squares. Corners of the volume in a row along the plane have
    the same height above it; the part below it is smooth there as everywhere else."""
    n = 41
    c = np.linspace(-1.2, 1.2, n)                      # the plane x + y = c in a cell of unit sides
    half = np.full((n, 2), 0.5)
    for axis in range(3):
        u, v = raster.transverse(axis)
        vol = raster.Volumes(axis, np.zeros((n, 3)), np.full(n, 0.5), half, half)
        nrm = np.zeros(3)
        nrm[u], nrm[v] = 1.0, 1.0
        # sections are squares of half side r = 0 .. 1/2, which the plane leaves less a corner
        want = np.where(c > 0, 1 - 0.5 * np.clip(1 - c, 0, 1) ** 3, 0.5 * np.clip(1 + c, 0, 1) ** 3)
        np.testing.assert_allclose(raster.halfspace_fraction(vol, nrm, c), want, atol=1e-12)
        nrm[v] = -1.0
        np.testing.assert_allclose(raster.halfspace_fraction(vol, nrm, c), want, atol=1e-12)
        # through an end of the edge and two corners of the base, and beside it
        for tilt in ((1.0, 1.0, 0.0), (1.0, 1.0, 1.0), (1.0, -1.0, 1.0), (2.0, 1.0, 1.0)):
            nrm = np.zeros(3)
            nrm[[axis, u, v]] = tilt
            near = nrm + np.array([1e-7, -2e-7, 3e-7])
            np.testing.assert_allclose(raster.halfspace_fraction(vol, nrm, c),
                                       raster.halfspace_fraction(vol, near, c), atol=2e-6)


def test_sampled_fraction_and_its_normal():
    rng = np.random.default_rng(7)
    for axis in range(3):
        vol = _random_volumes(rng, 400, axis)
        nrm = rng.normal(size=(vol.n, 3))
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        cut = rng.uniform(-0.05, 0.05, size=vol.n)
        c = vol.center

        def inside(x, y, z):
            return ((x - c[:, 0:1]) * nrm[:, 0:1] + (y - c[:, 1:2]) * nrm[:, 1:2]
                    + (z - c[:, 2:3]) * nrm[:, 2:3]) <= cut[:, None]

        frac, normal = raster.sampled_fraction(vol, inside, chunk=10 ** 9)
        exact = raster.halfspace_fraction(vol, nrm, cut)
        err = np.abs(frac - exact)
        assert err.max() < 0.05 and err.mean() < 0.012, (err.max(), err.mean())
        part = (exact > 0.05) & (exact < 0.95)
        # it points into the shape, against the outward normal, and hardly favours an axis: the
        # squared cosines, which weigh the two means of the permittivity, are off by 0.03 on average
        # (by 0.15 along the component axis if the first moment is taken for the normal)
        assert np.all(np.sum(normal * nrm, axis=1)[part] < 0)
        cos2 = normal ** 2 / np.sum(normal ** 2, axis=1, keepdims=True).clip(1e-300)
        off = (cos2 - nrm ** 2)[part]
        assert np.abs(off.mean(axis=0)).max() < 0.04, off.mean(axis=0)
        assert off.std() < 0.08, off.std()
    # flat faces along the axes are not rounded the same way on every slice
    vol = _random_volumes(rng, 400, 2)
    f, _ = raster.sampled_fraction(vol, lambda x, y, z: z <= 0.02)
    np.testing.assert_allclose(f, raster.box_fraction(vol, [-9, -9, -9], [9, 9, 0.02]), atol=0.05)
    f, _ = raster.sampled_fraction(vol, lambda x, y, z: x <= 0.02)
    np.testing.assert_allclose(f, raster.box_fraction(vol, [-9, -9, -9], [0.02, 9, 9]), atol=0.05)


def test_sample_points_integrate_over_the_volume():
    """Equal weights, all points inside the bipyramid, the centroid at the component position for
    a symmetric volume, and the second moments along the edge (h^2 / 10) and across it
    (3 h^2 / 10)."""
    vol = Volumes(0, np.zeros((1, 3)), np.array([0.3]), np.full((1, 2), 0.2), np.full((1, 2), 0.2))
    pts, w = raster.sample_points(vol)
    assert w.sum() == pytest.approx(1.0)
    s = 1 - np.abs(pts[0, :, 0]) / 0.3
    assert np.all(np.abs(pts[0, :, 1]) <= 0.2 * s + 1e-12)
    assert np.all(np.abs(pts[0, :, 2]) <= 0.2 * s + 1e-12)
    np.testing.assert_allclose((w[..., None] * pts).sum(axis=1), 0.0, atol=1e-15)
    assert (w * pts[..., 0] ** 2).sum() == pytest.approx(0.3 ** 2 / 10, rel=2e-2)
    assert (w * pts[..., 1] ** 2).sum() == pytest.approx(0.2 ** 2 / 5, rel=2e-2)


def test_sample_points_see_the_image_of_a_cell_as_the_image():
    """Cells of unequal halves, mirrored along each axis or turned, with the shape in them: the same share to
    the last digits, and one within half a hundredth of the exact one."""
    rng = np.random.default_rng(9)
    for axis in range(3):
        vol = _random_volumes(rng, 200, axis)
        for d in range(3):
            turn = np.where(np.arange(3) == d, -1.0, 1.0)
            other = dataclasses.replace(vol, center=vol.center * turn)
            if d != axis:
                col = raster.transverse(axis).index(d)
                minus, plus = vol.minus.copy(), vol.plus.copy()
                minus[:, col], plus[:, col] = vol.plus[:, col], vol.minus[:, col]
                other = dataclasses.replace(other, minus=minus, plus=plus)

            def inside(x, y, z):
                x, y, z = (np.abs(v) if k == d else v for k, v in enumerate((x, y, z)))
                return 0.8 * x + 0.5 * y + 0.3 * z < 0.25

            here, normal = raster.sampled_fraction(vol, inside)
            there, mirrored = raster.sampled_fraction(other, inside)
            np.testing.assert_allclose(here, there, atol=1e-13)
            np.testing.assert_allclose(normal, mirrored * turn, atol=1e-9)
            # the same with the two axes across the edge exchanged
            p, q = raster.transverse(axis)
            turned = np.arange(3)
            turned[[p, q]] = q, p
            other = Volumes(axis, vol.center[:, turned], vol.half_a, vol.minus[:, ::-1], vol.plus[:, ::-1])
            there, _ = raster.sampled_fraction(other, lambda *at: inside(*(at[k] for k in turned)))
            np.testing.assert_allclose(here, there, atol=1e-13)
            fine, _ = raster.sampled_fraction(vol, inside, n=160 * raster.SAMPLES, chunk=50)
            assert np.sqrt(np.mean((here - fine) ** 2)) < 5e-3
    with pytest.raises(ValueError, match="multiple of 512"):
        raster.sample_points(vol, 500)


def test_polygon_rect_area_and_chord():
    # an L-shaped (concave) polygon, both orientations
    poly = np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]], dtype=float)
    for verts in (poly, poly[::-1]):
        assert raster.polygon_rect_area(verts, -5, 5, -5, 5) == pytest.approx(3.0)
        assert raster.polygon_rect_area(verts, 0.5, 1.5, 0.5, 1.5) == pytest.approx(0.75)
        assert raster.polygon_rect_area(verts, 1.2, 1.8, 1.2, 1.8) == pytest.approx(0.0)
        assert raster.polygon_rect_area(verts, 1.5, 3.0, -1.0, 0.5) == pytest.approx(0.25)
        assert raster.polygon_chord(verts, 0.5, -5, 5) == pytest.approx(2.0)
        assert raster.polygon_chord(verts, 1.5, -5, 5) == pytest.approx(1.0)
        assert raster.polygon_chord(verts, 1.5, 0.5, 5) == pytest.approx(0.5)
        assert raster.polygon_chord(verts, 2.5, -5, 5) == pytest.approx(0.0)
    # a random star-shaped polygon against sampling
    rng = np.random.default_rng(4)
    ang = np.sort(rng.uniform(0, 2 * np.pi, 23))
    rad = rng.uniform(0.4, 1.0, 23)
    star = np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=1)
    from matplotlib.path import Path
    path = Path(star)
    for _ in range(25):
        p1, q1 = rng.uniform(-1, 0.6, 2)
        p2, q2 = p1 + rng.uniform(0.05, 0.8), q1 + rng.uniform(0.05, 0.8)
        pts = rng.uniform([p1, q1], [p2, q2], size=(200000, 2))
        ref = path.contains_points(pts).mean() * (p2 - p1) * (q2 - q1)
        assert raster.polygon_rect_area(star, p1, p2, q1, q2) == pytest.approx(ref, abs=2e-3)
        x0 = rng.uniform(-0.9, 0.9)
        qq = np.linspace(q1, q2, 200001)
        ref = path.contains_points(np.stack([np.full(qq.size, x0), qq], axis=1)).mean() * (q2 - q1)
        assert raster.polygon_chord(star, x0, q1, q2) == pytest.approx(ref, abs=1e-4)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_polyslab_against_sampling(axis):
    from matplotlib.path import Path
    rng = np.random.default_rng(30 + axis)
    vol = _random_volumes(rng, 8, axis)
    for i in range(vol.n):
        one = vol.take(slice(i, i + 1))
        for w in range(3):
            p, q = raster.transverse(w)
            # a pentagon whose boundary passes near the volume
            ang = np.sort(rng.uniform(0, 2 * np.pi, 5))
            verts = np.stack([one.center[0, p] + rng.uniform(-0.1, 0.1) + 0.3 * np.cos(ang),
                              one.center[0, q] + rng.uniform(-0.1, 0.1) + 0.3 * np.sin(ang)], axis=1)
            lo_w = one.center[0, w] - rng.uniform(0.01, 0.3)
            hi_w = one.center[0, w] + rng.uniform(0.01, 0.3)
            path = Path(verts)
            got = raster.polyslab_fraction(one, verts, w, lo_w, hi_w)[0]

            def inside(x, y, z, w=w, p=p, q=q, lo_w=lo_w, hi_w=hi_w, path=path):
                r3 = (x, y, z)
                return path.contains_points(np.stack([r3[p], r3[q]], axis=1)) \
                    & (r3[w] >= lo_w) & (r3[w] <= hi_w)
            ref = _brute(one, inside, seed=200 + i, k=400000)[0]
            assert abs(got - ref) < 6e-3, (axis, w, i, got, ref)


def _clipped_area(vertices, p1, p2, q1, q2):
    """Area of a polygon inside a rectangle by clipping it against the four sides, one after the
    other, and the shoelace formula: a second way to the same number."""
    poly = [tuple(v) for v in np.asarray(vertices, dtype=float)]
    for col, bound, keep_above in ((0, p1, True), (0, p2, False), (1, q1, True), (1, q2, False)):
        out = []
        for i, cur in enumerate(poly):
            prev = poly[i - 1]
            ins = [(pt[col] >= bound) == keep_above or pt[col] == bound for pt in (prev, cur)]
            if ins[0] != ins[1]:
                t = (bound - prev[col]) / (cur[col] - prev[col])
                out.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
            if ins[1]:
                out.append(cur)
        poly = out
        if not poly:
            return 0.0
    x, y = np.array(poly).T
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _many_edged_polygons():
    rng = np.random.default_rng(11)
    ang = np.linspace(0, 2 * np.pi, 301)[:-1]
    rad = 1 + 0.3 * rng.uniform(-1, 1, 300)
    star = np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=1)
    # a comb: forty teeth, so that a rectangle sees many long edges at once
    teeth = []
    for k in range(40):
        teeth += [(0.05 * k, 0.0 if k == 0 else 0.2), (0.05 * k, 1.0), (0.05 * k + 0.03, 1.0),
                  (0.05 * k + 0.03, 0.2)]
    comb = np.array(teeth + [(2.0, 0.2), (2.0, -0.1), (0.0, -0.1)]) - [1.0, 0.4]
    return {"star": star, "comb": comb, "star, clockwise": star[::-1]}


@pytest.mark.parametrize("name", ["star", "comb", "star, clockwise"])
def test_polygons_with_many_edges_against_a_second_way(name):
    """The lookup of nearby edges changes nothing: areas against clipping, chords against the
    crossings, containment against matplotlib."""
    from matplotlib.path import Path
    verts = _many_edged_polygons()[name]
    rng = np.random.default_rng(5)
    for size in (0.02, 0.3, 3.0):
        p1 = rng.uniform(-1.4, 1.2, 60)
        q1 = rng.uniform(-1.4, 1.2, 60)
        p2, q2 = p1 + rng.uniform(0.2, 1.0, 60) * size, q1 + rng.uniform(0.2, 1.0, 60) * size
        ref = np.array([_clipped_area(verts, *r) for r in zip(p1, p2, q1, q2)])
        np.testing.assert_allclose(raster.polygon_rect_area(verts, p1, p2, q1, q2), ref, atol=1e-12)
        # the slices of one volume: scaled copies of a rectangle about a point inside it
        s = np.linspace(0.05, 1.0, 7)[None, :]
        cp, cq = 0.3 * p1 + 0.7 * p2, 0.6 * q1 + 0.4 * q2
        args = [c[:, None] + (e - c)[:, None] * s for c, e in ((cp, p1), (cp, p2), (cq, q1), (cq, q2))]
        ref = np.array([[_clipped_area(verts, *(a[i, j] for a in args)) for j in range(7)]
                        for i in range(60)])
        np.testing.assert_allclose(raster.polygon_rect_area(verts, *args, grouped=True), ref,
                                   atol=1e-12)
        # chords: the polygon lies between the first and second crossing, the third and fourth...
        x0 = rng.uniform(-1.3, 1.3, 60)
        ref = []
        for x, a, b in zip(x0, q1, q2):
            cross = raster.polygon_crossings(verts, 0, x)
            ref.append(sum(max(0.0, min(t2, b) - max(t1, a))
                           for t1, t2 in zip(cross[0::2], cross[1::2])))
        np.testing.assert_allclose(raster.polygon_chord(verts, x0, q1, q2), ref, atol=1e-12)
        grouped = raster.polygon_chord(verts, x0[:, None] + 0.01 * s, q1[:, None] + 0 * s,
                                       q2[:, None] + 0 * s, grouped=True)
        np.testing.assert_allclose(
            grouped, raster.polygon_chord(verts, x0[:, None] + 0.01 * s, q1[:, None] + 0 * s,
                                          q2[:, None] + 0 * s), atol=1e-12)
    pts = rng.uniform(-1.5, 1.5, size=(20000, 2))
    np.testing.assert_array_equal(raster.polygon_contains(verts, pts[:, 0], pts[:, 1]),
                                  Path(verts).contains_points(pts))
    # the nearest edge, found among the edges nearby or among all of them
    near = verts[rng.integers(0, len(verts), 400)] + rng.normal(0, 0.02, size=(400, 2))
    all_edges = raster.polygon_edge_normal(verts, near[:, 0], near[:, 1])
    for reach in (0.002, 0.05, 1.0):
        np.testing.assert_array_equal(
            raster.polygon_edge_normal(verts, near[:, 0], near[:, 1], reach), all_edges)


def test_a_nearly_level_edge_loses_no_digits():
    poly = np.array([[0, 1.0], [5, 1.0 + 2e-13], [5, 3], [0, 3]])
    assert raster.polygon_rect_area(poly, 1, 2, 0.99, 1.01) == pytest.approx(0.01, rel=1e-9)
    assert raster.polygon_rect_area(poly, 1, 2, 0.5, 1.0) == pytest.approx(0.0, abs=1e-12)
    far = poly + [3000.0, 7000.0]
    assert raster.polygon_rect_area(far, 3001, 3002, 7000.99, 7001.01) == pytest.approx(
        0.01, rel=1e-9)


def test_polygon_edges_through():
    square = np.array([[0, 0], [4, 0], [4, 4], [0, 4]], dtype=float)
    rects = np.array([[1, 2, -0.5, 0.5],          # 0: the bottom edge passes through
                      [3.5, 4.5, 1, 2],           # 1: the right edge
                      [3.5, 4.5, -0.5, 0.5],      # 2: holds a corner: two edges
                      [1, 2, 1, 2],               # 3: inside, nothing passes
                      [-1, 5, 1, 2],              # 4: two edges
                      [1, 2, 0.0, 1.0]])          # 5: an edge along its side does not pass
    for verts in (square, square[::-1]):
        row, normal, level = raster.polygon_edges_through(verts, *rects.T)
        np.testing.assert_array_equal(np.bincount(row, minlength=6), [1, 1, 2, 0, 2, 0])
        np.testing.assert_allclose(normal[row == 0], [[0, -1]], atol=1e-15)
        np.testing.assert_allclose(level[row == 0], [0], atol=1e-15)
        np.testing.assert_allclose(normal[row == 1], [[1, 0]], atol=1e-15)
        np.testing.assert_allclose(level[row == 1], [4], atol=1e-15)
        np.testing.assert_allclose(np.sort(level[row == 2]), [0, 4], atol=1e-15)
    # the one edge whose bounding box reaches the rectangle passes it by
    notch = np.array([[0, 0], [10, 10], [10, 3], [4, 3], [4, 0]], dtype=float)
    assert raster.polygon_edges_through(notch, [8.0], [9.0], [0.5], [1.5])[0].size == 0
    # a slanted edge: the polygon is on the side the normal points away from
    tri = np.array([[0, 0], [6, 1], [1, 7]], dtype=float)
    row, normal, level = raster.polygon_edges_through(tri, [2.9], [3.3], [0.3], [0.8])
    assert row.tolist() == [0]
    assert normal[0] @ [3.0, 0.4] > level[0] and normal[0] @ [3.0, 0.7] < level[0]
    cut = np.array([[2.9, 0.3], [3.3, 0.3], [3.3, 0.8], [2.9, 0.8]])
    below = np.array([[2.9, 0.3], [3.3, 0.3], [3.3, 3.3 / 6], [2.9, 2.9 / 6]])
    assert raster.polygon_rect_area(tri, 2.9, 3.3, 0.3, 0.8) == pytest.approx(
        _clipped_area(cut, -9, 9, -9, 9) - _clipped_area(below, -9, 9, -9, 9), abs=1e-13)


def _moved_out(vertices, dist):
    """A counter-clockwise polygon with every edge moved out by ``dist`` (in, when negative)."""
    v = np.asarray(vertices, dtype=float)
    before, after = v - np.roll(v, 1, axis=0), np.roll(v, -1, axis=0) - v
    n1, n2 = (np.stack([d[:, 1], -d[:, 0]], axis=1) / np.hypot(d[:, 0], d[:, 1])[:, None]
              for d in (before, after))
    miter = n1 + n2
    return v + 2.0 * dist * miter / np.sum(miter * miter, axis=1)[:, None]


ELL = np.array([[-0.6, -0.5], [0.55, -0.45], [0.6, 0.1], [0.1, 0.15], [0.05, 0.6], [-0.5, 0.55]])


@pytest.mark.parametrize("dist", [-0.12, 0.09])
@pytest.mark.parametrize("clockwise", [False, True])
def test_slanted_walls_against_the_polygon_at_every_height(dist, clockwise):
    """The cross-section, the points inside, and the cut across the polygon of a shape whose
    outline changes with the height, against the routines for one polygon."""
    low, high = ELL, _moved_out(ELL, dist)
    if clockwise:
        low, high = low[::-1], high[::-1]
    walls = raster.Walls(low, high, -0.3, 0.4)
    np.testing.assert_allclose(walls.outline(-0.3), low)
    np.testing.assert_allclose(walls.outline(0.4), high)
    np.testing.assert_allclose(walls.outline(0.05), 0.5 * (low + high))
    rng = np.random.default_rng(6)
    w = rng.uniform(-0.3, 0.4, 40)
    p1, q1 = rng.uniform(-0.8, 0.5, (2, 40))
    p2, q2 = p1 + rng.uniform(0.02, 0.5, 40), q1 + rng.uniform(0.02, 0.5, 40)
    want = [_clipped_area(walls.outline(h), *r) for h, *r in zip(w, p1, p2, q1, q2)]
    got = walls.rect_area(*(x[:, None] for x in (w, p1, p2, q1, q2)))[:, 0]
    np.testing.assert_allclose(got, want, atol=1e-13)
    pts, h = rng.uniform(-0.9, 0.9, (3000, 2)), rng.uniform(-0.3, 0.4, 3000)
    want = [raster.polygon_contains(walls.outline(z), *pt) for z, pt in zip(h, pts)]
    np.testing.assert_array_equal(walls.contains(pts[:, 0], pts[:, 1], h), want)
    # the cut at one p: the chords of the polygons at many heights, added up
    w1, w2 = np.sort(rng.uniform(-0.3, 0.4, (2, 40)), axis=0)
    t = (np.arange(4000) + 0.5) / 4000
    for walls_at, col in ((walls, 0), (walls.turned(), 1)):
        want = []
        for i in range(40):
            chords = [raster.polygon_chord(walls.outline(z)[:, ::1 if col == 0 else -1],
                                           p1[i], q1[i], q2[i])
                      for z in w1[i] + (w2[i] - w1[i]) * t[::40]]
            want.append(np.mean(chords) * (w2[i] - w1[i]))
        got = walls_at.section_area(*(x[:, None] for x in (p1, q1, q2, w1, w2)))[:, 0]
        np.testing.assert_allclose(got, want, atol=1e-3)


def test_slanted_walls_through_a_box():
    """Which walls pass through a box, against points on the walls."""
    square = np.array([[0, 0], [4, 0], [4, 4], [0, 4]], dtype=float)
    walls = raster.Walls(square, _moved_out(square, -1.0), 0.0, 2.0)
    # the wall at p = 4 leans inwards by half the height
    row, normal, level = walls.through([3.4], [3.6], [1.0], [2.0], [0.7], [0.9])
    assert row.tolist() == [0]
    np.testing.assert_allclose(normal, [np.array([2.0, 0.0, 1.0]) / np.sqrt(5)], atol=1e-15)
    assert level[0] == pytest.approx(normal[0] @ [3.6, 1.0, 0.8])
    # at the foot of the box it is still outside, at the head inside: nothing to see in between
    assert walls.through([3.4], [3.6], [1.0], [2.0], [0.0], [0.7])[0].size == 0
    assert walls.through([3.4], [3.6], [1.0], [2.0], [1.3], [2.0])[0].size == 0
    # a thin box the wall crosses from side to side between its foot and its head
    assert walls.through([3.49], [3.51], [1.0], [2.0], [0.0], [2.0])[0].tolist() == [0]
    assert walls.through([3.2], [3.9], [3.2], [3.9], [0.8], [1.2])[0].tolist() == [0, 0]
    rng = np.random.default_rng(8)
    walls = raster.Walls(ELL, _moved_out(ELL, -0.12), -0.3, 0.4)
    lo = rng.uniform([-0.8, -0.8, -0.3], [0.6, 0.6, 0.2], (300, 3))
    hi = lo + rng.uniform(0.03, 0.2, (300, 3))
    row, normal, level = walls.through(lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1], lo[:, 2], hi[:, 2])
    found = np.zeros((300, len(ELL)), dtype=bool)
    wall = np.argmin(np.abs(normal @ walls.normal.T - 1.0) + np.abs(level[:, None] - walls.level),
                     axis=1)
    found[row, wall] = True
    t, h = np.meshgrid(np.linspace(0, 1, 401), np.linspace(-0.3, 0.4, 281))
    for e in range(len(ELL)):
        a, b = (np.stack([walls._at(np.array(v), c, h) for c in (0, 1)], axis=-1)
                for v in (walls.start[e], walls.end[e]))
        pts = np.concatenate([a + t[..., None] * (b - a), h[..., None]], axis=-1).reshape(-1, 3)
        hit = np.array([np.any(np.all((pts > lo[i] + 1e-9) & (pts < hi[i] - 1e-9), axis=1))
                        for i in range(300)])
        # every box that holds a point of the wall is found; a box may be found that the wall
        # only touches between two of the points
        assert not np.any(hit & ~found[:, e])
        assert np.sum(found[:, e] & ~hit) <= 3


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("dist", [-0.12, 0.09])
def test_slanted_fraction_against_sampling(axis, dist):
    rng = np.random.default_rng(50 + axis)
    walls = raster.Walls(ELL, _moved_out(ELL, dist), -0.33, 0.41)
    for w in range(3):
        p, q = raster.transverse(w)
        vol = _random_volumes(rng, 30, axis)
        vol.center *= 0.7
        got = raster.slanted_fraction(vol, walls, w, -0.33, 0.41)
        pts, _ = raster.sample_points(vol, 40 * raster.SAMPLES)
        inside = (walls.contains(pts[..., p], pts[..., q], pts[..., w])
                  & (pts[..., w] >= -0.33) & (pts[..., w] <= 0.41))
        assert np.abs(got - inside.mean(axis=1)).max() < 6e-3
        # hardly any slant: the straight polygon
        near = raster.Walls(ELL, _moved_out(ELL, 1e-10), -0.33, 0.41)
        np.testing.assert_allclose(raster.slanted_fraction(vol, near, w, -0.33, 0.41),
                                   raster.polyslab_fraction(vol, ELL, w, -0.33, 0.41), atol=1e-8)
