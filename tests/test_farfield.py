# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The far field of a box of recorded fields (``openem.farfield``), against a point dipole whose
field is known in closed form everywhere."""

import numpy as np
import pytest

from openem import farfield

C0 = farfield.C0
EPS0 = 1.0 / (farfield.ETA0 * C0)
FREQ = 3e9
K = 2 * np.pi * FREQ / C0
WAVELENGTH = C0 / FREQ


def dipole(points, at, moment):
    """E and H of a point dipole of moment ``moment`` (C m) at ``at``; ``points`` is (..., 3)."""
    r_vec = points - np.asarray(at)
    r = np.linalg.norm(r_vec, axis=-1)[..., None]
    n = r_vec / r
    p = np.asarray(moment, dtype=complex)
    wave = np.exp(1j * K * r)
    n_x_p = np.cross(n, p)
    e = (K ** 2 * np.cross(n_x_p, n) * wave / r
         + (3 * n * np.sum(n * p, axis=-1, keepdims=True) - p) * (1 / r ** 3 - 1j * K / r ** 2)
         * wave) / (4 * np.pi * EPS0)
    h = C0 * K ** 2 / (4 * np.pi) * n_x_p * wave / r * (1 - 1 / (1j * K * r))
    return e, h


def far_of_dipole(theta, phi, at, moment):
    """``r E`` of the same dipole far away, phase referred to the origin, as (theta, phi) parts."""
    th, ph = np.meshgrid(theta, phi, indexing="ij")
    n = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=-1)
    p = np.asarray(moment, dtype=complex)
    e = K ** 2 / (4 * np.pi * EPS0) * np.cross(np.cross(n, p), n)
    e = e * np.exp(-1j * K * (n @ np.asarray(at)))[..., None]
    t_hat = np.stack([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)], axis=-1)
    p_hat = np.stack([-np.sin(ph), np.cos(ph), np.zeros_like(ph)], axis=-1)
    return np.sum(e * t_hat, axis=-1), np.sum(e * p_hat, axis=-1)


def box_faces(low, high, sources, step, skip=()):
    """The faces of a box with the field of ``sources`` (a list of (position, moment)) on them,
    sampled on points that reach a little beyond each face, as recorded data do."""
    faces = []
    for axis in range(3):
        b, c = farfield.CYCLIC[axis]
        for sign, position in ((-1, low[axis]), (1, high[axis])):
            if (axis, sign) in skip:
                continue
            u = np.arange(low[b] - 0.4 * step, high[b] + step, step)
            v = np.arange(low[c] - 0.7 * step, high[c] + step, step)
            pts = np.zeros((u.size, v.size, 3))
            pts[..., axis] = position
            pts[..., b] = u[:, None]
            pts[..., c] = v[None, :]
            e = sum(dipole(pts, at, m)[0] for at, m in sources)
            h = sum(dipole(pts, at, m)[1] for at, m in sources)
            faces.append({"axis": axis, "sign": sign, "position": position, "u": u, "v": v,
                          "bounds": ((low[b], high[b]), (low[c], high[c])),
                          "e": {"u": e[..., b], "v": e[..., c]},
                          "h": {"u": h[..., b], "v": h[..., c]}})
    return faces


def test_weights_integrate_a_linear_function_between_any_two_ends():
    x = np.array([0.0, 0.3, 1.0, 1.2, 2.0])
    f = 3.0 * x - 1.0
    for low, high in ((0.0, 2.0), (0.1, 1.9), (0.31, 0.35), (1.0, 1.2)):
        w = farfield.trapezoid_weights(x, low, high)
        assert np.sum(w * f) == pytest.approx(1.5 * (high ** 2 - low ** 2) - (high - low))
    assert farfield.trapezoid_weights(np.array([0.5]), 0.0, 2.0).tolist() == [2.0]


@pytest.mark.parametrize("moment", [(0, 0, 1e-12), (1e-12, 0, 0), (0.3e-12, -1e-12, 0.5e-12j)])
def test_a_dipole_off_centre_in_a_box_gives_its_own_far_field(moment):
    at = (0.01, -0.015, 0.02)
    half = 0.45 * WAVELENGTH
    faces = box_faces((-half,) * 3, (half,) * 3, [(at, moment)], WAVELENGTH / 40)
    theta, phi = farfield.angles(15.0)
    got = farfield.transform(faces, FREQ, theta, phi)
    want = far_of_dipole(theta, phi, at, moment)
    scale = np.max(np.abs(want[0])) + np.max(np.abs(want[1]))
    assert np.max(np.abs(got[0] - want[0])) < 4e-3 * scale
    assert np.max(np.abs(got[1] - want[1])) < 4e-3 * scale


def test_a_dipole_in_a_medium_gives_the_far_field_in_it():
    """In a medium of index n a dipole has the field of one n^2 times weaker at n times the frequency, with
    n times the magnetic field: far away it sends out n times what it does in a vacuum."""
    n, moment = 1.5, (0, 0, 1e-12)
    alone = tuple(x / n ** 2 for x in moment)
    half = 0.4 * WAVELENGTH
    faces = [{**f, "index": n, "h": {q: n * x for q, x in f["h"].items()}}
             for f in box_faces((-half,) * 3, (half,) * 3, [((0, 0, 0), alone)], WAVELENGTH / 40)]
    pat = farfield.pattern(faces, FREQ / n, step_deg=15.0)
    want = far_of_dipole(*farfield.angles(15.0), (0, 0, 0), alone)
    assert np.max(np.abs(pat.e_theta - want[0])) < 4e-3 * np.max(np.abs(want[0]))
    current_moment = 2 * np.pi * FREQ / n * moment[2]
    pat = farfield.pattern(faces, FREQ / n, step_deg=3.0)
    assert pat.radiated_power == pytest.approx(
        n * farfield.ETA0 * (K / n) ** 2 * current_moment ** 2 / (12 * np.pi), rel=5e-3)


def test_directivity_and_power_of_a_short_dipole():
    moment = (0, 0, 1e-12)
    half = 0.4 * WAVELENGTH
    faces = box_faces((-half,) * 3, (half,) * 3, [((0, 0, 0), moment)], WAVELENGTH / 40)
    pat = farfield.pattern(faces, FREQ, step_deg=3.0)
    current_moment = 2 * np.pi * FREQ * 1e-12                 # I l = w p
    assert pat.radiated_power == pytest.approx(farfield.ETA0 * K ** 2 * current_moment ** 2
                                               / (12 * np.pi), rel=5e-3)
    peak = pat.peak()
    assert peak["directivity"] == pytest.approx(1.5, rel=5e-3) and peak["theta_deg"] == 90.0
    angle, cut = pat.cut("xz")
    assert farfield.beamwidth(angle[angle >= 0], cut[angle >= 0]) == pytest.approx(90.0, abs=0.5)
    assert farfield.beamwidth(angle, cut) == pytest.approx(90.0, abs=0.5)        # one of its two equal lobes
    assert np.allclose(pat.cut("xy")[1], 1.5, rtol=5e-3)


@pytest.mark.parametrize("top", [0.0, 37.0, 180.0, -150.0])
def test_a_lobe_anywhere_on_a_circle(top):
    """cos^4 of half the angle from the top falls to one half at 2 acos(2^(-1/4)) from it; a small lobe
    lies opposite to it."""
    angle = np.linspace(-180, 180, 361)
    from_top = (angle - top + 180) % 360 - 180
    values = np.cos(np.radians(from_top) / 2) ** 4 + 0.1 * np.sin(np.radians(from_top) / 2) ** 40
    want = 2 * np.degrees(2 * np.arccos(2 ** -0.25))
    assert farfield.beamwidth(angle, values) == pytest.approx(want, abs=0.05)
    first, second = farfield.lobes(angle, values)
    assert (first[0] - top) % 360 == pytest.approx(0) and first[1] == pytest.approx(1)
    assert (second[0] - top) % 360 == pytest.approx(180) and second[1] == pytest.approx(0.1)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("kind", ["pec", "pmc"])
@pytest.mark.parametrize("side", [-1, 1])
def test_a_wall_is_replaced_by_the_images(axis, kind, side):
    """A dipole in front of a conducting wall: the five faces off the wall, with the images added,
    give the far field of the dipole and its image in free space."""
    moment = np.array([0.6e-12, -0.8e-12, 1e-12])
    at = np.array([0.012, -0.007, 0.009])
    at[axis] = -side * 0.11 * WAVELENGTH                      # in front of the wall
    image_at = at.copy()
    image_at[axis] *= -1
    flip = np.ones(3)
    flip[axis] = -1
    # an electric wall turns the part of the moment along the wall around; a magnetic wall turns
    # the part across it around
    image = (-moment * flip) if kind == "pec" else (moment * flip)
    sources = [(at, moment), (image_at, image)]
    half = 0.45 * WAVELENGTH
    low, high = np.full(3, -half), np.full(3, half)
    if side < 0:
        low[axis] = 0.0
    else:
        high[axis] = 0.0
    faces = box_faces(low, high, sources, WAVELENGTH / 40, skip=[(axis, side)])
    theta, phi = farfield.angles(15.0)
    e_theta, e_phi = farfield.transform(faces, FREQ, theta, phi)
    got = farfield.mirror(e_theta, e_phi, axis, side, kind)
    want = [a + b for a, b in zip(far_of_dipole(theta, phi, at, moment),
                                  far_of_dipole(theta, phi, image_at, image))]
    th, ph = np.meshgrid(theta, phi, indexing="ij")
    n = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    front = n[axis] * (-side) > 1e-9
    scale = np.max(np.abs(want[0])) + np.max(np.abs(want[1]))
    for g, w in zip(got, want):
        assert np.max(np.abs(g - w)[front]) < 6e-3 * scale
        assert np.all(g[n[axis] * (-side) < -1e-9] == 0)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("kind", ["pec", "pmc"])
def test_power_in_front_of_a_wall_is_half_of_the_power_of_source_and_image(axis, kind):
    """The pattern stops at the wall, so its integral must count the directions along the wall
    half; the source and its image in free space radiate exactly twice the power."""
    side = -1
    moment = np.array([0.6e-12, -0.8e-12, 1e-12])
    at = np.array([0.012, -0.007, 0.009])
    at[axis] = 0.11 * WAVELENGTH
    image_at = at.copy()
    image_at[axis] *= -1
    flip = np.ones(3)
    flip[axis] = -1
    image = (-moment * flip) if kind == "pec" else (moment * flip)
    sources = [(at, moment), (image_at, image)]
    half = 0.45 * WAVELENGTH
    low, high = np.full(3, -half), np.full(3, half)
    low[axis] = 0.0
    faces = box_faces(low, high, sources, WAVELENGTH / 40, skip=[(axis, side)])
    pat = farfield.pattern(faces, FREQ, walls=[(axis, side, kind)], step_deg=3.0)

    theta, phi = farfield.angles(1.0)                         # both sources in free space
    e_theta, e_phi = [a + b for a, b in zip(far_of_dipole(theta, phi, at, moment),
                                            far_of_dipole(theta, phi, image_at, image))]
    free = farfield.Pattern(theta, phi, e_theta, e_phi)
    assert pat.radiated_power == pytest.approx(0.5 * free.radiated_power, rel=5e-3)
    assert pat.peak()["directivity"] == pytest.approx(2 * free.peak()["directivity"], rel=1e-2)


def test_a_quarter_between_planes_of_symmetry_has_the_pattern_of_the_whole():
    """A dipole in the corner between an electric and a magnetic wall stands for four of them: with ``whole``
    the pattern is theirs in all directions, and its power is what the one quarter radiated."""
    at, moment = np.array([0.012, 0.007, 0.009]), np.array([0.6e-12, -0.8e-12, 1e-12])
    flips = np.array([[1, 1, 1], [-1, 1, 1], [1, -1, 1], [-1, -1, 1]])
    parity = [1, -1, 1, -1]                                   # electric wall at x = 0, magnetic one at y = 0
    sources = [(at * f, s * moment * f) for f, s in zip(flips, parity)]
    half = 0.45 * WAVELENGTH
    faces = box_faces(np.array([0, 0, -half]), np.full(3, half), sources, WAVELENGTH / 40,
                      skip=[(0, -1), (1, -1)])
    walls = [(0, -1, "pec"), (1, -1, "pmc")]
    pat = farfield.pattern(faces, FREQ, walls=walls, whole=True)
    want = [sum(x) for x in zip(*(far_of_dipole(pat.theta, pat.phi, *s) for s in sources))]
    scale = np.max(np.abs(want[0])) + np.max(np.abs(want[1]))
    for got, w in zip((pat.e_theta, pat.e_phi), want):
        assert np.max(np.abs(2 * got - w)) < 6e-3 * scale     # the power of four goes with twice the field
    free = farfield.Pattern(pat.theta, pat.phi, *want)
    assert pat.peak()["directivity"] == pytest.approx(free.peak()["directivity"], rel=1e-2)
    in_front = farfield.pattern(faces, FREQ, walls=walls)
    assert pat.radiated_power == pytest.approx(in_front.radiated_power, rel=5e-3)


def test_the_peak_at_a_pole_reports_phi_zero():
    theta, phi = farfield.angles(15.0)
    e_theta = np.cos(theta)[:, None] * np.ones(phi.size)[None, :] + 0j
    pat = farfield.Pattern(theta, phi, e_theta, np.zeros_like(e_theta))
    assert pat.peak()["theta_deg"] in (0.0, 180.0) and pat.peak()["phi_deg"] == 0.0


def layered(theta, phi, polarization, above, below, height=0.0):
    """A plane wave from the direction (theta, phi) with E along theta or phi, over a substrate: a
    function that gives E and H at points, from the Fresnel equations written for the field along
    phi."""
    own, other = (above, below) if np.cos(theta) >= 0 else (below, above)
    way = np.sign(np.cos(theta))
    sine = own * np.sin(theta) / other
    a, b = abs(np.cos(theta)), np.sqrt(1 - sine ** 2 + 0j)              # past the critical angle it decays
    if polarization == "phi":
        r = (own * a - other * b) / (own * a + other * b)
        t = 1 + r
    else:
        r = (other * a - own * b) / (other * a + own * b)               # of H
        t = (1 + r) * own / other                                       # of E along its own theta
    def unit(x, z):
        return np.array([x * np.cos(phi), x * np.sin(phi), z])
    y = np.array([-np.sin(phi), np.cos(phi), 0.0])
    waves = [(own, unit(-np.sin(theta), -way * a), 1.0, 1), (own, unit(-np.sin(theta), way * a), r, 1),
             (other, unit(-sine, -way * b), t, -1)]

    def field(points):
        e, h = np.zeros(points.shape, dtype=complex), np.zeros(points.shape, dtype=complex)
        shifted = points - np.array([0, 0, height])
        for index, n, size, half in waves:
            on = (way * half * shifted[..., 2] >= 0)[..., None]
            phase = np.where(on, np.exp(1j * K * index * (shifted @ n)[..., None]), 0) * size
            phase = phase * np.exp(-1j * K * own * way * a * height)
            if polarization == "phi":
                e += y * phase
                h += np.cross(n, y) * index / farfield.ETA0 * phase
            else:
                h += -y * index / farfield.ETA0 * phase
                e += np.cross(n, y) * phase
        return e, h
    return field


DIRECTIONS = [(0.0, 0.3), (0.5, 0.0), (1.1, 2.0), (2.75, 4.0), (np.pi, 0.0)]


@pytest.mark.parametrize("sheet", [0.03, -0.03])
def test_a_dipole_over_and_in_a_substrate(sheet):
    """A box around a dipole beside the plane, with the field the dipole has without it: what the
    plane sends back into the box has no source there and adds nothing. The far field is that of the
    wave from there at the place of the dipole. The index around the dipole is 1."""
    at, moment = np.array([0.004, -0.003, 0.0]), np.array([1.0, 0.4j, -0.7]) * 1e-12
    faces = box_faces((-0.02,) * 3, (0.02,) * 3, [(at, moment)], 0.0005)
    above, below = (1.0, 1.7) if sheet < 0 else (1.7, 1.0)
    theta, phi = np.array(DIRECTIONS).T
    got = farfield.over_substrate(faces, FREQ, theta, phi, above, below, sheet)
    current = -2j * np.pi * FREQ * moment
    for i, direction in enumerate(DIRECTIONS):
        for ours, name in zip(got, ("theta", "phi")):
            arriving = layered(*direction, name, above, below, sheet)(at[None])[0][0]
            exact = 1j * K * farfield.ETA0 / (4 * np.pi) * (current @ arriving)
            assert abs(ours[i] - exact) < 2e-3 * K ** 2 * 1e-12 / (4 * np.pi * EPS0)


def test_over_a_substrate_like_the_air_it_is_the_plain_far_field():
    faces = box_faces((-0.02, -0.01, -0.03), (0.03, 0.02, 0.02), [((0.0, 0.001, 0.0), (1e-12, 0, 2e-12))],
                      0.001)
    theta, phi = np.linspace(0.1, 3.0, 9), np.linspace(0, 6, 9)
    origin = (0.01, -0.02, 0.005)
    plain = farfield.far_field(faces, K, farfield.ETA0, theta, phi, origin)
    both = farfield.over_substrate(faces, FREQ, theta, phi, 1.0, 1.0, 0.004, origin)
    for a, b in zip(plain, both):
        np.testing.assert_allclose(b, a, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("polarization", ["theta", "phi"])
def test_a_wave_without_a_source_sends_nothing_from_a_box_through_the_plane(polarization):
    low, high, step = (-0.03, -0.02, -0.03), (0.03, 0.04, 0.02), 0.0005
    wave, faces, size = layered(0.6, 1.0, polarization, 1.0, 1.7), [], 0.0
    for axis in range(3):
        b, c = farfield.CYCLIC[axis]
        for sign, position in ((-1, low[axis]), (1, high[axis])):
            # the plane, where the field normal to it jumps, lies halfway between two samples
            u, v = (np.arange(low[d] - step / 2, high[d] + step, step) for d in (b, c))
            pts = np.zeros((u.size, v.size, 3))
            pts[..., axis], pts[..., b], pts[..., c] = position, u[:, None], v[None, :]
            e, h = wave(pts)
            faces.append(dict(axis=axis, sign=sign, position=position, u=u, v=v,
                              bounds=((low[b], high[b]), (low[c], high[c])),
                              e={"u": e[..., b], "v": e[..., c]}, h={"u": h[..., b], "v": h[..., c]}))
    theta, phi = np.array(DIRECTIONS + [(2.2, 1.0)]).T              # the last is past the critical angle
    for face in faces:
        one = farfield.over_substrate([face], FREQ, theta, phi, 1.0, 1.7)
        size = max(size, max(np.abs(x).max() for x in one))
    for got in farfield.over_substrate(faces, FREQ, theta, phi, 1.0, 1.7):
        assert np.abs(got).max() < 2e-4 * size
