# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The far field of something on or in layers without end: the formula against plane waves and dipoles of
which the answer is known, and a half sphere on a conducting plane against the series of the whole sphere."""

import numpy as np
import pytest

from test_farfield import DIRECTIONS, EPS0, FREQ, K, box_faces

import openem
from openem import farfield, spec

C0 = farfield.C0


@pytest.fixture(autouse=True)
def _on_the_processor(monkeypatch):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")


def stacked(theta, phi, polarization, media, edges):
    """A plane wave from ``(theta, phi)`` with E along theta or phi that meets layers across z, as a function
    that gives E and H at points: the two fields across z are carried from surface to surface by the
    matrix of each layer, beginning behind the last one. ``media`` and ``edges`` are as in over_layers."""
    side = 1 if np.cos(theta) >= 0 else -1
    media, edges = (media[::-1], edges[::-1]) if side > 0 else (media, edges)
    wall = media[-1] is None
    media = np.array(media[:-1] if wall else media, dtype=complex)
    depth = side * (edges[0] - np.array(edges))                       # of the surfaces, inwards
    along = np.sqrt(media[0].real) * np.sin(theta)                    # of the wave vector, over k0
    q = np.sqrt(media - along ** 2 + 0j)
    # the pair (field along phi, its partner across z): E and H for E along phi, H and E otherwise
    y = q if polarization == "phi" else q / media
    def go(i, d):                                                     # the pair at d from that at d + step
        c, s = np.cos(K * q[i] * d), np.sin(K * q[i] * d)
        return np.array([[c, -1j * s / y[i]], [-1j * s * y[i], c]])
    pair = (np.array([0, 1]) if polarization == "phi" else np.array([1, 0])) if wall else np.array([1, y[-1]])
    pairs = [pair.astype(complex)]                                    # at the surfaces, from the last one
    for i in range(len(depth) - 1, 0, -1):
        pairs.insert(0, go(i, depth[i] - depth[i - 1]) @ pairs[0])
    arriving = 0.5 * (pairs[0][0] + pairs[0][1] / y[0])
    pairs = [p / arriving * np.exp(-1j * K * q[0] * side * edges[0]) for p in pairs]
    unit = np.array([-np.sin(phi), np.cos(phi), 0.0])
    flat = np.array([-np.cos(phi), -np.sin(phi), 0.0])                # the way of the wave along the layers
    down = np.array([0.0, 0.0, -side])

    def field(points):
        e, h = (np.zeros(points.shape, dtype=complex) for _ in range(2))
        at = side * (edges[0] - points[..., 2])
        phase = np.exp(1j * K * along * (points @ flat))
        for i in range(len(media)):
            top, end = depth[i - 1] if i else -np.inf, depth[i] if i < len(depth) else np.inf
            here = (at >= top) & (at < end)
            if i < len(depth):                                        # from the surface behind, backwards
                c, s = np.cos(K * q[i] * (end - at[here])), np.sin(K * q[i] * (end - at[here]))
                a, b = pairs[i]
                first, second = c * a - 1j * s / y[i] * b, c * b - 1j * s * y[i] * a
            else:
                first, second = (p * np.exp(1j * K * q[i] * (at[here] - max(top, 0.0))) for p in pairs[-1])
            first, second = first * phase[here], second * phase[here]
            # curl E = i w mu H and curl H = -i w eps E for a wave exp(i k along) along the layers
            if polarization == "phi":
                e[here] = first[:, None] * unit
                h[here] = (along * first[:, None] * np.cross(flat, unit)
                           + second[:, None] * np.cross(down, unit)) / farfield.ETA0
            else:
                n = np.sqrt(media[0].real)
                h[here] = -n * first[:, None] * unit / farfield.ETA0
                e[here] = n * (along / media[i] * first[:, None] * np.cross(flat, unit)
                               + second[:, None] * np.cross(down, unit))
        return e, h
    return field


STACKS = {"a film": ([2.25, 4.0, 1.0], [-0.006, 0.001]),
          "two films that absorb": ([2.0, 3.0 + 0.4j, 5.0, 1.0], [-0.008, -0.002, 0.003]),
          "a coated conductor": ([None, 3.0, 1.0], [-0.005, 0.002]),
          "a conductor": ([None, 1.0], [-0.004])}


@pytest.mark.parametrize("name", list(STACKS))
@pytest.mark.parametrize("polarization", ["theta", "phi"])
def test_a_wave_without_a_source_sends_nothing_from_a_box_through_the_layers(name, polarization):
    """A wave with all that the layers make of it has no source in the box: by reciprocity its currents
    there pick up nothing of the wave from any other direction."""
    media, edges = STACKS[name]
    low, high, step = (-0.02, -0.015, -0.0195), (0.02, 0.025, 0.0155), 0.0005
    faces, size = [], 0.0
    wave = stacked(0.6, 1.0, polarization, media, edges)
    for axis in range(3):
        b, c = farfield.CYCLIC[axis]
        for sign, position in ((-1, low[axis]), (1, high[axis])):
            u, v = (np.arange(low[d] - step / 2, high[d] + step, step) for d in (b, c))
            pts = np.zeros((u.size, v.size, 3))
            pts[..., axis], pts[..., b], pts[..., c] = position, u[:, None], v[None, :]
            e, h = wave(pts)
            faces.append(dict(axis=axis, sign=sign, position=position, u=u, v=v,
                              bounds=((low[b], high[b]), (low[c], high[c])),
                              e={"u": e[..., b], "v": e[..., c]}, h={"u": h[..., b], "v": h[..., c]}))
    theta, phi = np.array(DIRECTIONS + [(2.2, 1.0), (1.3, 5.0)]).T
    for face in faces:
        one = farfield.over_layers([face], FREQ, theta, phi, media, edges)
        size = max(size, max(np.abs(x).max() for x in one))
    for got in farfield.over_layers(faces, FREQ, theta, phi, media, edges):
        assert np.abs(got).max() < 3e-4 * size
    if all(m is None or np.imag(m) == 0 for m in media):              # nor does any power stay in it
        assert abs(farfield.outflow(faces)) < 1e-3 * 0.04 ** 2 / farfield.ETA0


@pytest.mark.parametrize("name", list(STACKS))
def test_a_dipole_over_layers(name):
    """A box around a dipole above the layers, with the field the dipole has without them: what the layers
    send back into the box has no source there. The far field is the wave from there at the dipole."""
    media, edges = STACKS[name]
    shift = 0.03 + edges[-1]                                          # the box lies above all surfaces
    at, moment = np.array([0.004, -0.003, shift]), np.array([1.0, 0.4j, -0.7]) * 1e-12
    faces = box_faces((-0.02, -0.02, shift - 0.02), (0.02, 0.02, shift + 0.02), [(at, moment)], 0.0005)
    theta, phi = np.array(DIRECTIONS + [(2.2, 1.0)]).T
    got = farfield.over_layers(faces, FREQ, theta, phi, media, edges)
    for i, direction in enumerate(zip(theta, phi)):
        for ours, name in zip(got, ("theta", "phi")):
            out = media[-1 if np.cos(direction[0]) > 0 else 0]
            exact = 0.0
            if out is not None:
                arriving = stacked(*direction, name, media, edges)(at[None])[0][0]
                exact = 1j * K * farfield.ETA0 / (4 * np.pi) * (-2j * np.pi * FREQ * moment @ arriving)
            assert abs(ours[i] - exact) < 2e-3 * K ** 2 * 1e-12 / (4 * np.pi * EPS0)


@pytest.mark.parametrize("axis", [0, 1])
def test_layers_across_another_axis(axis):
    """The same box, layers and directions, all turned: the same field, with its two parts along the turned
    unit vectors."""
    media, edges = STACKS["two films that absorb"]
    dipole = [((0.004, -0.003, 0.03), (1e-12, 0.4e-12j, -0.7e-12))]
    low, high = (-0.02, -0.018, 0.01), (0.02, 0.022, 0.05)
    theta, phi = np.array(DIRECTIONS + [(1.3, 5.0)]).T
    way = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])

    def turned(v):                                                    # z goes to ``axis``, in cyclic order
        return tuple(np.asarray(v)[(np.arange(3) - axis + 2) % 3])

    def vector(e, theta, phi):
        return (e[0] * np.stack([np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)])
                + e[1] * np.stack([-np.sin(phi), np.cos(phi), 0 * phi]))

    want = vector(farfield.over_layers(box_faces(low, high, dipole, 0.001), FREQ, theta, phi, media, edges),
                  theta, phi)
    faces = box_faces(turned(low), turned(high), [(turned(dipole[0][0]), turned(dipole[0][1]))], 0.001)
    x, y, z = turned(way)
    there = np.arccos(z), np.arctan2(y, x)
    got = vector(farfield.over_layers(faces, FREQ, *there, media, edges, axis), *there)
    assert np.abs(got - np.array(turned(want))).max() < 1e-9 * np.abs(want).max()


def test_what_layers_have_to_be():
    with pytest.raises(ValueError, match="one medium more than surfaces"):
        farfield.over_layers([], 1e9, [0.1], [0.0], [1.0, 2.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="from the low end"):
        farfield.over_layers([], 1e9, [0.1], [0.0], [1.0, 2.0, 1.0], [1.0, 0.0])


# ---- a body on a ground, from a description ----


def sphere(k: float, radius: float, way, field, to) -> np.ndarray:
    """The far field (times the distance) of a perfectly conducting sphere at the origin in a plane wave
    along the unit vector ``way`` with the electric ``field``, towards the unit vectors ``to`` (3, n). From
    the exact series (Bohren and Huffman, 1983, chapter 4)."""
    from scipy.special import spherical_jn, spherical_yn

    x = k * radius
    n = np.arange(1, int(x + 4 * x ** (1 / 3) + 10))
    j, y = spherical_jn(n, x), spherical_yn(n, x)
    p, dp = x * j, j + x * spherical_jn(n, x, True)
    xi, dxi = p + 1j * x * y, dp + 1j * (y + x * spherical_yn(n, x, True))
    a, b = dp / dxi, p / xi
    c = way @ to
    pi, tau = np.zeros((n.size + 1, c.size)), np.zeros((n.size + 1, c.size))
    pi[1] = 1.0
    for m in range(1, n.size + 1):
        if m > 1:
            pi[m] = (2 * m - 1) / (m - 1) * c * pi[m - 1] - m / (m - 1) * pi[m - 2]
        tau[m] = m * c * pi[m] - (m + 1) * pi[m - 1]
    w = ((2 * n + 1) / (n * (n + 1)))[:, None]
    s1 = np.sum(w * (a[:, None] * pi[1:] + b[:, None] * tau[1:]), axis=0)
    s2 = np.sum(w * (a[:, None] * tau[1:] + b[:, None] * pi[1:]), axis=0)
    across = np.cross(way, to, axis=0)
    size = np.linalg.norm(across, axis=0)
    any_way = np.cross(way, np.eye(3)[np.argmin(np.abs(way))])
    across = np.where(size > 1e-9, across / np.maximum(size, 1e-30), any_way[:, None]
                      / np.linalg.norm(any_way))
    before = np.cross(across, way[:, None], axis=0)                   # in the plane, across the wave
    after = np.cross(across, to, axis=0)
    return 1j / k * (s2 * (field @ before) * after + s1 * (field @ across) * across)


def half_sphere(k: float, radius: float, angle: float, polarization: str, theta, phi) -> np.ndarray:
    """The far field of half a conducting sphere on the conducting plane z = 0, above it: that of the whole
    sphere in the wave, which comes down at ``angle`` radians towards +x, and in its mirror image."""
    to = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    way = np.array([np.sin(angle), 0.0, -np.cos(angle)])
    field = np.array([0.0, 1.0, 0.0]) if polarization == "s" else np.array([np.cos(angle), 0, np.sin(angle)])
    return (sphere(k, radius, way, field, to)
            + sphere(k, radius, way * [1, 1, -1], field * [-1, -1, 1], to))


def on_a_ground(ground, angle, polarization, cells=12, body=None) -> dict:
    """A body at the origin on layers below z = 0, in a wave of 10 GHz from above."""
    return {"unit": "mm", "frequency": {"min": 9.9, "max": 10.1, "points": 3, "unit": "GHz"},
            "domain": {"center": [0, 0, 2], "size": [44, 44, 40]},
            "objects": [*ground, body or {"name": "ball", "shape": "sphere", "center": [0, 0, 0],
                                          "radius": 5.0, "material": "pec"}],
            "sources": [{"type": "plane_wave", "axis": "z", "direction": "-", "box": "auto",
                         "polarization": "x" if polarization == "p" else "y",
                         **({"angle": angle, "towards": "x"} if angle else {})}],
            "monitors": [{"name": "far", "type": "far_field", "frequencies": [10.0]}],
            "mesh": {"cells_per_wavelength": cells, "conformal": True}}


def layer(low, high, material, name="ground"):
    return {"name": name, "shape": "box", "center": [0, 0, (low + high) / 2], "size": [90, 90, high - low],
            "material": material}


def solved(description) -> tuple:
    """(the pattern, the cross-sections, the run) of a description with one pattern."""
    built = spec.build(description)
    data = openem.run(built.sim, verbose=False)
    record, = built.far_fields
    pat, = farfield.from_data(data, record)
    return pat, farfield.cross_sections(pat, record["wave"], float(data[record["wave"]["taken"]].flux.item()),
                                        record["freqs"][0]), (built, data, record)


@pytest.mark.parametrize("angle, polarization", [(0.0, "p"), (40.0, "p"), (40.0, "s")])
def test_half_a_sphere_on_a_conducting_plane(angle, polarization):
    pat, got, (_, _, record) = solved(on_a_ground([layer(-30, 0, "pec")], angle, polarization, 20))
    k = 2 * np.pi * 1e10 / C0
    th, ph = np.meshgrid(pat.theta, pat.phi, indexing="ij")
    above = np.cos(th) > -1e-9
    far = half_sphere(k, 5e-3, np.radians(angle), polarization, th[above], ph[above])
    want = np.zeros(th.shape)
    want[above] = np.sum(np.abs(far) ** 2, axis=0)
    _, intensity = farfield.arrival(record["wave"], 1e10)
    ours = pat.intensity / intensity                                  # per solid angle, over that of the wave
    total = np.sum(want * pat.solid_angles([(2, -1, "pec")]))
    assert got["scattering_m2"] == pytest.approx(total, rel=0.06)
    assert got["scattering_high_m2"] == pytest.approx(got["scattering_m2"], rel=0.04)
    assert got["scattering_low_m2"] == 0.0 and np.all(pat.intensity[np.cos(th) < -1e-9] == 0)
    assert np.abs(ours - want).max() < 0.08 * want.max()
    assert abs(got["absorption_m2"]) < 5e-3 * total


def taken_out(built, data, record, media, edges) -> float:
    """What a body takes out of the wave, over the intensity of the wave, from the far field alone. The body
    weakens the plane waves that go out, the one that the layers send back and the one that they let
    through; with the electric field ``A`` of such a wave at the origin and the far field ``F`` of the body
    along its way, that is ``2 pi / (k eta) Im(conj(A) F)`` (the optical theorem)."""
    wave, freq, source = record["wave"], record["freqs"][0], built.sim.sources[0]
    way, intensity = farfield.arrival(wave, freq)
    down = wave["direction"] == "-"
    media, edges = np.array(media, dtype=complex), np.array(edges)
    first, last = (media[-1], media[0]) if down else (media[0], media[-1])
    k0 = 2 * np.pi * freq / C0
    along, polar = np.sqrt(first.real) * np.hypot(*way[:2]), built.spec["sources"][0]["polarization"]
    up = np.sign(way[2])
    field = np.array([0.0, 1.0, 0.0]) if polar == "y" else np.array([abs(way[2]), 0.0, -way[0] * up])
    q = np.sqrt(media - along ** 2 + 0j)
    # from the face where the wave enters the box, with the phase zero, to the layers; it lies on a line
    lines = np.asarray(built.sim.grid.boundaries.z)
    face, surface = lines[np.argmin(np.abs(lines - source.bounds[1 if down else 0][2]))] * 1e-6, edges[
        -1 if down else 0]
    size = np.sqrt(2 * farfield.ETA0 * intensity / np.sqrt(first.real)) * np.exp(
        1j * k0 * q[-1 if down else 0] * abs(surface - face))
    # the two fields across z behind the last layer, carried back to the first surface
    y = q if polar == "y" else q / media
    steps = range(1, len(media) - 1) if down else range(len(media) - 2, 0, -1)
    pair = np.array([1, y[0 if down else -1]])
    for i in steps:
        c, s = (f(k0 * q[i] * (edges[i] - edges[i - 1])) for f in (np.cos, np.sin))
        pair = np.array([[c, -1j * s / y[i]], [-1j * s * y[i], c]]) @ pair
    near = y[-1 if down else 0]
    through = 2 * near / (near * pair[0] + pair[1])
    back = through * pair[0] - 1
    origin = np.array(record["origin"]) * 1e-6
    faces, = farfield.faces_of(data, record)
    total, side = 0.0, 1.0 if down else -1.0
    leaving = edges[0 if down else -1]
    for eps, share, sign, at in ((first, back, side, surface), (last, through, -side, leaving)):
        index, kz = np.sqrt(eps.real), np.sqrt(eps - along ** 2 + 0j)
        if abs(kz.imag) > 0 or eps.imag > 0:
            continue                                                  # no wave goes out on this side
        n = np.array([way[0] / abs(way[0]) * along if way[0] else 0.0, 0.0, sign * kz.real]) / index
        if polar == "y":
            a = share * field
        else:                                                         # the share is that of H along y
            a = share * np.sqrt(first.real) / index * np.array([n[2] * up, 0, -n[0] * up])
        a = a * size * np.exp(1j * k0 * index * (n @ (origin - [0, 0, at])))
        th, ph = np.arccos(n[2]), np.arctan2(0.0, n[0]) if abs(n[0]) > 1e-12 else 0.0
        e = farfield.over_layers(faces, freq, [th], [ph], media, edges, 2, origin)
        f = (e[0][0] * np.array([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)])
             + e[1][0] * np.array([-np.sin(ph), np.cos(ph), 0.0]))
        total += 2 * np.pi / (k0 * farfield.ETA0) * float(np.imag(np.conj(a) @ f))
    return total / intensity


GLASS, BALL = {"permittivity": 2.25}, {"name": "ball", "shape": "sphere", "center": [0.0, 0.0, 2.0],
                                       "radius": 6, "material": {"permittivity": 4.0, "conductivity": 0.4}}


@pytest.mark.parametrize("angle, polarization, direction", [
    (0.0, "p", "-"), (35.0, "p", "-"), (35.0, "s", "-"), (30.0, "p", "+"), (60.0, "p", "+"),
    (60.0, "s", "+")])
def test_what_a_body_on_glass_scatters_and_absorbs_is_missing_in_the_wave(angle, polarization, direction):
    """A body that absorbs, half sunk in glass, in a wave from the air or from the glass; at 60 degrees from
    the glass all of the wave comes back."""
    d = on_a_ground([layer(-30, 0, GLASS)], angle, polarization, cells=16, body=BALL)
    d["sources"][0]["direction"] = direction
    _, got, run = solved(d)
    want = taken_out(*run, [2.25, 1.0], [0.0])
    assert got["extinction_m2"] == pytest.approx(want, rel=0.06)
    assert got["scattering_low_m2"] > got["scattering_high_m2"] > 0
    assert abs(got["scattering_along_m2"]) < 0.01 * got["scattering_m2"]


def test_a_film_that_guides_takes_a_part_of_the_power_with_it():
    ground = [layer(-30, 0, GLASS), layer(-6, 0, {"permittivity": 6.0}, "film")]
    d = on_a_ground(ground, 35.0, "s", cells=16, body=BALL)
    built = spec.build(d)
    assert any("run along the layers" in text for text in built.warnings)
    _, got, run = solved(d)
    want = taken_out(*run, [2.25, 6.0, 1.0], [-6e-3, 0.0])
    assert got["extinction_m2"] == pytest.approx(want, rel=0.06)
    assert got["scattering_along_m2"] > 0.1 * got["scattering_m2"]


def test_a_layer_of_air_changes_nothing():
    """A ball in a wave at an angle, with air drawn as a layer without end: the same as in open space."""
    ball = {"name": "ball", "shape": "sphere", "center": [0, 0, 0], "radius": 5, "material": "pec"}
    _, over, _ = solved(on_a_ground([layer(-30, -8, {"permittivity": 1.0})], 40.0, "p", 16, ball))
    open_space = on_a_ground([], 40.0, "p", 16, ball)
    _, alone, _ = solved(open_space)
    both = over["scattering_low_m2"] + over["scattering_high_m2"]
    assert both == pytest.approx(alone["scattering_m2"], rel=0.01)
    assert over["radar_back_m2"] == pytest.approx(alone["radar_back_m2"], rel=0.01)
    assert over["absorption_m2"] == pytest.approx(alone["absorption_m2"], abs=1e-3 * alone["scattering_m2"])


@pytest.mark.parametrize("ground", ["pec", {"permittivity": 2.25}])
def test_layers_that_run_into_an_absorber(ground):
    """"absorber" lets waves out as "pml" does: the layers go on in it, and the far field knows them."""
    found = []
    for side in ("pml", "absorber"):
        d = on_a_ground([layer(-30, 0, ground)], 30.0, "p")
        d["boundaries"] = {a: side for a in "xyz"}
        record, = spec.build(d).far_fields
        found.append((record["layers"], record["walls"]))
    assert found[0] == found[1] and len(found[0][0]["edges"]) == 1


def test_what_has_no_far_field_or_no_absorption():
    lossy = {"permittivity": 3.0, "conductivity": 0.5}
    built = spec.build(on_a_ground([layer(-30, 0, lossy)], 0.0, "p"))
    assert built.far_fields[0]["wave"]["layers_absorb"]                       # its own loss is not the ball's
    both = on_a_ground([layer(-30, 0, lossy), layer(0, 30, lossy, "above")], 0.0, "p")
    both["sources"] = [{"type": "dipole", "center": [0, 0, 8], "polarization": "x"}]
    with pytest.raises(spec.SpecError, match="nothing gets far away"):
        spec.build(both)
    fed = {"unit": "mm", "solver": "fem", "frequency": {"min": 9.9, "max": 10.1, "points": 3, "unit": "GHz"},
           "domain": {"center": [0, 0, 0], "size": [40, 40, 40]}, "objects": [layer(-30, 0, GLASS)],
           "ports": [{"name": "1", "center": [0, 0, 8], "size": [0, 1, 5], "voltage_axis": "z"}],
           "monitors": [{"name": "far", "type": "far_field", "frequencies": [10.0]}]}
    with pytest.raises(spec.SpecError, match='"fem" does not have the far field over layers'):
        spec.build(fed)
    film = on_a_ground([layer(-30, 0, {"sheet_resistance": 100.0})], 0.0, "p")
    with pytest.raises(spec.SpecError):
        spec.build(film)
