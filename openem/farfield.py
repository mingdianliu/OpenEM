# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Radiation into open space: the far field of what a closed box around a structure records.

The field on the six faces of a box that encloses every source is turned into equivalent surface
currents, ``J = n x H`` and ``M = -n x E``, whose radiation integrals give the field far away
(the surface equivalence theorem). On a face the phase of the integrand separates into a factor
per in-plane axis, so one face costs ``directions x points`` operations instead of a loop over
directions.

The box belongs near the structure. A wave on the grid is a little slower than light, by an amount that
depends on its direction, so the phase of the far field is off by more the farther out the faces are.
Where the phase matters, the attribute
``compensate_wave_speed`` (:mod:`openem.scene.wavespeed`) takes most of that away.

A conducting wall that the structure stands on (a ground plane, written as a ``pec`` boundary) is
handled by image theory: the face on the wall is left out, and the field of the mirrored currents
is added. The same holds for a ``pmc`` wall with the opposite sign. The origin of the far field
has to lie on every such wall. Where a wall is a plane of symmetry instead, and the model is a half or
a quarter of something that radiates to all sides, the far field is that of the whole (``whole``).

Conventions: fields are phasors with the time dependence ``exp(-i w t)`` (that of the field data
of a run), lengths are in metres, and angles follow the physics convention, ``theta`` from the
+z axis and ``phi`` from the +x axis towards +y.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

__all__ = ["ETA0", "Pattern", "PatternData", "angles", "arrival", "beamwidth", "box", "far_field",
           "from_data", "lobes", "mirror", "near_field", "outflow", "over_layers", "over_substrate", "pattern",
           "pattern_data", "pattern_over_layers", "slopes_of_faces", "summary", "transform",
           "trapezoid_weights"]

C0 = 299_792_458.0
ETA0 = 376.730313668
CYCLIC = {0: (1, 2), 1: (2, 0), 2: (0, 1)}      # normal axis -> the two in-plane axes, in order


def angles(step_deg: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """The directions a pattern is sampled at: ``theta`` from 0 to pi and ``phi`` from 0 to
    2 pi, both ends included, ``step_deg`` apart (it has to divide 90)."""
    n = round(90.0 / step_deg)
    if n < 1 or abs(n * step_deg - 90.0) > 1e-9:
        raise ValueError("the angular step has to divide 90 degrees")
    return np.linspace(0.0, np.pi, 2 * n + 1), np.linspace(0.0, 2.0 * np.pi, 4 * n + 1)


def trapezoid_weights(x: np.ndarray, low: float, high: float) -> np.ndarray:
    """Weights ``w`` with ``sum(w * f(x))`` equal to the integral from ``low`` to ``high`` of the
    piecewise-linear function through the samples ``f(x)``; ``x`` increases and covers the range
    (a sample point outside it only contributes through the interpolation at the end)."""
    x = np.asarray(x, dtype=np.float64)
    w = np.zeros(x.size)
    if x.size == 1:
        w[0] = high - low
        return w
    for i in range(x.size - 1):
        a, b = max(x[i], low), min(x[i + 1], high)
        if b <= a:
            continue
        h = x[i + 1] - x[i]
        # the integral of the linear interpolant over [a, b], as weights of its two end samples
        m = 0.5 * (a + b)
        w[i] += (b - a) * (x[i + 1] - m) / h
        w[i + 1] += (b - a) * (m - x[i]) / h
    # a range that reaches beyond the samples is continued with the end values
    if low < x[0]:
        w[0] += x[0] - low
    if high > x[-1]:
        w[-1] += high - x[-1]
    return w


def transform(faces: list, freq: float, theta: np.ndarray, phi: np.ndarray,
              origin=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """The far field of the equivalent currents on the faces of a box, at one frequency.

    Args:
        faces: One dict per face: ``axis`` (0, 1, 2: the normal), ``sign`` (+1 or -1: which way
            the outward normal points), ``position`` (coordinate of the face along its normal),
            ``u`` and ``v`` (coordinates of the samples along the two in-plane axes, in cyclic
            order after the normal), ``bounds`` (``((u_low, u_high), (v_low, v_high))``: the
            extent of the face), and ``e`` and ``h``: the tangential fields as
            ``{"u": array, "v": array}`` of shape ``(len(u), len(v))``, in V/m and A/m. ``index`` is
            the refractive index of the medium around; without it that is a vacuum.
        freq: Frequency in Hz.
        theta, phi: Directions, in radians; the result is on their outer grid.
        origin: The point the phase of the far field refers to.

    Returns:
        ``(e_theta, e_phi)``, each of shape ``(len(theta), len(phi))``: the far electric field
        times the distance, with the factor ``exp(i k r)`` left out, in volts.
    """
    th, ph = np.meshgrid(np.asarray(theta, dtype=float), np.asarray(phi, dtype=float),
                         indexing="ij")
    index = index_around(faces)
    e_theta, e_phi = far_field(faces, 2.0 * np.pi * freq * index / C0, ETA0 / index, th.ravel(),
                               ph.ravel(), origin)
    return e_theta.reshape(th.shape), e_phi.reshape(th.shape)


def index_around(faces: list) -> float:
    """The refractive index of the medium around the box with these faces."""
    return float(faces[0].get("index", 1.0))


def far_field(faces: list, k, eta, theta: np.ndarray, phi: np.ndarray, origin=(0.0, 0.0, 0.0)
              ) -> tuple[np.ndarray, np.ndarray]:
    """What :func:`transform` gives, in a medium of wavenumber ``k`` and impedance ``eta`` (ohm;
    both complex where it absorbs) and in the directions ``(theta[i], phi[i])``. Any unit of length
    will do as long as ``k``, the faces and the fields on them have the same."""
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    direction = np.stack([st * cp, st * sp, ct])                         # (3, ndir)
    n_vec = np.zeros((3, direction.shape[1]), dtype=np.complex128)
    l_vec = np.zeros_like(n_vec)
    for face in faces:
        a, b, c = int(face["axis"]), *CYCLIC[int(face["axis"])]
        u, v, wu, wv = _samples(face, origin)
        pu = wu[None, :] * np.exp(-1j * k * np.outer(direction[b], u))   # (ndir, nu)
        pv = wv[None, :] * np.exp(-1j * k * np.outer(direction[c], v))   # (ndir, nv)
        lead = np.exp(-1j * k * direction[a] * (float(face["position"]) - origin[a]))
        for vec, current in zip((n_vec, l_vec), _currents(face)):
            for axis, (sign, values) in current.items():
                vec[axis] += sign * (lead * np.einsum("dv,dv->d", pu @ values, pv))

    def spherical(vec):
        along_theta = vec[0] * ct * cp + vec[1] * ct * sp - vec[2] * st
        along_phi = -vec[0] * sp + vec[1] * cp
        return along_theta, along_phi

    n_theta, n_phi = spherical(n_vec)
    l_theta, l_phi = spherical(l_vec)
    factor = 1j * k / (4.0 * np.pi)
    return factor * (l_phi + eta * n_theta), -factor * (l_theta - eta * n_phi)


def near_field(faces: list, k, eta, points: np.ndarray, flat: int | None = None
               ) -> tuple[np.ndarray, np.ndarray]:
    """The field of the equivalent currents at any distance: ``(E, H)`` at the ``points``, each of
    shape ``(n, 3)``, in a medium as for :func:`far_field`. Outside the box it is that of the
    sources inside; on the faces themselves it has no value.

    A current element ``J`` at the distance ``R`` in the direction ``n`` gives, with the Green's
    function ``G = exp(i k R) / (4 pi R)`` and ``u = 1 / (k R)``,

        E = i k eta G [(1 + i u - u^2) J + (-1 - 3 i u + 3 u^2) (J . n) n],
        H = (i k - 1 / R) G n x J,

    and a magnetic one ``M`` the same with ``E -> H``, ``H -> -E`` and ``eta -> 1 / eta``.

    With ``flat``, an axis along which nothing changes, the elements are lines along it and
    ``G = (i / 4) H0(k R)`` with the Hankel function of the first kind and R across the axis:

        E = i k eta [G J + (G'' (J . n) n + G' / R (J - (J . n) n - (J . a) a)) / k^2],
        H = G' n x J,        a the direction of the axis.
    """
    if flat is not None:
        from scipy.special import hankel1
    e, h = (np.zeros((len(points), 3), dtype=np.complex128) for _ in range(2))
    for face in faces:
        a, b, c = int(face["axis"]), *CYCLIC[int(face["axis"])]
        u, v, wu, wv = _samples(face, (0.0, 0.0, 0.0))
        at = np.zeros((u.size, v.size, 3))
        at[..., a], at[..., b], at[..., c] = float(face["position"]), u[:, None], v[None, :]
        electric, magnetic = (np.zeros((u.size, v.size, 3), dtype=np.complex128) for _ in range(2))
        for out, current in zip((electric, magnetic), _currents(face)):
            for axis, (sign, values) in current.items():
                out[..., axis] = sign * values * np.outer(wu, wv)
        for i, point in enumerate(points):
            away = point - at
            if flat is not None:
                away[..., flat] = 0.0
            r = np.sqrt(np.sum(away ** 2, axis=-1, keepdims=True))
            n, x = away / r, 1.0 / (k * r)
            if flat is not None:
                green = 0.25j * hankel1(0, k * r)
                first = -0.25j * k * hankel1(1, k * r)
                second = -k ** 2 * green - first / r
                for current, own, other, sign, z in ((electric, e, h, 1.0, eta),
                                                     (magnetic, h, e, -1.0, 1.0 / eta)):
                    along = np.sum(current * n, axis=-1, keepdims=True) * n
                    turned = current - along
                    turned[..., flat] = 0.0
                    own[i] += np.sum(1j * k * z * (green * current + (
                        second * along + first / r * turned) / k ** 2), axis=(0, 1))
                    other[i] += sign * np.sum(first * np.cross(n, current), axis=(0, 1))
                continue
            green = np.exp(1j * k * r) / (4.0 * np.pi * r)
            for current, own, other, sign, z in ((electric, e, h, 1.0, eta),
                                                 (magnetic, h, e, -1.0, 1.0 / eta)):
                along = np.sum(current * n, axis=-1, keepdims=True) * n
                own[i] += np.sum(1j * k * z * green * ((1.0 + 1j * x - x ** 2) * current
                                 + (-1.0 - 3j * x + 3.0 * x ** 2) * along), axis=(0, 1))
                other[i] += sign * np.sum((1j * k - 1.0 / r) * green * np.cross(n, current),
                                          axis=(0, 1))
    return e, h


def over_substrate(faces: list, freq: float, theta: np.ndarray, phi: np.ndarray, above: float,
                   below: float, height: float = 0.0, origin=(0.0, 0.0, 0.0)
                   ) -> tuple[np.ndarray, np.ndarray]:
    """The far field of a box that stands in or near the plane ``z = height`` between two
    transparent media with the refractive indices ``above`` and ``below`` it: :func:`over_layers` for
    these two."""
    return over_layers(faces, freq, theta, phi, (below ** 2, above ** 2), (height,), 2, origin)


def over_layers(faces: list, freq: float, theta: np.ndarray, phi: np.ndarray, permittivity,
                edges, axis: int = 2, origin=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """The far field of a box that stands in or near layers without end across ``axis``. The box may
    reach through them.

    By reciprocity the field sent towards a direction is what the currents on the faces pick up
    from a plane wave that arrives from there, together with what the layers reflect of it and let
    through (the Fresnel equations, and the sum of all reflections between the surfaces). What runs along
    the layers, guided by them, is not in it: that never leaves them.

    Args:
        faces: The faces of the box and the field on them, as for :func:`transform`.
        theta, phi: The directions ``(theta[i], phi[i])`` as in :func:`far_field`.
        permittivity: The relative permittivity of every medium from the low end of ``axis`` to the high
            end, for the time dependence ``exp(-i w t)`` (a loss is a positive imaginary part); None for a
            perfect conductor, behind which there is no field. The first and the last one fill the half
            spaces.
        edges: The positions along ``axis`` (m) of the surfaces between them, one less than the media.

    Returns:
        ``(e_theta, e_phi)``: the far electric field times the distance, in volts, without the
        factor ``exp(i k r)`` of the medium a direction lies in. The power sent there per solid
        angle is ``n (|e_theta|^2 + |e_phi|^2) / (2 ETA0)`` with the index ``n`` of that medium. It is zero
        in a half space that conducts or absorbs, and along the layers; only along a bare conductor there is
        a field (on the high side of a conducting sheet with open space on both).
    """
    media = [None if e is None else complex(e) for e in permittivity]
    edges = np.asarray(edges, dtype=float)
    if len(media) != edges.size + 1 or np.any(np.diff(edges) < 0):
        raise ValueError("over_layers takes the surfaces from the low end of the axis to the high end, "
                         "and one medium more than surfaces")
    theta, phi = np.asarray(theta, dtype=float), np.asarray(phi, dtype=float)
    # the axes turned so that the layers lie across the third
    order = [(axis + 1) % 3, (axis + 2) % 3, axis]
    around, along_phi = np.stack([np.cos(phi), np.sin(phi)]), np.stack([-np.sin(phi), np.cos(phi), 0 * phi])
    way = np.stack([*(np.sin(theta) * around), np.cos(theta)])
    along_theta = np.stack([*(np.cos(theta) * around), -np.sin(theta)])
    x, y, z = way[order]
    turn = np.where(np.hypot(x, y) > 1e-12, np.arctan2(y, x), 0.0)
    cosine = np.where(np.abs(z) > 1e-12, z, 0.0)
    sine = np.sqrt(1.0 - cosine ** 2)
    faces = [{**face, "axis": (int(face["axis"]) - axis + 2) % 3} for face in faces]
    found = np.zeros((2, theta.size), dtype=np.complex128)
    for side, stack, places in ((-1, media, edges), (1, media[::-1], edges[::-1])):
        here = cosine * side >= 0
        if here.any() and stack[0] is not None and stack[0].imag <= 1e-9 * abs(stack[0]):
            found[:, here] = _from_one_side(faces, 2.0 * np.pi * freq / C0, side, sine[here], turn[here],
                                            stack, places, np.asarray(origin, dtype=float)[order])
    field = np.empty((3, theta.size), dtype=np.complex128)
    field[order] = (found[0] * np.stack([cosine * np.cos(turn), cosine * np.sin(turn), -sine])
                    + found[1] * np.stack([-np.sin(turn), np.cos(turn), 0 * turn]))
    return np.sum(field * along_theta, axis=0), np.sum(field * along_phi, axis=0)


def _from_one_side(faces: list, k0: float, side: int, sine, phi, media: list, places, origin) -> np.ndarray:
    """:func:`over_layers` for directions on one side of layers across z: ``media`` and ``places`` go
    from that side (+1 above, -1 below) inwards, and ``sine`` is that of the angle from z."""
    own = np.sqrt(media[0].real)
    conductor = next((i for i, e in enumerate(media) if e is None), None)
    media = np.array(media[:conductor])
    depth = side * (places[0] - places)                            # of the surfaces below the first one
    thick = np.diff(depth, prepend=0.0)                            # of medium i, from surface i - 1 to i
    sp, cp = np.sin(phi), np.cos(phi)
    across = -k0 * own * sine * np.stack([cp, sp])
    along_phi = np.stack([-sp, cp, np.zeros_like(sp)])
    kz = np.sqrt(media[:, None] * k0 ** 2 - (k0 * own * sine) ** 2 + 0j)
    kz[0] = k0 * own * np.sqrt(1.0 - sine ** 2)
    start = np.exp(-1j * kz[0] * side * (places[0] - origin[2]))

    def waves(ratio, mirror):
        """The field along phi in every medium as ``(down, up)``, the amplitude of the two waves at the
        surface where the medium begins (for the first one: where it ends), for what sets the reflection,
        ``ratio``, and the reflection ``mirror`` of a conductor."""
        count = len(media)
        back = [None] * count                     # at the far surface of each medium
        back[-1] = np.full(sine.size, mirror if conductor is not None else 0.0, dtype=np.complex128)
        fresnel = [np.divide(a - b, a + b, out=np.zeros_like(a), where=a + b != 0)      # 0 / 0 between two
                   for a, b in zip(ratio, ratio[1:])]                                   # alike: along them
        turned = [np.exp(1j * kz[i] * (thick[i] if i < thick.size else 0.0)) for i in range(count)]
        for i in range(count - 2, -1, -1):
            inner = back[i + 1] * turned[i + 1] ** 2
            back[i] = (fresnel[i] + inner) / (1.0 + fresnel[i] * inner)
        down = [start]
        for i in range(count - 1):
            inner = back[i + 1] * turned[i + 1] ** 2
            down.append(down[i] * turned[i] * (1.0 + fresnel[i]) / (1.0 + fresnel[i] * inner))
        return [(d, d * t * b) for d, t, b in zip(down, turned, back)]

    def wave(z):
        """E and ETA0 H at the heights ``z``, for a wave along theta and one along phi:
        (2, 3, directions, heights)."""
        below = side * (places[0] - origin[2] - z)                 # under the first surface
        e, h = (np.zeros((2, 3, sine.size, z.size), dtype=np.complex128) for _ in range(2))
        near = 1e-9 * max(float(np.ptp(z)), 1e-30)
        for pol, (ratio, mirror) in enumerate(((kz / media[:, None], 1.0), (kz, -1.0))):
            for i, (down, up) in enumerate(waves(ratio, mirror)):
                top = depth[i - 1] if i else -np.inf
                end = depth[i] if i < depth.size else np.inf
                # on a surface the mean of both sides; the whole where one side is a conductor
                share = np.where((below > top - near) & (below < end + near), 1.0, 0.0)
                share[np.abs(below - top) <= near] = 0.5
                share[np.abs(below - end) <= near] = 1.0 if i == len(media) - 1 else 0.5
                inside = np.where(share > 0, below - (top if i else 0.0), 0.0)
                left = np.where(share > 0, (end if np.isfinite(end) else 0.0) - below, 0.0)
                for way, size, run in ((-1, down, inside), (1, up, left)):
                    if way == 1 and i == len(media) - 1 and conductor is None:
                        continue                                   # nothing comes back from a half space
                    vector = np.stack([*across.astype(complex), way * side * kz[i]]) / k0
                    phase = share * np.exp(1j * kz[i][:, None] * run) * size[:, None]
                    first = (-own if pol == 0 else 1.0) * along_phi
                    second = np.cross(vector, first, axis=0) * (-1.0 / media[i] if pol == 0 else 1.0)
                    for field, part in zip((h, e) if pol == 0 else (e, h), (first, second)):
                        field[pol] += part[..., None] * phase
        return e, h

    out = np.zeros((2, sine.size), dtype=np.complex128)
    for face in faces:
        a, b, c = int(face["axis"]), *CYCLIC[int(face["axis"])]
        u, v, wu, wv = _samples(face, origin)
        at = {a: np.array([float(face["position"]) - origin[a]]), b: u, c: v}
        weight = {a: np.ones(1), b: wu, c: wv}
        px, py = (weight[i] * np.exp(1j * np.outer(across[i], at[i])) for i in (0, 1))
        e, h = (field * weight[2] for field in wave(at[2]))
        for field, unit, current in zip((e, h), (ETA0, -1.0), _currents(face)):
            for axis, (sign, values) in current.items():
                cube = values[None].transpose(np.argsort((a, b, c)))
                out += sign * unit * np.einsum("dx,dy,pdz,xyz->pd", px, py, field[:, axis], cube,
                                               optimize=True)
    return 1j * k0 / (4.0 * np.pi) * out


def _samples(face: dict, origin) -> tuple:
    """Positions of the samples of a face along its two axes, relative to ``origin``, and the
    weights that integrate over its extent."""
    out = []
    for name, axis, (low, high) in zip("uv", CYCLIC[int(face["axis"])], face["bounds"]):
        x = np.asarray(face[name], dtype=float) - origin[axis]
        out.append((x, trapezoid_weights(x, low - origin[axis], high - origin[axis])))
    return out[0][0], out[1][0], out[0][1], out[1][1]


def _currents(face: dict) -> tuple[dict, dict]:
    """``J = n x H`` and ``M = -n x E`` for the outward normal ``n``, as ``{axis: (sign, values)}``."""
    b, c = CYCLIC[int(face["axis"])]
    s = float(face["sign"])
    e, h = ({key: np.asarray(field[key], dtype=np.complex128) for key in "uv"}
            for field in (face["e"], face["h"]))
    return {b: (-s, h["v"]), c: (s, h["u"])}, {b: (s, e["v"]), c: (-s, e["u"])}


def mirror(e_theta: np.ndarray, e_phi: np.ndarray, axis: int, side: int, kind: str = "pec",
           whole: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Add the field of the images in a conducting wall through the origin.

    Args:
        e_theta, e_phi: A far field on the grid of :func:`angles`, the last two axes being
            ``theta`` and ``phi``.
        axis: The axis the wall is normal to.
        side: -1 when the structure lies on the positive side of the wall (the wall is the low
            boundary of the domain), +1 when it lies on the negative side.
        kind: ``"pec"`` or ``"pmc"``.
        whole: The wall is a plane of symmetry of a larger structure, and there is space on both sides of
            it. What is returned is then the field of both halves in all directions, over the square root
            of 2: as if the two together were fed with the power that the one half got.

    Returns:
        The total field; it is zero in the half space behind the wall, unless ``whole``.
    """
    nt, npi = e_theta.shape[-2:]
    if (nt - 1) % 2 or (npi - 1) % 4:
        raise ValueError("the pattern is not on the grid of angles()")
    q = (npi - 1) // 4                                   # samples per quarter turn of phi
    theta = np.linspace(0.0, np.pi, nt)
    phi = np.linspace(0.0, 2.0 * np.pi, npi)
    if axis == 2:                                        # theta -> pi - theta
        it = np.arange(nt)[::-1]
        ip = np.arange(npi)
        sign_theta, sign_phi = 1.0, -1.0
        front = np.cos(theta)[:, None] * np.ones(npi)[None, :]
    else:
        it = np.arange(nt)
        # x wall: phi -> pi - phi; y wall: phi -> -phi
        ip = ((2 * q - np.arange(npi)) % (4 * q)) if axis == 0 else ((4 * q - np.arange(npi)) % (4 * q))
        sign_theta, sign_phi = -1.0, 1.0
        along = np.cos(phi) if axis == 0 else np.sin(phi)
        front = np.sin(theta)[:, None] * along[None, :]
    s = -1.0 if kind == "pec" else 1.0
    # the image field is s * (mirror of the field at the mirrored point); in spherical components
    # the mirror in z keeps phi-hat and turns theta-hat, the mirrors in x and y do the opposite
    img_theta = -s * sign_theta * e_theta[..., it, :][..., :, ip]
    img_phi = -s * sign_phi * e_phi[..., it, :][..., :, ip]
    if whole:
        return (e_theta + img_theta) / np.sqrt(2.0), (e_phi + img_phi) / np.sqrt(2.0)
    keep = (front * (-side) > 1e-12).astype(float)
    edge = (np.abs(front) <= 1e-12).astype(float)        # directions along the wall itself
    mask = keep + edge
    return (e_theta + img_theta) * mask, (e_phi + img_phi) * mask


class Pattern:
    """A far field on the grid of :func:`angles` and the quantities that follow from it.

    Attributes:
        theta, phi: The directions, in radians.
        e_theta, e_phi: The far electric field times the distance, in volts.
        intensity: Radiation intensity in watts per steradian, ``index (|E_theta|^2 + |E_phi|^2) /
            (2 eta0)``.
        radiated_power: Its integral over all directions, in watts.
        halves: Over layers without end (:func:`pattern_over_layers`), the part of it that goes out
            on the low and on the high side of the axis across them; otherwise None.
        outflow: With these layers, the power through the faces of the box; otherwise None. What is more
            than ``radiated_power`` runs along the layers, or is lost in them.
    """

    halves = outflow = None

    def __init__(self, theta, phi, e_theta, e_phi, walls=(), index=1.0) -> None:
        self.theta, self.phi = np.asarray(theta), np.asarray(phi)
        self.e_theta, self.e_phi = np.asarray(e_theta), np.asarray(e_phi)
        self.intensity = index * (np.abs(self.e_theta) ** 2 + np.abs(self.e_phi) ** 2) / (2.0 * ETA0)
        self.radiated_power = float(np.sum(self.intensity * self.solid_angles(walls)))

    def solid_angles(self, walls=()) -> np.ndarray:
        """The solid angle that each direction of the grid stands for (trapezoid rule).

        Behind a conducting wall the field is zero, so the pattern jumps at the directions
        along the wall; those directions bound the integral and count half.
        """
        def ends(x):
            w = np.zeros(x.size)
            w[:-1] += 0.5 * np.diff(x)
            w[1:] += 0.5 * np.diff(x)
            return w

        sin_t = np.sin(self.theta)
        out = (ends(self.theta) * sin_t)[:, None] * ends(self.phi)[None, :]
        for axis, _side, _kind in walls:
            if axis == 2:
                front = np.cos(self.theta)[:, None] * np.ones(self.phi.size)[None, :]
            else:
                along = np.cos(self.phi) if axis == 0 else np.sin(self.phi)
                front = sin_t[:, None] * along[None, :]
            out = np.where(np.abs(front) <= 1e-12, 0.5 * out, out)
        return out

    @property
    def directivity(self) -> np.ndarray:
        """Directivity in every direction, as a plain ratio."""
        return 4.0 * np.pi * self.intensity / self.radiated_power

    def peak(self) -> dict:
        """The direction of the strongest radiation and the directivity there."""
        i, j = np.unravel_index(int(np.argmax(self.intensity)), self.intensity.shape)
        d = float(self.directivity[i, j])
        if i in (0, self.theta.size - 1):                # at a pole every phi is the same direction
            j = 0
        return {"theta_deg": float(np.degrees(self.theta[i])),
                "phi_deg": float(np.degrees(self.phi[j])), "directivity": d,
                "directivity_dbi": float(10.0 * np.log10(d))}

    def cut(self, plane: str) -> tuple[np.ndarray, np.ndarray]:
        """Directivity along a great circle, as ``(angle in degrees, directivity)``.

        ``"xz"`` and ``"yz"`` run through the +z axis: the angle is measured from +z towards +x
        (or +y) and goes from -180 to 180. ``"xy"`` is the horizon: the angle is ``phi``.
        """
        d = self.directivity
        q = (self.phi.size - 1) // 4
        if plane == "xy":
            return np.degrees(self.phi), d[(self.theta.size - 1) // 2]
        j = {"xz": 0, "yz": q}[plane]
        ang = np.degrees(self.theta)
        # the half with negative angles is the same circle on the other side of the z axis
        return (np.concatenate([-ang[:0:-1], ang]),
                np.concatenate([d[:0:-1, j + 2 * q], d[:, j]]))


def _closed(angle_deg: np.ndarray) -> bool:
    """Whether a cut goes all the way around: its last direction is the first one again."""
    return bool(np.isclose(abs(angle_deg[-1] - angle_deg[0]), 360.0))


def _from_the_back(angle_deg: np.ndarray, values: np.ndarray) -> tuple:
    """A cut all the way around, begun opposite to its maximum, so that the lobe there lies in one
    piece; any other cut as it is. And the place of the maximum in it."""
    if not _closed(angle_deg):
        return angle_deg, values, int(np.argmax(values))
    n, turn = values.size - 1, angle_deg[-1] - angle_deg[0]
    at = int(np.argmax(values[:-1])) + np.arange(n + 1) - n // 2
    return angle_deg[at % n] + turn * (at // n), values[at % n], n // 2


def lobes(angle_deg: np.ndarray, values: np.ndarray) -> list[tuple[float, float]]:
    """The lobes of a cut, the strongest first: ``(angle in degrees, value)`` of every maximum inside
    it, and of one at its ends when it goes all the way around."""
    angle_deg, values = np.asarray(angle_deg, dtype=float), np.asarray(values, dtype=float)
    if _closed(angle_deg):
        before, v, after = np.roll(values[:-1], 1), values[:-1], np.roll(values[:-1], -1)
    else:
        before, v, after = np.append(np.inf, values[:-1]), values, np.append(values[1:], np.inf)
    top = np.flatnonzero((v > before) & (v >= after))
    return sorted(((float(angle_deg[i]), float(values[i])) for i in top), key=lambda lobe: -lobe[1])


def beamwidth(angle_deg: np.ndarray, values: np.ndarray, level: float = 0.5) -> float | None:
    """Width in degrees of the lobe around the maximum of a cut, between the points where it has
    fallen to ``level`` times the maximum; None when it does not fall that far on both sides."""
    angle_deg, values, k = _from_the_back(np.asarray(angle_deg, dtype=float), np.asarray(values))
    target = level * values[k]
    edges = []
    for step in (-1, 1):
        i = k
        while 0 <= i + step < values.size and values[i + step] > target:
            i += step
        if not 0 <= i + step < values.size:
            return None
        a, b = values[i], values[i + step]
        frac = (a - target) / (a - b) if a != b else 0.0
        edges.append(angle_deg[i] + frac * (angle_deg[i + step] - angle_deg[i]))
    return float(abs(edges[1] - edges[0]))


def pattern(faces: list, freq: float, origin=(0.0, 0.0, 0.0), walls=(), step_deg: float = 3.0,
            whole: bool = False) -> Pattern:
    """The radiation pattern of the currents on ``faces`` at one frequency.

    Args:
        walls: Conducting walls through ``origin`` that the structure stands on, as
            ``(axis, side, kind)`` with the meanings of :func:`mirror`; at most one per axis.
        whole: Whether the walls are planes of symmetry instead, with space behind them.
    """
    theta, phi = angles(step_deg)
    e_theta, e_phi = transform(faces, freq, theta, phi, origin)
    for axis, side, kind in walls:
        e_theta, e_phi = mirror(e_theta, e_phi, axis, side, kind, whole)
    return Pattern(theta, phi, e_theta, e_phi, () if whole else walls, index_around(faces))


def outflow(faces: list) -> float:
    """The power in watts that the field on ``faces`` carries out of the box, by Poynting's vector."""
    out = 0.0
    for face in faces:
        across = np.real(np.asarray(face["e"]["u"]) * np.conj(face["h"]["v"])
                         - np.asarray(face["e"]["v"]) * np.conj(face["h"]["u"]))
        wu, wv = (trapezoid_weights(np.asarray(face[name], dtype=float), *ends)
                  for name, ends in zip("uv", face["bounds"]))
        out += 0.5 * float(face["sign"]) * float(wu @ across @ wv)
    return out


def pattern_over_layers(faces: list, freq: float, permittivity, edges, axis: int = 2,
                        origin=(0.0, 0.0, 0.0), walls=(), step_deg: float = 3.0, whole: bool = False
                        ) -> Pattern:
    """The radiation pattern of the currents on ``faces`` among layers without end across ``axis``,
    which are given as for :func:`over_layers`; the rest is as for :func:`pattern`, with ``walls`` that
    the layers run into."""
    theta, phi = angles(step_deg)
    th, ph = np.meshgrid(theta, phi, indexing="ij")
    e_theta, e_phi = (e.reshape(th.shape) for e in over_layers(
        faces, freq, th.ravel(), ph.ravel(), permittivity, edges, axis, origin))
    for d, side, kind in walls:
        e_theta, e_phi = mirror(e_theta, e_phi, d, side, kind, whole)
    along = (np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th))[axis]
    low, high = (None if e is None else float(np.sqrt(complex(e)).real)
                 for e in (permittivity[0], permittivity[-1]))
    upper = along > -1e-12 if high is not None else along > 1e-12
    bounds = () if whole else list(walls)
    if low is None or high is None:                      # the pattern ends at the surface of a conductor
        bounds = [*bounds, (axis, -1 if low is None else 1, "pec")]
    out = Pattern(theta, phi, e_theta, e_phi, bounds, np.where(upper, high or 1.0, low or 1.0))
    out.halves = _power_beside(faces, freq, permittivity, edges, axis, origin, walls)
    out.radiated_power, out.outflow = sum(out.halves), outflow(faces)
    return out


def _power_beside(faces: list, freq: float, permittivity, edges, axis: int, origin, walls) -> tuple:
    """The power (W) that goes out on the low and on the high side of layers, as in :func:`over_layers`.

    Its density has a kink at the angle from the axis beyond which the medium of the other side takes no
    wave, so that a grid of equal steps is off by a few percent. Here it is a sum by Gauss' rule on both sides
    of that angle, with the points closer to each other there, and over equal steps around the axis."""
    media = [None if e is None else complex(e) for e in permittivity]
    index = [0.0 if e is None or e.imag > 1e-9 * abs(e) else np.sqrt(e.real) for e in (media[0], media[-1])]
    across = float(max(np.ptp(np.concatenate([f["bounds"][i] for f in faces])) for i in (0, 1)))
    out = []
    for side, n, other in ((-1, *index), (1, *index[::-1])):
        if n == 0.0:
            out.append(0.0)
            continue
        orders = 2 * np.pi * freq / C0 * n * across          # of the waves around the largest side of the box
        x, w = np.polynomial.legendre.leggauss(12 + int(0.6 * orders))
        x, w = 0.5 * (x + 1), 0.5 * w
        kink = np.arcsin(other / n) if 0 < other < n else 0.5 * np.pi
        tilt, weight = kink * (1 - x ** 2), kink * 2 * x * w
        if kink < 0.5 * np.pi:
            rest = 0.5 * np.pi - kink
            tilt, weight = np.r_[tilt, kink + rest * x ** 2], np.r_[weight, rest * 2 * x * w]
        count = 2 * (12 + int(1.5 * orders))
        turn = 2 * np.pi * np.arange(count) / count
        way = np.zeros((3, tilt.size, count))
        way[axis] = side * np.cos(tilt)[:, None]
        way[CYCLIC[axis][0]] = np.outer(np.sin(tilt), np.cos(turn))
        way[CYCLIC[axis][1]] = np.outer(np.sin(tilt), np.sin(turn))
        theta, phi = np.arccos(np.clip(way[2], -1, 1)), np.arctan2(way[1], way[0])
        e_theta, e_phi = (e.reshape(theta.shape) for e in over_layers(
            faces, freq, theta.ravel(), phi.ravel(), permittivity, edges, axis, origin))
        out_z = np.array([np.cos(phi), np.sin(phi), np.zeros_like(phi)])        # from the z axis outwards
        field = (e_theta * (np.cos(theta) * out_z - np.sin(theta) * np.array([0.0, 0.0, 1.0])[:, None, None])
                 + e_phi * np.array([-np.sin(phi), np.cos(phi), np.zeros_like(phi)]))
        for d, _, kind in walls:                             # the images, over all directions: twice the power
            turned = ((count // 2 if d == CYCLIC[axis][0] else 0) - np.arange(count)) % count
            image = field[:, :, turned] * (-1.0 if kind == "pec" else 1.0)
            image[d] *= -1.0
            field = (field + image) / np.sqrt(2.0)
        density = n * np.sum(np.abs(field) ** 2, axis=0) / (2 * ETA0)
        out.append(float(np.sum(density * (weight * np.sin(tilt))[:, None]) * 2 * np.pi / count))
    return tuple(out)


def cut_field(faces: list, freq: float, phi: float, origin=(0.0, 0.0, 0.0), walls=(),
              step_deg: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The far field along the half circle of constant ``phi`` from the +z axis to the -z axis.

    A pattern on the grid of :func:`angles` costs as many directions as the square of what one
    cut costs, which a narrow beam cannot afford; its principal cuts can be had at any step.

    Args:
        walls: As for :func:`pattern`; only a wall normal to z is supported here.
        step_deg: Step of ``theta``; it has to divide 90.

    Returns:
        ``(theta, e_theta, e_phi)``: the angles in radians and the far field there, in volts.
    """
    if any(axis != 2 for axis, _side, _kind in walls):
        raise NotImplementedError("a cut is only available with conducting walls normal to z")
    theta, _ = angles(step_deg)
    e_theta, e_phi = transform(faces, freq, theta, np.array([float(phi)]), origin)
    for axis, side, kind in walls:
        e_theta, e_phi = mirror(e_theta, e_phi, axis, side, kind)
    return theta, e_theta[:, 0], e_phi[:, 0]


def faces_of(data, record: dict) -> list:
    """The faces of a ``far_field`` monitor of a description with the fields on them, one list
    per frequency, in the form :func:`transform` takes.

    Args:
        data: The ``SimulationData`` of the run. The box lies in the medium of its simulation.
        record: The record of the monitor in ``Built.far_fields`` (see :mod:`openem.spec`). What lies
            in one of its ``guides`` counts as zero: the closed surface goes around such a guide. A face
            that a guide goes through comes in two halves, since its components lie at their own places
            on the grid: ``E_u`` with ``H_v``, and ``E_v`` with ``H_u``.
    """
    um = 1e-6
    low, high = (np.asarray(record[key], dtype=float) * um for key in ("low", "high"))
    names = "xyz"
    around = [_index_of(data.simulation.medium, f) for f in record["freqs"]]
    loaded = []
    for axis, sign, monitor in record["faces"]:
        fd = data[monitor]
        b, c = CYCLIC[axis]

        def part(letter, a, fd=fd, axis=axis, b=b, c=c):
            arr = getattr(fd, letter + names[a]).isel({names[axis]: 0})
            return np.asarray(arr.transpose(names[b], names[c], "f").values) / um   # per um -> per m

        through = [s[1:] for s in record.get("guides", ()) if s[0] == monitor]
        if through:
            for e, h in ((b, c), (c, b)):
                at = getattr(fd, "E" + names[e]).coords
                u, v = (np.asarray(at[names[i]].values, dtype=float) for i in (b, c))
                outside = _outside(through, u, v)[..., None]
                electric, magnetic = part("E", e) * outside, part("H", h) * outside
                zero = np.zeros_like(electric)
                loaded.append({
                    "axis": axis, "sign": sign, "position": float((low if sign < 0 else high)[axis]),
                    "u": u * um, "v": v * um, "bounds": ((low[b], high[b]), (low[c], high[c])),
                    "e": tuple(electric if i == e else zero for i in (b, c)),
                    "h": tuple(magnetic if i == h else zero for i in (b, c))})
            continue
        first = getattr(fd, "E" + names[b])
        loaded.append({
            "axis": axis, "sign": sign, "position": float((low if sign < 0 else high)[axis]),
            "u": np.asarray(first.coords[names[b]].values, dtype=float) * um,
            "v": np.asarray(first.coords[names[c]].values, dtype=float) * um,
            "bounds": ((low[b], high[b]), (low[c], high[c])),
            "e": (part("E", b), part("E", c)), "h": (part("H", b), part("H", c))})
    return [[{**face, "index": around[n], "e": {"u": face["e"][0][..., n], "v": face["e"][1][..., n]},
              "h": {"u": face["h"][0][..., n], "v": face["h"][1][..., n]}} for face in loaded]
            for n in range(len(record["freqs"]))]


def _index_of(medium, freq: float) -> float:
    """The refractive index of a medium that a wave crosses without loss; any other has no far field."""
    if getattr(medium, "is_magnetic", False):
        raise NotImplementedError("the far field in a medium with a permeability is not supported yet")
    index = complex(np.sqrt(complex(medium.eps_model(freq))))
    if abs(index.imag) > 1e-9 * index.real:
        raise NotImplementedError(f"the far field in a medium that absorbs (n = {index:.4g}): what "
                                  "arrives far away depends on the distance")
    return index.real


def _outside(through: list, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Which samples of a face, at ``u`` and ``v``, lie in none of the guides ``through`` it."""
    out = np.ones((u.size, v.size), dtype=bool)
    for (u_lo, u_hi), (v_lo, v_hi) in through:
        out &= ~np.logical_and.outer((u > u_lo) & (u < u_hi), (v > v_lo) & (v < v_hi))
    return out


def from_data(data, record: dict, step_deg: float = 3.0) -> list:
    """One :class:`Pattern` per frequency of a ``far_field`` monitor of a description.

    Args:
        data: The ``SimulationData`` of the run.
        record: The record of the monitor in ``Built.far_fields`` (see :mod:`openem.spec`).
    """
    origin = np.asarray(record["origin"], dtype=float) * 1e-6
    walls = [tuple(w) for w in record["walls"]]
    layers, whole = record.get("layers"), record.get("whole", False)
    if layers:
        edges = np.asarray(layers["edges"], dtype=float) * 1e-6
        return [pattern_over_layers(faces, freq, media, edges, layers["axis"], origin, walls, step_deg, whole)
                for faces, freq, media in zip(faces_of(data, record), record["freqs"],
                                              layers["permittivity"])]
    return [pattern(faces, freq, origin, walls, step_deg, whole)
            for faces, freq in zip(faces_of(data, record), record["freqs"])]


def summary(pat: Pattern, freq: float, available: float | None = None,
            accepted: float | None = None) -> dict:
    """The numbers that sum up a pattern.

    Args:
        available: Power available from the source that drove the run, in watts.
        accepted: Power that entered the structure through the driven port, in watts.

    Returns:
        Directivity and its direction, radiated power, beamwidths at half power in the three
        principal planes (where the strongest lobe of that cut falls that far), the ratio of the
        peak to the opposite direction, and, when the powers are given, the radiation efficiency
        (radiated over accepted), the total efficiency (radiated over available), the gain and
        the realized gain.
    """
    def db(x):
        return float(10.0 * np.log10(max(x, 1e-30)))

    peak = pat.peak()
    d = pat.directivity
    i, j = np.unravel_index(int(np.argmax(pat.intensity)), pat.intensity.shape)
    q = (pat.phi.size - 1) // 4
    back = float(d[pat.theta.size - 1 - i, (j + 2 * q) % (4 * q)])
    out = {"frequency_hz": float(freq), "directivity_dbi": peak["directivity_dbi"],
           "peak_theta_deg": peak["theta_deg"], "peak_phi_deg": peak["phi_deg"],
           "radiated_power_w": pat.radiated_power,
           "front_to_back_db": db(peak["directivity"]) - db(back) if back > 0 else None,
           "beamwidth_deg": {plane: beamwidth(*pat.cut(plane)) for plane in ("xz", "yz", "xy")}}
    if accepted is not None and accepted > 0:
        out["radiation_efficiency"] = pat.radiated_power / accepted
        out["gain_dbi"] = peak["directivity_dbi"] + db(out["radiation_efficiency"])
    if available is not None and available > 0:
        out["total_efficiency"] = pat.radiated_power / available
        out["realized_gain_dbi"] = peak["directivity_dbi"] + db(out["total_efficiency"])
    return out


def arrival(wave: dict, freq: float | None = None) -> tuple[np.ndarray, float]:
    """The unit vector along which a plane wave travels at ``freq`` (Hz), and its intensity in W/m^2: the
    power through a square metre across its way.

    ``wave`` is as in :func:`cross_sections`. ``w_per_m2`` is the power through a square metre across its
    ``axis``, so that a wave at the angle ``t`` from the axis is stronger by ``1 / cos t``. With the wave
    vector across the axis the same at all frequencies, ``sin t`` goes as ``1 / freq``.
    """
    way = np.zeros(3)
    way["xyz".index(wave["axis"])] = 1.0 if wave["direction"] == "+" else -1.0
    if not wave.get("angle"):
        return way, wave["w_per_m2"]
    sine = np.sin(np.radians(wave["angle"])) * (1.0 if freq is None else wave["middle_hz"] / freq)
    cosine = np.sqrt(1.0 - sine ** 2)
    way *= cosine
    if isinstance(wave["towards"], str):
        way["xyz".index(wave["towards"])] = sine
    else:                                   # the azimuth from the first axis across the wave to the second
        phi = np.radians(wave["towards"])
        way[[d for d in range(3) if "xyz"[d] != wave["axis"]]] = sine * np.cos(phi), sine * np.sin(phi)
    return way, float(wave["w_per_m2"] / cosine)


def cross_sections(pat: Pattern, wave: dict, outflow: float | None = None,
                   freq: float | None = None) -> dict:
    """What an object does with a plane wave that meets it, as areas in square metres.

    Every area is a power over the intensity of the wave that arrives, alone: the power through a square
    metre across its way, and not across a surface that it meets at an angle. Where the object stands on
    a layer, the wave that the layer sends back is not counted in that intensity, though it meets the
    object as well.

    Over layers without end the scattered power is that through the box around the object. Of it
    ``scattering_low_m2`` and ``scattering_high_m2`` leave into the half spaces on the low and the high side
    of the axis, and ``scattering_along_m2``, the rest, runs along the layers or is lost in them. There is
    no value straight on, since the layers turn the wave or stop it.

    Args:
        pat: The far field of what the object scatters.
        wave: ``axis`` ("x", "y" or "z") and ``direction`` ("+" or "-") of the wave, and the power
            ``w_per_m2`` that it carries through a square metre across the axis. For a wave at an angle
            also ``angle`` in degrees, ``towards``, an axis or the azimuth in degrees from the first axis
            across the wave to the second, and ``middle_hz``, the frequency of that angle.
            ``layers_absorb`` says that layers around the object take power out of the wave without it.
        outflow: The power in watts that the whole field, the wave included, carries out of a closed
            surface around the object. Layers that absorb in it would count as the object, so it is
            then left out.
        freq: The frequency of the pattern in Hz, by default ``middle_hz``.

    Returns:
        The scattering cross-section (the power scattered over the intensity of the wave), and the
        radar cross-section (``4 pi`` times the power scattered per solid angle over the intensity) back
        to where the wave comes from, straight on, and in its strongest direction, which is given as
        ``theta`` and ``phi`` in degrees. With ``outflow`` also the absorption and the extinction
        cross-section.
    """
    way, intensity = arrival(wave, freq)
    area = 4.0 * np.pi * pat.intensity / intensity
    theta, phi = np.meshgrid(pat.theta, pat.phi, indexing="ij")
    along = np.tensordot(way, np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi),
                                        np.cos(theta)]), 1)
    top = np.unravel_index(int(np.argmax(area)), area.shape)
    out = {"scattering_m2": (pat.radiated_power if pat.outflow is None else pat.outflow) / intensity,
           "radar_back_m2": float(area.flat[np.argmin(along)]),
           "radar_largest_m2": float(area[top]),
           "radar_largest_theta_deg": float(np.degrees(pat.theta[top[0]])),
           "radar_largest_phi_deg": float(np.degrees(pat.phi[top[1]]))}
    if pat.halves is None:
        out["radar_forward_m2"] = float(area.flat[np.argmax(along)])
    else:
        low, high = (power / intensity for power in pat.halves)
        out |= {"scattering_low_m2": low, "scattering_high_m2": high,
                "scattering_along_m2": out["scattering_m2"] - low - high}
    if outflow is not None and not wave.get("layers_absorb"):
        out["absorption_m2"] = -float(outflow) / intensity
        out["extinction_m2"] = out["scattering_m2"] + out["absorption_m2"]
    return out


# ---------------------------------------------------------------------------------------------
# The far field as data of a run, and the way back from it: for openem.gradient
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class PatternData:
    """The patterns of a ``far_field`` monitor of a description, as the other monitor data of a run
    are held: arrays with named axes. ``Etheta``, ``Ephi`` (the far electric field times the
    distance, V) and ``directivity`` (a plain ratio) over ``(theta, phi, f)``, the angles in
    radians, and ``radiated_power`` (W) over ``f``."""

    monitor: object
    Etheta: object
    Ephi: object
    directivity: object
    radiated_power: object


def box(name: str, freqs, low, high, origin=None, walls=(), guides=()) -> tuple[dict, list]:
    """The faces of a closed box around everything that radiates in an :class:`openem.em.Simulation`.

    Args:
        name: Name of the pattern.
        freqs: Frequencies in Hz.
        low, high: Corners of the box in um. On a conducting wall the box reaches it.
        origin: The point in um that the phase refers to, by default the middle of the box; on
            every wall.
        walls: The conducting walls that the box reaches, as ``(axis, side, kind)`` with the
            meanings of :func:`mirror`.
        guides: The waveguides and cables that feed the structure through a face of the box, as
            ``(axis, side, low, high)``: the face, and the corners in um of the cross-section, which are
            those of a :class:`openem.rf.WavePort` on it. What travels in them is not radiation.

    Returns:
        ``(record, monitors)``: the record that :func:`from_data` and :mod:`openem.gradient` take,
        and the monitors on the faces for the simulation.
    """
    from openem import em

    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    faces, monitors = [], []
    for d in range(3):
        for sign, at in ((-1, low), (1, high)):
            if any(axis == d and side == sign for axis, side, _kind in walls):
                continue
            centre, size = 0.5 * (low + high), high - low
            centre[d], size[d] = at[d], 0.0
            face = f"{name}__far_{'xyz'[d]}{'m' if sign < 0 else 'p'}"
            faces.append([d, sign, face])
            monitors.append(em.FieldMonitor(center=tuple(centre), size=tuple(size),
                                            freqs=[float(f) for f in freqs], name=face))
    middle = 0.5 * (low + high) if origin is None else np.asarray(origin, dtype=float)
    cut = sections(faces, guides)
    return dict(name=name, freqs=[float(f) for f in freqs], low=low.tolist(), high=high.tolist(),
                origin=middle.tolist(), faces=faces, walls=[list(w) for w in walls],
                guides=cut), at_their_places(monitors, cut)


def sections(faces: list, guides) -> list:
    """``[monitor, [low, high], [low, high]]`` for each of the ``guides`` of :func:`box`: its extent along
    the two axes of its face."""
    of = {(axis, sign): monitor for axis, sign, monitor in faces}
    return [[of[axis, side], *([float(low[i]), float(high[i])] for i in CYCLIC[axis])]
            for axis, side, low, high in guides]


def at_their_places(monitors: list, guides: list) -> list:
    """The monitors on the faces; those that one of the ``guides`` of a record goes through record every
    component where the grid has it. On the surface of a conductor the mean with the zero inside would
    be half the field."""
    cut = {g[0] for g in guides}
    return [m.updated_copy(colocate=False) if m.name in cut else m for m in monitors]


def pattern_data(data, record: dict, step_deg: float = 3.0) -> PatternData:
    """The :class:`PatternData` of a record (:func:`from_data`); its ``monitor`` has the name and
    the frequencies of the record."""
    import xarray as xr

    patterns = from_data(data, record, step_deg)
    freqs = [float(f) for f in record["freqs"]]
    coords = dict(theta=patterns[0].theta, phi=patterns[0].phi, f=freqs)

    def over_angles(name):
        return xr.DataArray(np.stack([getattr(p, name) for p in patterns], axis=-1), coords=coords,
                            dims=("theta", "phi", "f"))

    return PatternData(
        monitor=SimpleNamespace(name=record["name"], freqs=freqs), Etheta=over_angles("e_theta"),
        Ephi=over_angles("e_phi"), directivity=over_angles("directivity"),
        radiated_power=xr.DataArray([p.radiated_power for p in patterns], coords=dict(f=freqs), dims="f"))


def slopes_of_faces(data, record: dict, found: dict, step_deg: float = 3.0) -> dict:
    """From the derivative of a number with respect to the arrays of :class:`PatternData`,
    ``found = {array: dJ/dRe z + i dJ/dIm z}``, to that with respect to the fields on the faces,
    ``{(monitor, array): ...}`` in the shape of the data: :func:`transform` and :func:`mirror`
    backwards."""
    if record.get("layers"):
        raise NotImplementedError("the gradient of a far field over layers without end is not supported yet")
    if record.get("guides") or record.get("whole"):
        raise NotImplementedError("the gradient of a far field whose box a guide goes through, or of a whole "
                                  "structure of which the model holds a part")
    um = 1e-6
    theta, phi = angles(step_deg)
    origin = np.asarray(record["origin"], dtype=float) * um
    walls = [tuple(w) for w in record["walls"]]
    out: dict = {}
    for n, (faces, freq) in enumerate(zip(faces_of(data, record), record["freqs"])):
        pat = pattern(faces, freq, origin, walls, step_deg)
        back = [np.array(found[name][..., n], dtype=np.complex128) if name in found
                else np.zeros(pat.e_theta.shape, dtype=np.complex128) for name in ("Etheta", "Ephi")]
        # directivity and radiated power follow from the intensity n (|Etheta|^2 + |Ephi|^2) / (2 eta0)
        angle, total = pat.solid_angles(walls), 0.0
        intensity = np.zeros(pat.intensity.shape)
        if "directivity" in found:
            given = np.real(found["directivity"][..., n])
            intensity += 4.0 * np.pi * given / pat.radiated_power
            total -= float(np.sum(given * pat.directivity)) / pat.radiated_power
        if "radiated_power" in found:
            total += float(np.real(found["radiated_power"][n]))
        intensity += total * angle
        back[0] += intensity * pat.e_theta * index_around(faces) / ETA0
        back[1] += intensity * pat.e_phi * index_around(faces) / ETA0
        for axis, side, kind in reversed(walls):
            back = _mirror_back(*back, axis, side, kind)
        spread = _transform_back(faces, freq, theta, phi, origin, back)
        for (_, _, monitor), one in zip(record["faces"], spread):
            for name, values in one.items():                           # per V/m -> per V/um
                array = getattr(data[monitor], name)
                if (monitor, name) not in out:
                    out[monitor, name] = np.zeros(array.shape, dtype=np.complex128)
                out[monitor, name][..., n] += values.reshape(array.shape[:3]) / um
    return out


def _mirror_back(e_theta: np.ndarray, e_phi: np.ndarray, axis: int, side: int, kind: str) -> list:
    """The transpose of :func:`mirror`, which is real: found from what it does to the place of
    every direction."""
    shape = e_theta.shape
    place = np.arange(e_theta.size, dtype=float).reshape(shape) + 1.0
    alone = mirror(np.ones(shape), np.ones(shape), axis, side, kind)
    placed = mirror(place, place, axis, side, kind)
    mask = np.any([np.abs(a) > 0 for a in placed] + [np.abs(a) > 0 for a in alone], axis=0)
    out = []
    for slope, one, two in zip((e_theta, e_phi), alone, placed):
        # one = 1 + s, two = place + s * (place of the image), with s = +1 or -1
        sign = np.where(one > 1.0, 1.0, -1.0)
        image = np.rint((two - place) * sign - 1.0).astype(int)
        here = np.where(mask, slope, 0.0)
        total = here.astype(np.complex128)
        np.add.at(total.reshape(-1), image[mask], (sign * here)[mask])
        out.append(total)
    return out


def _transform_back(faces: list, freq: float, theta, phi, origin, slopes) -> list:
    """The transpose of :func:`transform`: for each face the slopes of the tangential fields, in
    the names of the global components."""
    index = index_around(faces)
    k = 2.0 * np.pi * freq * index / C0
    th, ph = np.meshgrid(theta, phi, indexing="ij")
    st, ct, sp, cp = (x.ravel() for x in (np.sin(th), np.cos(th), np.sin(ph), np.cos(ph)))
    direction = np.stack([st * cp, st * sp, ct])
    along_theta = np.stack([ct * cp, ct * sp, -st])
    along_phi = np.stack([-sp, cp, np.zeros_like(sp)])
    e_theta, e_phi = (np.conj(1j * k / (4.0 * np.pi)) * np.ravel(x) for x in slopes)
    n_vec = ETA0 / index * (along_theta * e_theta + along_phi * e_phi)
    l_vec = along_phi * e_theta - along_theta * e_phi
    out = []
    for face in faces:
        a = int(face["axis"])
        b, c = CYCLIC[a]
        s = float(face["sign"])
        u, v = (np.asarray(face[key], dtype=float) - origin[d] for key, d in (("u", b), ("v", c)))
        (u_lo, u_hi), (v_lo, v_hi) = face["bounds"]
        wu = trapezoid_weights(u, u_lo - origin[b], u_hi - origin[b])
        wv = trapezoid_weights(v, v_lo - origin[c], v_hi - origin[c])
        pu = wu[None, :] * np.exp(1j * k * np.outer(direction[b], u))
        pv = wv[None, :] * np.exp(1j * k * np.outer(direction[c], v))
        lead = np.exp(1j * k * direction[a] * (float(face["position"]) - origin[a]))

        def spread(x, pu=pu, pv=pv, lead=lead):
            return (pu * (lead * x)[:, None]).T @ pv

        one = {"H" + "xyz"[c]: -s * spread(n_vec[b]), "H" + "xyz"[b]: s * spread(n_vec[c]),
               "E" + "xyz"[c]: s * spread(l_vec[b]), "E" + "xyz"[b]: -s * spread(l_vec[c])}
        # (u, v) are in cyclic order, the data in the order x, y, z
        out.append({name: x if b < c else x.T for name, x in one.items()})
    return out
