# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Radiation into open space: the far field of what a closed box around a structure records.

The field on the six faces of a box that encloses every source is turned into equivalent surface
currents, ``J = n x H`` and ``M = -n x E``, whose radiation integrals give the field far away
(the surface equivalence theorem). On a face the phase of the integrand separates into a factor
per in-plane axis, so one face costs ``directions x points`` operations instead of a loop over
directions.

A conducting wall that the structure stands on (a ground plane, written as a ``pec`` boundary) is
handled by image theory: the face on the wall is left out, and the field of the mirrored currents
is added. The same holds for a ``pmc`` wall with the opposite sign. The origin of the far field
has to lie on every such wall.

Conventions: fields are phasors with the time dependence ``exp(-i w t)`` (that of the field data
of a run), lengths are in metres, and angles follow the physics convention, ``theta`` from the
+z axis and ``phi`` from the +x axis towards +y.
"""

from __future__ import annotations

import numpy as np

__all__ = ["ETA0", "Pattern", "angles", "beamwidth", "from_data", "mirror", "pattern",
           "summary", "transform", "trapezoid_weights"]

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
            ``{"u": array, "v": array}`` of shape ``(len(u), len(v))``, in V/m and A/m.
        freq: Frequency in Hz.
        theta, phi: Directions, in radians; the result is on their outer grid.
        origin: The point the phase of the far field refers to.

    Returns:
        ``(e_theta, e_phi)``, each of shape ``(len(theta), len(phi))``: the far electric field
        times the distance, with the factor ``exp(i k r)`` left out, in volts.
    """
    k = 2.0 * np.pi * freq / C0
    th, ph = np.meshgrid(np.asarray(theta, dtype=float), np.asarray(phi, dtype=float),
                         indexing="ij")
    st, ct, sp, cp = np.sin(th), np.cos(th), np.sin(ph), np.cos(ph)
    direction = np.stack([st * cp, st * sp, ct]).reshape(3, -1)          # (3, ndir)
    n_vec = np.zeros((3, direction.shape[1]), dtype=np.complex128)
    l_vec = np.zeros_like(n_vec)
    for face in faces:
        a = int(face["axis"])
        b, c = CYCLIC[a]
        s = float(face["sign"])
        u = np.asarray(face["u"], dtype=float) - origin[b]
        v = np.asarray(face["v"], dtype=float) - origin[c]
        (u_lo, u_hi), (v_lo, v_hi) = face["bounds"]
        wu = trapezoid_weights(u, u_lo - origin[b], u_hi - origin[b])
        wv = trapezoid_weights(v, v_lo - origin[c], v_hi - origin[c])
        pu = wu[None, :] * np.exp(-1j * k * np.outer(direction[b], u))   # (ndir, nu)
        pv = wv[None, :] * np.exp(-1j * k * np.outer(direction[c], v))   # (ndir, nv)
        lead = np.exp(-1j * k * direction[a] * (float(face["position"]) - origin[a]))

        def integral(f, pu=pu, pv=pv, lead=lead):
            return lead * np.einsum("dv,dv->d", pu @ np.asarray(f, dtype=np.complex128), pv)

        # J = n x H and M = -n x E for the outward normal n = s * (unit vector of the axis)
        n_vec[b] += -s * integral(face["h"]["v"])
        n_vec[c] += s * integral(face["h"]["u"])
        l_vec[b] += s * integral(face["e"]["v"])
        l_vec[c] += -s * integral(face["e"]["u"])
    st, ct, sp, cp = (x.ravel() for x in (st, ct, sp, cp))

    def spherical(vec):
        along_theta = vec[0] * ct * cp + vec[1] * ct * sp - vec[2] * st
        along_phi = -vec[0] * sp + vec[1] * cp
        return along_theta, along_phi

    n_theta, n_phi = spherical(n_vec)
    l_theta, l_phi = spherical(l_vec)
    factor = 1j * k / (4.0 * np.pi)
    e_theta = factor * (l_phi + ETA0 * n_theta)
    e_phi = -factor * (l_theta - ETA0 * n_phi)
    return e_theta.reshape(th.shape), e_phi.reshape(th.shape)


def mirror(e_theta: np.ndarray, e_phi: np.ndarray, axis: int, side: int, kind: str = "pec"
           ) -> tuple[np.ndarray, np.ndarray]:
    """Add the field of the images in a conducting wall through the origin.

    Args:
        e_theta, e_phi: A far field on the grid of :func:`angles`, the last two axes being
            ``theta`` and ``phi``.
        axis: The axis the wall is normal to.
        side: -1 when the structure lies on the positive side of the wall (the wall is the low
            boundary of the domain), +1 when it lies on the negative side.
        kind: ``"pec"`` or ``"pmc"``.

    Returns:
        The total field; it is zero in the half space behind the wall.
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
    keep = (front * (-side) > 1e-12).astype(float)
    edge = (np.abs(front) <= 1e-12).astype(float)        # directions along the wall itself
    mask = keep + edge
    return (e_theta + img_theta) * mask, (e_phi + img_phi) * mask


class Pattern:
    """A far field on the grid of :func:`angles` and the quantities that follow from it.

    Attributes:
        theta, phi: The directions, in radians.
        e_theta, e_phi: The far electric field times the distance, in volts.
        intensity: Radiation intensity in watts per steradian, ``(|E_theta|^2 + |E_phi|^2) /
            (2 eta0)``.
        radiated_power: Its integral over all directions, in watts.
    """

    def __init__(self, theta, phi, e_theta, e_phi, walls=()) -> None:
        self.theta, self.phi = np.asarray(theta), np.asarray(phi)
        self.e_theta, self.e_phi = np.asarray(e_theta), np.asarray(e_phi)
        self.intensity = (np.abs(self.e_theta) ** 2 + np.abs(self.e_phi) ** 2) / (2.0 * ETA0)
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


def beamwidth(angle_deg: np.ndarray, values: np.ndarray, level: float = 0.5) -> float | None:
    """Width in degrees of the lobe around the maximum of a cut, between the points where it has
    fallen to ``level`` times the maximum; None when it does not fall that far on both sides."""
    k = int(np.argmax(values))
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


def pattern(faces: list, freq: float, origin=(0.0, 0.0, 0.0), walls=(), step_deg: float = 3.0
            ) -> Pattern:
    """The radiation pattern of the currents on ``faces`` at one frequency.

    Args:
        walls: Conducting walls through ``origin`` that the structure stands on, as
            ``(axis, side, kind)`` with the meanings of :func:`mirror`; at most one per axis.
    """
    theta, phi = angles(step_deg)
    e_theta, e_phi = transform(faces, freq, theta, phi, origin)
    for axis, side, kind in walls:
        e_theta, e_phi = mirror(e_theta, e_phi, axis, side, kind)
    return Pattern(theta, phi, e_theta, e_phi, walls)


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
        data: The ``td.SimulationData`` of the run.
        record: The record of the monitor in ``Built.far_fields`` (see :mod:`openem.spec`).
    """
    um = 1e-6
    low, high = (np.asarray(record[key], dtype=float) * um for key in ("low", "high"))
    names = "xyz"
    loaded = []
    for axis, sign, monitor in record["faces"]:
        fd = data[monitor]
        b, c = CYCLIC[axis]

        def part(letter, a, fd=fd, axis=axis, b=b, c=c):
            arr = getattr(fd, letter + names[a]).isel({names[axis]: 0})
            return np.asarray(arr.transpose(names[b], names[c], "f").values) / um   # per um -> per m

        first = getattr(fd, "E" + names[b])
        loaded.append({
            "axis": axis, "sign": sign, "position": float((low if sign < 0 else high)[axis]),
            "u": np.asarray(first.coords[names[b]].values, dtype=float) * um,
            "v": np.asarray(first.coords[names[c]].values, dtype=float) * um,
            "bounds": ((low[b], high[b]), (low[c], high[c])),
            "e": (part("E", b), part("E", c)), "h": (part("H", b), part("H", c))})
    return [[{**face, "e": {"u": face["e"][0][..., n], "v": face["e"][1][..., n]},
              "h": {"u": face["h"][0][..., n], "v": face["h"][1][..., n]}} for face in loaded]
            for n in range(len(record["freqs"]))]


def from_data(data, record: dict, step_deg: float = 3.0) -> list:
    """One :class:`Pattern` per frequency of a ``far_field`` monitor of a description.

    Args:
        data: The ``td.SimulationData`` of the run.
        record: The record of the monitor in ``Built.far_fields`` (see :mod:`openem.spec`).
    """
    origin = np.asarray(record["origin"], dtype=float) * 1e-6
    walls = [tuple(w) for w in record["walls"]]
    return [pattern(faces, freq, origin, walls, step_deg)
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
