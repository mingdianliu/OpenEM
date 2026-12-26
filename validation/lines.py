# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Transmission-line quantities: the closed forms for a microstrip line, and the extraction of
the propagation constant and the characteristic impedance from the simulated field.

The extraction uses the voltage between ground and strip and the current on the strip at many
cross sections along the line, both taken from the field where the solver holds it:

- the voltage is the line integral of the vertical electric field under the middle of the strip;
- the current is the circulation of the magnetic field around the strip (Ampere's law).

A standing wave is allowed. The voltage is fitted with a forward and a backward wave,
``V(y) = A exp(-g y) + B exp(+g y)``, which gives the propagation constant ``g``; the current is
then ``(A exp(-g y) - B exp(+g y)) / Z0``, which gives the characteristic impedance ``Z0``.
Neither the ports nor their mismatch enter the result.
"""

from __future__ import annotations

import math

import numpy as np

C0 = 299_792_458.0
ETA0 = 376.730313668


def hammerstad_jensen(width: float, thickness: float, permittivity: float) -> tuple[float, float]:
    """Static characteristic impedance (ohms) and effective permittivity of a microstrip line with
    a strip of zero thickness (E. Hammerstad and O. Jensen, IEEE MTT-S Digest, 1980, p. 407).
    The stated accuracy is 0.01 % for the impedance in air and 0.2 % for the permittivity."""
    u = width / thickness
    er = permittivity

    def z01(u):
        f = 6.0 + (2.0 * np.pi - 6.0) * np.exp(-(30.666 / u) ** 0.7528)
        return ETA0 / (2.0 * np.pi) * np.log(f / u + np.sqrt(1.0 + (2.0 / u) ** 2))

    a = (1.0 + np.log((u ** 4 + (u / 52.0) ** 2) / (u ** 4 + 0.432)) / 49.0
         + np.log(1.0 + (u / 18.1) ** 3) / 18.7)
    b = 0.564 * ((er - 0.9) / (er + 3.0)) ** 0.053
    eeff = (er + 1.0) / 2.0 + (er - 1.0) / 2.0 * (1.0 + 10.0 / u) ** (-a * b)
    return float(z01(u) / np.sqrt(eeff)), float(eeff)


def kirschning_jansen(freq, width: float, thickness: float, permittivity: float) -> np.ndarray:
    """Effective permittivity against frequency (M. Kirschning and R. H. Jansen, Electron. Lett.
    18, 272, 1982). ``freq`` in Hz, lengths in metres."""
    u = width / thickness
    er = permittivity
    e0 = hammerstad_jensen(width, thickness, permittivity)[1]
    fn = np.asarray(freq, dtype=float) * 1e-9 * thickness * 1e3            # GHz mm
    p1 = 0.27488 + (0.6315 + 0.525 / (1.0 + 0.0157 * fn) ** 20) * u - 0.065683 * np.exp(-8.7513 * u)
    p2 = 0.33622 * (1.0 - np.exp(-0.03442 * er))
    p3 = 0.0363 * np.exp(-4.6 * u) * (1.0 - np.exp(-(fn / 38.7) ** 4.97))
    p4 = 1.0 + 2.751 * (1.0 - np.exp(-(er / 15.916) ** 8))
    p = p1 * p2 * ((0.1844 + p3 * p4) * fn) ** 1.5763
    return er - (er - e0) / (1.0 + p)


def coupled_kirschning_jansen(width: float, gap: float, thickness: float,
                              permittivity: float) -> dict:
    """Static even- and odd-mode impedance (ohms, per line) and effective permittivity of two
    equal microstrip lines side by side (M. Kirschning and R. H. Jansen, IEEE Trans. MTT 32, 83,
    1984). The stated accuracy is about 1 % for 0.1 <= w/h <= 10 and 0.1 <= s/h <= 10."""
    u, g, er = width / thickness, gap / thickness, permittivity
    z0, e0 = hammerstad_jensen(width, thickness, permittivity)
    v = u * (20.0 + g * g) / (10.0 + g * g) + g * np.exp(-g)
    a = (1.0 + np.log((v ** 4 + (v / 52.0) ** 2) / (v ** 4 + 0.432)) / 49.0
         + np.log(1.0 + (v / 18.1) ** 3) / 18.7)
    b = 0.564 * ((er - 0.9) / (er + 3.0)) ** 0.053
    e_even = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (1.0 + 10.0 / v) ** (-a * b)
    a_o = 0.7287 * (e0 - 0.5 * (er + 1.0)) * (1.0 - np.exp(-0.179 * u))
    b_o = 0.747 * er / (0.15 + er)
    c_o = b_o - (b_o - 0.207) * np.exp(-0.414 * u)
    d_o = 0.593 + 0.694 * np.exp(-0.562 * u)
    e_odd = (0.5 * (er + 1.0) + a_o - e0) * np.exp(-c_o * g ** d_o) + e0
    q1 = 0.8695 * u ** 0.194
    q2 = 1.0 + 0.7519 * g + 0.189 * g ** 2.31
    q3 = (0.1975 + (16.6 + (8.4 / g) ** 6) ** -0.387
          + np.log(g ** 10 / (1.0 + (g / 3.4) ** 10)) / 241.0)
    q4 = 2.0 * q1 / (q2 * (np.exp(-g) * u ** q3 + (2.0 - np.exp(-g)) * u ** -q3))
    z_even = z0 * np.sqrt(e0 / e_even) / (1.0 - z0 / ETA0 * np.sqrt(e0) * q4)
    q5 = 1.794 + 1.14 * np.log(1.0 + 0.638 / (g + 0.517 * g ** 2.43))
    q6 = (0.2305 + np.log(g ** 10 / (1.0 + (g / 5.8) ** 10)) / 281.3
          + np.log(1.0 + 0.598 * g ** 1.154) / 5.1)
    q7 = (10.0 + 190.0 * g * g) / (1.0 + 82.3 * g ** 3)
    q8 = np.exp(-6.5 - 0.95 * np.log(g) - (g / 0.15) ** 5)
    q9 = np.log(q7) * (q8 + 1.0 / 16.5)
    q10 = (q2 * q4 - q5 * np.exp(np.log(u) * q6 * u ** -q9)) / q2
    z_odd = z0 * np.sqrt(e0 / e_odd) / (1.0 - z0 / ETA0 * np.sqrt(e0) * q10)
    return {"z_even": float(z_even), "z_odd": float(z_odd), "e_even": float(e_even),
            "e_odd": float(e_odd)}


def _axis(marks: list, cells: list, grow: float = 1.15) -> np.ndarray:
    """Grid nodes of one axis: ``cells[n]`` equal cells between ``marks[n]`` and ``marks[n+1]``;
    the last stretch starts with the cell before it and grows by ``grow`` per cell."""
    x = [np.linspace(a, b, n + 1)[:-1] for a, b, n in zip(marks[:-2], marks[1:-1], cells)]
    x = list(np.concatenate(x)) + [marks[-2]]
    step = x[-1] - x[-2]
    while x[-1] < marks[-1]:
        step *= grow
        x.append(x[-1] + step)
    return np.asarray(x)


def coupled_static(width: float, gap: float, thickness: float, permittivity: float,
                   level: int = 8, far: float = 60.0) -> dict:
    """The same four quantities from the static field of the cross section: Laplace's equation
    by finite differences on a grid that carries a node on every edge of the strips, solved on
    two grids and extrapolated to zero cell size (the error falls with the first power of the
    cell size because of the field singularity at the strip edges).

    A reference of its own kind for the closed form above: no fitted coefficients, and an error
    that the two grids let one estimate (``spread``, the relative change of the last
    refinement).

    Args:
        level: The finer grid has ``4 * level`` cells across half the gap and across the board,
            and cells of the same size across the strip.
        far: Distance of the grounded outer walls, in board thicknesses.
    """
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl

    def capacitances(n: int) -> np.ndarray:
        half = 0.5 * gap
        n_w = max(int(round(width / half * n)), 2 * n)
        x = _axis([0.0, half, half + width, half + width + far * thickness], [n, n_w])
        z = _axis([0.0, thickness, far * thickness], [n])
        nx, nz = x.size, z.size
        dx, dz = np.diff(x), np.diff(z)
        strip = np.zeros((nx, nz), dtype=bool)
        strip[n:n + n_w + 1, n] = True
        out = []
        for mode in ("even", "odd"):
            for eps_board in (permittivity, 1.0):
                eps = np.where(np.arange(nz - 1) < n, eps_board, 1.0)[None, :] * np.ones((nx - 1, 1))
                # an edge between two nodes carries the two cells beside it
                wx = np.zeros((nx - 1, nz))
                wx[:, :-1] += 0.5 * eps * dz[None, :] / dx[:, None]
                wx[:, 1:] += 0.5 * eps * dz[None, :] / dx[:, None]
                wz = np.zeros((nx, nz - 1))
                wz[:-1, :] += 0.5 * eps * dx[:, None] / dz[None, :]
                wz[1:, :] += 0.5 * eps * dx[:, None] / dz[None, :]
                fixed = strip.copy()
                fixed[:, 0] = fixed[:, -1] = fixed[-1, :] = True
                if mode == "odd":
                    fixed[0, :] = True              # an electric wall between the two strips
                number = -np.ones((nx, nz), dtype=np.int64)
                number[~fixed] = np.arange(np.count_nonzero(~fixed))
                value = strip.astype(float)
                rows, cols, vals = [], [], []
                rhs = np.zeros(np.count_nonzero(~fixed))
                for (a, b, w) in ((np.s_[:-1, :], np.s_[1:, :], wx), (np.s_[:, :-1], np.s_[:, 1:], wz)):
                    for p, q in ((a, b), (b, a)):
                        r, c, wgt = number[p].ravel(), number[q].ravel(), w.ravel()
                        free = r >= 0
                        rows.append(r[free])
                        cols.append(r[free])
                        vals.append(wgt[free])
                        both = free & (c >= 0)
                        rows.append(r[both])
                        cols.append(c[both])
                        vals.append(-wgt[both])
                        wall = free & (c < 0)
                        np.add.at(rhs, r[wall], wgt[wall] * value[q].ravel()[wall])
                matrix = sp.csc_matrix((np.concatenate(vals),
                                        (np.concatenate(rows), np.concatenate(cols))),
                                       shape=(rhs.size, rhs.size))
                phi = value.copy()
                phi[~fixed] = spl.spsolve(matrix, rhs)
                # the energy of the field is C V^2 / 2; with V = 1 this sum is C / eps0
                out.append(np.sum(wx * np.diff(phi, axis=0) ** 2)
                           + np.sum(wz * np.diff(phi, axis=1) ** 2))
        return np.asarray(out)

    def modes(c: np.ndarray) -> np.ndarray:
        return np.array([ETA0 / np.sqrt(c[0] * c[1]), ETA0 / np.sqrt(c[2] * c[3]),
                         c[0] / c[1], c[2] / c[3]])

    coarse, fine = capacitances(2 * level), capacitances(4 * level)
    limit = modes(2.0 * fine - coarse)
    spread = np.abs(modes(fine) / limit - 1.0)
    return {"z_even": float(limit[0]), "z_odd": float(limit[1]), "e_even": float(limit[2]),
            "e_odd": float(limit[3]), "spread": float(spread.max())}


def coplanar_closed_form(width: float, gap: float, thickness: float,
                         permittivity: float) -> tuple[float, float]:
    """Impedance and effective permittivity of a coplanar line over a ground plane after
    G. Ghione and C. Naldi, "Parameters of coplanar waveguides with lower ground plane"
    (1983): the capacitances of the half space above the line and of the board under it, each
    by conformal mapping as if no field passed through the two gaps. The sheets beside the
    strip have no end there. The paper writes 60 pi for half the impedance of free space, which
    is 0.07 % more; the exact value is used here."""
    from scipy.special import ellipk

    def ratio(k: float) -> float:
        return float(ellipk(k * k) / ellipk(1.0 - k * k))          # K(k) / K(k')

    a, b = 0.5 * width, 0.5 * width + gap
    above = ratio(a / b)
    under = ratio(math.tanh(0.5 * math.pi * a / thickness)
                  / math.tanh(0.5 * math.pi * b / thickness))
    eeff = (above + permittivity * under) / (above + under)
    return 0.5 * ETA0 / (math.sqrt(eeff) * (above + under)), eeff


def coplanar_static(width: float, gap: float, thickness: float, permittivity: float,
                    side: float, level: int = 8, far: float = 60.0) -> dict:
    """Impedance and effective permittivity of a coplanar line over a ground plane, from the
    static field of the cross section: a strip between two sheets on the same face of the
    board, ``gap`` away from it, which reach ``side`` further to conducting walls that join them
    to the ground plane under the board. ``bottom`` is the part of the return current that
    flows in the ground plane; the rest flows in the two sheets.

    Laplace's equation by finite differences as in :func:`coupled_static`, on lines that crowd
    towards the edges of the strip and of the sheets, solved on two grids and extrapolated to
    zero cell size; ``spread`` is the relative change of the last refinement.

    Args:
        level: The smallest cell of the finer grid is the gap over ``32 * level``.
        far: Height of the grounded lid over the line, in board thicknesses.
    """
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl

    from validation.conductors import _lines

    a, b = 0.5 * width, 0.5 * width + gap
    mid = 0.5 * (a + b)

    def capacitances(first: float) -> np.ndarray:
        # half of the cross section: x = 0 is the middle of the strip
        x = np.concatenate([_lines(a, 0.0, first)[::-1], _lines(a, mid, first)[1:],
                            _lines(b, mid, first)[-2::-1], _lines(b, b + side, first)[1:]])
        z = np.concatenate([_lines(thickness, 0.0, first)[::-1],
                            _lines(thickness, far * thickness, first)[1:]])
        nx, nz = x.size, z.size
        dx, dz = np.diff(x), np.diff(z)
        level_z = int(np.argmin(np.abs(z - thickness)))
        plane = np.arange(nz) == level_z
        strip = np.outer(x <= a * (1 + 1e-9), plane)
        fixed = strip | np.outer(x >= b * (1 - 1e-9), plane)
        fixed[:, 0] = fixed[:, -1] = fixed[-1, :] = True
        number = -np.ones((nx, nz), dtype=np.int64)
        number[~fixed] = np.arange(np.count_nonzero(~fixed))
        value = strip.astype(float)
        out = []
        for eps_board in (permittivity, 1.0):
            eps = np.where(np.arange(nz - 1) < level_z, eps_board, 1.0)[None, :] * np.ones(
                (nx - 1, 1))
            # an edge between two nodes carries the two cells beside it
            wx = np.zeros((nx - 1, nz))
            wx[:, :-1] += 0.5 * eps * dz[None, :] / dx[:, None]
            wx[:, 1:] += 0.5 * eps * dz[None, :] / dx[:, None]
            wz = np.zeros((nx, nz - 1))
            wz[:-1, :] += 0.5 * eps * dx[:, None] / dz[None, :]
            wz[1:, :] += 0.5 * eps * dx[:, None] / dz[None, :]
            rows, cols, vals = [], [], []
            rhs = np.zeros(np.count_nonzero(~fixed))
            for lo, up, w in ((np.s_[:-1, :], np.s_[1:, :], wx), (np.s_[:, :-1], np.s_[:, 1:], wz)):
                for p, q in ((lo, up), (up, lo)):
                    r, c, wgt = number[p].ravel(), number[q].ravel(), w.ravel()
                    free = r >= 0
                    both, wall = free & (c >= 0), free & (c < 0)
                    rows += [r[free], r[both]]
                    cols += [r[free], c[both]]
                    vals += [wgt[free], -wgt[both]]
                    np.add.at(rhs, r[wall], wgt[wall] * value[q].ravel()[wall])
            matrix = sp.csc_matrix((np.concatenate(vals),
                                    (np.concatenate(rows), np.concatenate(cols))),
                                   shape=(rhs.size, rhs.size))
            phi = value.copy()
            phi[~fixed] = spl.spsolve(matrix, rhs)
            # the energy of half the field is C V^2 / 4; with V = 1 twice this sum is C / eps0.
            # The second number is the charge that the ground plane holds.
            out += [2.0 * (np.sum(wx * np.diff(phi, axis=0) ** 2)
                           + np.sum(wz * np.diff(phi, axis=1) ** 2)),
                    2.0 * np.sum(wz[:, 0] * phi[:, 1])]
        return np.asarray(out)

    def line(c: np.ndarray) -> np.ndarray:
        return np.array([ETA0 / np.sqrt(c[0] * c[2]), c[0] / c[2], c[3] / c[2]])

    coarse, fine = capacitances(gap / (16 * level)), capacitances(gap / (32 * level))
    limit = line(2.0 * fine - coarse)
    spread = np.abs(line(fine) / limit - 1.0)
    return {"z0": float(limit[0]), "eeff": float(limit[1]), "bottom": float(limit[2]),
            "spread": float(spread.max())}


def stripline_closed_form(width: float, thickness: float, permittivity: float) -> float:
    """Impedance of a strip without thickness in the middle between two planes that are
    ``2 * thickness`` apart, in a board without end (S. B. Cohn, 1954). The mapping is exact."""
    from scipy.special import ellipk

    k = math.tanh(0.25 * math.pi * width / thickness)
    return float(0.25 * ETA0 / math.sqrt(permittivity) * ellipk(1.0 - k * k) / ellipk(k * k))


def stripline_static(width: float, thickness: float, permittivity: float, side: float,
                     grow: float = 1.05) -> dict:
    """Impedance and effective permittivity of a stripline with conducting walls ``side``
    beside its strip, which join the two planes. The board fills the box, so the wave has no
    field along the line: its effective permittivity is that of the board, and its impedance
    that of the same box in air over the square root of it.

    The static field as in :func:`validation.conductors.static_loss`, on lines that crowd
    towards the two edges of the strip and whose cells grow by ``grow`` from one to the next.
    With the walls far away the result is 0.01 % under the closed form."""
    from validation.conductors import _lines, static_loss

    half, first = 0.5 * width, 1e-5 * width
    right = np.concatenate([_lines(half, 0.0, first, grow)[::-1],
                            _lines(half, half + side, first, grow)[1:]])
    x = np.concatenate([-right[:0:-1], right])
    z = np.concatenate([_lines(thickness, 0.0, first, grow)[::-1],
                        _lines(thickness, 2 * thickness, first, grow)[1:]])
    level = int(np.argmin(np.abs(z - thickness)))
    strip = np.outer(np.abs(x) <= half * (1 + 1e-9), np.arange(z.size) == level)
    in_air = static_loss(x, z, strip)[2]
    return {"z0": float(in_air / math.sqrt(permittivity)), "eeff": float(permittivity)}


def coupled_s_params(freq, length: float, modes: dict, z0: float = 50.0) -> dict:
    """S-parameters of a section of two coupled lines between four ports of impedance ``z0``,
    from the even and the odd mode (each a transmission line of its own): reflection ``s11``,
    through ``s21``, near-end coupling ``s31`` and far-end coupling ``s41`` for a wave entering
    at port 1. ``freq`` in Hz, ``length`` in metres."""
    k0 = 2.0 * np.pi * np.asarray(freq, dtype=float) / C0
    part = {}
    for name in ("even", "odd"):
        zc = modes[f"z_{name}"] / z0
        theta = k0 * np.sqrt(modes[f"e_{name}"]) * length
        den = 2.0 * np.cos(theta) + 1j * (zc + 1.0 / zc) * np.sin(theta)
        part[name] = (1j * (zc - 1.0 / zc) * np.sin(theta) / den, 2.0 / den)
    (re, te), (ro, to) = part["even"], part["odd"]
    return {"s11": 0.5 * (re + ro), "s21": 0.5 * (te + to), "s31": 0.5 * (re - ro),
            "s41": 0.5 * (te - to)}


def dielectric_attenuation(freq, permittivity: float, eeff, loss_tangent: float) -> np.ndarray:
    """Attenuation constant from the loss of the board, in nepers per metre."""
    k0 = 2.0 * np.pi * np.asarray(freq, dtype=float) / C0
    eeff = np.asarray(eeff, dtype=float)
    return (k0 * permittivity * (eeff - 1.0) * loss_tangent
            / (2.0 * np.sqrt(eeff) * (permittivity - 1.0)))


def voltage_current(field, x_strip: tuple, z_ground: float, z_strip: float, x_loop=None):
    """Voltage and current along a strip that runs along y, from field data that were recorded
    without colocation (every component where the solver holds it).

    Args:
        field: A ``td.FieldData`` with Ez, Hx and Hz over a box that contains the cross
            section, with coordinates in micrometres.
        x_strip: ``(x_low, x_high)`` of the strip.
        z_ground, z_strip: Heights of the ground and of the strip.
        x_loop: ``(x_low, x_high)`` of the two upright sides of the loop that the current is
            taken around. By default they stand half a board thickness (and at least a quarter
            of the strip width) away from the strip; next to another strip a side has to stand
            in the gap between the two.

    Returns:
        ``(y_v, v, y_i, i)`` with ``v`` of shape (ny_v, nf) in volts per unit source and ``i`` of
        shape (ny_i, nf); the positions are in micrometres. The current is counted along +y.
    """
    ez, hx, hz = field.Ez, field.Hx, field.Hz
    # voltage: minus the integral of Ez from the ground up to the strip, under its middle
    x_mid = 0.5 * (x_strip[0] + x_strip[1])
    xs = np.asarray(ez.coords["x"].values)
    zs = np.asarray(ez.coords["z"].values)
    i_mid = int(np.argmin(np.abs(xs - x_mid)))
    inside = np.where((zs > z_ground) & (zs < z_strip))[0]
    edges = _edges(zs, inside, z_ground, z_strip)
    dz = np.diff(edges)
    e = np.asarray(ez.values)[i_mid][:, inside, :]                    # (ny, nz, nf)
    v = -np.einsum("jkf,k->jf", e, dz)                                # field in V/um, dz in um
    y_v = np.asarray(ez.coords["y"].values)

    # current: the circulation of H around the strip on the lines of the magnetic field that lie
    # nearest to a rectangle one board half-thickness away from the strip
    gap = z_strip - z_ground
    hx_z = np.asarray(hx.coords["z"].values)
    hx_x = np.asarray(hx.coords["x"].values)
    hz_z = np.asarray(hz.coords["z"].values)
    hz_x = np.asarray(hz.coords["x"].values)
    k_lo = int(np.argmin(np.abs(hx_z - (z_strip - 0.5 * gap))))
    k_hi = int(np.argmin(np.abs(hx_z - (z_strip + 0.5 * gap))))
    width = x_strip[1] - x_strip[0]
    if x_loop is None:
        x_loop = (x_strip[0] - max(0.5 * gap, 0.25 * width),
                  x_strip[1] + max(0.5 * gap, 0.25 * width))
    i_lo = int(np.argmin(np.abs(hz_x - x_loop[0])))
    i_hi = int(np.argmin(np.abs(hz_x - x_loop[1])))
    # Hx sits between the Hz lines along x, Hz between the Hx lines along z
    xs_in = np.where((hx_x > hz_x[i_lo]) & (hx_x < hz_x[i_hi]))[0]
    zs_in = np.where((hz_z > hx_z[k_lo]) & (hz_z < hx_z[k_hi]))[0]
    dx = np.diff(_edges(hx_x, xs_in, hz_x[i_lo], hz_x[i_hi]))
    dzl = np.diff(_edges(hz_z, zs_in, hx_z[k_lo], hx_z[k_hi]))
    hxv = np.asarray(hx.values)
    hzv = np.asarray(hz.values)
    below = np.einsum("ijf,i->jf", hxv[xs_in][:, :, k_lo, :], dx)
    above = np.einsum("ijf,i->jf", hxv[xs_in][:, :, k_hi, :], dx)
    right = np.einsum("jkf,k->jf", hzv[i_hi][:, zs_in, :], dzl)
    left = np.einsum("jkf,k->jf", hzv[i_lo][:, zs_in, :], dzl)
    # right-handed about +y: +z on the low-x side, +x on the upper side, -z on the high-x side,
    # -x on the lower side
    cur = (left + above - right - below)
    y_i = np.asarray(hx.coords["y"].values)
    return y_v, v, y_i, cur


def _edges(points: np.ndarray, pick: np.ndarray, low: float, high: float) -> np.ndarray:
    """The ends of the intervals that the picked sample points stand for, between low and high."""
    p = points[pick]
    mid = 0.5 * (p[1:] + p[:-1])
    return np.concatenate([[low], mid, [high]])


def fit_line(y_v, v, y_i, cur, guess: complex) -> dict:
    """Propagation constant and characteristic impedance at one frequency.

    Args:
        y_v, v: Positions (metres) and complex voltages, as phasors of exp(-i w t).
        y_i, cur: Positions (metres) and complex currents, counted along +y.
        guess: A first value of the propagation constant ``alpha + j beta`` in 1/m.

    Returns:
        ``{"gamma", "z0", "forward", "backward", "residual"}``; ``residual`` is the relative
        misfit of the voltage.
    """
    from scipy.optimize import least_squares

    # field data use exp(-i w t); the line equations here are written for exp(+j w t), in which
    # a wave towards +y is exp(-g y)
    y_v = np.asarray(y_v, dtype=float)
    v = np.conj(np.asarray(v, dtype=complex))
    cur = np.conj(np.asarray(cur, dtype=complex))
    scale = float(np.max(np.abs(v))) or 1.0

    def waves(g):
        basis = np.stack([np.exp(-g * y_v), np.exp(g * y_v)], axis=1)
        coef, *_ = np.linalg.lstsq(basis, v, rcond=None)
        return coef, basis @ coef - v

    def cost(p):
        r = waves(p[0] + 1j * p[1])[1] / scale
        return np.concatenate([r.real, r.imag])

    best = None
    for factor in (1.0, 0.9, 1.1):
        fit = least_squares(cost, [guess.real, guess.imag * factor], x_scale=[1.0, abs(guess.imag)])
        if best is None or fit.cost < best.cost:
            best = fit
    g = best.x[0] + 1j * best.x[1]
    if g.imag < 0:
        g = -g
    (a, b), res = waves(g)
    y_i = np.asarray(y_i, dtype=float)
    wave = a * np.exp(-g * y_i) - b * np.exp(g * y_i)
    z0 = np.vdot(cur, wave) / np.vdot(cur, cur)
    return {"gamma": g, "z0": z0, "forward": a, "backward": b,
            "residual": float(np.linalg.norm(res) / np.linalg.norm(v))}
