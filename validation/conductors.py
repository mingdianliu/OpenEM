# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Conductors with a finite conductivity: two models whose loss has a closed form, and the
loss of a strip over a ground plane from the static field of its cross section.

A rectangular waveguide and a rectangular cavity, each an air box in a block of metal. Their
walls lie on grid planes and have no free rim, so the loss follows from the surface resistance
of the walls and the fields of one mode alone: the perturbation formulas of the textbooks (for
example D. M. Pozar, Microwave Engineering, 4th ed., sections 3.3 and 6.3). A cylindrical
cavity has the same kind of closed form and a side wall that the grid draws in steps.

A strip has a rim, where the current crowds. :func:`static_loss` integrates the squared surface
current of a cross section, for the strip without thickness on the grid of a run and for a
strip of rectangular section on a grid that resolves its corners.

Over a band the surface resistance of a metal grows as the square root of the frequency, and
its surface impedance has a reactance of the same size. A strip of air between two plates of
metal resonates where its length is a whole number of half waves, and each of these modes
measures the surface impedance of the plates at one frequency (:func:`plate_resonance`).

The closed forms take metres and hertz, the descriptions are in millimetres and gigahertz.
"""

from __future__ import annotations

import math

import numpy as np

from validation import boards

C0 = 299_792_458.0
MU0 = 4e-7 * math.pi
ETA0 = MU0 * C0
WALL = 2.0            # mm of metal between the air and the wall of the domain
BIG = 1000.0          # mm; larger than any domain here
DECAY = 1e-10         # the cavity runs until the energy of its mode has fallen this far
P01 = 2.404825557695773   # the first zero of the Bessel function J0
P11 = 1.8411837813406593  # the first zero of the derivative of the Bessel function J1


# ----------------------------------------------------------------------------------------------
# closed forms
# ----------------------------------------------------------------------------------------------

def surface_resistance(conductivity: float, freq):
    """Surface resistance of a good conductor in ohm per square, ``sqrt(pi f mu0 / sigma)``."""
    return np.sqrt(np.pi * np.asarray(freq, dtype=np.float64) * MU0 / conductivity)


def plate_impedance(freq, conductivity: float, f_lo: float, f_hi: float,
                    loss: str = "narrowband") -> np.ndarray:
    """The surface impedance of a metal in ohm per square in the model ``loss`` of a
    description, at the frequencies ``freq`` (Hz, may be complex): the surface resistance of
    the middle of the band and no reactance, or ``sqrt(j w mu0 / sigma)``, which is the surface
    resistance of every frequency with a reactance of the same size."""
    freq = np.atleast_1d(np.asarray(freq))
    if loss == "wideband":
        return np.sqrt(2j * np.pi * freq * MU0 / conductivity)
    return np.full(freq.shape, surface_resistance(conductivity, 0.5 * (f_lo + f_hi)),
                   dtype=np.complex128)


def plate_resonance(mode: int, length: float, height: float, conductivity: float, f_lo: float,
                    f_hi: float, loss: str = "narrowband") -> tuple[float, float]:
    """Frequency (Hz) and quality factor of mode ``mode`` of the air between two plates of metal
    ``height`` apart, ``length`` long between perfectly conducting end walls, in the model
    ``loss``.

    The field between the plates is uniform across the gap, and the field inside the two plates
    adds its flux to that of the gap: with the surface impedance ``Zs`` the wave travels as in a
    medium of the permeability ``mu0 (1 + 2 Zs / (j w mu0 h))``. (That is the plane-wave mode of
    two impedance walls for a gap much smaller than the wavelength over ``sqrt(Zs / eta0)``,
    which leaves 1e-4 here.) Mode ``m`` is the complex frequency ``f`` with

        f * sqrt(1 + Zs(f) / (j pi f mu0 h)) = m c / (2 a)

    Its real part is the resonance and ``Re f / (2 Im f)`` the quality factor: for a small loss
    ``pi f mu0 h / Rs``, the gap over the skin depth, while the reactance lowers the resonance
    by one part in twice that.
    """
    f = complex(mode * C0 / (2.0 * length))
    for _ in range(60):
        zs = plate_impedance(f, conductivity, f_lo, f_hi, loss)[0]
        f = mode * C0 / (2.0 * length * np.sqrt(1.0 + zs / (1j * np.pi * f * MU0 * height)))
    return float(f.real), float(f.real / (2.0 * abs(f.imag)))


def guide_attenuation(freq, a: float, b: float, rs) -> np.ndarray:
    """Attenuation of the TE10 mode of an air-filled rectangular waveguide in nepers per metre:
    the power lost in the four walls over twice the power carried.

    Args:
        freq: Frequencies above the cut-off ``c / (2 a)``.
        a, b: The wide and the narrow side.
        rs: The surface resistance of the walls, a number or one per frequency.
    """
    k = 2 * np.pi * np.asarray(freq, dtype=np.float64) / C0
    beta = np.sqrt(k ** 2 - (np.pi / a) ** 2)
    return rs * (2 * b * np.pi ** 2 + a ** 3 * k ** 2) / (a ** 3 * b * beta * k * ETA0)


def coax_attenuation(inner: float, outer: float, rs) -> float:
    """Attenuation of the TEM wave of a coaxial air line in nepers per metre: the power lost on
    the rod of radius ``inner`` and on the wall of radius ``outer`` over twice the power
    carried. With one surface resistance it is the same at all frequencies."""
    return rs * (1 / inner + 1 / outer) / (2 * ETA0 * math.log(outer / inner))


def cavity_frequency(a: float, d: float) -> float:
    """Resonance of the TE101 mode of an air-filled box whose sides across the field are ``a``
    and ``d``."""
    return 0.5 * C0 * math.sqrt(1 / a ** 2 + 1 / d ** 2)


def cavity_q(a: float, b: float, d: float, rs: float) -> float:
    """Quality factor of that mode from the loss in the six walls; the field is along ``b``."""
    k = 2 * math.pi * cavity_frequency(a, d) / C0
    return ((k * a * d) ** 3 * b * ETA0
            / (2 * math.pi ** 2 * rs * (2 * a ** 3 * b + 2 * b * d ** 3 + a ** 3 * d + a * d ** 3)))


def strip_attenuation(rs: float, z0: float, width: float, crowding: bool = True) -> float:
    """Conductor attenuation of a microstrip line in nepers per metre, strip and ground plane
    together, after E. Hammerstad and O. Jensen, "Accurate models for microstrip computer-aided
    design" (1980): ``Rs / (Z0 w)`` times a factor for the distribution of the current,
    ``exp(-1.2 (Z0 / eta0)^0.7)``. The authors give it for a strip more than three skin depths
    thick. Without ``crowding`` the factor is left out: a current spread evenly over the width
    of the strip, on its lower face, and over the same width of the ground plane."""
    factor = math.exp(-1.2 * (z0 / ETA0) ** 0.7) if crowding else 1.0
    return factor * rs / (z0 * width)


# ----------------------------------------------------------------------------------------------
# a strip over a ground plane: the loss integral of the static field of the cross section
# ----------------------------------------------------------------------------------------------

def _lines(a: float, b: float, first: float, grow: float = 1.15) -> np.ndarray:
    """Lines from ``a`` to ``b`` whose cells grow by the factor ``grow`` away from ``a``; the
    first cell is ``first``."""
    out, d = [0.0], first
    while out[-1] + d < abs(b - a) - 0.5 * d:
        out.append(out[-1] + d)
        d *= grow
    return a + math.copysign(1.0, b - a) * np.array(out + [abs(b - a)])


def static_loss(x, z, strip, foil: float = 0.0, potential=None,
                count=None) -> tuple[float, float, float]:
    """Resistance per length of a strip and of its ground plane, each over the surface
    resistance (in 1 / the unit of the lines), and the impedance of the line in air.

    The currents of a line flow where the charges of the same conductors sit in air, so
    Laplace's equation gives them. ``x`` and ``z`` are the lines of a grid whose first line
    along z is the ground plane and whose other three sides are far away; ``strip`` marks the
    nodes of the strip. Every field value beside a conducting node counts with the length it
    stands for: that is the rule of the solver, and on a grid that resolves the surface it is
    the integral of the squared surface current.

    With ``foil``, the strip is one row of nodes that stands for a foil of that thickness, and
    its two rims lose what the solver makes them lose (:mod:`openem.scene.rim`): the field
    beyond a rim counts ``more`` times more, and the node on the rim has a resistance of its
    own for the current that ends on it.

    ``strip`` may mark several strips side by side, and ``potential`` then holds the potential
    of every node of them (1 on all of them without it). The results are those of the strips
    together, over the square of the current that the potentials weigh: two equal strips at 1
    and 1 are in their even mode, at 1 and -1 in their odd mode, and twice each result is that
    of one strip, with its half of the ground plane, over its own current. A rim is where a
    strip ends with a node beside it that conducts no more, so two strips that are one cell
    apart have no rims between them, as in the solver. ``count`` marks the nodes of ``strip``
    whose loss the first result is (all of them without it): with a strip at 1 and sheets at 0
    beside it, the strip alone or the sheets alone.
    """
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl

    x, z = np.asarray(x, dtype=np.float64), np.asarray(z, dtype=np.float64)
    dx, dz = np.diff(x), np.diff(z)
    wide = np.concatenate([[0.5 * dx[0]], 0.5 * (dx[:-1] + dx[1:]), [0.5 * dx[-1]]])
    high = np.concatenate([[0.5 * dz[0]], 0.5 * (dz[:-1] + dz[1:]), [0.5 * dz[-1]]])
    wx = high[None, :] / dx[:, None]               # the flux through an edge along x, per volt
    wz = wide[:, None] / dz[None, :]
    held = strip.copy()
    held[0, :] = held[-1, :] = held[:, 0] = held[:, -1] = True
    volts = strip.astype(np.float64) if potential is None else np.where(strip, potential, 0.0)
    number = np.full(strip.shape, -1)
    number[~held] = np.arange(np.count_nonzero(~held))
    rows, cols, vals, rhs = [], [], [], np.zeros(np.count_nonzero(~held))
    for low, up, weight in ((np.s_[:-1, :], np.s_[1:, :], wx), (np.s_[:, :-1], np.s_[:, 1:], wz)):
        for here, there in ((low, up), (up, low)):
            r, c, w = number[here].ravel(), number[there].ravel(), weight.ravel()
            free, both = r >= 0, (r >= 0) & (c >= 0)
            rows += [r[free], r[both]]
            cols += [r[free], c[both]]
            vals += [w[free], -w[both]]
            np.add.at(rhs, r[free & ~both], (w * volts[there].ravel())[free & ~both])
    matrix = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(rhs.size, rhs.size))
    phi = volts.copy()
    phi[~held] = spl.spsolve(matrix, rhs)
    ex2, ez2 = (np.diff(phi, axis=0) / dx[:, None]) ** 2, (np.diff(phi, axis=1) / dz[None, :]) ** 2
    charge = np.sum(wx * np.diff(phi, axis=0) ** 2) + np.sum(wz * np.diff(phi, axis=1) ** 2)
    ground = np.zeros_like(strip)
    ground[:, 0] = True

    def lost(metal) -> float:
        beside_z = metal[:, :-1].astype(float) + metal[:, 1:]
        beside_x = metal[:-1, :].astype(float) + metal[1:, :]
        return float((np.sum(beside_z * ez2 * wide[:, None])
                      + np.sum(beside_x * ex2 * high[None, :])) / charge ** 2)

    rims = 0.0
    if foil:
        from openem.grid import Axis
        from openem.scene import rim

        on, level = np.nonzero(strip.any(axis=1))[0], int(np.nonzero(strip.any(axis=0))[0][0])
        if np.count_nonzero(strip) != on.size:
            raise ValueError("a strip with rims of a foil is one row of nodes")
        axes = Axis(x, "PML", "PML"), Axis(z, "PML", "PML")
        ends = [(int(n), out) for n in on for out in (-1, 1)
                if 0 <= n + out < x.size and not strip[n + out, level]
                and (count is None or count[n, level])]
        for node, out in ends:
            more, edge = rim.rim_on_grid(*axes, node, level, out, foil)
            link = node if out > 0 else node - 1              # from the rim to the node beyond
            here = phi[node, level]
            current = (wx[link, level] * (here - phi[node + out, level])
                       + wz[node, level] * (here - phi[node, level + 1])
                       + wz[node, level - 1] * (here - phi[node, level - 1]))
            rims += more * dx[link] * ex2[link, level] * high[level] + edge * current ** 2
    counted = strip if count is None else count
    return lost(counted) + float(rims / charge ** 2), lost(ground), float(ETA0 / charge)


def strip_on_lines(x, z, width: float, height: float, far: float = 40.0,
                   foil: float = 0.0, block: float = 0.0) -> tuple:
    """:func:`static_loss` of a strip without thickness on the lines of a run: ``x`` across the
    strip, which is centred on 0, and ``z`` from the ground plane upwards, both continued with
    growing cells to walls ``far`` board thicknesses away. The strip takes the lines within its
    width, as it does in the solver, and with ``foil`` its rims lose as those of a foil of that
    thickness do there. With ``block`` the strip is a box that thick which stands on the plane
    at ``height`` and takes the lines within it: its faces lose, and nothing is added at its
    edges."""
    x, z = np.asarray(x, dtype=np.float64), np.asarray(z, dtype=np.float64)
    reach = max(far * height, 2 * abs(x[0]), 2 * abs(x[-1]), 2 * z[-1])
    x = np.concatenate([_lines(x[0], -reach, x[1] - x[0])[:0:-1], x,
                        _lines(x[-1], reach, x[-1] - x[-2])[1:]])
    z = np.concatenate([z, _lines(z[-1], reach, z[-1] - z[-2])[1:]])
    level = int(np.argmin(np.abs(z - height)))
    if abs(z[level] - height) > 1e-6 * height:
        raise ValueError("no grid line in the plane of the strip")
    rows = (z > z[level] - 1e-9 * height) & (z < height + block + 1e-9 * height)
    strip = np.outer(np.abs(x) <= 0.5 * width * (1 + 1e-9), rows)
    return static_loss(x, z, strip, foil)


def _pair(x, z, strip, mode: str, foil: float = 0.0) -> tuple:
    """:func:`static_loss` of two equal strips on the two sides of x = 0 in their mode "even"
    or "odd", for one strip with its half of the ground plane and the current of that strip."""
    sign = np.where(x < 0, -1.0, 1.0) if mode == "odd" else np.ones(x.size)
    both = static_loss(x, z, strip, foil, potential=np.outer(sign, np.ones(z.size)))
    return tuple(2.0 * v for v in both)


def pair_on_lines(x, z, width: float, gap: float, height: float, mode: str, far: float = 40.0,
                  foil: float = 0.0) -> tuple:
    """:func:`static_loss` of one of two equal strips without thickness on the lines of a run,
    in the mode "even" or "odd" of the pair: ``x`` across the pair, whose gap is centred on 0,
    and ``z`` from the ground plane upwards, both continued as in :func:`strip_on_lines`. Each
    strip takes the lines within its width, and with ``foil`` its rims lose as those of a foil
    of that thickness do in the solver."""
    x, z = np.asarray(x, dtype=np.float64), np.asarray(z, dtype=np.float64)
    reach = max(far * height, 2 * abs(x[0]), 2 * abs(x[-1]), 2 * z[-1])
    x = np.concatenate([_lines(x[0], -reach, x[1] - x[0])[:0:-1], x,
                        _lines(x[-1], reach, x[-1] - x[-2])[1:]])
    z = np.concatenate([z, _lines(z[-1], reach, z[-1] - z[-2])[1:]])
    level = int(np.argmin(np.abs(z - height)))
    if abs(z[level] - height) > 1e-6 * height:
        raise ValueError("no grid line in the plane of the strips")
    inside = ((np.abs(x) >= 0.5 * gap * (1 - 1e-9))
              & (np.abs(x) <= (0.5 * gap + width) * (1 + 1e-9)))
    return _pair(x, z, np.outer(inside, np.arange(z.size) == level), mode, foil)


def pair_with_thickness(width: float, gap: float, height: float, thickness: float, mode: str,
                        far: float = 40.0) -> tuple:
    """:func:`static_loss` of one of two equal strips of rectangular section, ``gap`` apart, in
    the mode "even" or "odd" of the pair, on lines that crowd towards the corners of the
    strips, extrapolated as in :func:`strip_with_thickness`."""
    a, b, reach, top = 0.5 * gap, 0.5 * gap + width, far * height, height + thickness
    mid = 0.5 * (a + b)

    def on(first: float) -> np.ndarray:
        right = np.concatenate([_lines(a, 0.0, first)[::-1], _lines(a, mid, first)[1:],
                                _lines(b, mid, first)[-2::-1], _lines(b, reach, first)[1:]])
        x = np.concatenate([-right[:0:-1], right])
        z = np.concatenate([_lines(height, 0.0, first)[::-1],
                            _lines(height, height + 0.5 * thickness, first)[1:],
                            _lines(top, height + 0.5 * thickness, first)[-2::-1],
                            _lines(top, reach, first)[1:]])
        inside = (np.abs(x) >= a * (1 - 1e-9)) & (np.abs(x) <= b * (1 + 1e-9))
        rows = (z >= height * (1 - 1e-9)) & (z <= top * (1 + 1e-9))
        return np.array(_pair(x, z, np.outer(inside, rows), mode))

    coarse, fine = on(1e-4 * thickness), on(1e-5 * thickness)
    rate = 10 ** (-1 / 3)
    return tuple(float(v) for v in fine + (fine - coarse) * rate / (1 - rate))


def _coplanar(x, z, strip, sheets, foil: float = 0.0) -> tuple:
    """:func:`static_loss` of a strip at 1 with sheets at 0 beside it: the resistance per length
    of the strip, of the sheets and of the ground plane, each over the surface resistance, and
    the impedance of the line in air."""
    metal, volts = strip | sheets, strip.astype(np.float64)
    of_strip, ground, impedance = static_loss(x, z, metal, foil, volts, count=strip)
    return of_strip, static_loss(x, z, metal, foil, volts, count=sheets)[0], ground, impedance


def coplanar_on_lines(x, z, width: float, gap: float, height: float, far: float = 40.0,
                      foil: float = 0.0) -> tuple:
    """:func:`static_loss` of a coplanar line over a ground plane on the lines of a run: a strip
    without thickness, centred on 0, between two sheets ``gap`` away from it that reach the
    first and the last line of ``x``, which are conducting walls. ``z`` runs from the ground
    plane upwards and is continued as in :func:`strip_on_lines`. Strip and sheets take the lines
    within them, and with ``foil`` their rims lose as those of a foil of that thickness do in
    the solver. Returns the resistance per length of the strip, of the two sheets and of the
    ground plane, each over the surface resistance, and the impedance of the line in air."""
    x, z = np.asarray(x, dtype=np.float64), np.asarray(z, dtype=np.float64)
    z = np.concatenate([z, _lines(z[-1], max(far * height, 2 * z[-1]), z[-1] - z[-2])[1:]])
    level = int(np.argmin(np.abs(z - height)))
    if abs(z[level] - height) > 1e-6 * height:
        raise ValueError("no grid line in the plane of the strip")
    plane = np.arange(z.size) == level
    return _coplanar(x, z, np.outer(np.abs(x) <= 0.5 * width * (1 + 1e-9), plane),
                     np.outer(np.abs(x) >= (0.5 * width + gap) * (1 - 1e-9), plane), foil)


def coplanar_with_thickness(width: float, gap: float, height: float, thickness: float,
                            side: float, far: float = 40.0) -> tuple:
    """:func:`static_loss` of the same line with a strip and sheets of rectangular section, the
    sheets ``side`` wide between the gap and the walls, on lines that crowd towards the corners
    on the two gaps, extrapolated as in :func:`strip_with_thickness`."""
    a, b, top = 0.5 * width, 0.5 * width + gap, height + thickness
    mid = 0.5 * (a + b)

    def on(first: float) -> np.ndarray:
        right = np.concatenate([_lines(a, 0.0, first)[::-1], _lines(a, mid, first)[1:],
                                _lines(b, mid, first)[-2::-1], _lines(b, b + side, first)[1:]])
        x = np.concatenate([-right[:0:-1], right])
        z = np.concatenate([_lines(height, 0.0, first)[::-1],
                            _lines(height, height + 0.5 * thickness, first)[1:],
                            _lines(top, height + 0.5 * thickness, first)[-2::-1],
                            _lines(top, far * height, first)[1:]])
        rows = (z >= height * (1 - 1e-9)) & (z <= top * (1 + 1e-9))
        return np.array(_coplanar(x, z, np.outer(np.abs(x) <= a * (1 + 1e-9), rows),
                                  np.outer(np.abs(x) >= b * (1 - 1e-9), rows)))

    coarse, fine = on(1e-4 * thickness), on(1e-5 * thickness)
    rate = 10 ** (-1 / 3)
    return tuple(float(v) for v in fine + (fine - coarse) * rate / (1 - rate))


def stripline_on_lines(x, z, width: float, height: float, foil: float = 0.0) -> tuple:
    """:func:`static_loss` of a stripline on the lines of a run: a strip without thickness,
    centred on 0 and ``height`` over the lower plane, in a box whose two walls are the first
    and the last line of ``x`` and whose two planes are the first and the last line of ``z``.
    With ``foil`` the rims of the strip lose as those of a foil of that thickness do in the
    solver. Returns the resistance per length of the strip, of the lower and of the upper
    plane, each over the surface resistance, and the impedance of the line in air."""
    x, z = np.asarray(x, dtype=np.float64), np.asarray(z, dtype=np.float64)
    level = int(np.argmin(np.abs(z - height)))
    if abs(z[level] - height) > 1e-6 * height:
        raise ValueError("no grid line in the plane of the strip")
    strip = np.outer(np.abs(x) <= 0.5 * width * (1 + 1e-9), np.arange(z.size) == level)
    of_strip, lower, impedance = static_loss(x, z, strip, foil)
    # the same box upside down: its ground plane is the upper plane of this one
    upper = static_loss(x, z[-1] - z[::-1], strip[:, ::-1])[1]
    return of_strip, lower, upper, impedance


def stripline_with_thickness(width: float, height: float, thickness: float,
                             side: float) -> tuple:
    """:func:`static_loss` of the same line with a strip of rectangular section, whose middle
    is ``height`` over the lower plane and under the upper one, and with walls ``side`` beside
    it; on lines that crowd towards its four corners, extrapolated as in
    :func:`strip_with_thickness`. The two planes lose the same."""
    half, low, top = 0.5 * width, height - 0.5 * thickness, height + 0.5 * thickness

    def on(first: float) -> np.ndarray:
        right = np.concatenate([_lines(half, 0.0, first)[::-1],
                                _lines(half, half + side, first)[1:]])
        x = np.concatenate([-right[:0:-1], right])
        z = np.concatenate([_lines(low, 0.0, first)[::-1], _lines(low, height, first)[1:],
                            _lines(top, height, first)[-2::-1],
                            _lines(top, 2 * height, first)[1:]])
        strip = np.outer(np.abs(x) <= half * (1 + 1e-9),
                         (z >= low * (1 - 1e-9)) & (z <= top * (1 + 1e-9)))
        of_strip, plane, impedance = static_loss(x, z, strip)
        return np.array([of_strip, plane, plane, impedance])

    coarse, fine = on(1e-4 * thickness), on(1e-5 * thickness)
    rate = 10 ** (-1 / 3)
    return tuple(float(v) for v in fine + (fine - coarse) * rate / (1 - rate))


def strip_with_thickness(width: float, height: float, thickness: float,
                         far: float = 40.0) -> tuple:
    """:func:`static_loss` of a strip of rectangular section, on lines that crowd towards its
    four corners. The current there grows as the distance to the power -1/3, so the error of
    the loss falls with the cube root of the smallest cell, and two grids whose smallest cells
    are a factor ten apart are extrapolated."""
    half, reach, top = 0.5 * width, far * height, height + thickness

    def on(first: float) -> np.ndarray:
        right = np.concatenate([_lines(half, 0.0, first)[::-1], _lines(half, reach, first)[1:]])
        x = np.concatenate([-right[:0:-1], right])
        z = np.concatenate([_lines(height, 0.0, first)[::-1],
                            _lines(height, height + 0.5 * thickness, first)[1:],
                            _lines(top, height + 0.5 * thickness, first)[-2::-1],
                            _lines(top, reach, first)[1:]])
        strip = np.outer(np.abs(x) <= half * (1 + 1e-9),
                         (z >= height * (1 - 1e-9)) & (z <= top * (1 + 1e-9)))
        return np.array(static_loss(x, z, strip))

    coarse, fine = on(1e-4 * thickness), on(1e-5 * thickness)
    rate = 10 ** (-1 / 3)
    return tuple(float(v) for v in fine + (fine - coarse) * rate / (1 - rate))


def grid_resonance(x_lines, z_lines, dt: float) -> float:
    """Resonance of the TE101 mode on the grid itself, without loss: the lowest standing wave of
    the difference equations between conducting walls on the first and the last of the grid
    lines along each of the two axes, and the frequency the time stepping gives it.

    It differs from :func:`cavity_frequency` by the dispersion of the grid, a part in a
    thousand at 25 cells across, which is more than the width of the resonance of a copper box.
    """
    def lowest(lines) -> float:
        d = np.diff(np.asarray(lines, dtype=np.float64))
        dual = 0.5 * (d[:-1] + d[1:])
        n = d.size - 1
        m = np.zeros((n, n))
        for i in range(n):
            m[i, i] = (1 / d[i] + 1 / d[i + 1]) / dual[i]
            if i > 0:
                m[i, i - 1] = -1 / (d[i] * dual[i])
            if i < n - 1:
                m[i, i + 1] = -1 / (d[i + 1] * dual[i])
        return float(np.min(np.linalg.eigvals(m).real))

    k = math.sqrt(lowest(x_lines) + lowest(z_lines))
    return math.asin(0.5 * C0 * dt * k) / (math.pi * dt)


def line_static(x, y, across_x, across_y, along, loss=None) -> dict:
    """The TEM wave of a line of two conductors along z as a grid draws them, from the two static
    fields of its cross section.

    ``x`` and ``y`` are the grid lines in metres; the outermost ones are a conducting wall and
    belong to the outer conductor. ``across_x``, ``across_y`` and ``along`` mark the conducting
    edges of Ex, Ey and Ez in one layer, each at its own place: the cell ``[i, j]`` of the three
    lies between the points ``(i, j)`` and ``(i + 1, j)``, between ``(i, j)`` and ``(i, j + 1)``,
    and at the point ``(i, j)``.

    The electric field is the gradient of a potential on the grid points, which a conducting
    edge across the line holds equal at its two ends: this gives the capacitance. The magnetic
    field is the curl of a potential on the same points, held only where the edge along the line
    conducts: this gives the inductance. Where the walls follow the grid, the two are the same
    points and the wave has the speed of light. Where a wall is drawn in steps, the edges along
    the line end up to a cell short of it: more inductance, a higher impedance, a slower wave.

    ``loss`` is the surface loss of the layer, ``(component, i, j, magnetic conductivity)`` for
    Hx (0) at the place of Ey and Hy (1) at the place of Ex. With it the resistance per length
    of each conductor follows from the magnetic field of one ampere.

    Returns:
        ``impedance`` (ohm), ``speed_over_c``, ``capacitance`` (F/m), ``inductance`` (H/m), and
        with ``loss`` ``resistance_inner``, ``resistance_outer`` (ohm/m) and ``attenuation``
        (Np/m).
    """
    import scipy.sparse as sp
    import scipy.sparse.csgraph as graph
    import scipy.sparse.linalg as spl

    x, y = (np.asarray(v, dtype=np.float64) for v in (x, y))
    nx, ny = x.size - 1, y.size - 1
    dx, dy = np.diff(x), np.diff(y)
    wide = np.concatenate([[0.5 * dx[0]], 0.5 * (dx[:-1] + dx[1:]), [0.5 * dx[-1]]])
    high = np.concatenate([[0.5 * dy[0]], 0.5 * (dy[:-1] + dy[1:]), [0.5 * dy[-1]]])
    point = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
    # the links along x and along y: their two ends, and the width of the strip of field each
    # stands for over its length
    links = [(point[:-1, :].ravel(), point[1:, :].ravel(), (high[None, :] / dx[:, None]).ravel()),
             (point[:, :-1].ravel(), point[:, 1:].ravel(), (wide[:, None] / dy[None, :]).ravel())]
    tied = [np.zeros((nx, ny + 1), dtype=bool), np.zeros((nx + 1, ny), dtype=bool)]
    tied[0][:, :ny] = np.asarray(across_x, dtype=bool)[:nx, :ny]
    tied[1][:nx, :] = np.asarray(across_y, dtype=bool)[:nx, :ny]
    tied[0][:, [0, ny]] = tied[1][[0, nx], :] = True              # the walls
    held = np.zeros((nx + 1, ny + 1), dtype=bool)
    held[:nx, :ny] = np.asarray(along, dtype=bool)[:nx, :ny]
    held[[0, nx], :] = held[:, [0, ny]] = True

    # the conductors: the points that conducting edges across the line tie together
    ends = [np.concatenate([links[axis][end][tied[axis].ravel()] for axis in (0, 1)])
            for end in (0, 1)]
    joined = sp.coo_matrix((np.ones(ends[0].size), (ends[0], ends[1])), shape=(point.size,) * 2)
    group = graph.connected_components(joined, directed=False)[1]
    size = np.bincount(group)
    inner = [g for g in np.flatnonzero(size > 1) if g != group[0]]
    if len(inner) != 1:
        raise ValueError(f"the cross section has {len(inner) + 1} conductors, not two")
    conductor = np.where(group == group[0], 0, np.where(group == inner[0], 1, -1))   # -1: none

    def field(fixed):
        """The potential that is 1 and 0 where ``fixed`` says so and harmonic elsewhere: its
        steps along the links, and the sum of their squares times what the links stand for."""
        free = fixed < 0
        number = np.cumsum(free) - 1
        count = int(free.sum())
        rows, cols, vals = [np.arange(count)], [np.arange(count)], []
        diagonal, rhs = np.zeros(point.size), np.zeros(count)
        for p, q, g in links:
            np.add.at(diagonal, p, g)
            np.add.at(diagonal, q, g)
            both = free[p] & free[q]
            rows += [number[p[both]], number[q[both]]]
            cols += [number[q[both]], number[p[both]]]
            vals += [-g[both], -g[both]]
            for me, other in ((p, q), (q, p)):
                beside = free[me] & (fixed[other] == 1)
                np.add.at(rhs, number[me[beside]], g[beside])
        matrix = sp.coo_matrix((np.concatenate([diagonal[free]] + vals),
                                (np.concatenate(rows), np.concatenate(cols))),
                               shape=(count, count)).tocsc()
        value = fixed.astype(np.float64)
        value[free] = spl.spsolve(matrix, rhs)
        steps = [value[q] - value[p] for p, q, _ in links]
        return steps, sum(float((g * step ** 2).sum()) for (_, _, g), step in zip(links, steps))

    _, electric = field(conductor)                        # C / eps0
    steps, magnetic = field(np.where(held.ravel(), conductor, -1))        # mu0 / L
    out = {"impedance": ETA0 / math.sqrt(electric * magnetic),
           "speed_over_c": math.sqrt(magnetic / electric),
           "capacitance": electric / (MU0 * C0 ** 2), "inductance": MU0 / magnetic}
    if loss is not None:
        component, i, j, sigma = (np.asarray(v) for v in loss)
        resistance = {0: 0.0, 1: 0.0}
        for c, axis, at in ((0, 1, i * ny + j), (1, 0, i * (ny + 1) + j)):
            pick = component == c
            p, q, g = (v[at[pick]] for v in links[axis])
            share = sigma[pick] * g * steps[axis][at[pick]] ** 2 / magnetic ** 2
            side = np.maximum(conductor[p], conductor[q])
            if np.any(side < 0):
                raise ValueError("a loss beside no conductor")
            for which in (0, 1):
                resistance[which] += float(share[side == which].sum())
        out.update(resistance_inner=resistance[1], resistance_outer=resistance[0],
                   attenuation=(resistance[0] + resistance[1]) / (2 * out["impedance"]))
    return out


def fit_pole(freq, response) -> tuple[float, float, float]:
    """Resonance frequency and quality factor from the response of one mode near its resonance,
    ``response = A / (f - fc) + B0 + B1 f`` with a complex ``fc``: multiplied by ``f - fc`` this
    is linear in ``fc`` and three more unknowns, which a least-squares fit gives.

    Returns:
        The resonance frequency, the quality factor ``Re fc / (2 |Im fc|)``, and the largest
        difference between the response and the fitted one over the largest response.
    """
    f = np.asarray(freq, dtype=np.float64)
    e = np.asarray(response, dtype=np.complex128)
    mid, half = float(f.mean()), 0.5 * float(f.max() - f.min())
    u = ((f - mid) / half).astype(np.complex128)   # the same fit in a variable of order one
    m = np.column_stack([e, np.ones_like(e), u, u * u])
    uc, c0, c1, c2 = np.linalg.lstsq(m, e * u, rcond=None)[0]
    fitted = (c0 + c1 * u + c2 * u * u) / (u - uc)
    fc = mid + half * uc
    return (float(fc.real), float(abs(fc.real / (2 * fc.imag))),
            float(np.max(np.abs(fitted - e)) / np.max(np.abs(e))))


# ----------------------------------------------------------------------------------------------
# descriptions
# ----------------------------------------------------------------------------------------------

def round_cavity_frequency(radius: float, height: float = 0.0, mode: str = "tm010") -> float:
    """Resonance of a mode of an air-filled cylindrical cavity: ``"tm010"``, whose field points
    along the axis and does not change along it (the height does not enter), or ``"te111"``,
    whose field crosses the axis and has half a wave along it."""
    if mode == "tm010":
        return P01 * C0 / (2 * math.pi * radius)
    return C0 / (2 * math.pi) * math.hypot(P11 / radius, math.pi / height)


def round_cavity_q(radius: float, height: float, rs: float, mode: str = "tm010") -> float:
    """Quality factor of that mode when the walls all have the surface resistance ``rs``.

    In the TM010 mode the side wall takes ``height / (radius + height)`` of the loss and the two
    ends take the rest; its H runs around the axis everywhere. The H of the TE111 mode has a
    part along the axis on the side wall as well."""
    if mode == "tm010":
        return ETA0 * P01 / (2 * rs * (1 + radius / height))
    along, slim = (math.pi * radius / height) ** 2, 2 * radius / height
    return (ETA0 / (2 * rs) * (1 - 1 / P11 ** 2) * (P11 ** 2 + along) ** 1.5
            / (P11 ** 2 + slim * along + (1 - slim) * along / P11 ** 2))


def _metal(conductivity: float | None):
    return {"conductivity": conductivity} if conductivity else "pec"


def waveguide(conductivity: float | None = 5.8e7, a: float = 22.86, b: float = 10.16,
              span: float = 200.0, lead: float = 40.0, cells: tuple = (24, 12),
              f_min: float = 8.0, f_max: float = 12.0, points: int = 41,
              cells_per_wavelength: int = 20, time: float = 6e-7) -> dict:
    """A rectangular waveguide along z: ``a`` x ``b`` of air in a block of metal, a dipole on its
    axis and two planes ``span`` apart that take the power on its way to the far end. Both ends
    run into the absorber. ``conductivity`` None makes the block a perfect conductor.

    The pulse also excites the guide near its cut-off, 6.56 GHz, where the wave hardly moves
    and the absorber hardly absorbs. ``time`` is long enough for that part to leave as well:
    after a quarter of it the power ratio of the two planes still ripples by 2e-4 over the
    band, which is 2 % of what copper walls take from it."""
    length = span + 3 * lead
    z_source = -length / 2 + lead
    near = z_source + lead
    return {
        "title": f"Rectangular waveguide, {a:g} x {b:g} mm",
        "unit": "mm",
        "frequency": {"min": f_min, "max": f_max, "unit": "GHz", "points": points},
        "objects": [
            {"name": "block", "shape": "box", "center": [0, 0, 0],
             "size": [a + 4 * WALL, b + 4 * WALL, BIG], "material": _metal(conductivity)},
            {"name": "inside", "shape": "box", "center": [0, 0, 0], "size": [a, b, BIG],
             "material": "air"},
        ],
        "sources": [{"type": "dipole", "center": [0, 0, z_source], "polarization": "y"}],
        "monitors": [{"name": name, "type": "flux", "center": [0, 0, z], "size": [a, b, 0]}
                     for name, z in (("near", near), ("far", near + span))],
        "domain": {"center": [0, 0, 0], "size": [a + 2 * WALL, b + 2 * WALL, length]},
        "boundaries": {"x": "pec", "y": "pec", "z": "pml"},
        "mesh": {"cells_per_wavelength": cells_per_wavelength,
                 "min_cells": {"inside": [cells[0], cells[1], 0]}},
        "run": {"time": time, "shutoff": 0},           # the whole time
    }


def coax(conductivity: float | None = 5.8e7, inner: float = 1.52, outer: float = 3.5,
         span: float = 200.0, lead: float = 40.0, cells: tuple = (36, 16),
         f_min: float = 4.0, f_max: float = 8.0, points: int = 41,
         cells_per_wavelength: int = 20, time: float = 5e-9) -> dict:
    """A coaxial air line along z (7 mm, 50 ohm): a rod of radius ``inner`` in a round hole of
    radius ``outer`` in a block of metal, a dipole between the two and two planes ``span`` apart
    that take the power on its way to the far end. Both ends run into the absorber. The grid
    draws both conductors in steps; ``cells`` are the cells across the hole and across the rod.
    ``conductivity`` None makes both conductors perfect.

    The band lies below the cut-off of the next mode (19 GHz), so the wave has no dispersion and
    the run is over once the pulse has left."""
    length = span + 3 * lead
    z_source = -length / 2 + lead
    near = z_source + lead
    return {
        "title": f"Coaxial air line, radii {inner:g} and {outer:g} mm",
        "unit": "mm",
        "frequency": {"min": f_min, "max": f_max, "unit": "GHz", "points": points},
        "objects": [
            {"name": "block", "shape": "box", "center": [0, 0, 0],
             "size": [2 * outer + 4 * WALL, 2 * outer + 4 * WALL, BIG],
             "material": _metal(conductivity)},
            {"name": "inside", "shape": "cylinder", "center": [0, 0, 0], "radius": outer,
             "length": BIG, "axis": "z", "material": "air"},
            {"name": "rod", "shape": "cylinder", "center": [0, 0, 0], "radius": inner,
             "length": BIG, "axis": "z", "material": _metal(conductivity)},
        ],
        "sources": [{"type": "dipole", "center": [0.5 * (inner + outer), 0, z_source],
                     "polarization": "x"}],
        "monitors": [{"name": name, "type": "flux", "center": [0, 0, z],
                      "size": [2 * outer, 2 * outer, 0]}
                     for name, z in (("near", near), ("far", near + span))],
        "domain": {"center": [0, 0, 0],
                   "size": [2 * outer + 2 * WALL, 2 * outer + 2 * WALL, length]},
        "boundaries": {"x": "pec", "y": "pec", "z": "pml"},
        "mesh": {"cells_per_wavelength": cells_per_wavelength,
                 "min_cells": {"inside": [cells[0], cells[0], 0], "rod": [cells[1], cells[1], 0]}},
        "run": {"time": time, "shutoff": 0},           # the whole time
    }


def coax_section(conductivity: float | None = 1e5, length: float = 25.0,
                 cells: tuple = (36, 16)) -> dict:
    """A section of that line ``length`` long between two walls of the domain, which short it at
    both ends: its first resonance lies where the section is half a wavelength long, and its
    quality factor is that of the line, ``beta / (2 alpha)``, since the two walls have no loss.
    The dipole sits in the middle, and the run lasts until the mode has decayed."""
    description = coax(conductivity, cells=cells, cells_per_wavelength=40)
    inner, outer = (description["objects"][at]["radius"] for at in (2, 1))
    band = description["frequency"]
    rs = float(surface_resistance(conductivity or 5.8e7, 0.5e9 * (band["min"] + band["max"])))
    q = math.pi / (2e-3 * length * coax_attenuation(1e-3 * inner, 1e-3 * outer, rs))
    f = C0 / (2e-3 * length)
    description["title"] = f"Shorted section of a coaxial air line, {length:g} mm"
    description["sources"][0]["center"][2] = 0.0
    for monitor, z in zip(description["monitors"], (-0.25 * length, 0.25 * length)):
        monitor["center"][2] = z
    description["domain"]["size"][2] = length
    description["boundaries"]["z"] = "pec"
    description["run"] = {"time": math.log(1 / DECAY) * q / (2 * math.pi * f), "shutoff": 0}
    return description


def cavity(conductivity: float | None = 5.8e7, a: float = 22.86, b: float = 10.16,
           d: float = 22.86, cells: tuple = (24, 12, 24), half_band: float = 0.75,
           time: float | None = None) -> dict:
    """A rectangular cavity: ``a`` x ``b`` x ``d`` of air in a block of metal, with a dipole at
    its centre along ``b``. The band is centred on the TE101 resonance, and the run lasts until
    the mode has decayed (``time`` None: by the quality factor of the closed form). It does not
    stop earlier: the width of the resonance is read from the whole decay."""
    f = cavity_frequency(a * 1e-3, d * 1e-3)
    if time is None:
        rs = float(surface_resistance(conductivity or 5.8e7, f))
        q = cavity_q(a * 1e-3, b * 1e-3, d * 1e-3, rs)
        time = math.log(1 / DECAY) * q / (2 * math.pi * f)
    return {
        "title": f"Rectangular cavity, {a:g} x {b:g} x {d:g} mm",
        "unit": "mm",
        "frequency": {"min": f / 1e9 - half_band, "max": f / 1e9 + half_band, "unit": "GHz",
                      "points": 3},
        "objects": [
            {"name": "block", "shape": "box", "center": [0, 0, 0],
             "size": [a + 4 * WALL, b + 4 * WALL, d + 4 * WALL], "material": _metal(conductivity)},
            {"name": "inside", "shape": "box", "center": [0, 0, 0], "size": [a, b, d],
             "material": "air"},
        ],
        "sources": [{"type": "dipole", "center": [0, 0, 0], "polarization": "y"}],
        "domain": {"center": [0, 0, 0], "size": [a + 2 * WALL, b + 2 * WALL, d + 2 * WALL]},
        "boundaries": {"x": "pec", "y": "pec", "z": "pec"},
        "mesh": {"cells_per_wavelength": 20, "min_cells": {"inside": list(cells)}},
        "run": {"time": time, "shutoff": 0},
    }


def plates(conductivity: float = 1e5, f_min: float = 1.0, f_max: float = 10.0,
           first: float = 1.1, width: float = 4.0, height: float = 1.6, cells: int = 4,
           loss: str | None = None) -> dict:
    """A strip of air between two plates of metal (a block of it with a slot ``height`` high),
    with perfectly conducting walls at its two ends (x) and magnetic walls along its sides (y),
    as long as it takes for its lowest mode to lie at ``first`` GHz and narrow enough for the
    modes across it to lie above the band. Its modes are then ``first`` GHz apart. A dipole
    across the gap near one end drives every mode along the strip. The run lasts until the
    lowest mode, which decays the slowest when the resistance follows the frequency, has
    fallen by ``DECAY`` in energy, and does not stop earlier: the width of a resonance is read
    from the whole decay."""
    length = 1e3 * C0 / (2.0 * first * 1e9)
    if C0 / (2.0 * width * 1e-3) < 1.2 * f_max * 1e9:
        raise ValueError(f"a strip {width:g} mm wide has modes across it inside the band")
    # the field of a mode falls as exp(-Rs t / (mu0 h))
    rate = float(surface_resistance(conductivity, first * 1e9)) / (MU0 * height * 1e-3)
    out = {
        "title": f"Resonator of two plates, {length:.4g} x {width:g} x {height:g} mm",
        "unit": "mm",
        "frequency": {"min": f_min, "max": f_max, "unit": "GHz", "points": 3},
        "objects": [
            {"name": "block", "shape": "box", "center": [0, 0, 0],
             "size": [BIG, BIG, height + 4 * WALL], "material": _metal(conductivity)},
            {"name": "inside", "shape": "box", "center": [0, 0, 0], "size": [BIG, BIG, height],
             "material": "air"},
        ],
        "sources": [{"type": "dipole", "center": [(boards.OFFSET - 0.5) * length, 0, 0],
                     "polarization": "z"}],
        "domain": {"center": [0, 0, 0], "size": [length, width, height + 2 * WALL]},
        "boundaries": {"x": "pec", "y": "pmc", "z": "pec"},
        "mesh": {"cells_per_wavelength": 20, "min_cells": {"inside": [0, 0, cells]}},
        "run": {"time": math.log(1.0 / DECAY) / (2.0 * rate), "shutoff": 0},
    }
    return out if loss is None else {**out, "loss": loss}


def round_cavity(conductivity: float | None = 1e5, radius: float = 12.0, height: float = 10.0,
                 cells: tuple = (30, 30, 12), half_band: float = 0.75,
                 time: float | None = None, mode: str = "tm010") -> dict:
    """A cylindrical cavity: air of ``radius`` and ``height`` along z in a block of metal, with
    a dipole at its centre: along the axis for the TM010 mode, across it for the TE111 mode,
    which is the only mode near its frequency that has a field across the axis there. The side
    wall does not follow the grid, which draws it in steps. The band is centred on the
    resonance of the closed form, and the run lasts until the mode has decayed and does not
    stop earlier, as in :func:`cavity`."""
    f = round_cavity_frequency(radius * 1e-3, height * 1e-3, mode)
    if time is None:
        rs = float(surface_resistance(conductivity or 5.8e7, f))
        q = round_cavity_q(radius * 1e-3, height * 1e-3, rs, mode)
        time = math.log(1 / DECAY) * q / (2 * math.pi * f)
    side = 2 * radius
    return {
        "title": f"Cylindrical cavity, radius {radius:g} mm, {height:g} mm high, "
                 f"{mode.upper()} mode",
        "unit": "mm",
        "frequency": {"min": f / 1e9 - half_band, "max": f / 1e9 + half_band, "unit": "GHz",
                      "points": 3},
        "objects": [
            {"name": "block", "shape": "box", "center": [0, 0, 0],
             "size": [side + 4 * WALL, side + 4 * WALL, height + 4 * WALL],
             "material": _metal(conductivity)},
            {"name": "inside", "shape": "cylinder", "center": [0, 0, 0], "radius": radius,
             "length": height, "axis": "z", "material": "air"},
        ],
        "sources": [{"type": "dipole", "center": [0, 0, 0],
                     "polarization": "z" if mode == "tm010" else "x"}],
        "domain": {"center": [0, 0, 0],
                   "size": [side + 2 * WALL, side + 2 * WALL, height + 2 * WALL]},
        "boundaries": {"x": "pec", "y": "pec", "z": "pec"},
        "mesh": {"cells_per_wavelength": 20, "min_cells": {"inside": list(cells)}},
        "run": {"time": time, "shutoff": 0},
    }
