# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Circuits of ideal lines, which the pages solve as voltages along lines: here ``openem.network``. One of
them is also put on a board and simulated. ``validation.comsol`` tells what the examples share."""

from __future__ import annotations

import time

import numpy as np

from openem import em
from openem.antennas import effective_permittivity, microstrip_width
from openem.network import C_0, Network, line_constants, resistor
from validation.comsol.gratings import _result
from validation.comsol.lines import THIN
from validation.comsol.modes import BLOCK, _impedance, _index, _modes, _round
from validation.comsol.shapes import PERMITTIVITY, box, circuit, port

#: The pages take 250 nH and 100 pF to the metre for a line of 50 ohms.
LINE = line_constants(0, 250e-9, 0, 100e-12)
INDEX = float(np.real(LINE["index"](1e9))[0])

#: What the pages report. The S-parameters in dB are read off their plots, the phases are those of their
#: table, and so are the constants of the cable.
PUBLISHED = {
    "transmission_line_lpf": {"values": {
        "s11 at 1.5 GHz": -11.3, "s11 at 2.4 GHz": -9.64, "s11 at 4.5 GHz": -2.0, "s21 at 4.5 GHz": -4.2,
        "s21 at 5 GHz": -10.4, "s21 at 6 GHz": -24.9, "s21 at 6.5 GHz": -33.7, "s21 at 11 GHz": -10.2,
        "s11 at 13.5 GHz": -9.64, "s21 at 4 GHz": -0.5}},
    "transmission_line_wpd": {"values": {
        "s21 at 3 GHz": -3.0, "s11 at 1 GHz": -10.8, "s11 at 2 GHz": -15.1, "s11 at 2.5 GHz": -20.8,
        "s22 at 1 GHz": -16.3, "s22 at 2 GHz": -29.1, "s22 at 2.5 GHz": -41.2,
        "s32 at 1 GHz": -8.1, "s32 at 2 GHz": -14.7, "s32 at 2.5 GHz": -21.7}},
    "transmission_line_butler": {"values": {
        "power at an output, dB": -6.0, "most at another input, dB": -100.0,
        **{f"phase from {i} to {o}": p for i, row in enumerate((
            (-90, -135, -180, 135), (-180, -45, 90, -135), (-135, 90, -45, -180), (135, -180, -135, -90)), 1)
           for o, p in enumerate(row, 5)}}},
    "transmission_line_coaxial": {"values": {
        "R, ohm/m": 4.2, "L, nH/m": 256.0, "C, pF/m": 98.0, "Zc, ohm": 51.0, "Zc, imaginary": -0.067,
        "attenuation, 1/m": 0.041, "phase, rad/m": 31.5}},
}


def _db(s) -> np.ndarray:
    return 20 * np.log10(np.maximum(np.abs(s), 1e-9))


def _asked(which, freqs, s, names) -> dict:
    """The values of ``PUBLISHED[which]`` that are S-parameters in dB."""
    out = {}
    for key in PUBLISHED[which]["values"]:
        o, i, ghz = key[1], key[2], float(key.split()[2])
        curve = s[:, names.index(o), names.index(i)]
        out[key] = float(np.interp(ghz * 1e9, freqs, _db(curve)))
    return out


def transmission_line_lpf(out, fine: float = 1.0, board: bool = False) -> dict:
    """"Transmission-Line Low-Pass Filter": three open stubs and the two lines between them, all an eighth of
    a wavelength at 4 GHz. With ``board`` the same as strips on 20 mil of a permittivity of 3.38: widths and
    lengths from the formulas for a strip, without any correction for the joints and the open ends."""
    started, f0, name = time.time(), 4e9, "transmission_line_lpf"
    between, outer, middle = 50 * 2.5963, 50 * 1.62645, 50 * 0.911826
    if board:
        return _result(out, name, fine, 0, started, *_on_a_board(out, fine, f0, between, outer, middle))
    net, eighth = Network(), C_0 / INDEX / f0 / 8
    net.line("1", "a", eighth, 50, INDEX)
    net.line("a", "b", eighth, between, INDEX)
    net.line("b", "c", eighth, between, INDEX)
    net.line("c", "2", eighth, 50, INDEX)
    for node, ohm in (("a", outer), ("b", middle), ("c", outer)):
        net.line(node, f"end of {node}", eighth, ohm, INDEX)
    freqs = np.linspace(1e9, 20e9, 1901)
    s = net.s(freqs, {"1": 50, "2": 50})
    return _result(out, name, fine, 0, started, _asked(name, freqs, s, "12"), freq=freqs, s=s)


def _on_a_board(out, fine, f0, between, outer, middle) -> tuple:
    from validation import run as cases

    def strip(ohm):
        """The width of a strip and the eighth of its wavelength, in mm."""
        w = microstrip_width(ohm, PERMITTIVITY, THIN)
        return w, 1e-3 * C_0 / f0 / 8 / np.sqrt(effective_permittivity(PERMITTIVITY, w, THIN))

    (w0, _), (w1, a), (w2, up2), (w3, up3) = (strip(z) for z in (50.0, between, outer, middle))
    end, h = a + 4.0, THIN
    objects = [box("substrate", (-end - 3, end + 3), (-6, 11), (0, h), "board"),
               box("line", (-a, a), (-w1 / 2, w1 / 2), (h, h)),
               *(box(n, sorted((s * (a - w2 / 2), s * end)), (-w0 / 2, w0 / 2), (h, h))
                 for n, s in (("in", -1), ("out", 1))),
               *(box(f"stub{i}", (x - w / 2, x + w / 2), (-w1 / 2, up), (h, h))
                 for i, (x, w, up) in enumerate(((-a, w2, up2), (0, w3, up3), (a, w2, up2))))]
    description = circuit(
        "transmission_line_lpf", objects,
        [port("1", (-end, 0, h / 2), (0, w0, h)), port("2", (end, 0, h / 2), (0, w0, h))], 1, 14, 261,
        [(-end - 3, end + 3), (-6, 11), (0, 8)], fine=fine, z_top="pml", drive="1", run={"time": 6e-9},
        min_cells={"substrate": (0, 0, 5), "line": (0, 4, 0), "in": (0, 12, 0), "stub0": (6, 0, 0),
                   "stub1": (10, 0, 0), "stub2": (6, 0, 0)})
    built, data, _ = cases.solve(description, out)
    return _asked("transmission_line_lpf", data.freqs, data.s, "12"), {}


def transmission_line_wpd(out, fine: float = 1.0) -> dict:
    """"Transmission-Line Wilkinson Power Divider": two lines of a quarter of a wavelength at 3 GHz from one
    port to two, with a resistor of 100 ohms between these."""
    started, quarter, net = time.time(), C_0 / INDEX / 3e9 / 4, Network()
    for o in "23":
        net.line("1", o, quarter, 50 * np.sqrt(2), INDEX)
    net.part("2", "3", resistor(100))
    freqs = np.linspace(1e9, 5e9, 401)
    s = net.s(freqs, {p: 50 for p in "123"})
    return _result(out, "transmission_line_wpd", fine, 0, started,
                   _asked("transmission_line_wpd", freqs, s, "123"), freq=freqs, s=s)


def transmission_line_butler(out, fine: float = 1.0) -> dict:
    """"Fast Prototyping of a Butler Matrix Beamforming Network": four couplers, two crossings and the lines
    between them, in quarters of a wavelength at 30 GHz. The phases at the outputs, in degrees."""
    started, f0, net = time.time(), 30e9, Network()
    quarter, apart = C_0 / INDEX / f0 / 4, 0.48 * C_0 / f0

    def line(a, b, length, ohm=50.0):
        net.line(str(a), str(b), length * quarter, ohm, INDEX)

    def ladder(x, y, sections, ohm):
        """Two lines at the heights y and y + 1 with a rung in the middle of each quarter."""
        places = [x, *(x + 0.5 + i for i in range(sections + 1)), x + sections + 1]
        for v in (y, y + 1):
            for i, (a, b) in enumerate(zip(places, places[1:])):
                line((a, v), (b, v), b - a, ohm if 0 < i <= sections else 50.0)
        for a in places[1:-1]:
            line((a, y), (a, y + 1), 1)

    for y in (0, 2):
        ladder(0, y, 1, 50 / np.sqrt(2))
        ladder(5, y, 1, 50 / np.sqrt(2))
    for x in (2, 7):
        ladder(x, 1, 2, 50.0)
    for y in (0, 3):
        line((2, y), (5, y), 4.5)
        line((7, y), (10, y), 4)
    # the lines that lead to antennas further apart are equally long
    tail = (1.5 * (apart - quarter) + 6 * quarter - 1.5 * apart) / quarter
    for i, y in enumerate((3, 2, 1, 0)):
        line((10, y), f"out {i + 5}", tail)
    ports = {**{str((0, y)): 50 for y in (3, 2, 1, 0)}, **{f"out {i}": 50 for i in range(5, 9)}}
    s = net.s(f0, ports)[0]
    passed = s[4:, :4]
    return _result(out, "transmission_line_butler", fine, 0, started, {
        "power at an output, dB": float(_db(passed).mean()),
        "most at another input, dB": float(_db(s[:4, :4]).max()),
        # from -180 on, and not 180 where rounding would have it
        **{f"phase from {i + 1} to {o + 5}": float(
            (np.degrees(np.angle(passed[o, i])) + 180.001) % 360 - 180.001)
           for i in range(4) for o in range(4)}})


def transmission_line_coaxial(out, fine: float = 1.0) -> dict:
    """"Transmission Line Parameters of a Coaxial Cable": copper, radii of 0.405 mm and 1.45 mm, permittivity
    2.25, 1 GHz. L and C are those of the mode between perfect conductors. R follows from how L grows when
    the walls draw back (Wheeler's rule), which adds the same as a reactance."""
    started, freq, a, b, copper = time.time(), 1e9, 405.0, 1450.0, 5.98e7
    w, inside = 2 * np.pi * freq, em.Medium(permittivity=2.25)
    lines = np.linspace(-1700, 1700, 2 * round(85 * fine) + 1)

    def inductance(back):
        """L in H/m and C in F/m with the walls ``back`` um further from each other."""
        line = [BLOCK, _round(0, b + back, inside), _round(0, a - back, em.PECMedium())]
        modes = _modes(lines, lines, em.Medium(), line, freq, 1, 1.5, symmetry=(1, 1))
        index, ohm = float(_index(modes)[0].real), _impedance(modes, 0, 1700)
        return ohm * index / 299792458.0, index / ohm / 299792458.0

    henry, farad = inductance(0.0)
    far = 40.0
    grows = (inductance(far)[0] - inductance(-far)[0]) / (2e-6 * far)
    surface = np.sqrt(w * em.MU_0 * 1e6 / (2 * copper))

    def constants(henry, farad, grows):
        r = surface / (em.MU_0 * 1e6) * grows
        henry = henry + r / w
        along, across = r + 1j * w * henry, 1j * w * farad
        zc, gamma = np.sqrt(along / across), np.sqrt(along * across)
        return dict(zip(PUBLISHED["transmission_line_coaxial"]["values"], (
            r, 1e9 * henry, 1e12 * farad, zc.real, zc.imag, gamma.real, gamma.imag)))

    mu, eps, log = em.MU_0 * 1e6, 2.25 * em.EPSILON_0 * 1e6, np.log(b / a)
    exact = constants(mu * log / (2 * np.pi), 2 * np.pi * eps / log, mu * (1e6 / a + 1e6 / b) / (2 * np.pi))
    return _result(out, "transmission_line_coaxial", fine, lines.size ** 2, started, {
        k: float(v) for k, v in constants(henry, farad, grows).items()},
        {k: float(v) for k, v in exact.items()})


MEASURES = (transmission_line_lpf, transmission_line_wpd, transmission_line_butler, transmission_line_coaxial)
#: The filter of ideal lines, and as strips on a board.
SWEEP = {"transmission_line_lpf": ({}, {"board": True})}
