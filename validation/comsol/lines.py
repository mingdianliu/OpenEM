# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Signals on printed lines and in cables: what a step or a pulse at one port looks like at the others, and
lines fed on their cross-section. The responses in time are worked out from the S-parameters of one run.
``validation.comsol`` tells what the models share."""

from __future__ import annotations

import numpy as np

from openem.transient import rise
from validation.comsol.shapes import PERMITTIVITY, box, circle, guide, many, port, rod, sheet, wave

THIN = 0.508                            # 20 mil

#: What the pages report: in their text or read off their plots.
PUBLISHED = {
    "cpw_numeric_tem_port": {"s11_below_db": -30.0, "s21_above_db": -0.05},
    "microstrip_line_tem_via": {"s11_db": [-30.2, -21.8, -18.5], "s31_db": [-31.6, -22.3, -18.5]},
    "polarized_circular_ports": {"values": {"S31 at 12 GHz, dB": -3.0, "S41 at 12 GHz, dB": -3.0}},
    "microstrip_line_discontinuity": {"values": {
        "first step low": -0.131, "first step high": 0.108,
        "second step high": 0.119, "second step low": -0.094}},
    "high_speed_interconnect_tdr": {"values": {"lowest at the bend": 45.1, "highest at the via": 60.0}},
    "microstrip_line_crosstalk": {"values": {
        "near end at 300 MHz": 0.0155, "far end at 300 MHz": -0.0655, "far end at 600 MHz": -0.128}},
}


def _open(name, objects, ports, low, high, points, domain, boundaries, *, fine, cells=20, min_cells,
          **more) -> dict:
    """Lines on boards of a permittivity of 3.38, in open air on the sides that ``boundaries`` leaves open."""
    return {"title": name, "unit": "mm",
            "frequency": {"min": low, "max": high, "unit": "GHz", "points": points},
            "materials": {"board": {"permittivity": PERMITTIVITY}}, "objects": objects, "ports": ports,
            "domain": {"center": [(a + b) / 2 for a, b in domain], "size": [b - a for a, b in domain]},
            "boundaries": dict(zip("xyz", boundaries)),
            "mesh": {"cells_per_wavelength": cells * fine,
                     "min_cells": {k: many(v, fine) for k, v in min_cells.items()}},
            **more}


def cpw_numeric_tem_port(fine: float = 1.0) -> dict:
    """"Modeling of a CPW Using Numeric TEM Ports": a strip of 0.2 mm between slots of 0.125 mm on 0.2 mm of
    a material with a permittivity of 12.9, without metal on its back."""
    w, slot, h, wide, end = 0.2, 0.125, 0.2, 1.5, 3.0
    out = _open(
        "cpw_numeric_tem_port",
        [box("substrate", (-end, end), (-wide, wide), (-h, 0), "board"),
         box("below", (-end, end), (-0.3, 0.3), (-0.1, 0), "board"),         # the same, for its finer cells
         box("strip", (-end, end), (-w / 2, w / 2), (0, 0)),
         *(box(f"plane{n}", (-end, end), sorted((s * (w / 2 + slot), s * wide)), (0, 0))
           for n, s in (("1", 1), ("2", -1)))],
        [wave("1", (-end, 0, 0), (0, 3.9, 1.9), "+"), wave("2", (end, 0, 0), (0, 3.9, 1.9), "-")],
        5, 15, 41, [(-end, end), (-2, 2), (-1, 1)], ("pml", "pml", "pml"), fine=fine, drive="1",
        min_cells={"strip": (0, 12, 0), "below": (0, 40, 6), "substrate": (0, 0, 8)})
    out["materials"]["board"]["permittivity"] = 12.9
    return out


def microstrip_line_tem_via(fine: float = 1.0) -> dict:
    """"Modeling of Microstrip Lines with Vias": two lines beside each other on a thin board in a metal box.
    Each ends in a pad; a via grounds the pad of the second line, and the port "2" stands in the place of the
    via of the first one. What is reflected is small, and the inductance of that port and the capacitance of
    its pad make most of it: they take cells in the pads that are fine along the lines as well."""
    h, w, y = THIN, 1.13, 0.8
    first = [box("line1", (0, 7.5), (y - w / 2, y + w / 2), (h, h)), sheet("pad1", circle(0.8, (7.5, y)), h)]
    second = [box("line2", (2.5, 10), (-y - w / 2, -y + w / 2), (h, h)),
              sheet("pad2", circle(0.8, (2.5, -y)), h),
              rod("via", (2.5, 2.5), (-y, -y), (0, h), 0.4, "z")]
    out = _open(
        "microstrip_line_tem_via", [box("substrate", (0, 10), (-4, 4), (0, h), "board"), *first, *second],
        [wave("1", (0, 0, 2.54), (0, 8, 5.08), "+"), port("2", (7.5, y, h / 2), (0.56, 0.56, h)),
         wave("3", (10, 0, 2.54), (0, 8, 5.08), "-")],
        1, 5, 41, [(0, 10), (-4, 4), (0, 10 * h)], ("pml", "pec", "pec"), fine=fine, drive="1",
        run={"time": 3e-8},
        min_cells={"substrate": (0, 60, 6), "line1": (0, 10, 0), "line2": (0, 10, 0), "via": (8, 8, 0)})
    out["mesh"]["max_step"] = {pad: [0.1 / fine, 0.1 / fine, h] for pad in ("pad1", "pad2")}
    return out


def polarized_circular_ports(out, fine: float = 1.0) -> dict:
    """"Polarized Circular Ports": a round guide of 10 mm of radius and 100 mm of length with two ports on
    either end, one for each of its two modes TE11. Those of one end are turned by 45 degrees against those of
    the other, so that either takes half of the power: -3.01 dB. The band begins at 1.02 times the cut-off of
    these modes, 8.79 GHz, where the guide rings on for longer than any run."""
    from validation import run as cases

    wide = (-11, 11)
    description = guide(
        "polarized_circular_ports",
        [box("block", wide, wide, (-50, 50)),
         {**rod("bore", (0, 0), (0, 0), (-50, 50), 10.0, "z"), "material": "air"}],
        [{**wave(name, (0, 0, z), (22, 22, 0), d), "polarization": turn}
         for name, z, d, turn in (("1", -50, "+", 0), ("2", -50, "+", 90),
                                  ("3", 50, "-", 45), ("4", 50, "-", 135))],
        9, 15, 61, ("pec", "pec", "pml"), fine=fine, time=2e-8, conformal=True)
    built, data, seconds = cases.solve(description, out)
    back, on = (np.array([[data.s_param(o, i) for i in "12"] for o in ends]) for ends in ("12", "34"))
    passed = np.sum(np.abs(on) ** 2, axis=0)
    at = int(np.argmin(np.abs(np.asarray(data.freqs) - 12e9)))
    return _result(out, "polarized_circular_ports", fine, built, seconds, {
        "largest reflection dB": float(20 * np.log10(np.abs(back).max())),
        "power passed, least": float(passed.min()), "power passed, most": float(passed.max()),
        **{f"S{o}1 at 12 GHz, dB": float(20 * np.log10(np.abs(data.s_param(o, "1")[at]))) for o in "34"}},
        {}, data)


def _result(out, which, fine, built, seconds, values, exact, data, **curves) -> dict:
    from validation import run as cases

    return cases._save(out, {
        "case": "commercial", "which": which, "options": {"which": which, "fine": fine}, **cases._grid(built),
        "warnings": built.warnings, "seconds": round(seconds, 2), "values": values, "exact": exact},
        **({"freq": data.freqs, "s": data.s} if data else {}), **curves)


def microstrip_line_discontinuity(out, fine: float = 1.0) -> dict:
    """"Study of a Defective Microstrip Line via Frequency-to-Time FFT Analysis": a line of 65 mm with a wide
    piece of 11 mm. The voltage at its first port in time is the sum the page takes, over 30 frequencies under
    a Gaussian window, as a share of its largest value. The width of the window, 6.5 GHz, is the one that
    gives the first pulse of the page's plot."""
    from validation import run as cases

    h = 1.524
    description = _open(
        "microstrip_line_discontinuity",
        [box("substrate", (-10, 10), (-32.5, 32.5), (0, h), "board"),
         box("line", (-1.65, 1.65), (-32.5, 32.5), (h, h)), box("wide", (-3, 3), (-10, 1), (h, h))],
        [port("1", (0, 32.5, h / 2), (3.3, 0, h)), port("2", (0, -32.5, h / 2), (3.3, 0, h))],
        0.1, 30.1, 301, [(-15, 15), (-35, 35), (0, 10)], ("pml", "pml", ["pec", "pml"]), fine=fine, drive="1",
        cells=16, min_cells={"substrate": (0, 0, 6), "line": (10, 0, 0)})
    built, data, seconds = cases.solve(description, out)
    f = 1e9 * (0.01 + np.arange(30))
    s11 = data.s_param("1", "1")
    s = np.interp(f, data.freqs, s11.real) + 1j * np.interp(f, data.freqs, s11.imag)
    t = np.linspace(0, 1e-9, 2001)
    window = np.exp(-0.5 * ((f - 15e9) / 6.5e9) ** 2)
    v = np.real(np.exp(2j * np.pi * np.outer(t, f)) @ (window * (1 + s)))
    v = v / v[0]

    def between(a, b, pick):
        return float(pick(v[(t > a * 1e-9) & (t < b * 1e-9)]))

    return _result(out, "microstrip_line_discontinuity", fine, built, seconds, {
        "first step low": between(0.3, 0.45, np.min), "first step high": between(0.3, 0.45, np.max),
        "second step high": between(0.45, 0.6, np.max), "second step low": between(0.45, 0.6, np.min)}, {},
        data, time=t, voltage=v)


def high_speed_interconnect_tdr(out, fine: float = 1.0) -> dict:
    """"High-Speed Interconnect Tuning by Time-Domain Reflectometry", before the tuning: two lines on the two
    sides of a board of two layers, each with a bend, joined by a via through the ground plane between them.
    What a step that rises within 21 ps sees at the first port, as an impedance."""
    from validation import run as cases

    h, w, half = THIN, 1.13, 7.5
    q, leg = np.sqrt(0.5), half / 2
    low = -leg * q + w / 2 * (1 - q)                             # the axis of the straight part
    far = -leg * q + w / 2 * q                                    # where it ends
    straight = [(-half, low - w / 2), (far, low - w / 2), (far, low + w / 2), (-half, low + w / 2)]
    slanted = [(q * (u - v), q * (u + v)) for u in (-leg, 0) for v in (-w / 2, w / 2)]
    slanted = [slanted[i] for i in (0, 2, 3, 1)]
    wide = 20.0

    def back(points):
        return [(-u, -v) for u, v in points]

    plane = sheet("ground", [(-half, -wide), (half, -wide), (half, wide), (-half, wide)], 0, [circle(0.8)])
    description = _open(
        "high_speed_interconnect_tdr",
        [box("substrate", (-half, half), (-wide, wide), (-h, h), "board"), plane,
         sheet("top", straight, h), sheet("top_slanted", slanted, h), sheet("pad", circle(0.4), h),
         sheet("bottom", back(straight), -h), sheet("bottom_slanted", back(slanted), -h),
         sheet("pad2", circle(0.4), -h),
         rod("via", (0, 0), (0, 0), (-h, h), 0.15, "z")],
        [port("1", (-half, low, h / 2), (0, w, h)), port("2", (half, -low, -h / 2), (0, w, h))],
        0.5, 80, 160, [(-9.5, 9.5), (-7.5, 7.5), (-7.62, 7.62)], ("pml", "pml", "pml"), fine=fine, drive="1",
        cells=12,
        min_cells={"substrate": (0, 0, 10), "via": (4, 4, 0), "top": (0, 10, 0), "bottom": (0, 10, 0)})
    built, data, seconds = cases.solve(description, out)
    t = np.linspace(0, 1.6e-10, 641)
    v, z = data.step_reflection("1", t, 1 / 6e9 / 8)
    at = {"bend": (t > 5e-11) & (t < 9e-11), "via": (t > 9e-11) & (t < 1.4e-10)}
    return _result(out, "high_speed_interconnect_tdr", fine, built, seconds, {
        "lowest at the bend": float(z[at["bend"]].min()),
        "highest at the via": float(z[at["via"]].max())}, {}, data, time=t, voltage=v, impedance=z)


def microstrip_line_crosstalk(out, fine: float = 1.0) -> dict:
    """"Signal Integrity and TDR Analysis of Adjacent Microstrip Lines": two lines of 6 inches, 1.8 mm apart,
    and a pulse of 1 V that lasts half a period of 300 or 600 MHz on one of them. The largest voltages at the
    two ends of the other one."""
    from validation import run as cases

    h, w, length, y = THIN, 1.13, 152.4, 0.9 + 0.565
    lines = [box(f"line{n}", (0, length), (s * y - w / 2, s * y + w / 2), (h, h))
             for n, s in (("1", 1), ("2", -1))]
    description = _open(
        "microstrip_line_crosstalk", [box("substrate", (0, length), (-12.7, 12.7), (0, h), "board"), *lines],
        [port(n, (x, s * y, h / 2), (0, w, h))
         for n, x, s in (("1", 0, 1), ("2", length, 1), ("3", 0, -1), ("4", length, -1))],
        0.02, 10, 500, [(-6.35, length + 6.35), (-12.7, 12.7), (0, 15 * h)], ("pml", "pml", ["pec", "pml"]),
        fine=fine, drive="1", run={"time": 6e-8},
        min_cells={"substrate": (0, 0, 6), "line1": (0, 10, 0), "line2": (0, 10, 0)})
    built, data, seconds = cases.solve(description, out)
    values, curves = {}, {}
    for f0 in (300, 600):
        last = 0.5e-6 / f0
        edge = last / 4

        def pulse(t, last=last, edge=edge):
            return rise(t, edge) - rise(t - last + edge, edge)

        t = np.linspace(0, 8.3e-10 + last, 1001)
        for name, key in (("3", "near"), ("4", "far")):
            v = data.response(name, "1", t, pulse)
            curves.update({f"time_{f0}": t, f"{key}_{f0}": v})
            # the near end sees a plateau, the far end a dip at the rise of the pulse
            values[f"{key} end at {f0} MHz"] = float(
                np.interp(0.5 * last, t, v) if key == "near" else v.min())
    return _result(out, "microstrip_line_crosstalk", fine, built, seconds, values, {}, data, **curves)


MODELS = (cpw_numeric_tem_port, microstrip_line_tem_via)
MEASURES = (polarized_circular_ports, microstrip_line_discontinuity, high_speed_interconnect_tdr,
            microstrip_line_crosstalk)
