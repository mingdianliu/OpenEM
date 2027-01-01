# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Lines and a divider on boards, in a package or in open air, and antennas printed on boards.
``validation.comsol`` tells what the models share."""

from __future__ import annotations

import numpy as np

from validation.comsol.shapes import (
    BOARD, antenna, box, circuit, many, port, rod, sheet, wave, wire)

THIN = 0.508                            # 20 mil

#: What the pages report: in their text or read off their plots.
PUBLISHED = {
    "wilkinson_power_divider": {"lowest_reflection_hz": 3.0e9, "s21_db": -3.0, "s31_db": -3.0},
    "microstrip_line_mixed_mode": {"scd12_3ghz_db": -20.4, "sdd22_3ghz_db": -23.4},
    "dual_band_antenna_transient": {"dips": [[0.725e9, -17.5], [2.28e9, -15.2]]},
    "uhf_wireless_power_transfer": {"s11_below_db": -20.0, "s21_db": -12.5},
    "dielectric_resonator_antenna": {},
}


def turned(points, degrees, center=(0.0, 0.0)) -> list:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return (np.array(points, dtype=float) @ [[c, s], [-s, c]] + center).tolist()


def wilkinson_power_divider(fine: float = 1.0) -> dict:
    """"SMA Connectorized Wilkinson Power Divider": a split ring with a resistor of 100 Ohm on a board in a
    metal package, with the end of a coaxial receptacle at each of its three ports."""
    h, r, inner, outer = BOARD, 8.5, 0.635, 2.05
    arc = [np.linspace(-np.pi / 2 + e, 1.5 * np.pi - e, 181)     # the cut of 2 mm in the ring
           for e in (np.arcsin(1 / r), np.arcsin(1 / (r - 1.9)))]
    ring = [(r * np.cos(t), r * np.sin(t)) for t in arc[0]]
    ring += [((r - 1.9) * np.cos(t), (r - 1.9) * np.sin(t)) for t in arc[1][::-1]]
    arm = turned([(0, 0), (3.2, 0), (3.2, 6), (0, 6)], -28, (-8.6, -11))
    strips = [sheet("ring", ring, h), box("in", (-1.6, 1.6), (8, 13), (h, h)),
              sheet("arm1", arm, h), sheet("arm2", [(-u, v) for u, v in arm[::-1]], h),
              box("out1", (-8.6, -5.4), (-13, -11), (h, h)), box("out2", (5.4, 8.6), (-13, -11), (h, h))]
    parts, ports, z = [], [], h + inner                           # the height of the axes of the lines
    for name, x, s in (("1", 0, 1), ("2", -7, -1), ("3", 7, -1)):
        filling = rod(f"filling{name}", (x, x), sorted((s * 13, s * 21)), (z, z), outer, "y")
        parts += [{**filling, "material": "ptfe"},
                  rod(f"pin{name}", (x, x), sorted((s * 12, s * 21)), (z, z), inner, "y"),
                  # the pin and the strip touch along a line: a thin wall on it makes that certain
                  box(f"solder{name}", (x, x), sorted((s * 12, s * 13)), (h, z))]
        ports.append(wave(name, (x, s * 20, z), (5, 0, 5), "-" if s > 0 else "+"))
    for n, (x, y) in enumerate((s * 12, t * 10) for s in (-1, 1) for t in (-1, 1)):
        parts += [rod(f"screw{n}", (x, x), (y, y), (h - 8, h), 1.0, "z"),
                  rod(f"head{n}", (x, x), (y, y), (h, h + 1), 1.5, "z")]
    domain = [(-16, 16), (-20, 20), (h - 9, h + 13)]
    out = circuit(
        "wilkinson_power_divider",
        [box("block", *domain), box("package", (-15, 15), (-13, 13), (h - 8, h + 12), "air"),
         box("substrate", (-15, 15), (-13, 13), (0, h), "board"),
         box("ground", (-15, 15), (-13, 13), (0, 0)), *strips, *parts],
        ports, 2, 4, 201, domain, fine=fine, drive="1",
        elements=[{"name": "resistor", "center": [0, -7.5, h], "size": [2, 1, 0], "voltage_axis": "x",
                   "resistance": 100}],
        min_cells={"substrate": (0, 0, 5), "in": (8, 0, 0),
                   **{f"filling{n}": (20, 0, 20) for n in "123"}})
    out["mesh"]["max_step"] = {n: [0.35 / fine] * 3 for n in ("ring", "arm1", "arm2")}  # 1.9 and 3.2 mm wide
    out["materials"]["ptfe"] = {"permittivity": 2.1}
    out["boundaries"]["y"] = "pml"
    return out


def microstrip_line_mixed_mode(fine: float = 1.0) -> dict:
    """"Mixed-Mode S-Parameters Analysis": two lines with a bend on a thin board. One of them has a gap of 2
    mm, which a round wire bridges in half a circle."""
    h, w, q = THIN, 1.13, np.sqrt(0.5)
    end, step = 7.5, 2.5 * q                                      # the slanted part is 5 mm long
    low = -step + (w / 2 - w / 2 * q)                             # the axis of the straight part
    joint = -step + w / 2 * q                                     # where the straight part ends
    straight = [(-end, low - w / 2), (joint, low - w / 2), (joint, low + w / 2), (-end, low + w / 2)]
    slanted = turned([(-2.5, -w / 2), (2.5, -w / 2), (2.5, w / 2), (-2.5, w / 2)], 45)

    def line(n, mirror, up, cut):
        m = -1 if mirror else 1
        parts = [straight, [(-u, -v) for u, v in straight]]
        if cut:
            parts += [turned([(s * 1, -w / 2), (s * 2.5, -w / 2), (s * 2.5, w / 2), (s * 1, w / 2)], 45)
                      for s in (-1, 1)]
        else:
            parts.append(slanted)
        return [sheet(f"line{n}_{k}", [(m * u, v + up) for u, v in p], h) for k, p in enumerate(parts)]

    turn = np.linspace(0, np.pi, 25)
    turn = turn[[0, *range(25), -1]]
    along, height = 1.3 * np.cos(turn), h + 0.02 + 1.3 * np.sin(turn)
    height[[0, -1]] = h                                           # it stands upright on the strips
    bond = wire("bond", np.stack([along * q, -3 - along * q, height], axis=1), 0.15, corners=12)
    a, b = low + 3, -low + 3                                      # where the lines meet the sides
    ports = [port("1", (-end, a, h / 2), (0, w, h)), port("2", (end, b, h / 2), (0, w, h)),
             port("3", (-end, b - 6, h / 2), (0, w, h)), port("4", (end, a - 6, h / 2), (0, w, h))]
    out = circuit(
        "microstrip_line_mixed_mode",
        [box("substrate", (-end, end), (-end, end), (0, h), "board"),
         box("ground", (-end, end), (-end, end), (0, 0)),
         *line(1, False, 3, False), *line(2, True, -3, True), bond],
        ports, 1, 3, 41, [(-9.5, 9.5), (-8.5, 8.5), (-1, 15 * h - 1)], fine=fine, drive="all",
        sides="pml", cells=30,
        min_cells={"substrate": (0, 0, 5), "bond": (16, 16, 12), "line1_0": (0, 8, 0), "line2_0": (0, 8, 0)})
    out["boundaries"]["z"] = "pml"                                # the board hangs in the air
    return out


def dual_band_antenna_transient(fine: float = 1.0) -> dict:
    """"Transient Analysis of a Printed Dual-Band Strip Antenna": a strip with two forks at either end, on a
    block of foam."""
    z = 5.0
    strips = [box(f"{n}{s}", sorted((s * a, s * b)), y, (z, z))
              for s in (-1, 1)
              for n, a, b, y in (("middle", 2.5, 25, (-5, 5)), ("bar", 25, 30, (-35, 35)),
                                 ("up", 25, 70, (30, 35)), ("down", 25, 70, (-35, -30)))]
    out = antenna(
        "dual_band_antenna_transient",
        [box("foam", (-80, 80), (-55, 55), (-z, z), "foam"), *strips],
        port("feed", (0, 0, z), (5, 10, 0), axis="x"), 0.1, 2.9, 561, [0.725, 2.28], 80, fine=fine,
        max_step={f"{n}{s}": [1, 1, 1] for s in (-1, 1) for n in ("middle", "bar", "up", "down")})
    out["materials"]["foam"] = {"permittivity": 1.05}
    return out


def uhf_wireless_power_transfer(fine: float = 1.0) -> dict:
    """"Simulating Wireless Power Transfer in Circular Loop Antennas": two loops of 72 mm, each with a coil of
    66 nH at the top, on boards of PTFE that face each other 160 mm apart."""
    def loop(n, x, s):                                            # in the plane x, the board behind it
        outer, inner = 36.0, 33.0
        a, b = np.arcsin(1 / outer), np.arcsin(1 / inner)         # the cut of 2 mm at the top and bottom
        sides = []
        for t in (1, -1):
            out = np.linspace(-np.pi / 2 + a, np.pi / 2 - a, 91)
            back = np.linspace(np.pi / 2 - b, -np.pi / 2 + b, 91)
            ring = [(t * outer * np.cos(u), outer * np.sin(u)) for u in out]
            ring += [(t * inner * np.cos(u), inner * np.sin(u)) for u in back]
            sides.append({"name": f"side{n}{t}", "shape": "polygon", "axis": "x", "range": [x, x],
                          "vertices": ring, "material": "pec"})
            sides.append(box(f"foot{n}{t}", (x, x), sorted((t, t * 3)), (-40, -34)))
        return [box(f"board{n}", sorted((x, x + s * 2)), (-50, 50), (-50, 50), "ptfe"), *sides]

    def across(x, z, high):
        return {"center": [x, 0, z], "size": [0, 2, high], "voltage_axis": "y"}

    return {
        "title": "uhf_wireless_power_transfer", "unit": "mm",
        "frequency": {"min": 0.8, "max": 1.03, "unit": "GHz", "points": 231},
        "materials": {"ptfe": {"permittivity": 2.1}},
        "objects": [*loop("1", -80, -1), *loop("2", 80, 1)],
        "ports": [{"name": n, "impedance": 50, **across(x, -39.375, 1.25)}
                  for n, x in (("1", -80), ("2", 80))],
        "elements": [{"name": f"coil{n}", "inductance": 66e-9, **across(x, 34.5, 1.25)}
                     for n, x in (("1", -80), ("2", 80))],
        "drive": "1", "domain": {"padding": 90}, "boundaries": {"x": "pml", "y": "pml", "z": "pml"},
        "mesh": {"cells_per_wavelength": 20 * fine,
                 "max_step": {f"{part}{n}{t}": [1, 0.6 / fine, 0.6 / fine] for part in ("side", "foot")
                              for n in "12" for t in (1, -1)},
                 "min_cells": {f"board{n}": many((3, 0, 0), fine) for n in "12"}}}


def dielectric_resonator_antenna(fine: float = 1.0) -> dict:
    """"Dielectric Resonator Antenna": a block of quartz over a slot in a ground plane, fed by a strip on
    the other side of a thin board."""
    h, w, y0 = THIN, 1.12, 0.5
    out = antenna(
        "dielectric_resonator_antenna",
        [box("substrate", (-20, 20), (-20, 20), (-h, 0), "board"),
         sheet("ground", [(-20, -20), (20, -20), (20, 20), (-20, 20)], 0,
               [[(-7, -y0), (7, -y0), (7, y0), (-7, y0)]]),
         box("line", (-w / 2, w / 2), (y0 - 10, y0), (-h, -h)),
         box("short", (-w / 2, w / 2), (y0, y0), (-h, 0)),
         box("resonator", (-8, 8), (-6.5, 6.5), (0, 14.5), "quartz")],
        port("feed", (0, y0 - 10, -h / 2), (w, 0, h)), 8, 12, 201, [9, 10, 11], 15, fine=fine,
        max_step={"line": [w / 8, 0.25, h / 4], "short": [w / 8, 0.25, h / 4]})
    out["materials"]["quartz"] = {"permittivity": 4.2}
    return out


MODELS = (
    wilkinson_power_divider,
    microstrip_line_mixed_mode,
    dual_band_antenna_transient,
    uhf_wireless_power_transfer,
    dielectric_resonator_antenna)
