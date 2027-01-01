# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Antennas as they are built into things: in a housing with their cable, in a telephone, on a tag, beside a
head."""

from __future__ import annotations

import numpy as np

from validation.comsol.lines import _result
from validation.comsol.shapes import antenna, box, lofted, port, rod, sheet, wire


def ball(name, center, radius, material) -> dict:
    return {"name": name, "shape": "sphere", "center": list(center), "radius": radius, "material": material}


def arc(center, radius, angles, points=9) -> list:
    """Points on a circle in the plane of x and z, the angle counted from x towards z, in degrees."""
    at = np.radians(np.linspace(*angles, points))
    return [(center[0] + radius * np.cos(a), 0.0, center[1] + radius * np.sin(a)) for a in at]


def dipole_antenna_balun(fine: float = 1.0) -> dict:
    """"Dipole Antenna with a Quarter-Wave Coaxial Balun": a dipole for 1.575 GHz at the end of a cable, with
    a wire beside the cable that keeps the current off its outside, in a housing of ABS. The metal has the
    dimensions of the page; the housing, which the page reads from a file, is measured in its figure 2 to
    0.15 mm (walls of 1 mm, outer radii of 7 and 3 mm) and its length in figure 1 to 0.5 mm. The metal of the
    cable has no thickness on the page; here it lies inside, 0.35 mm thick, around a pin that gives the line
    its impedance."""
    r, big, z0, long, turn = 0.635, 2.05, 1.2, 41.0, 2.05
    low = -3.25 - 0.9 * long
    bore = big - 0.35
    upper = [(-3.2, 0, z0), *arc((-turn, 3.25), turn, (-90, 0)), (0, 0, 3.25 + long)]
    lower = [(-5, 0, -z0), *arc((-turn, -3.25), turn, (90, 0)), (0, 0, low)]
    side = [(0, 0, 5.8), *arc((-long, 3.75), turn, (90, 180)), (-long - turn, 0, 3)]
    objects = [rod("body", (-51, 3.6), (0, 0), (z0, z0), 7, "x") | {"material": "abs"},
               ball("end", (3.6, 0, z0), 7, "abs"),
               rod("arm", (0, 0), (0, 0), (-46.5, 46.5), 3, "z") | {"material": "abs"},
               rod("inside", (-50, 3.6), (0, 0), (z0, z0), 6, "x") | {"material": "air"},
               ball("hollow", (3.6, 0, z0), 6, "air"),
               rod("bore", (0, 0), (0, 0), (-45.5, 45.5), 2, "z") | {"material": "air"},
               rod("connector", (-57, -52), (0, 0), (z0, z0), 2.45, "x"),
               rod("flange", (-52, -51), (0, 0), (z0, z0), 5, "x"),
               rod("jacket", (-57, -3), (0, 0), (z0, z0), big, "x"),
               rod("solder", (-long - turn, -long - turn), (0, 0), (z0 + 1, 3.75), 1.5, "z"),
               rod("filling", (-56, -3), (0, 0), (z0, z0), bore, "x") | {"material": "ptfe"},
               rod("pin", (-55, -3), (0, 0), (z0, z0), r * bore / big, "x"),
               wire("upper", upper, r), wire("lower", lower, r), wire("side", side, r)]
    step = {"jacket": [1, 0.2, 0.2], "upper": [0.25, 0.25, 1], "lower": [0.25, 0.25, 1],
            "side": [1, 0.25, 0.25]}
    description = antenna("dipole_antenna_balun", objects, port("feed", (-55.5, 0, z0), (1, 0, 0), "x"),
                          1.4, 1.75, 141, [1.575], 45, fine=fine, max_step=step, conformal=True)
    description["materials"]["abs"] = {"permittivity": 2.4}
    return description


def rounded(x: float, y: float, radius: float, points=12) -> list:
    """A rectangle around the origin with the half sides ``x`` and ``y`` and round corners."""
    a = np.radians(np.linspace(0, 90, points))
    return [(sx * (x - radius) + radius * np.cos(q + turn), sy * (y - radius) + radius * np.sin(q + turn))
            for sx, sy, turn in ((1, 1, 0), (-1, 1, np.pi / 2), (-1, -1, np.pi), (1, -1, 1.5 * np.pi))
            for q in a]


def pifa_handheld(fine: float = 1.0) -> dict:
    """"Modeling of a Mobile Device Antenna": a flat antenna on a block of PTFE in the corner of a telephone,
    with a strip to the ground beside the one that feeds it. The antenna has the dimensions of the page; the
    telephone, which the page reads from a file, is measured in the page's pictures of the geometry to 0.3 mm:
    a case of 60 mm x 120 mm x 8 mm with walls of 1.5 mm and 1 mm, a board of 1 mm in it and a display of two
    plates. The slot for the sound, 10 mm x 1 mm, is left out."""
    rings = [[(*p, z) for p in rounded(30 - cut, 60 - cut, 15 - cut)]
             for z, cut in ((0, 1.25), (1.2, 0.3), (4, 0), (6.8, 0.3), (8, 1.25))]
    inside = rounded(28.5, 58.5, 13.5)

    def plate(name, low, high, material):
        return {**sheet(name, inside, low), "range": [low, high], "material": material}
    objects = [lofted("case", rings, "abs"), plate("hollow", 2, 7, "air"), plate("board", 1, 2, "fr4"),
               box("silicon", (-24.8, 24.8), (-43.7, 43.7), (6, 7), "silicon"),
               box("glass", (-24.8, 24.8), (-43.7, 43.7), (7, 8), "glass"),
               box("block", (-20, -4.1), (45, 55), (2, 6), "ptfe"),
               # for the cells
               box("corner", (-20, -18.6), (45, 55), (2, 6), "ptfe"), sheet("ground", inside, 1),
               box("top", (-20, -4.1), (45, 55), (6, 6)), box("short", (-20, -20), (45, 47), (1, 6)),
               box("strip", (-19.6, -18.6), (45, 45), (2, 6))]
    description = antenna("pifa_handheld", objects, port("feed", (-19.1, 45, 1.5), (1, 0, 1)), 1.95, 2.35,
                          161,
                          [2.155], 50, fine=fine, max_step={
                              "block": [0.5, 0.5, 0.33], "corner": [0.2, 0.5, 0.33],
                              "short": [100, 0.25, 0.33], "strip": [0.2, 100, 0.33],
                              "board": [2.5, 2.5, 0.25], "glass": [2.5, 2.5, 0.5],
                              "silicon": [2.5, 2.5, 0.5]})
    description["materials"] |= {"abs": {"permittivity": 2.1},
                                 "fr4": {"permittivity": 4.5, "conductivity": 0.004},
                                 "glass": {"permittivity": 4.2}, "silicon": {"permittivity": 11.7}}
    return description


def rf_coil(out, fine: float = 1.0, metal: str = "copper") -> dict:
    """"RF Coil", driven: two turns of a bar of 5 mm x 5 mm, with two strips down from its ends to a port
    between them. The page reads the turns from a file; here they are measured in its figure 1: half circles,
    those on the right around the origin with inner radii of 45 mm and 35 mm, those on the left around (0, 5
    mm) with 40 mm and 30 mm. The port has 100 ohm, far less than the reactance of its own gap of 15 mm: the
    resistor of a port fills the gap evenly, and where the field of the gap is uneven it takes more than V^2 /
    R. With 3000 ohm that makes the coil look 1.4 times as lossy."""
    from validation import run as cases

    edges = ([], [])
    for k, (radius, center) in enumerate(((45, 0), (40, 5), (35, 0), (30, 5))):
        a = np.radians(np.linspace(180 * k - 90, 180 * k + 90, 61)[(k > 0):])
        for edge, r in zip(edges, (radius, radius + 5)):
            edge.extend(np.stack([r * np.cos(a), r * np.sin(a) + center], axis=1).tolist())
    objects = [{"name": "coil", "shape": "polygon", "axis": "z", "range": [-2.5, 2.5], "material": metal,
                "vertices": edges[1] + edges[0][::-1]},
               box("down1", (0, 0), (-50, -45), (-17.5, -2.5)),
               box("down2", (0, 0), (-30, -25), (-17.5, -2.5))]
    step = {"coil": [1.25, 1.25, 1.25], "down1": [1.25, 1.25, 1.25], "down2": [1.25, 1.25, 1.25]}
    description = antenna("rf_coil", objects, port("gap", (0, -37.5, -15), (0, 15, 5), "y", 100),
                          0.165, 0.185, 2001, [0.174], 250, fine=fine, max_step=step,
                          conformal=metal == "pec", run={"time": 1e-6, "shutoff": 1e-11})
    description["materials"] = {"copper": {"conductivity": 5.998e7}} if metal == "copper" else {}
    description["monitors"] = []
    built, data, seconds = cases.solve(description, out)
    size = np.abs(data.z_in("gap"))
    k = int(np.argmax(size))
    high = np.flatnonzero(size > size[k] / 2)
    width = float(np.ptp(data.freqs[high]))
    return _result(out, "rf_coil", fine, built, seconds, {
        "resonance, MHz": float(data.freqs[k]) / 1e6, "quality": float(data.freqs[k]) / width,
        "impedance, kohm": float(size[k]) / 1e3}, {}, data)


def uhf_rfid_tag(out, fine: float = 1.0) -> dict:
    """"Modeling of a UHF RFID Tag": a folded line of 2 mm with gaps of 2 mm and a strip of metal beside it,
    on a board in a case of PTFE, at 915 MHz. The page reads the shape from a file; here it is measured in the
    page's pictures of the geometry and of the field, to 0.1 mm along the board and to 0.2 mm across it. The
    impedance in the gap in its middle, and how well it suits a chip of 15 - 125j ohm."""
    from openem import farfield
    from validation import run as cases

    f0, chip, top, low, mid = 915e6, 15 - 125j, 13.75, -13.75, -6.85

    def turn(name, x, outer, inner):
        """The bend between two lines, with its two outer corners cut off at 1 mm."""
        cut = np.sign(inner - outer)
        return sheet(name, [(x[0], inner), (x[0], outer + cut), (x[0] + 1, outer), (x[1] - 1, outer),
                            (x[1], outer + cut), (x[1], inner)], 0)

    case = [(-30, 14), (-30, -15), (-25, -19.7), (25, -19.7), (30, -15), (30, 14), (27, 19.5), (10.1, 31),
            (8.6, 54), (4, 58.9), (-4, 58.9), (-8.6, 54), (-10.1, 31), (-27, 19.5)]
    objects = [{"name": "case", "shape": "polygon", "vertices": case, "range": [-1.25, 1.25], "axis": "z",
                "material": "ptfe"}, box("board", (-25, 25), (-15.75, 15.75), (-1, 0), "fr4")]
    step = {}
    for n, s in (("a", 1), ("b", -1)):
        def across(low_x, high_x, s=s):
            return tuple(sorted((s * low_x, s * high_x)))
        for i, y in enumerate((0.25, -4.8, -4.8, -11.7, -11.7, -9.85)):
            objects.append(box(f"line{n}{i}", across(4 * i + 1, 4 * i + 3), (y, 11.75), (0, 0)))
            step[f"line{n}{i}"] = [0.33, 0.8, 100]
        objects.append(sheet(f"start{n}", [(s * 1, 0.25), (s * 1, -0.75), (s * 2, -0.75), (s * 3, 0.25)], 0))
        objects += [turn(f"top{n}{i}", across(x, x + 6), top, 11.75) for i, x in enumerate((1, 9, 17))]
        objects += [turn(f"middle{n}", across(5, 11), mid, -4.8),
                    turn(f"bottom{n}", across(13, 19), low, -11.7)]
    half = [(3, -1.95), (3, -8.8), (11.1, -8.8), (12.1, -9.8), (12.1, -12.75), (11.1, low)]
    objects += [sheet("strip", half + [(-x, y) for x, y in half[::-1]], 0),
                box("near", (-25, 25), (-15.75, 15.75), (0, 1), "ptfe")]  # for the cells
    step |= {"near": [0.5, 0.5, 0.25], "board": [0.5, 0.5, 0.25], "strip": [0.33, 0.33, 100]}
    description = antenna("uhf_rfid_tag", objects, port("chip", (0, 0, 0), (2, 1.5, 0), "x"), 0.8, 1.03, 47,
                          [f0 / 1e9], 80, fine=fine, max_step=step)
    description["materials"]["fr4"] = {"permittivity": 4.5, "conductivity": 0.004}
    built, data, seconds = cases.solve(description, out)
    k = int(np.argmin(np.abs(data.freqs - f0)))
    z = complex(data.z_in("chip")[k])
    pattern = farfield.from_data(data.sim_data["chip"], built.far_fields[0], 1.0)[0]
    numbers = farfield.summary(pattern, f0, data.power_available("chip"), data.power_accepted("chip")[k])
    return _result(out, "uhf_rfid_tag", fine, built, seconds, {
        "resistance": z.real, "reactance": z.imag,
        "reflection for the chip, dB": float(20 * np.log10(abs((z - chip.conjugate()) / (z + chip)))),
        "realized gain at 50 ohm": numbers["realized_gain_dbi"]}, {}, data)


MODELS = (dipole_antenna_balun, pifa_handheld)
MEASURES = (uhf_rfid_tag, rf_coil)
#: What the pages report, read off their plots.
PUBLISHED = {
    # the impedance from the text, which has a reflection below -15 dB, the gain from the scale of figure 3
    "uhf_rfid_tag": {"values": {"resistance": 17.0, "reactance": 124.0, "realized gain at 50 ohm": -6.65}},
    # read off figure 4, where the width of the peak at half its height is written, 0.372928 MHz
    "rf_coil": {"values": {"resonance, MHz": 174.0, "quality": 467.0, "impedance, kohm": 335.0}},
    # the lowest of the points of figure 4, 5 MHz apart
    "pifa_handheld": {"resonance_hz": 2.135e9, "s11_db": -14.95},
    # the lowest of the points of figure 6, 25 MHz apart
    "dipole_antenna_balun": {"resonance_hz": 1.575e9, "s11_db": -13.1},
}
