# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Couplers and filters, on boards and in cavities. ``validation.comsol`` tells what the models share."""

from __future__ import annotations

import numpy as np

from validation.comsol.shapes import BOARD, PERMITTIVITY, box, sheet, circle, port, wave, many, circuit

#: What the pages report: in their text or read off their plots.
PUBLISHED = {
    "branch_line_coupler": {
        "s21_db": -3.0, "s31_db": -3.0, "phase_difference_deg": 89.9, "box_resonance_hz": 4.6e9},
    "coupled_line_filter": {"reflection_zeros_hz": [3.463e9, 3.587e9, 3.63e9]},
    "cascaded_cavity_filter": {"reflection_zeros_hz": [3.3353e9, 3.342e9, 3.3477e9]},
    "substrate_integrated_waveguide": {"s21_6ghz_db": -38.9},
    "lumped_element_filter": {"s21_1ghz_db": -6.0, "s21_2ghz_db": -29.7},
    "rat_race_coupler": {"s21_db": -3.0, "s31_db": -3.0, "s41_below_db": -30.0},
    "cylindrical_cavity_filter_evanescent": {"lowest_reflection_hz": 3.53e9},
    "notch_filter_srr": {"notch_hz": 2.4e9, "s21_notch_db": -16.4},
}


def branch_line_coupler(fine: float = 1.0) -> dict:
    """"Branch-Line Coupler": two lines joined by two branches, in a metal box."""
    h, w = BOARD, 3.2
    strips = [box(f"line{s}{t}", (s * 8.4 - w / 2, s * 8.4 + w / 2), sorted((t * 6.5, t * 20)), (h, h))
              for s in (-1, 1) for t in (-1, 1)]
    strips += [box(f"main{s}", sorted((s * 6.8, s * 11.8)), (-6.5, 6.5), (h, h)) for s in (-1, 1)]
    strips += [box(f"branch{t}", (-6.8, 6.8), sorted((t * 6.5, t * 9.5)), (h, h)) for t in (-1, 1)]
    return circuit(
        "branch_line_coupler", [box("substrate", (-20, 20), (-20, 20), (0, h), "board"), *strips],
        # 1 the input, 2 straight on, 3 coupled, 4 isolated
        [port(n, (x * 8.4, y * 20, h / 2), (w, 0, h))
         for n, x, y in (("1", -1, -1), ("2", -1, 1), ("3", 1, 1), ("4", 1, -1))],
        1, 5, 401, [(-20, 20), (-22.5, 22.5), (0, 7.62)], fine=fine, drive="1",
        min_cells={"substrate": (0, 0, 5), **{s["name"]: (8, 0, 0) for s in strips[:6]},
                   "branch-1": (0, 8, 0), "branch1": (0, 8, 0)})


def coupled_line_filter(fine: float = 1.0) -> dict:
    """"Coupled-Line Bandpass Filter": five half-wave strips side by side on a thin board in a metal box."""
    h, w = 0.508, 1.13
    strips = [(-3.009, -20, 15), (-1.83, -12.5, 25), (0, 0, 25), (1.83, 12.5, 25), (3.009, 20, 15)]
    return circuit(
        "coupled_line_filter",
        [box("substrate", (-6.25, 6.25), (-27.5, 27.5), (0, h), "board")]
        + [box(f"strip{i}", (x - w / 2, x + w / 2), (y - n / 2, y + n / 2), (h, h))
           for i, (x, y, n) in enumerate(strips)],
        [port("1", (-3.009, -27.5, h / 2), (w, 0, h)), port("2", (3.009, 27.5, h / 2), (w, 0, h))],
        3, 4.2, 601, [(-6.25, 6.25), (-30, 30), (0, 5)], fine=fine, drive="1",
        cells=60, min_cells={"substrate": (0, 0, 9), **{f"strip{i}": (8, 0, 0) for i in range(5)}})


def cascaded_cavity_filter(fine: float = 1.0) -> dict:
    """"Cascaded Rectangular Cavity Filter": three cavities of 100 mm x 50 mm x 50 mm, joined by
    slots, with a shorted microstrip line over a slot at either end. Everything is cut out of a
    block of metal."""
    d, parts, ports = BOARD, [box("middle", (-50, 50), (-25, 25), (-25, 25), "air")], []

    def slot(x, half):
        return [(x[0], -half), (x[1], -half), (x[1], half), (x[0], half)]

    def plate(name, x, z, holes):
        return sheet(name, slot(x, 25), z, holes)

    for name, s in (("1", -1), ("2", 1)):
        def along(a, b, s=s):
            return sorted((s * a, s * b))
        parts += [box(f"cavity{name}", along(12.5, 112.5), (-25, 25), (25, 75), "air"),
                  box(f"lid{name}", along(79.1667, 112.5), (-25, 25), (75, 95), "air"),
                  box(f"board{name}", along(79.1667, 112.5), (-25, 25), (75, 75 + d), "board"),
                  plate(f"ground{name}", along(12.5, 112.5), 75, [slot(along(93, 96), 22.5)]),
                  box(f"strip{name}", along(93, 106), (-1.6, 1.6), (75 + d, 75 + d)),
                  box(f"short{name}", along(93, 93), (-1.6, 1.6), (75, 75 + d))]
        ports.append(port(name, (s * 106, 0, 75 + d / 2), (0, 3.2, d)))
    parts.append(plate("floor", (-112.5, 112.5), 25, [slot((s * 28.5 - 1.75, s * 28.5 + 1.75), 13.2)
                                                      for s in (-1, 1)]))
    return {"title": "cascaded_cavity_filter", "unit": "mm",
            "frequency": {"min": 3.3, "max": 3.38, "unit": "GHz", "points": 801},
            "materials": {"board": {"permittivity": PERMITTIVITY}},
            "objects": [box("block", (-120, 120), (-30, 30), (-30, 100)), *parts], "ports": ports,
            "drive": "1", "domain": {"center": [0, 0, 35], "size": [240, 60, 130]}, "boundaries":
            {"x": "pec", "y": "pec", "z": "pec"}, "run": {"time": 1.5e-6, "shutoff": 1e-6},
            "mesh": {"cells_per_wavelength": 60 * fine, "min_cells": {
                **{f"board{n}": many((0, 0, 3), fine) for n in "12"},
                **{f"strip{n}": many((0, 4, 0), fine) for n in "12"}}}}


def substrate_integrated_waveguide(fine: float = 1.0) -> dict:
    """"Substrate Integrated Waveguide": a guide between two rows of vias, fed by microstrip lines
    with a short taper. The board goes on into the absorbing layers at its sides."""
    h, w = BOARD, 3.2
    vias = [{"name": f"via{s}{i}", "shape": "cylinder", "axis": "z", "radius": 0.5, "length": h,
             "center": [s * 5.25, -9.75 + 1.5 * i, h / 2], "material": "pec"}
            for s in (-1, 1) for i in range(14)]
    tapers = [sheet(f"taper{t}", [(-w / 2, t * 12), (-4.75, t * 9.75), (4.75, t * 9.75), (w / 2, t * 12)], h)
              for t in (-1, 1)]
    return circuit(
        "substrate_integrated_waveguide",
        [box("substrate", (-20, 20), (-15, 15), (0, h), "board"),
         box("topper", (-6.25, 6.25), (-9.75, 9.75), (h, h)),
         box("line-1", (-w / 2, w / 2), (-15, -9.75), (h, h)),
         box("line1", (-w / 2, w / 2), (9.75, 15), (h, h)), *tapers, *vias],
        [port("1", (0, -15, h / 2), (w, 0, h)), port("2", (0, 15, h / 2), (w, 0, h))],
        6, 11, 251, [(-10, 10), (-18.75, 18.75), (0, 7.62)], fine=fine, drive="1", z_top="pml", sides="pml",
        min_cells={"substrate": (0, 0, 5), "line1": (8, 0, 0)}) | {"mesh": {
            "cells_per_wavelength": 25 * fine, "min_cells": {"substrate": many((0, 0, 5), fine)},
            "max_step": {"topper": [0.25 / fine, 0.25 / fine, 50]}}}


def lumped_element_filter(fine: float = 1.0) -> dict:
    """"A Low-Pass and Band-Pass Filter Using Lumped Elements", the low-pass one: three inductors
    and two capacitors on pads between two microstrip lines, for 1 GHz."""
    h, w, f, z0 = BOARD, 3.2, 1e9, 50.0
    inner, outer = 2 * z0 / (2 * np.pi * f), 0.618 * z0 / (2 * np.pi * f)
    shunt = 1.618 / (2 * np.pi * f * z0)
    objects = [box("substrate", (-8, 8), (-15, 15), (0, h), "board"),
               box("line-1", (-w / 2, w / 2), (-15, -3.1), (h, h)),
               box("line1", (-w / 2, w / 2), (3.1, 15), (h, h)),
               box("node-1", (-0.25, 0.25), (-2.1, -0.5), (h, h)),
               box("node1", (-0.25, 0.25), (0.5, 2.1), (h, h)),
               box("pad", (-3.25, -1.25), (-2.3, 2.3), (h, h))]
    objects += [{"name": f"via{i}", "shape": "cylinder", "axis": "z", "radius": 0.4, "length": h,
                 "center": [-2.25, 1.5 * i, h / 2], "material": "pec"} for i in (-1, 0, 1)]
    elements = [{"name": f"L{i}", "center": [0, y, h], "size": [0.5, 1, 0], "voltage_axis": "y",
                 "inductance": value} for i, y, value in ((1, -2.6, outer), (2, 0, inner), (3, 2.6, outer))]
    elements += [{"name": f"C{i}", "center": [-0.75, y, h], "size": [1, 0.5, 0], "voltage_axis": "x",
                  "capacitance": shunt} for i, y in ((1, -1.3), (2, 1.3))]
    return circuit(
        "lumped_element_filter", objects,
        [port("1", (0, -15, h / 2), (w, 0, h)), port("2", (0, 15, h / 2), (w, 0, h))],
        0.2, 2, 181, [(-8, 8), (-18.75, 18.75), (0, 8)], fine=fine, drive="1", z_top="pml", sides="pml",
        min_cells={}, elements=elements) | {"run": {"shutoff": 1e-8}, "mesh": {
            "cells_per_wavelength": 20 * fine, "min_cells": {"substrate": many((0, 0, 8), fine)},
            "max_step": {"pad": [0.2 / fine, 0.3 / fine, 50], "node1": [0.15 / fine, 0.3 / fine, 50],
                         "node-1": [0.15 / fine, 0.3 / fine, 50], "line1": [0.4 / fine, 1 / fine, 50],
                         "line-1": [0.4 / fine, 1 / fine, 50]}}}


def rat_race_coupler(fine: float = 1.0) -> dict:
    """"Rat-Race Coupler": a ring of one and a half wavelengths at 3 GHz with four lines, in a round
    metal box of 27.5 mm radius and 7.62 mm height with a post in its middle; the box stands in a
    block of metal here. Two of the lines run at 60 degrees to the grid, and so do their ports."""
    h, w, ring, reach = BOARD, 3.2, 14.7, 25.0
    corners = [np.array([[c, -s], [s, c]]) @ [side * 2 * w, reach]
               for c, s in ((np.cos(t), np.sin(t)) for t in np.pi / 3 * np.arange(6)) for side in (1, -1)]
    objects = [box("block", (-30, 30), (-30, 30), (0, 9)),
               {"name": "air", "shape": "cylinder", "axis": "z", "radius": 27.5, "length": 7.62,
                "center": [0, 0, 3.81], "material": "air"},
               {"name": "substrate", "shape": "polygon", "axis": "z", "range": [0, h],
                "vertices": [[float(v) for v in c] for c in corners], "material": "board"},
               {"name": "post", "shape": "cylinder", "axis": "z", "radius": 5, "length": 7.62,
                "center": [0, 0, 3.81], "material": "pec"},
               sheet("ring", circle(ring + 0.7), h, holes=[circle(ring - 0.7)])]
    ports = []
    # 2 at the top, then 1, 3 and 4 every 60 degrees to the left
    for name, turn in (("2", 0), ("1", 60), ("3", 120), ("4", 180)):
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        arm = [(-w / 2, ring), (w / 2, ring), (w / 2, reach), (-w / 2, reach)]
        objects.append(sheet(f"line{name}", [(u * c - v * s, u * s + v * c) for u, v in arm], h))
        ports.append(port(name, (-reach * s, reach * c, h / 2), (w, 0, h), turn=turn % 180))
    ports.sort(key=lambda p: p["name"])
    return circuit("rat_race_coupler", objects, ports, 1, 5, 401, [(-30, 30), (-30, 30), (0, 9)],
                    fine=fine, drive="1", min_cells={"substrate": (0, 0, 4)}) | {"mesh": {
                        "cells_per_wavelength": 20 * fine, "min_cells": {"substrate": many((0, 0, 4), fine)},
                        "max_step": {"ring": [0.3 / fine, 0.3 / fine, 50]}}}


def cylindrical_cavity_filter_evanescent(fine: float = 1.0, conformal: bool = True) -> dict:
    """"Evanescent Mode Cylindrical Cavity Filter": a round cavity of 25 mm radius and 100 mm length
    with a ring of PTFE in it, fed through a slot in either end by a shorted microstrip line."""
    d, far = BOARD, 100.0
    parts = [{"name": name, "shape": "cylinder", "axis": "z", "radius": r, "length": n, "center": [0, 0, 50],
              "material": m} for name, r, n, m in (("cavity", 25, far, "air"), ("ring", 25, 20, "ptfe"),
                                                   ("bore", 15, 20, "air"))]
    ports = []
    for name, s, at, out in (("1", 1, 0.0, -1), ("2", -1, far, 1)):
        below = sorted((at, at + out * d))
        parts += [box(f"board{name}", (-30, 30), (-30, 30), below, "board"),
                  sheet(f"end{name}", [(-30, -30), (30, -30), (30, 30), (-30, 30)], at,
                        holes=[[(-21, -1.5), (21, -1.5), (21, 1.5), (-21, 1.5)]]),
                  box(f"strip{name}", (-1.6, 1.6), sorted((-1.5 * s, 23.5 * s)), (at + out * d,) * 2),
                  box(f"short{name}", (-1.6, 1.6), (-1.5 * s, -1.5 * s), below)]
        ports.append(port(name, (0, 23.5 * s, at + out * d / 2), (3.2, 0, d)))
    return {"title": "cylindrical_cavity_filter_evanescent", "unit": "mm",
            "frequency": {"min": 3.45, "max": 3.61, "unit": "GHz", "points": 321},
            "materials": {"board": {"permittivity": PERMITTIVITY}, "ptfe": {"permittivity": 2.1}},
            "objects": [box("block", (-30, 30), (-30, 30), (0, far)), *parts], "ports": ports, "drive": "1",
            "domain": {"center": [0, 0, 50], "size": [60, 60, 140]},
            "boundaries": {"x": "pec", "y": "pec", "z": "pec"}, "run": {"time": 1e-6, "shutoff": 1e-6},
            "mesh": {"cells_per_wavelength": 50 * fine, "conformal": conformal, "min_cells": {
                **{f"board{n}": many((0, 0, 3), fine) for n in "12"},
                **{f"strip{n}": many((4, 0, 0), fine) for n in "12"}}}}


def notch_filter_srr(fine: float = 1.0) -> dict:
    """"Notch Filter Using a Split Ring Resonator": a square ring with a slit, 0.1 mm beside a
    microstrip line. The board goes on under the absorber where the page bounds it.

    The lowest transmission lies at 2.423, 2.412, 2.395 and 2.361 GHz with ``fine`` 2, 1.4, 1 and 0.7, and at
    2.40 GHz on the page: it settles about 1 % above the page."""
    h, line = BOARD, (16.4, 19.6)
    ring = [(0.5, 16.3), (13, 16.3), (16, 13.3), (16, -12.7), (13, -15.7), (-13, -15.7), (-16, -12.7),
            (-16, 13.3), (-13, 16.3), (-0.5, 16.3), (-0.5, 13.3), (-13, 13.3), (-13, -12.7), (13, -12.7),
            (13, 13.3), (0.5, 13.3)]
    out = circuit(
        "notch_filter_srr",
        [box("substrate", (-30, 30), (-60, 60), (0, h), "board"), box("line", (-30, 30), line, (h, h)),
         sheet("ring", ring, h), box("slit", (-13, 13), (16.3, 16.4), (h, h + 0.5), "air")],
        [wave("1", (-30, 18, 8), (0, 24, 16), "+"), wave("2", (30, 18, 8), (0, 24, 16), "-")],
        2.1, 2.7, 241, [(-30, 30), (-35, 35), (0, 25)], fine=fine, z_top="pml", sides="pml", drive="all",
        min_cells={"substrate": (0, 0, 10), "line": (0, 8, 0), "slit": (0, 2, 0)}, run={"time": 1.5e-7})
    # the slit and the corners of the ring set its resonance: with cells twice as large it is 3 % lower
    out["mesh"]["max_step"] = {"ring": [0.5 / fine, 0.5 / fine, 100]}
    return out


MODELS = (
    branch_line_coupler,
    coupled_line_filter,
    cascaded_cavity_filter,
    substrate_integrated_waveguide,
    lumped_element_filter,
    rat_race_coupler,
    cylindrical_cavity_filter_evanescent,
    notch_filter_srr)
