# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Antennas. ``validation.comsol`` tells what the models share."""

from __future__ import annotations

import numpy as np

from validation.comsol.shapes import BOARD, PERMITTIVITY, box, sheet, circle, rod, port, many

#: What the pages report: in their text or read off their plots.
PUBLISHED = {
    "microstrip_patch_antenna_inset": {
        "lowest_reflection_hz": 1.574e9, "directivity_dbi": 6.9, "front_to_back_db": 15.0},
    "vivaldi_antenna": {"standing_wave_ratio_below": 2.35},
    "spiral_slot_antenna": {"s11_below_db": -10.4},
    "log_periodic_antenna": {"standing_wave_ratio_below": 2.0},
    "yagi_uda_antenna": {"lowest_reflection_hz": 2.457e9, "beamwidth_deg": 58.0},
    "dipole_antenna": {"resistance_ohm": 120.0},
}


def microstrip_patch_antenna_inset(fine: float = 1.0) -> dict:
    """"Microstrip Patch Antenna": a patch of 53 mm x 52 mm with its feed line set into it."""
    h, notch = BOARD, 15.5
    outline = [(-26.5, -26), (-8.6, -26), (-8.6, notch - 26), (-1.6, notch - 26), (-1.6, -26), (1.6, -26),
               (1.6, notch - 26), (8.6, notch - 26), (8.6, -26), (26.5, -26), (26.5, 26), (-26.5, 26)]
    return {"title": "microstrip_patch_antenna_inset", "unit": "mm",
            "frequency": {"min": 1.5, "max": 1.65, "unit": "GHz", "points": 151},
            "materials": {"board": {"permittivity": PERMITTIVITY}},
            "objects": [box("substrate", (-50, 50), (-50, 50), (0, h), "board"),
                        box("ground", (-50, 50), (-50, 50), (0, 0)), sheet("patch", outline, h)],
            "ports": [port("feed", (0, -26, h / 2), (3.2, 0, h))],
            "monitors": [{"type": "far_field", "name": "far",
                          "frequencies": [1.56, 1.565, 1.57, 1.575, 1.58, 1.585]}],
            "domain": {"padding": 48}, "boundaries": {"x": "pml", "y": "pml", "z": "pml"},
            "mesh": {"cells_per_wavelength": 30 * fine,
                     "min_cells": {"substrate": many((0, 0, 4), fine)},
                     "max_step": {"patch": [0.9 / fine, 0.9 / fine, 100]}}}


def vivaldi_antenna(fine: float = 1.0) -> dict:
    """"Vivaldi Antenna": a slot that opens as an exponential, fed by a microstrip line across it that
    is shorted to its far edge."""
    t, half = BOARD / 2, 0.25
    s = np.linspace(0, 70, 141)
    taper = np.stack([s - 15, np.exp(0.044 * s) - 1 + half], axis=1)
    turn = np.linspace(np.arcsin(half / 12), 2 * np.pi - np.arcsin(half / 12), 121)
    stub = np.stack([-40.5 + 12 * np.cos(turn), 12 * np.sin(turn)], axis=1)
    outline = [(-55, -40), (55, -40), *(taper[::-1] * [1, -1]), *stub[::-1], *taper, (55, 40), (-55, 40)]
    return {"title": "vivaldi_antenna", "unit": "mm",
            "frequency": {"min": 2, "max": 6.5, "unit": "GHz", "points": 181},
            "materials": {"board": {"permittivity": PERMITTIVITY}},
            "objects": [box("substrate", (-55, 55), (-40, 40), (-t, t), "board"), sheet("metal", outline, t),
                        box("line", (-27.6, -24.4), (-40, half), (-t, -t)),
                        box("short", (-27.6, -24.4), (half, half), (-t, t))],
            "ports": [port("feed", (-26, -40, 0), (3.2, 0, 2 * t))],
            "domain": {"padding": 38}, "boundaries": {"x": "pml", "y": "pml", "z": "pml"},
            "mesh": {"cells_per_wavelength": 20 * fine,
                     "min_cells": {"substrate": many((0, 0, 4), fine), "line": many((6, 0, 0), fine)},
                     "max_step": {"substrate": [0.8 / fine, 0.4 / fine, 50]}}}


def spiral_slot_antenna(fine: float = 1.0) -> dict:
    """"Spiral Slot Antenna": two slots that wind from the centre of a metal disk on a round board.
    The whole is turned by 19.5 degrees here, by which the feed lies along the grid."""
    h, back = BOARD, -np.arctan2(1, np.sqrt(8))
    s = np.linspace(0, 7 * np.pi, 421)[:, None]
    way = np.concatenate([np.cos(s), np.sin(s)], axis=1)
    arm = np.concatenate([1.5 * s * way, ((1.5 + 1.5 * s) * way)[::-1]])
    c, d = np.cos(back), np.sin(back)
    arm = arm @ np.array([[c, d], [-d, c]])
    half = np.sqrt(2)
    return {"title": "spiral_slot_antenna", "unit": "mm",
            "frequency": {"min": 1.5, "max": 4, "unit": "GHz", "points": 101},
            "materials": {"board": {"permittivity": PERMITTIVITY}},
            "objects": [{"name": "substrate", "shape": "cylinder", "axis": "z", "radius": 40, "length": h,
                         "center": [0, 0, h / 2], "material": "board"},
                        sheet("metal", circle(40), h, holes=[
                            arm, -arm, [(-half, -0.5), (half, -0.5), (half, 0.5), (-half, 0.5)]])],
            "ports": [port("feed", (0, 0, h), (1, 1, 0), "y")],
            "domain": {"padding": 50}, "boundaries": {"x": "pml", "y": "pml", "z": "pml"},
            "mesh": {"cells_per_wavelength": 20 * fine, "min_cells": {"substrate": many((0, 0, 3), fine)},
                     "max_step": {"metal": [0.35 / fine, 0.35 / fine, 50]}}}


def log_periodic_antenna(fine: float = 1.0, conformal: bool = True) -> dict:
    """"Log-Periodic Antenna": seven dipoles of rods of 5 mm radius on two bars, with the port at the
    short end of the bars and 300 ohm at the long one."""
    c0, r, ratio, gap = 299_792.458, 5.0, 1.27, 10.0
    longest = c0 / 250
    place = np.concatenate([[0], np.cumsum(longest / 8 * ratio ** -np.arange(6.0))])
    ends = (-r, place[-1] + r + 20)
    objects = [box(name, ends, (-10, 10), z) for name, z in (("lower", (-15, -5)), ("upper", (5, 15)))]
    for n, x in enumerate(place):
        arm = longest / 4 / ratio ** n
        for side in (1, -1):
            y = side * (-1) ** n
            objects.append(rod(f"rod{n}{'ul'[side < 0]}", (x, x), sorted((0, y * arm)),
                                (side * 10, side * 10), r, "y"))
    return {"title": "log_periodic_antenna", "unit": "mm",
            "frequency": {"min": 250, "max": 750, "unit": "MHz", "points": 101}, "materials": {},
            "objects": objects, "ports": [port("feed", (ends[1], 0, 0), (0, 20, gap))],
            "elements": [{"name": "stub", "center": [ends[0], 0, 0], "size": [0, 20, gap],
                          "voltage_axis": "z", "resistance": 300}],
            "domain": {"padding": 300}, "boundaries": {"x": "pml", "y": "pml", "z": "pml"},
            "mesh": {"cells_per_wavelength": 20 * fine, "conformal": conformal, "min_cells": {
                **{o["name"]: many((5, 0, 5), fine) for o in objects[2:]}, "lower": many((0, 6, 4), fine)}}}


def yagi_uda_antenna(fine: float = 1.0, conformal: bool = True) -> dict:
    """"Wi-Fi Booster Yagi-Uda Antenna": a dipole with a reflector and four directors on a bar of PTFE, 2.45
    GHz."""
    wave = 299.792458 / 2.45
    arm, d = 0.43 * wave / 2, 0.2 * wave
    r, gap = arm / 20, arm / 100
    objects = [box("bar", (-d - 1.5 * r, 4 * d + 1.5 * r), (-1.5 * r, 1.5 * r), (-r, r), "ptfe"),
               *(rod(name, (0, 0), (0, 0), sorted((side * gap / 2, side * (gap / 2 + arm))), r, "z")
                 for name, side in (("upper", 1), ("lower", -1))),
               rod("reflector", (-d, -d), (0, 0), (-0.24 * wave, 0.24 * wave), 1.2 * r, "z")]
    objects += [rod(f"director{i}", (i * d,) * 2, (0, 0), (-0.175 * wave, 0.175 * wave), r, "z")
                for i in range(1, 5)]
    return {"title": "yagi_uda_antenna", "unit": "mm",
            "frequency": {"min": 2.3, "max": 2.6, "unit": "GHz", "points": 151},
            "materials": {"ptfe": {"permittivity": 2.1}}, "objects": objects,
            "ports": [port("feed", (0, 0, 0), (1.4 * r, 1.4 * r, gap))],
            "monitors": [{"type": "far_field", "name": "far", "frequencies": [2.4, 2.45, 2.5]}],
            "domain": {"padding": 40}, "boundaries": {"x": "pml", "y": "pml", "z": "pml"},
            "mesh": {"cells_per_wavelength": 25 * fine, "conformal": conformal, "min_cells": {
                o["name"]: many((6, 6, 30), fine) for o in objects[1:]}}}


def dipole_antenna(fine: float = 1.0, conformal: bool = True) -> dict:
    """"Dipole Antenna": two arms of 1 m length and 5 cm radius, for a wavelength of 4 m."""
    arm, r, gap = 1000.0, 50.0, 10.0
    return {"title": "dipole_antenna", "unit": "mm",
            "frequency": {"min": 60, "max": 90, "unit": "MHz", "points": 61}, "materials": {},
            "objects": [rod(name, (0, 0), (0, 0), sorted((side * gap / 2, side * (gap / 2 + arm))), r, "z")
                        for name, side in (("upper", 1), ("lower", -1))],
            "ports": [port("feed", (0, 0, 0), (1.4 * r, 1.4 * r, gap))],
            "monitors": [{"type": "far_field", "name": "far", "frequencies": [70, 74.948, 80]}],
            "domain": {"padding": 1000}, "boundaries": {"x": "pml", "y": "pml", "z": "pml"},
            "mesh": {"cells_per_wavelength": 20 * fine, "conformal": conformal,
                     "min_cells": {name: many((8, 8, 40), fine) for name in ("upper", "lower")}}}


#: Radius and distance in metres of the ends of two rods with the port between them.
BETWEEN = {"yagi_uda_antenna": (0.43 * 299.792458e-3 / 2.45 / 40, 0.43 * 299.792458e-3 / 2.45 / 200),
           "dipole_antenna": (0.05, 0.01)}

MODELS = (
    microstrip_patch_antenna_inset,
    vivaldi_antenna,
    spiral_slot_antenna,
    log_periodic_antenna,
    yagi_uda_antenna,
    dipole_antenna)
