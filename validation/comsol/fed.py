# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Antennas at the end of a coaxial cable. ``validation.comsol`` tells what the models share.

On the pages the port lies on the cross-section of the cable, and nothing is behind it. Here the cable
is closed behind that plane, with the port between its inner conductor and the end wall.
"""

from __future__ import annotations

import numpy as np

from validation.comsol.shapes import antenna, box, cable, circle, cone, lofted, rod, sheet, wave, wire

#: What the pages report: in their text or read off their plots. Gains are realized gains in dBi, by
#: the frequency in GHz.
PUBLISHED = {
    "circularly_polarized_antenna": {"gain_dbi": {1.57542: 6.79}, "axial_ratio_db": 0.3},
    "sierpinski_fractal_monopole_antenna": {"gain_dbi": {1.6: 4.98}, "s11_below_db": {1.6: -10, 3.0: -10}},
    # read off the plot of S11
    "biconical_antenna": {"s11_db": [[1.5, -10.3], [1.7, -12.6], [1.9, -16.6], [2.1, -24.7], [2.3, -30.0],
                                     [2.5, -19.0], [2.7, -14.6], [2.9, -12.1], [3.1, -10.6]]},
    "helical_antenna": {"gain_dbi": {4.77: 10.6}, "s11_below_db": {0.385: -10, 4.77: -10}},
    "double_ridged_horn_antenna": {"directivity_dbi": {6.0: 12.9}, "standing_wave_ratio_below": 1.7},
}


def circularly_polarized_antenna(fine: float = 1.0) -> dict:
    """"Circularly Polarized Antenna for GPS Applications": a square patch without two of its corners."""
    h, w, c = 1.524, 50.28 / 2, 3.5
    line, feed = cable(0, -2, h, center=(0, -10), inner=0.5)
    patch = [(c - w, -w), (w, -w), (w, w - c), (w - c, w), (-w, w), (-w, c - w)]
    return antenna(
        "circularly_polarized_antenna",
        [box("substrate", (-50, 50), (-50, 50), (0, h), "board"),
         sheet("ground", [(-50, -50), (50, -50), (50, 50), (-50, 50)], 0, [circle(2.05, (0, -10))]),
         *line[:2], sheet("patch", patch, h), line[2]],
        feed, 1.45, 1.7, 251, [1.57542], 48, fine=fine,
        max_step={"filling": [0.4, 0.4, 0.5], "substrate": [100, 100, 0.4], "patch": [1, 1, 100]})


def sierpinski_fractal_monopole_antenna(fine: float = 1.0) -> dict:
    """"Sierpinski Fractal Monopole Antenna": 81 triangles that touch at their corners."""
    line, feed = cable(-50, -55, -48, wall=0.45)
    corners = [(0, 0)]
    for by in (1, 2, 4, 8):
        corners = [(z + up, x + side) for up, side in ((0, 0), (7 * by, 4 * by), (7 * by, -4 * by))
                   for z, x in corners]
    tall = np.sqrt(3) / 1.75

    def plate(name, outline):
        return {"name": name, "shape": "polygon", "axis": "y", "range": [-2.5, 2.5], "material": "pec",
                "vertices": [[float(x), float(z * tall - 48)] for z, x in outline]}

    return antenna(
        "sierpinski_fractal_monopole_antenna",
        [box("fractal", (-33, 33), (-3, 3), (-48, 63), "air"),
         rod("ground", (0, 0), (0, 0), (-55, -50), 100, "z"), *line,
         plate("foot", [(0, 1.6), (0, -1.6), (7, -4), (7, 4)]),
         *(plate(f"plate{i}", [(z, x), (z + 7, x + 4), (z + 7, x - 4)]) for i, (z, x) in enumerate(corners))],
        feed, 1.2, 3.4, 221, [1.6, 3.0], 50, fine=fine,
        max_step={"filling": [0.4, 0.4, 1], "fractal": [1, 1.25, 1]})


def biconical_antenna(fine: float = 1.0) -> dict:
    """"Biconical Antenna": two hollow cones, tip to tip and open at their wide ends, on a cable that comes
    from the side between them. Their wall, a surface on the page, is 1 thick here and lies inside. The outer
    conductor of the cable is a surface of radius 2.05 on the page. It is one cell thick here and lies
    outside, so that it goes to that surface with the mesh. Its end faces the tips of the cones: with finite
    elements a wall of .5 in place of .1 shifts the match from 2.24 to 2.37 GHz."""
    slope, wall, floor = np.tan(np.radians(40)), 1.0, 3.0
    tip = 51 - 51 * slope
    hole = tip + floor * slope - wall / np.cos(np.radians(40))
    turn = np.linspace(0, np.pi / 2, 13)
    bend = np.stack([2.05 * np.sin(turn) - 2.05, 0 * turn, 3.25 - 2.05 * np.cos(turn)], axis=1).tolist()
    objects = []
    for s in (-1, 1):
        objects += [cone(f"cone{s}", (0, 0), (tip, 51), (s * 3.25, s * 54.25)),
                    cone(f"inside{s}", (0, 0), (hole, hole + (52 - floor) * slope),
                         (s * (3.25 + floor), s * 55.25), "air"),
                    box(f"cutout{s}", (-10, -2), (-4.5, 4.5), sorted((s * 2, s * 5)), "air")]
    x, z, shell, gap = (-9.0, -4.0), 1.2, 0.2 / fine, 0.5
    down = [(u, v, -w) for u, v, w in bend]
    objects += [rod("jacket", (x[0] - gap - shell, x[1]), (0, 0), (z, z), 2.05 + shell, "x"),
                {**rod("filling", (x[0] - gap, x[1]), (0, 0), (z, z), 2.05, "x"), "material": "ptfe"},
                wire("pin", [(x[0], 0, z), (-3, 0, z), *bend], 0.635),
                wire("return", [(-7, 0, -z), (-3, 0, -z), *down], 0.635)]
    feed = {"name": "feed", "center": [x[0] - gap / 2, 0, z], "size": [gap, 0, 0], "voltage_axis": "x",
            "impedance": 50}
    return antenna("biconical_antenna", [box("middle", (-10, 3), (-3, 3), (-4, 4), "air"), *objects],
                   feed, 1.4, 3.6, 221, [1.9], 52, fine=fine,
                   max_step={"middle": [0.2, 0.2, 0.2], "filling": [0.5, 0.4, 0.4], "cone1": [0.6, 0.6, 0.6],
                             "cone-1": [0.6, 0.6, 0.6]})


def helical_antenna(fine: float = 1.0, conformal: bool = True) -> dict:
    """"Two-Arm Helical Antenna": two arms of five turns, one on the cable and one on the ground."""
    pitch, turns = 15.7, 5
    t = np.linspace(0, 2 * np.pi * turns, 36 * turns + 1)
    arc = np.linspace(0, np.pi, 19)[1:]
    arm = np.concatenate([np.stack([10 * np.cos(t), 10 * np.sin(t), pitch * t / (2 * np.pi)], axis=1),
                          np.stack([5 + 5 * np.cos(arc), 5 * np.sin(arc), 0 * arc + pitch * turns], axis=1)])
    line, feed = cable(-3, -13, 0, center=(10, 0))
    turn = np.linspace(np.arccos(6 / 8), np.pi - np.arccos(6 / 8), 13)
    stub = 8 * np.stack([np.cos(turn), np.sin(turn)], axis=1)   # up to z = 7 it ends at x = -6 and x = 6
    disk = 50 + 299.792458 / 0.385 / 4
    return antenna(
        "helical_antenna",
        [box("inside", (-12.05, 12.05), (-12, 12), (-3, 81), "air"),
         *(box(f"gap{s}", sorted((s * 6, s * 7)), (-2.05, 2.05), (-0.5, 3.5), "air") for s in (1, -1)),
         rod("ground", (0, 0), (0, 0), (-13, -3), disk, "z"), *line,
         rod("pin2", (-10, -10), (0, 0), (-3, 0), 0.635, "z"),
         *({"name": f"ball{s}", "shape": "sphere", "center": [s * 10.0, 0.0, 1.5], "radius": 3.6,
            "material": "pec"} for s in (1, -1)),
         {"name": "stub", "shape": "polygon", "axis": "z", "range": [-3.0, 7.0],
          "vertices": [*stub.tolist(), *(-stub).tolist()], "material": "pec"},
         cone("top", (0, 0), (8, 8), (7, 12)),
         wire("arm1", arm, 1.0), wire("arm2", arm * [-1, -1, 1], 1.0)],
        feed, 0.3, 5.0, 941, [0.385, 4.77], 100, fine=fine, cells=16, conformal=conformal,
        max_step={"filling": [0.4, 0.4, 1], "inside": [0.5, 0.5, 0.5],
                  "gap1": [0.2, 0.5, 0.5], "gap-1": [0.2, 0.5, 0.5]})


def double_ridged_horn_antenna(fine: float = 1.0) -> dict:
    """"Double-Ridged Horn Antenna": a flare with two ridges whose slot opens as an exponential."""
    slot, wall = 0.9, 2.0                       # half the slot; the walls of the page have no thickness
    s = np.linspace(0, 150, 101)
    edge = np.exp(0.028 * s) - 1 + slot
    high, around = edge[-1], ((-1, -1), (1, -1), (1, 1), (-1, 1))

    def flare(name, more, material):
        ends = ((-128.0 - more, 25, 15), (-100.0, 25, 15), (50.0, 95, high))
        return lofted(name, [[(x, u * (y + more), v * (z + more)) for u, v in around] for x, y, z in ends],
                      material)

    ridges = [{"name": f"ridge{t}", "shape": "polygon", "axis": "y", "range": [-3.5, 3.5], "material": "pec",
               "vertices": [[-120.15, t * 15.0], [-120.15, t * slot],
                            *([float(a - 100), float(t * b)] for a, b in zip(s[:-1], edge[:-1])),
                            [49.0, t * (high + 0.5)], [-100.0, t * 15.5]]} for t in (-1, 1)]
    # the cable goes on behind its port
    x, top, end = -117.5, 23.0, 400.0
    line = [rod("jacket", (x, x), (0, 0), (15, end), 2.65, "z"),
            {**rod("filling", (x, x), (0, 0), (slot, end), 2.05, "z"), "material": "ptfe"},
            rod("pin", (x, x), (0, 0), (-slot, end), 0.635, "z")]
    return antenna(
        "double_ridged_horn_antenna",
        [box("slot", (-121, -100), (-4, 4), (-slot, slot), "air"),
         flare("horn", wall, "pec"), flare("inside", 0.0, "air"), *ridges, *line],
        wave("feed", (x, 0, top), (4.6, 4.6, 0), "-"), 1.9, 6.1, 211, [2, 3, 4, 5, 6], 40, fine=fine,
        max_step={"horn": [2, 2, 2], "filling": [0.3, 0.3, 1], "slot": [1, 1, 0.3]},
        domain={"center": [-40, 0, 0], "size": [260, 274, 218]}, conformal=True)


MODELS = (circularly_polarized_antenna, sierpinski_fractal_monopole_antenna, biconical_antenna,
          helical_antenna, double_ridged_horn_antenna)
