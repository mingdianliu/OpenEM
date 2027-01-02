# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Antennas with several elements, in a radome or made of a frame. The elements of an array are fed in the
same run. ``validation.comsol`` tells what the models share."""

from __future__ import annotations

import pathlib

import numpy as np

from validation.comsol.lines import _result
from validation.comsol.shapes import BOARD, antenna, box, cable, circle, port, rod, sheet, wire

#: What the pages report: in their text or read off their plots.
PUBLISHED = {
    "dipole_antenna_array": {"values": {"beamwidth deg": 8.6, "first side lobe dB": 9.21 - 22.3}},
    "monopole_antenna_array": {"values": {
        "gain with one driven dBi": 4.07, "gain at -90 deg dBi": 7.41, "gain at -45 deg dBi": 7.42,
        "gain at 0 deg dBi": 7.57, "gain at 45 deg dBi": 7.43, "gain at 90 deg dBi": 7.42}},
    "radome_antenna": {"gain_dbi": {"1.62": 12.1}},
    "biconical_frame_antenna": {"gain_dbi": {"0.07": 1.55}},
}


def fed_together(out, description, f0: float, step: float, turn: float = 0.0) -> tuple:
    """Run an antenna with all its ports driven, each later than the one before it by ``turn`` degrees at
    ``f0``, and return the pattern at ``f0``, its numbers, and what the run says."""
    import time

    from openem import farfield, rf
    from openem import spec as sp
    from openem.nb import backend

    built = sp.build(description)
    backend.WORK_DIR = pathlib.Path(out) / "work"
    names = [p.name for p in built.ports]
    late = [n * turn / 360 / f0 for n in range(len(names))]
    delays = {name: t - min(late) for name, t in zip(names, late)}
    started = time.time()
    data = rf.solve_together(built.sim, built.ports, built.freqs, delays=delays, verbose=False)
    k = int(np.argmin(np.abs(data.freqs - f0)))
    pattern = farfield.from_data(data.sim_data, built.far_fields[0], step)[0]
    numbers = farfield.summary(pattern, f0, data.power_available()[k], data.power_accepted()[k])
    return pattern, numbers, built, time.time() - started


def dipole_antenna_array(out, fine: float = 1.0) -> dict:
    """"Modeling of Dipole Antenna Array Using the Boundary Element Method": twelve dipoles of 135 mm x 5 mm x
    5 mm, 150 mm apart, at 1 GHz."""
    from openem import farfield

    objects, ports = [], []
    for n in range(12):
        y = 150.0 * (n - 5.5)
        objects += [box(f"arm{n}{s}", sorted((s * 2.5, s * 67.5)), (y - 2.5, y + 2.5), (-2.5, 2.5))
                    for s in (-1, 1)]
        ports.append(port(f"{n + 1}", (0, y, 0), (5, 5, 5), "x"))
    description = antenna("dipole_antenna_array", objects, ports[0], 0.9, 1.1, 21, [1.0], 90, fine=fine,
                          max_step={o["name"]: (2.5, 1.25, 1.25) for o in objects})
    description["ports"] = ports
    pattern, row, built, seconds = fed_together(out, description, 1e9, 0.5)
    angle, d = pattern.cut("yz")
    front = np.abs(angle) <= 90                               # the other half is its mirror image
    angle, d = angle[front], d[front]
    main, side = farfield.lobes(angle, d)[:2]
    return _result(out, "dipole_antenna_array", fine, built, seconds, {
        "beamwidth deg": farfield.beamwidth(angle, d),
        "first side lobe dB": float(10 * np.log10(side[1] / main[1])),
        "directivity dBi": row["directivity_dbi"]}, {}, None, angle=angle, directivity=d)


def _monopoles(name, fine: float, closed=()) -> dict:
    """Four wires on a board, each the inner conductor of a cable through the ground plane. The cables
    numbered in ``closed`` end in metal, the others in a port."""
    h, at = 5.0, 299.792458 / 2.4 * 0.47 * (np.arange(4) - 1.5)
    objects, ports = [box("board", (-30, 30), (-120, 120), (0, h), "board"),
                      sheet("ground", [(-30, -120), (30, -120), (30, 120), (-30, 120)], 0,
                            [circle(2.35, (0, y)) for y in at])], []
    for n, y in enumerate(at):
        parts, feed = cable(0, -5, 36, (0, y), 0.5, 2.35)
        if n + 1 in closed:
            parts.append(rod("plug", (0, 0), (y, y), (-5.5, -5), 2.35, "z"))
        else:
            ports.append({**feed, "name": f"{n + 1}"})
        parts.append(sheet("patch", circle(5.5, (0, y)), h))
        objects += [{**p, "name": f"{p['name']}{n}"} for p in parts]
    steps = {f"{k}{n}": v for n in range(4)
             for k, v in (("filling", (0.4, 0.4, 0.5)), ("patch", (0.5, 0.5, 100)))}
    description = antenna(name, objects, ports[0], 2.3, 2.5, 21, [2.4], 45, fine=fine,
                          max_step=steps, conformal=True)
    return {**description, "ports": ports}


def monopole_antenna_array(out, fine: float = 1.0) -> dict:
    """"Monopole Antenna Array": four monopoles at 2.4 GHz, 0.47 wavelengths apart, with one of them driven
    while the cables of the others end in metal, and all of them at an even phase from each to the next."""
    values, curves, took = {}, {}, 0.0
    for name, closed, turn in (("one", (2, 3, 4), 0), *((str(a), (), a) for a in (-90, -45, 0, 45, 90))):
        pattern, row, built, seconds = fed_together(
            pathlib.Path(out) / name, _monopoles("monopole_antenna_array", fine, closed), 2.4e9, 3.0, turn)
        label = "gain with one driven dBi" if closed else f"gain at {turn} deg dBi"
        values[label], took = row["realized_gain_dbi"], took + seconds
        curves[f"directivity_{name}"] = pattern.directivity
    return _result(out, "monopole_antenna_array", fine, built, took, values, {}, None, **curves)


def radome_antenna(fine: float = 1.0) -> dict:
    """"Radome Antenna": a patch on a round board in a housing of PTFE, under a half sphere of quartz glass,
    over a metal cavity that PTFE fills. The cavity, a surface on the page, has a wall one cell thick here,
    outside that surface: thinner than a cell it has openings on the grid and the directivity is .6 dB low."""
    h, z, shell = BOARD, -40 + BOARD / 2, 3 / fine
    half = [(1.5, -25), (1.5, -8), (6.5, -8), (6.5, -25), (25.5, -25), (25.5, 25)]
    outline = half + [(-u, v) for u, v in half[::-1]]

    def drum(name, radius, low, high, material="pec"):
        return {**rod(name, (0, 0), (0, 0), (low, high), radius, "z"), "material": material}

    def ball(name, radius, material):
        return {"name": name, "shape": "sphere", "center": [0, 0, 15], "radius": radius, "material": material}

    out = antenna(
        "radome_antenna",
        [ball("dome", 100, "ptfe"), ball("lens", 70, "quartz"), drum("cavity", 100 + shell, -85 - shell, -65),
         drum("wall", 100, -85, 15, "ptfe"), drum("inside", 70, -65, 15, "air"),
         drum("board", 50, z - h, z, "board"),
         drum("ground", 50, z - h, z - h), sheet("patch", outline, z)],
        port("feed", (0, -25, z - h / 2), (3, 0, h)), 1.5, 1.75, 101, [1.6, 1.61, 1.62, 1.63, 1.64, 1.65], 45,
        fine=fine, max_step={"patch": (1, 1, 100), "board": (100, 100, 0.4), "cavity": (3, 3, 3)})
    out["materials"]["quartz"] = {"permittivity": 4.2}
    return out


def biconical_frame_antenna(fine: float = 1.0) -> dict:
    """"Modeling a Biconical Antenna for EMI/EMC Testing": six strips of 2 cm on either side, bent at the
    widest place, between a plate at the feed and one at the end. A wire of a radius of a quarter of the width
    stands for a strip."""
    objects, apothem = [], 10 * np.sqrt(3)
    for s, side in ((1, "up"), (-1, "down")):
        for n in range(6):
            c, d = np.cos(np.pi / 3 * n + np.pi / 2), np.sin(np.pi / 3 * n + np.pi / 2)
            points = [(r * c, r * d, s * z) for r, z in ((apothem, 20), (400, 500), (apothem, 670))]
            objects += [wire(f"{side}{n}{part}", np.linspace(a, b, 2), 5.0)
                        for part, a, b in (("a", *points[:2]), ("b", *points[1:]))]
        objects += [rod(f"{side}{end}", (0, 0), (0, 0), sorted((s * z, s * (z + 5))), 20.0, "z")
                    for end, z in (("in", 17.5), ("out", 667.5))]
        objects.append(rod(f"{side}pin", (0, 0), (0, 0), sorted((s * 2.5, s * 20)), 5.0, "z"))
    return antenna("biconical_frame_antenna", objects, port("feed", (0, 0, 0), (7, 7, 5)), 0.06, 0.24, 181,
                   [0.07], 400, fine=fine,
                   max_step={o["name"]: (2, 2, 2) if "pin" in o["name"] else (6, 6, 6) for o in objects})


MODELS = (radome_antenna, biconical_frame_antenna)
MEASURES = (dipole_antenna_array, monopole_antenna_array)
