# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Hollow guides and cables. ``validation.comsol`` tells what the models share."""

from __future__ import annotations

import numpy as np

from validation.comsol.shapes import box, sheet, wave, many, guide

#: What the pages report: in their text or read off their plots.
PUBLISHED = {
    "h_bend_waveguide_2d": {"reflection_zeros_hz": [4.225e9, 5.1e9]},
    "h_bend_waveguide_3d": {"reflection_zeros_hz": [4.225e9, 5.1e9]},
    "waveguide_iris_filter": {"s21_8.5ghz_db": -60.3, "s21_11.5ghz_db": -35.4},
    "circular_waveguide_filter": {"center_hz": 4.98e9, "s21_4.8ghz_db": -55.0, "s21_5.2ghz_db": -43.0},
    "coaxial_waveguide_coupling": {"s11_6ghz_db": -8.4, "s21_6ghz_db": -0.7},
}


def _h_bend(name, height, fine) -> dict:
    w, length, tall = 40.0, 100.0, (0, height)
    turn = np.radians(np.linspace(-90, 0, 91))
    ring = [(r * np.cos(a), r * np.sin(a)) for r, way in ((2 * w, turn), (w, turn[::-1])) for a in way]
    bend = {**sheet("bend", ring, 0), "range": [float(v) for v in tall], "material": "glass"}
    return guide(
        name,
        [box("block", (-length, 90), (-90, length), tall),
         box("in", (-length, 0), (-2 * w, -w), tall, "air"),
         box("out", (w, 2 * w), (0, length), tall, "air"), bend],
        [wave("1", (-length, -1.5 * w, height / 2), (0, w, height), "+"),
         wave("2", (1.5 * w, length, height / 2), (w, 0, height), "-")],
        4, 5.2, 241, (["pml", "pec"], ["pec", "pml"], "pec"), fine=fine, time=2e-7, conformal=True,
        materials={"glass": {"permittivity": 1.44 ** 2}}, min_cells={"bend": [0, 0, 4]})


def h_bend_waveguide_3d(fine: float = 1.0) -> dict:
    """"H-Bend Waveguide 3D": a guide of 40 mm x 20 mm turns by 90 degrees; the bend is filled with glass."""
    return _h_bend("h_bend_waveguide_3d", 20.0, fine)


def h_bend_waveguide_2d(fine: float = 1.0) -> dict:
    """"H-Bend Waveguide 2D": the same bend without an extent along the electric field, here a guide of 4 mm
    of height: the height of a guide does not matter to its first mode."""
    return _h_bend("h_bend_waveguide_2d", 4.0, fine)


def waveguide_iris_filter(fine: float = 1.0) -> dict:
    """"Waveguide Iris Bandpass Filter": four pairs of plates across a WR-90 guide."""
    a, b, end, spacing = 22.86, 10.16, 60.0, 20.3
    tall, wide = (-b / 2, b / 2), a / 2
    plates = [box(f"iris{n}{'-+'[s > 0]}{'ab'[t > 0]}", (s * x - 1.5, s * x + 1.5),
                  sorted((t * wide, t * (wide - deep))), tall)
              for n, (x, deep) in enumerate(((spacing / 2, 6.95), (1.42 * spacing, 5.3)))
              for s in (-1, 1) for t in (-1, 1)]
    return guide(
        "waveguide_iris_filter", plates,
        [wave("1", (-end, 0, 0), (0, a, b), "+"), wave("2", (end, 0, 0), (0, a, b), "-")],
        8.5, 11.5, 301, ("pml", "pec", "pec"), fine=fine, time=2e-7, cells=30,
        domain=[(-end, end), (-wide, wide), tall],
        min_cells={p["name"]: many((4, 0, 0), fine) for p in plates})


def circular_waveguide_filter(fine: float = 1.0) -> dict:
    """"Circular Waveguide Filter": six rings in a round guide of 20 mm radius. The mode of the guide is
    there twice, turned by 90 degrees; the half of the guide on an electric wall has one of the two."""
    r, end, wide, high = 20.0, 200.0, (-21.0, 21.0), (0.0, 21.0)

    def round_(name, radius, z0, z1, material="air"):
        return {"name": name, "shape": "cylinder", "axis": "z", "center": [0, 0, (z0 + z1) / 2],
                "radius": radius, "length": z1 - z0, "material": material}

    objects = [box("block", wide, high, (-end, end)), round_("guide", r, -end, end)]
    for n, (z, deep) in enumerate(((144.5, 6.0), (90.5, 8.8), (30.5, 9.6))):
        for s in (-1, 1):
            objects += [round_(f"ring{n}{'-+'[s > 0]}", r + 0.5, s * z - 1, s * z + 1, "pec"),
                        round_(f"hole{n}{'-+'[s > 0]}", r - deep, s * z - 1, s * z + 1)]
    return guide(
        "circular_waveguide_filter", objects,
        [wave("1", (0, 10.5, -end), (42, 21, 0), "+"), wave("2", (0, 10.5, end), (42, 21, 0), "-")],
        4.8, 5.2, 401, ("pec", "pec", "pml"), fine=fine, time=6e-7, cells=40, conformal=True,
        domain=[wide, high, (-end, end)],
        min_cells={o["name"]: many((0, 0, 2), fine) for o in objects if o["name"].startswith("ring")})


def coaxial_waveguide_coupling(fine: float = 1.0) -> dict:
    """"Coaxial to Waveguide Coupling": the pin of a cable reaches through the floor of a guide of
    35 mm x 17.5 mm, 17.5 mm in front of its closed end."""
    h, length, down = 17.5, 100.0, 20.0

    def round_(name, radius, z0, z1, material):
        return {"name": name, "shape": "cylinder", "axis": "z", "center": [h, h, (z0 + z1) / 2],
                "radius": radius, "length": z1 - z0, "material": material}

    return guide(
        "coaxial_waveguide_coupling",
        [box("floor", (0, length), (0, 2 * h), (-down, 0)), round_("cable", 5.0, -down, 0, "filling"),
         round_("pin", 1.0, -down, h / 2, "pec")],
        [wave("1", (h, h, -down), (10.5, 10.5, 0), "+"), wave("2", (length, h, h / 2), (0, 2 * h, h), "-")],
        5.5, 6.5, 101, (["pec", "pml"], "pec", ["pml", "pec"]), fine=fine, time=1e-7, conformal=True,
        materials={"filling": {"permittivity": 2.0}}, domain=[(0, length), (0, 2 * h), (-down, h)],
        min_cells={"pin": many((4, 4, 0), fine), "cable": many((20, 20, 0), fine)})


MODELS = (
    h_bend_waveguide_2d,
    h_bend_waveguide_3d,
    waveguide_iris_filter,
    circular_waveguide_filter,
    coaxial_waveguide_coupling)
