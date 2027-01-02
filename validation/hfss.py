# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Structures from the public getting-started guides of Ansys HFSS, as descriptions for OpenEM.

The guides are open to everyone (:func:`page`); each of them builds one or two models step by step
and prints what comes out. The models here are written from the dimensions in the guides, and only the
addresses and the numbers that a guide reports are kept (:data:`PUBLISHED`). Lengths are in the unit
of the guide. A model takes ``fine``, by which the cells of its usual mesh are divided.

The public examples of PyAEDT follow, as far as they print their dimensions.

The common runner can do the circuits and the antennas. The others have a run of their own here
(:data:`MEASURES`): a cube in a plane wave, two periodic structures, two inductors whose numbers come from
their admittance, two lines of which the impedance is asked, and three antennas, two at the end of a
coaxial line and one on a board without an end.

One guide is missing: "A Ridged Horn Antenna" opens a finished model and does not print its dimensions.
"""

from __future__ import annotations

import math
import pathlib
import time

import numpy as np

from validation.comsol.shapes import box, circle, many, port, sheet

C0 = 299_792_458.0
BIG = 1e4                 # in the unit of a model: larger than any domain, for what has no end
DUROID = {"permittivity": 2.2, "loss_tangent": 0.0009}


#: The guide or the PyAEDT example of every model.
GUIDES = {
    "band_stop": "3D Layout Microstrip Filter", "low_pass": "3D Layout Low Pass Filter",
    "spiral": "Spiral Inductor", "cube": "Radar Cross Section", "array_cell": "Floquet Ports",
    "screen": "Floquet Ports", "resonator": "A Dielectric Resonator Antenna",
    "slot_patch": "3D Layout Slot Fed Patch Antenna", "probe_patch": "Probe Feed Patch Antenna",
    "sleeve_dipole": "Ultra High Frequency Probe", "coax_tee": "Coax Tee", "coax_bend": "Coax Connector",
    "cavity_filter": "Bandpass Filter", "waveguide_tee": "Tee Waveguide Junction",
    "combiner": "20 GHz Waveguide Combiner"}
EXAMPLES = {
    "iris_filter": "radiofrequency_mmwave/iris_filter", "stripline": "radiofrequency_mmwave/stripline",
    "coplanar_waveguide": "radiofrequency_mmwave/coplanar_waveguide",
    "lumped_filter": "radiofrequency_mmwave/lumped_element", "octagon_spiral": "radiofrequency_mmwave/spiral",
    "coax_patch": "antenna/patch", "series_array": "antenna/antenna_parametrics_5G",
    "wire_dipole": "antenna/dipole", "flex_cable": "emc/flex_cable"}


def page(name: str) -> str:
    """Address of the guide or the example that a model is from."""
    if name in GUIDES:
        return ("https://ansyshelp.ansys.com/public/Views/Secured/Electronics/v251/en/PDFs/HFSS%20"
                + GUIDES[name].replace(" ", "%20") + ".pdf")
    return ("https://examples.aedt.docs.pyansys.com/version/dev/examples/high_frequency/"
            + EXAMPLES[name] + ".html")


#: What the guides report: in their text, in a table or beside a marker ("text"), or read off their
#: plots ("plot"). The magnitudes of S-parameters are given at frequencies in GHz.
PUBLISHED = {
    # plot: sigma over the square of the wavelength; back to the wave, its smallest value in the
    # plane across the electric field, and straight on
    "cube": {"values": {"backward dB": 5.8, "smallest dB": -2.85, "forward dB": 11.05,
                        "backward from 45 deg dB": 0.57}},
    # text, straight ahead and at 15 degrees: what comes back into the waveguide and what goes into
    # the beam; the angle at which everything comes back
    "array_cell": {"values": {"S11 head on": 0.22253, "beam head on": 0.97493, "S11 at 15 deg": 0.12632,
                              "beam at 15 deg": 0.99199, "blind angle deg": 27.5}},
    # plot; "about 18 GHz" in the text for the phase
    "screen": {"values": {"lowest S11 GHz": 18.01, "phase of zero GHz": 18.05}},
    # the text has the third one at 15.2 GHz, the two plots at 14.83
    "band_stop": {"lowest_reflection_hz": 8.75e9, "s21_minima_hz": [12.46e9, 14.83e9]},
    # plot and table; the text of the guide has the lowest point at 2.1 GHz. OpenEM has it at 2.24 to 2.28 GHz
    # on three meshes, openem.fem at 2.24 on three of its own, and none of eight places of the wall that
    # absorbs brings it to 1.63: open. 17 to 21 % of the power is gone below 2 GHz, within 0.01 as much as in
    # the table; the wall above the strips draws about that
    "low_pass": {"lowest_reflection_hz": 1.632e9,
                 "s11": {"1.6": 0.011629, "1.7": 0.016838, "1.8": 0.035079, "1.9": 0.052364},
                 "s21": {"1.6": 0.91317, "1.7": 0.90566, "1.8": 0.89734, "1.9": 0.88829}},
    # text, of the model with a surface impedance on the metal; "inside" are those of the second
    # model of the guide, which has cells inside the metal, off its plots
    "spiral": {"values": {"L of zero GHz": 14.5, "highest Q": 8.7, "at GHz": 3.3,
                          "L from 0.5 to 7.25 GHz, least nH": 2.21, "L from 0.5 to 7.25 GHz, most nH": 2.77},
               "s11": {"19.4": 0.84431, "20": 0.84147}, "s21": {"19.4": 0.018518, "20": 0.018442},
               "inside": {"L of zero GHz": 14.58, "highest Q": 8.94, "at GHz": 3.0}},
    "resonator": {"lowest_reflection_hz": 3.45e9, "resistance_peaks": [[3.364e9, 66.9], [4.820e9, 281.0]],
                  "s11": {"3.7": 0.51738, "3.72": 0.5398, "3.75": 0.56959}},
    # text. The guide solves this one with the method of moments on a fixed mesh
    "slot_patch": {"values": {"lowest S11 GHz": 2.3, "lowest S11 dB": -7.9369, "gain dBi": 5.73}},
    "probe_patch": {"values": {"lowest S11 GHz": 2.3625, "lowest S11 dB": -17.2139, "gain dBi": 6.7,
                               "S11 at 2.2 GHz": 0.88473, "S11 at 2.25 GHz": 0.79296,
                               "S11 at 2.3 GHz": 0.57629}},
    "sleeve_dipole": {"values": {"lowest S11 GHz": 0.548, "lowest S11 dB": -29.4848, "gain dBi": 8.2,
                                 "S11 at 0.74 GHz": 0.64237, "S11 at 0.75 GHz": 0.65277}},
    "coax_tee": {"s11": {"5": 0.33343}, "s21": {"5": 0.66489}, "s31": {"5": 0.66839}, "s22": {"5": 0.34048}},
    "coax_bend": {"s11": {"8.07": 0.066593, "8.1": 0.065587}, "s21": {"8.07": 0.99721, "8.1": 0.99698},
                  "lowest_reflection_hz": 3.83e9},
    # plot: the frequencies without reflection
    "cavity_filter": {"reflection_zeros_hz": [1.087e9, 1.206e9, 1.467e9, 1.612e9, 1.857e9, 1.994e9]},
    # plot, for the two places of the septum; port 2 is the one it moves towards
    "waveguide_tee": {"0": {"s11": {"8": 0.146, "10": 0.204}, "s21": {"8": 0.70, "10": 0.69}},
                      "0.2": {"s11": {"8": 0.085, "10": 0.074}, "s21": {"8": 0.298, "10": 0.424},
                              "s31": {"8": 0.951, "10": 0.904}}},
    # text, at 20 GHz; plot: the smallest reflection
    "combiner": {"s11": {"20": 0.0253}, "s21": {"20": 0.698}, "s31": {"20": 0.098}, "s41": {"20": 0.703},
                 "lowest_reflection_hz": 20.04e9},
    # The public PyAEDT examples, all off their plots: see :func:`example`
    "iris_filter": {"reflection_zeros_hz": [9.820e9, 9.944e9, 10.090e9, 10.206e9],
                    "half_power_hz": [9.775e9, 10.276e9]},
    "coplanar_waveguide": {"values": {"Z0 ohm": 58.976}},
    # the two strips with the same voltage, and with opposite ones
    "stripline": {"values": {"common Z0 ohm": 24.790, "differential Z0 ohm": 83.5}},
    "lumped_filter": {"s21_minima_hz": [0.62e9, 1.62e9]},
    "octagon_spiral": {"values": {"L of zero GHz": 14.8, "lowest Q": -4.65, "at GHz": 7.5,
                                  "L at 2 GHz nH": 2.37, "L at 5 GHz nH": 2.59, "L at 10 GHz nH": 3.99}},
    "coax_patch": {"lowest_reflection_hz": 9.97e9, "lowest_reflection_db": -16.1},
    # its radius and gap are not printed
    "wire_dipole": {"lowest_reflection_hz": 1.28e9, "lowest_reflection_db": -18.4, "gain_dbi": 2.2},
}


def _tube(name, axis, low, high, radius, material="air", u: float = 0.0, v: float = 0.0) -> dict:
    """A cylinder from ``low`` to ``high`` along ``axis``, a disk where the two are equal; (u, v) is its
    middle in the plane across."""
    center = [u, v]
    center.insert("xyz".index(axis), (low + high) / 2)
    return {"name": name, "shape": "cylinder", "axis": axis, "center": center, "radius": radius,
            "length": high - low, "material": material}


def _far(frequency: float) -> dict:
    return {"name": "far", "type": "far_field", "frequencies": [frequency]}


def _region(description: dict, low, high, metre: float, film: float) -> dict:
    """Ends the domain at ``low`` and ``high`` as the finite element solver does where it is told to let
    waves out: with the wall that absorbs a plane wave that meets it head on, whose tangential fields
    have the ratio of free space. A film that thick, of 377 ohm a square, in front of a magnetic wall is
    the same. Unlike an open end it also draws power from the near field of a circuit that lies close to
    it. ``metre`` is the unit of the model; a low z side at 0 stays the ground plane."""
    sides = list(zip(low, high))
    floor = low[2] == 0
    film_box = [box(f"wall{2 * a + k}", *sides[:a], ends, *sides[a + 1:], "film") for a, (lo, hi)
                in enumerate(sides) for k, ends in enumerate(((lo, lo + film), (hi - film, hi)))
                if not (floor and a == 2 and k == 0)]
    return {**description, "objects": [*description["objects"], *film_box],
            "materials": {**description.get("materials", {}),
                          "film": {"permittivity": 1.0, "conductivity": 1 / (376.73 * film * metre)}},
            "domain": {"center": [(a + b) / 2 for a, b in sides], "size": [b - a for a, b in sides]},
            "boundaries": {"x": "pmc", "y": "pmc", "z": ["pec" if floor else "pmc", "pmc"]}}


# ----------------------------------------------------------------------------------------------
# Circuits
# ----------------------------------------------------------------------------------------------

def band_stop(fine: float = 1.0, air: float = 0.0) -> dict:
    """From "3D Layout Microstrip Filter", in mil: a line 4.8 wide on 5 of permittivity 9.9, with a stub at
    each end of its middle part that turns and runs along the line, one on each side, a line width away.
    All metal is perfect; board and ground plane end 10.6 beyond the ports.

    The region that the guide solves ends 10 above and below the board, twice its height, and 22.5
    beside it, in a wall that takes up waves (the distances are read off its picture of the region).
    That is close enough to move the two stop frequencies by 1 and 2 % and to draw power, so it is so
    here too (:func:`_region`). With ``air`` the circuit lies in that much air in front of an absorber
    instead."""
    h = 5.0
    strips = {"line": ((-14.4, 110.4), (0, 4.8)), "stub1": ((0, 4.8), (-4.8, 0)),
              "arm1": ((0, 86.4), (-9.6, -4.8)), "stub2": ((91.2, 96), (4.8, 9.6)),
              "arm2": ((9.6, 96), (9.6, 14.4))}
    circuit = {"title": "band_stop", "unit": "mil",
               "frequency": {"min": 4, "max": 20, "unit": "GHz", "points": 801},
               "materials": {"board": {"permittivity": 9.9}},
               "objects": [box("substrate", (-25, 125), (-25, 25), (0, h), "board"),
                           box("ground", (-25, 125), (-25, 25), (0, 0))]
               + [box(name, x, y, (h, h)) for name, (x, y) in strips.items()],
               "ports": [port(n, (x, 2.4, h / 2), (0, 4.8, h)) for n, x in (("1", -14.4), ("2", 110.4))],
               "drive": "1", "domain": {"padding": air or "auto"},
               # along x too: an end of each arm lies a line width from a stub
               "mesh": {"cells_per_wavelength": 20 * fine, "min_cells": {
                   "substrate": many((0, 0, 7), fine), "line": many((80, 7, 0), fine),
                   **{name: many((0, 7, 0), fine) for name in ("arm1", "arm2")},
                   **{name: many((7, 0, 0), fine) for name in ("stub1", "stub2")}}}}
    return circuit if air else _region(circuit, (-47.5, -47.5, -10), (147.5, 47.5, h + 10), 2.54e-5, 0.5)


def low_pass(fine: float = 1.0, air: float = 0.0, conductivity: float = 5.8e7) -> dict:
    """From "3D Layout Low Pass Filter", in mm: between two lines 4.6 wide on 1.6 of permittivity 2.2 a
    narrow one of 0.7, with an open stub at each of its ends and a wide one in its middle, and two
    slanted steps in width. The copper is smooth here, and a sheet without the edge loss that a
    thickness would give, as the guide prints neither. The board has no end.

    The guide does not say where the region ends that it solves. With the settings of :func:`band_stop`,
    the same program's own, that is 3.2 above the board, twice its height, and 9.6 beside the metal, and
    so it is here. With ``air`` there is that much air above the board and beside the metal, in front
    of an absorber."""
    h, length = 1.6, 63.8
    metal = {"conductivity": conductivity}
    strips = {"line1": ((0, 20), (0, 4.6)), "line2": ((43.8, length), (0, 4.6)),
              "narrow": ((21.05, 42.75), (0, 0.7)), "stub1": ((20, 22.1), (-10.5, 0)),
              "stub2": ((41.7, 43.8), (-10.5, 0)), "middle": ((29.3, 34.6), (-10.5, 0))}
    steps = {"step1": [(20, 0), (21.05, 0), (21.05, 0.7), (20, 4.6)],
             "step2": [(42.75, 0), (43.8, 0), (43.8, 4.6), (42.75, 0.7)]}
    circuit = {"title": "low_pass", "unit": "mm",
               "frequency": {"min": 1.5, "max": 4.5, "unit": "GHz", "points": 301},
               "materials": {"board": {"permittivity": 2.2}},
               "objects": [box("substrate", (-BIG, BIG), (-BIG, BIG), (0, h), "board")]
               + [box(name, x, y, (h, h), metal) for name, (x, y) in strips.items()]
               + [{**sheet(name, outline, h), "material": metal} for name, outline in steps.items()],
               "ports": [port(n, (x, 2.3, h / 2), (0, 4.6, h)) for n, x in (("1", 0), ("2", length))],
               "drive": "1", "domain": {"center": [length / 2, -2.95, (h + air) / 2],
                                        "size": [length + 2 * air, 15.1 + 2 * air, h + air]},
               "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]},
               "mesh": {"cells_per_wavelength": 30 * fine,
                        "max_step": {**{name: [BIG, BIG, h / 6 / fine] for name in strips},
                                     **{name: [0.2 / fine, 0.2 / fine, h / 6 / fine] for name in steps}},
                        "min_cells": {"substrate": many((0, 0, 6), fine), "narrow": many((0, 4, 0), fine),
                                      "line1": many((0, 8, 0), fine), "stub1": many((6, 0, 0), fine),
                                      "stub2": many((6, 0, 0), fine), "middle": many((8, 0, 0), fine)}}}
    return circuit if air else _region(circuit, (-9.6, -20.1, 0), (length + 9.6, 14.2, h + 3.2), 1e-3, 0.16)


#: The line along the middle of the spiral, in um, from its inner end to the end of its lead.
TURNS = ((-67.5, 7.5), (-67.5, -67.5), (84, -67.5), (84, 84), (-84, 84), (-84, -84), (100.5, -84),
         (100.5, 100.5), (-100.5, 100.5), (-100.5, -100.5), (117, -100.5), (117, 0), (131, 0))


def spiral(fine: float = 1.0, side: float = 270.0, sides: str = "pml", inside: int = 4,
           flat: bool = False) -> dict:
    """From "Spiral Inductor", in um: two and a half turns of a strip 15 wide and 2 thick in the oxide of a
    chip, over 300 of a substrate of 10 S/m on a perfect ground, with a strip underneath that leads the
    inner end out and a guard ring around it. A port lies in each of the two gaps between the spiral and
    arms of the ring. The guide cuts all layers 270 from the middle with a radiation boundary; here they
    run into an absorber ``side`` from the middle, or meet magnetic walls with ``sides="pmc"``.

    Below 5 GHz the strip is less than a skin depth thick, so the grid has ``inside`` cells through it and
    the field inside the metal is solved. Without them (0) the metal has the surface impedance of a thick
    conductor, which has too little resistance there: the quality factor is two to three times that of the
    guide. With ``flat`` the strips are sheets with the resistance of foils 2 and 0.5 thick instead."""
    half, z = 7.5, (304.8, 306.8)
    turns = []
    last = len(TURNS) - 2
    for k, (a, b) in enumerate(zip(TURNS, TURNS[1:])):
        # a side reaches half a width beyond its two corners; the two ends of the spiral do not
        ahead = np.sign(np.subtract(b, a))
        a, b = a - ahead * half * (k > 0), b + ahead * half * (k < last)
        across = half * (ahead == 0)
        low, high = np.minimum(a, b) - across, np.maximum(a, b) + across
        turns.append(box(f"side{k + 1}", (low[0], high[0]), (low[1], high[1]), z, "metal"))
    strip = (-half, half)
    leads = [box("underpass", (-135, -60), strip, (303.5, 304.0), "metal"),
             box("via1", (-75, -60), strip, (304.0, z[0]), "metal"),
             box("via2", (-135, -120), strip, (304.0, z[0]), "metal"),
             box("lead", (-142, -120), strip, z, "metal")]
    if flat:
        inside = 0
        for o in turns + leads:
            if not o["name"].startswith("via"):
                o["size"][2], o["material"] = 0, "foil" if o["name"] != "underpass" else "thin_foil"
        for o in leads[1:3]:
            o.update(center=[*o["center"][:2], 304.775], size=[*o["size"][:2], 2.05])
    ring = [box("ring1", (-225, -210), (-225, 225), z), box("ring2", (210, 225), (-225, 225), z),
            box("ring3", (-225, 225), (-225, -210), z), box("ring4", (-225, 225), (210, 225), z),
            box("arm1", (-210, -157), strip, z), box("arm2", (146, 210), strip, z)]
    all_over = ((-BIG, BIG), (-BIG, BIG))
    thin = {o["name"]: many((4, 0, 0) if o["size"][0] < o["size"][1] else (0, 4, 0), fine)
            for o in turns + leads + ring}
    if inside:
        for o in turns + leads[3:]:
            thin[o["name"]][2] = inside
        thin["underpass"][2] = (inside + 1) // 2
    return {"title": "spiral", "unit": "um",
            "frequency": {"min": 0.1, "max": 20, "unit": "GHz", "points": 200},
            "materials": {"substrate": {"permittivity": 11.9, "conductivity": 10.0},
                          "oxide": {"permittivity": 4.0}, "cover": {"permittivity": 7.9},
                          "metal": {"conductivity": 2.8e7, **({"solve_inside": True} if inside else {})},
                          "foil": {"conductivity": 2.8e7, "thickness": 2},
                          "thin_foil": {"conductivity": 2.8e7, "thickness": 0.5}},
            "objects": [box("substrate", *all_over, (0, 300), "substrate"),
                        box("oxide", *all_over, (300, 309.8), "oxide"),
                        box("cover", *all_over, (309.8, 310.5), "cover"), *ring, *turns, *leads],
            "ports": [port(n, (x, 0, 305.8), (15, 15, 0), "x") for n, x in (("1", -149.5), ("2", 138.5))],
            "drive": "all", "domain": {"center": [0, 0, 300], "size": [2 * side, 2 * side, 600]},
            "boundaries": {"x": sides, "y": sides, "z": ["pec", "pml"]}, "loss": "wideband",
            "mesh": {"cells_per_wavelength": 20 * fine, "min_cells": {
                **thin, "via1": many((4, 0, 2), fine), "substrate": many((0, 0, 10), fine),
                **({"oxide": many((0, 0, 8), fine)} if flat else {})}}}


# ----------------------------------------------------------------------------------------------
# A body in a plane wave, and periodic structures
# ----------------------------------------------------------------------------------------------

def cube(fine: float = 1.0, angle: float = 0.0, held: float = 1400.0, air: float = 400.0) -> dict:
    """From "Radar Cross Section", in mm: a perfectly conducting cube of 750 in a plane wave of 0.3 GHz.

    The wave travels along -z with its electric field along y, and the cube is turned about y by
    ``angle`` degrees in its place: with the wave from the direction (theta, phi = 0) and the field
    along phi, as the guide has it, this is the same scattering seen from the wave. A box of side
    ``held`` that holds the incident wave takes the place of the plane wave, which would fill the domain
    (see :func:`validation.tutorials.sphere`); ``air`` lies between it and the absorber."""
    half, turn = 375.0, math.radians(angle)
    body = {"shape": "box", "center": [0, 0, 0], "size": [2 * half] * 3}
    if angle:
        c, s = half * math.cos(turn), half * math.sin(turn)
        body = {"shape": "polygon", "axis": "y", "range": [-half, half],
                "vertices": [[x * c + z * s, z * c - x * s] for x, z in ((-1, -1), (1, -1), (1, 1), (-1, 1))]}
    return {"title": "cube", "unit": "mm",
            "frequency": {"min": 250, "max": 350, "unit": "MHz", "points": 3},
            "objects": [{"name": "cube", **body, "material": "pec"}],
            "sources": [{"type": "plane_wave", "axis": "z", "direction": "-", "position": held / 2,
                         "polarization": "y"}],
            "domain": {"center": [0, 0, 0], "size": [held + 2 * air] * 3},
            "mesh": {"cells_per_wavelength": 40 * fine, "conformal": bool(angle)}}


PERIOD, WAVEGUIDE, ARRAY_HZ = 672.9, 623.8, 299.79e6          # mm, mm, Hz


def array_cell(fine: float = 1.0, angle: float = 0.0) -> dict:
    """From "Floquet Ports", first model, in mm: square waveguides of 623.8 that open into the air through a
    metal plane, one every 672.9 both ways, at 299.79 MHz.

    The guide feeds the waveguide and reads the waves that leave. Here a plane wave arrives from the
    direction to which the array would send its beam, ``angle`` degrees from z towards y with the
    electric field in the plane of the two, and the waveguide, which runs on into the absorber, carries
    away what it picks up. By reciprocity the share is the same both ways."""
    middle = ARRAY_HZ / 1e6
    # the cells keep one phase between them, so a steep wave takes a narrow band: here it reaches 0.4 of
    # the way from the middle to the frequency that would run along the plane
    reach = middle * min(0.15, 0.4 * (1 - math.sin(math.radians(angle))))
    top, bottom, cell = 1500.0, -1400.0, (-PERIOD / 2, PERIOD / 2)
    inside = (-WAVEGUIDE / 2, WAVEGUIDE / 2)
    return {"title": "array_cell", "unit": "mm",
            "frequency": {"min": middle - reach, "max": middle + reach, "unit": "MHz", "points": 3},
            "objects": [box("plane", cell, cell, (-BIG, 0)),
                        box("waveguide", inside, inside, (-BIG, 0), "air")],
            "sources": [{"type": "plane_wave", "axis": "z", "direction": "-", "position": top - 300,
                         "angle": angle, "towards": "y", "polarization": "y"}],
            "monitors": [{"name": "picked", "type": "flux", "center": [0, 0, -1000],
                          "size": [PERIOD, PERIOD, 0]},
                         {"name": "back", "type": "diffraction", "axis": "z", "position": top - 100,
                          "direction": "+"}],
            "domain": {"center": [0, 0, (top + bottom) / 2], "size": [PERIOD, PERIOD, top - bottom]},
            "boundaries": {"x": "periodic", "y": "periodic", "z": "pml"},
            "mesh": {"cells_per_wavelength": 30 * fine}}


SCREEN = (17.3, 29.964)              # mm; the rectangular cell with two holes


def screen(fine: float = 1.0, air: float = 40.0, holes: bool = True, conformal: bool = False) -> dict:
    """From "Floquet Ports", second model, in mm: a conducting screen without thickness, with round holes of
    radius 6 at the corners of triangles with sides of 17.3, under a plane wave that meets it head on.

    The guide has one hole in a cell that is a rhombus. The same screen is made of rectangular cells
    with two holes, one in the lower half and the two halves of another on the sides of the upper half.
    The first diffraction orders travel from 20.01 GHz on, where the band of the guide ends; it ends a
    little below here. Without ``holes`` and plate the wave alone is left, which the results are
    measured against."""
    a, b = SCREEN
    turn = np.pi * (np.arange(36) + 0.5) / 36                     # half a circle, from -y to +y
    bite = [(6 * math.sin(t), -6 * math.cos(t)) for t in turn]
    right = [(a / 2 - u, b / 4 + v) for u, v in [(0, -6), *bite, (0, 6)]]
    outline = [(-a / 2, -b / 2), (a / 2, -b / 2), *right, (a / 2, b / 2), (-a / 2, b / 2),
               *[(-x, y) for x, y in reversed(right)]]
    step = 17.3 / 30 / fine
    return {"title": "screen", "unit": "mm",
            "frequency": {"min": 8, "max": 19.95, "unit": "GHz", "points": 240},
            # a name for the fine cells, which are there without the plate too
            "objects": [box("middle", (-a / 2, a / 2), (-b / 2, b / 2), (-2 * step, 2 * step), "air")]
            + ([sheet("plate", outline, 0, [circle(6.0, (0, -b / 4), 72)])] if holes else []),
            "sources": [{"type": "plane_wave", "axis": "z", "direction": "+", "position": 5 - air,
                         "polarization": "x"}],
            "domain": {"center": [0, 0, 0], "size": [a, b, 2 * air]},
            "boundaries": {"x": "periodic", "y": "periodic", "z": "pml"},
            "mesh": {"cells_per_wavelength": 20 * fine, "conformal": conformal, "max_step": {"middle": step}}}


# ----------------------------------------------------------------------------------------------
# Antennas
# ----------------------------------------------------------------------------------------------

def resonator(fine: float = 1.0, air: float = 20.0, conformal: bool = False, wide: float = 0.2) -> dict:
    """From "A Dielectric Resonator Antenna", in mm: a hemisphere of permittivity 9.5 and radius 12.5 on a
    ground plane, over a slot between the radii of 4.8 and 5.8 with a hemispherical cavity of radius 25
    behind it. The port lies across the slot. In the guide it is 1 wide, and its flat ends touch the round
    rims in their middle or their corners only; here it is ``wide`` and begins on the chord of the inner
    rim, so that both ends lie on metal over their whole width. The guide solves one half of the antenna
    and ends the air 30 from the axis and 35 above the plane; here ``air`` is the distance from the
    dielectric to the absorber."""
    step, side, chord = 0.2 / fine, 12.5 + air, math.sqrt(4.8 ** 2 - wide ** 2 / 4)
    return {"title": "resonator", "unit": "mm",
            "frequency": {"min": 2.5, "max": 5, "unit": "GHz", "points": 251},
            "materials": {"ceramic": {"permittivity": 9.5}},
            "objects": [box("block", (-BIG, BIG), (-BIG, BIG), (-BIG, 0)),
                        {"name": "cavity", "shape": "sphere", "center": [0, 0, 0], "radius": 25,
                         "material": "air"},
                        {"name": "ceramic", "shape": "sphere", "center": [0, 0, 0], "radius": 12.5,
                         "material": "ceramic"},
                        # the lower half of the ceramic is air again; the box lies inside the cavity
                        box("lower", (-14, 14), (-14, 14), (-12.5, 0), "air"),
                        # a name for the fine cells around the slot
                        box("slot", (-6.3, 6.3), (-6.3, 6.3), (-2 * step, 0), "air"),
                        sheet("ground", circle(25.5), 0, [circle(5.8)]),
                        _tube("disk", "z", 0, 0, 4.8, "pec")],
            "ports": [port("feed", (0, (5.8 + chord) / 2, 0), (wide, 5.8 - chord, 0), "y")],
            "domain": {"center": [0, 0, (side - 26) / 2], "size": [2 * side, 2 * side, side + 26]},
            "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]},
            "mesh": {"cells_per_wavelength": 20 * fine, "conformal": conformal, "max_step": {"slot": step}}}


def slot_patch(fine: float = 1.0, side: float = 16.0, above: float = 5.0) -> dict:
    """From "3D Layout Slot Fed Patch Antenna", in cm: a patch of 4 by 3 on 0.16 of RT/duroid 5880 over a
    ground plane, and a strip under 0.16 more of it on the other side of that plane, which feeds the
    patch through a slot of 0.155 by 1.4. In the guide, solved with the method of moments for layers,
    boards and ground plane have no end: they run into the absorber here, ``side`` from the middle. Its
    copper is rough, without a number; here it is smooth."""
    h = 0.16
    metal = {"conductivity": 5.8e7}
    all_over = ((-BIG, BIG), (-BIG, BIG))
    plane = sheet("ground", [(-BIG, -BIG), (BIG, -BIG), (BIG, BIG), (-BIG, BIG)], h,
                  [[(-0.0775, -0.7), (0.0775, -0.7), (0.0775, 0.7), (-0.0775, 0.7)]])
    return {"title": "slot_patch", "unit": "cm",
            "frequency": {"min": 1, "max": 3.5, "unit": "GHz", "points": 501}, "materials": {"board": DUROID},
            "objects": [box("lower", *all_over, (0, h), "board"),
                        box("upper", *all_over, (h, 2 * h), "board"),
                        # a name for the fine cells around the slot
                        box("slot", (-0.0775, 0.0775), (-0.7, 0.7), (h, 1.5 * h), "board"),
                        {**plane, "material": metal}, box("strip", (-5, 2), (-0.2475, 0.2475), (0, 0), metal),
                        box("patch", (-2, 2), (-1.5, 1.5), (2 * h, 2 * h), metal)],
            "ports": [port("feed", (-5, 0, h / 2), (0, 0.495, h))],
            "domain": {"center": [0, 0, h], "size": [2 * side, 2 * side, 2 * (above + h)]},
            "mesh": {"cells_per_wavelength": 30 * fine,
                     "max_step": {"slot": [0.155 / 5 / fine, BIG, BIG],
                                  "patch": [0.1 / fine, 0.1 / fine, h / 5 / fine]},
                     "min_cells": {"lower": many((0, 0, 5), fine), "upper": many((0, 0, 5), fine),
                                   "strip": many((0, 10, 0), fine)}}}


def _wave(name: str, center, size, direction: str) -> dict:
    return {"name": name, "type": "wave", "center": list(center), "size": list(size),
            "direction": direction}


def _line(x: float, shield: float, length: float, filling: str) -> tuple[list, dict]:
    """The shield of a coaxial line that comes up along z through a block of metal to z = 0, and the
    wave port at its end, ``length`` below; the pin is left to the model."""
    return ([box("block", (-BIG, BIG), (-BIG, BIG), (-length, 0)),
             _tube("line", "z", -length, 0, shield, filling, u=x)],
            _wave("feed", (x, 0, -length), (2.2 * shield, 2.2 * shield, 0), "+"))


def probe_patch(fine: float = 1.0, feed: str = "line", side: float = 2.0, above: float = 4.0) -> dict:
    """From "Probe Feed Patch Antenna", in cm: a patch of 4 by 3 on a board of 10 by 9 by 0.32 of RT/duroid
    5880 over a ground plane without an end, fed 0.5 from its middle by the pin of a coaxial line (radii
    0.07 and 0.16, polyethylene) that comes through the ground plane. The guide has its port in the
    line, 0.5 below the plane.

    With ``feed="line"`` it is so here. With ``"gap"`` there is no line and no hole: a lumped port lies
    in a gap of a tenth of the board at the foot of the pin, and the line is added by its formula. The
    far field is taken from this one, for which the ground plane has to be the floor of the domain. The
    guide ends the air at the rim of the board and 3 above it; here the board ends in ``side`` of air,
    and the absorber is ``above`` over it."""
    h, x = 0.32, -0.5
    if feed == "line":
        parts, source = _line(x, 0.16, 0.5, "polyethylene")
        low = foot = -0.5
        # the ground plane under the board, around the line
        plane = [sheet("plane", [(-BIG, -BIG), (BIG, -BIG), (BIG, BIG), (-BIG, BIG)], 0,
                       [circle(0.16, (x, 0))])]
    else:
        parts, plane, low, foot = [], [], 0.0, h / 10
        source = port("feed", (x, 0, foot / 2), (0.1, 0.1, foot))
    step = 0.035 / fine
    return {"title": "probe_patch", "unit": "cm",
            "frequency": {"min": 1, "max": 3.5, "unit": "GHz", "points": 501},
            "materials": {"board": DUROID, "polyethylene": {"permittivity": 2.25, "loss_tangent": 0.001}},
            "objects": [*parts, box("substrate", (-5, 5), (-4.5, 4.5), (0, h), "board"), *plane,
                        _tube("probe", "z", foot, h, 0.07, "pec", u=x),
                        box("patch", (-2, 2), (-1.5, 1.5), (h, h))],
            "ports": [source],
            "monitors": [] if feed == "line" else [_far(2.25)],
            "domain": {"center": [0, 0, (h + above + low) / 2],
                       "size": [10 + 2 * side, 9 + 2 * side, h + above - low]},
            "boundaries": {"x": "pml", "y": "pml", "z": ["pml" if feed == "line" else "pec", "pml"]},
            "mesh": {"cells_per_wavelength": 30 * fine, "conformal": True,
                     "max_step": {"line" if feed == "line" else "probe": [step, step, BIG]},
                     "min_cells": {"substrate": many((0, 0, 4), fine)}}}


def sleeve_dipole(fine: float = 1.0, feed: str = "line", air: float = 6.0) -> dict:
    """From "Ultra High Frequency Probe", in inches: two coaxial tubes 5 high on a ground plane without an
    end, one strip that leaves their top to one side and another that leaves the pin in their middle to
    the other side, and a post that shorts the second strip to the ground plane 1 from the pin. The
    guide has its port at the ground plane, between the pin and the inner tube (radii 0.1 and 0.31).
    Here ``feed`` is as in :func:`probe_patch`, with 0.5 of line below the plane that is taken off
    afterwards. The copper of the guide is a perfect conductor here."""
    if feed == "line":
        parts, source = _line(0.0, 0.31, 0.5, "air")
        low = foot = -0.5
    else:
        parts, low, foot = [], 0.0, 0.1
        source = port("feed", (0, 0, foot / 2), (0.1, 0.1, foot))
    top, step = 5.165, 0.04 / fine
    return {"title": "sleeve_dipole", "unit": "in",
            "frequency": {"min": 0.35, "max": 0.75, "unit": "GHz", "points": 401},
            "objects": [_tube("tube1", "z", 0, 5, 0.5, "pec"), _tube("gap1", "z", 0, 5, 0.435),
                        _tube("tube2", "z", 0, 5, 0.37, "pec"), *parts, _tube("gap2", "z", low, 5, 0.31),
                        _tube("pin", "z", foot, 5.1, 0.1, "pec"),
                        # the first strip is part of both tubes and stops at the inside of the inner one
                        box("arm1", (-0.1, 0.1), (-5, -0.31), (4.935, 5)),
                        box("arm2", (-0.1, 0.1), (-0.1, 5), (5.1, top)),
                        _tube("post", "z", 0, 5.1, 0.0625, "pec", v=1.0)],
            "ports": [source],
            "monitors": [] if feed == "line" else [_far(0.55)],
            "domain": {"center": [0, 0, (top + air + low) / 2],
                       "size": [1 + 2 * air, 10 + 2 * air, top + air - low]},
            "boundaries": {"x": "pml", "y": "pml", "z": ["pml" if feed == "line" else "pec", "pml"]},
            "mesh": {"cells_per_wavelength": 40 * fine, "conformal": True,
                     "max_step": {name: [step, step, BIG] for name in ("tube1", "post")},
                     "min_cells": {name: many((5, 0, 1), fine) for name in ("arm1", "arm2")}}}


# ----------------------------------------------------------------------------------------------
# Structures between the cross-sections of lines and waveguides
# ----------------------------------------------------------------------------------------------

def coax_tee(fine: float = 1.0, conformal: bool = False) -> dict:
    """From "Coax Tee", in mm: three coaxial lines, radii 0.86 and 2, in a block of metal, that leave the
    origin along +x (port 1), +y (port 2) and -x (port 3), 6 each. The ports are the cross-sections at
    the three ends, for 50 ohm; the line has 50.6."""
    arms = (("x", -6, 6), ("y", 0, 6))
    return {"title": "coax_tee", "unit": "mm",
            "frequency": {"min": 1, "max": 10, "unit": "GHz", "points": 91},
            "objects": [box("block", *[(-BIG, BIG)] * 3),
                        *[_tube(f"line_{a}", a, low, high, 2) for a, low, high in arms],
                        *[_tube(f"pin_{a}", a, low, high, 0.86, "pec") for a, low, high in arms]],
            "ports": [_wave("1", (6, 0, 0), (0, 4.4, 4.4), "-"), _wave("2", (0, 6, 0), (4.4, 0, 4.4), "-"),
                      _wave("3", (-6, 0, 0), (0, 4.4, 4.4), "+")],
            "drive": "all", "domain": {"center": [0, 1.75, 0], "size": [12, 8.5, 5]},
            "boundaries": {"x": "pml", "y": ["pec", "pml"], "z": "pec"},
            "mesh": {"cells_per_wavelength": 20 * fine, "conformal": conformal,
                     "max_step": {f"line_{a}": 0.2 / fine for a, _, _ in arms}}}


def _elbow(radius: float, bend: float, y: float, z: float, slices: int = 12) -> list:
    """A quarter turn of a round conductor in the plane x = 0, from +z to +y around the line through (y,
    z), as slabs across x: each is the part of a ring with the area that the round conductor has
    there."""
    edges = np.linspace(-radius, radius, slices + 1)
    area = 0.5 * (edges * np.sqrt(radius ** 2 - edges ** 2) + radius ** 2 * np.arcsin(edges / radius))
    turn = np.radians(np.linspace(90, 180, 25))
    parts = []
    for k, half in enumerate(np.diff(area) / np.diff(edges)):
        ring = [[float(y + r * math.cos(t)), float(z + r * math.sin(t))]
                for r, along in ((bend + half, turn), (bend - half, turn[::-1])) for t in along]
        parts.append({"name": f"elbow{k + 1}", "shape": "polygon", "axis": "x", "vertices": ring,
                      "range": [float(edges[k]), float(edges[k + 1])], "material": "pec"})
    return parts


def coax_bend(fine: float = 1.0, conformal: bool = False) -> dict:
    """From "Coax Connector", in cm: a line of radii 0.152 and 0.351 comes up along z from port 1 at z = 0,
    its inner conductor turns towards +y with a radius of 0.4, and the line goes on as one of radii
    0.225 and 0.511 to port 2 at y = 2. Two insulators of permittivity 2.1, one with a ring of
    permittivity 3 in it, hold the inner conductor. The copper of the guide is a perfect conductor
    here, and the band starts at 0.5 GHz in place of 0.1, which saves most of the time steps."""
    z = 1.848
    return {"title": "coax_bend", "unit": "cm",
            "frequency": {"min": 0.5, "max": 8.1, "unit": "GHz", "points": 761},
            "materials": {"teflon": {"permittivity": 2.1}, "ring": {"permittivity": 3.0}},
            "objects": [box("block", *[(-BIG, BIG)] * 3), _tube("line2", "y", 0.7, 2, 0.511, v=z),
                        _tube("back", "y", -0.536, 0.7, 0.351, v=z), _tube("line1", "z", 0, 2.348, 0.351),
                        _tube("teflon1", "z", 0.46, 0.736, 0.511, "teflon"),
                        _tube("ring", "z", 0.736, 0.972, 0.511, "ring"),
                        _tube("in_ring", "z", 0.736, 0.972, 0.351, "teflon"),
                        _tube("teflon2", "z", 0.972, 1.248, 0.511, "teflon"),
                        _tube("teflon3", "y", 0.464, 0.7, 0.511, "teflon", v=z),
                        _tube("pin1", "z", 0, 1.448, 0.152, "pec"), *_elbow(0.152, 0.4, 0.4, 1.448),
                        _tube("pin2", "y", 0.4, 0.7, 0.152, "pec", v=z),
                        _tube("pin3", "y", 0.7, 2, 0.225, "pec", v=z)],
            "ports": [_wave("1", (0, 0, 0), (0.78, 0.78, 0), "+"), _wave("2", (0, 2, z), (1.1, 0, 1.1), "-")],
            "drive": "all", "domain": {"center": [0, 0.7, 1.21], "size": [1.12, 2.6, 2.42]},
            "boundaries": {"x": "pec", "y": ["pec", "pml"], "z": ["pml", "pec"]},
            "mesh": {"cells_per_wavelength": 20 * fine, "conformal": conformal,
                     "max_step": {name: 0.033 / fine for name in ("line1", "line2")}}}


def cavity_filter(fine: float = 1.0) -> dict:
    """From "Bandpass Filter", in inches: a box of 2 by 3.4 by 0.625 with eight bars that stand on the wall x
    = -1 or x = 1; the first and the last stand on none and hold the pins of two coaxial lines, radii
    0.06 and 0.14. The ports are the cross-sections of the lines at x = 1.75 (port 1) and x = -1.75
    (port 2), for 50 ohm; the lines have 50.8. The run goes on until 1e-8 of the energy is left: at the usual
    1e-6 the S-parameters are off by up to 0.006, and with this by 0.0013."""
    metal = {"conductivity": 3.8e7}
    bars, lines = [], []
    for k, (x0, x1, y) in enumerate(((-0.85, 0.85, -0.9625), (-1, 0.818, -0.75),
                                     (-0.818, 1, -0.48), (-1, 0.818, -0.2))):
        bars += [box(f"bar{k + 1}", (x0, x1), (y, y + 0.125), (-0.03, 0.03), metal),
                 box(f"bar{8 - k}", (-x1, -x0), (-y - 0.125, -y), (-0.03, 0.03), metal)]
    for n, s in (("1", 1), ("2", -1)):
        lines += [_tube(f"line{n}", "x", *sorted((s, 1.75 * s)), 0.14, u=-0.9 * s),
                  _tube(f"pin{n}", "x", *sorted((0.85 * s, 1.75 * s)), 0.06, metal, u=-0.9 * s)]
    width, height = (-1.7, 1.7), (-0.3125, 0.3125)
    return {"title": "cavity_filter", "unit": "in",
            "frequency": {"min": 0.6, "max": 2.4, "unit": "GHz", "points": 451},
            "objects": [box("block", *[(-BIG, BIG)] * 3), box("inside", (-1, 1), width, height, "air"),
                        *bars, *lines],
            "ports": [_wave("1", (1.75, -0.9, 0), (0, 0.3, 0.3), "-"),
                      _wave("2", (-1.75, 0.9, 0), (0, 0.3, 0.3), "+")],
            "drive": "all", "domain": {"center": [0, 0, 0], "size": [3.5, 3.4, 0.625]},
            "boundaries": {"x": "pml", "y": "pec", "z": "pec"}, "run": {"shutoff": 1e-8},
            "mesh": {"cells_per_wavelength": 20 * fine,
                     "max_step": {name: [BIG, 0.02 / fine, 0.02 / fine] for name in ("line1", "line2")},
                     "min_cells": {bar["name"]: many((0, 6, 3), fine) for bar in bars}}}


def waveguide_tee(fine: float = 1.0, offset: float = 0.0) -> dict:
    """From "Tee Waveguide Junction", in inches: three waveguides of 0.9 by 0.4 from the origin along +x
    (port 1), +y (port 2) and -y (port 3), 2 each, and a septum 0.1 thick in the wall across from port
    1, moved by ``offset`` towards port 2. The ports are the cross-sections at the three ends. Two
    blocks of metal and the sides of the domain, which are walls, leave the three waveguides."""
    corner = many((60, 60, 0), fine)
    return {"title": "waveguide_tee", "unit": "in",
            "frequency": {"min": 8, "max": 10, "unit": "GHz", "points": 41},
            "objects": [box("corner2", (0.45, 2), (0.45, 2), (0, 0.4)),
                        box("corner3", (0.45, 2), (-2, -0.45), (0, 0.4)),
                        box("septum", (-0.45, 0), (offset - 0.05, offset + 0.05), (0, 0.4))],
            "ports": [_wave("1", (2, 0, 0.2), (0, 0.9, 0.4), "-"),
                      _wave("2", (0, 2, 0.2), (0.9, 0, 0.4), "-"),
                      _wave("3", (0, -2, 0.2), (0.9, 0, 0.4), "+")],
            "drive": "all", "domain": {"center": [0.775, 0, 0.2], "size": [2.45, 4, 0.4]},
            "boundaries": {"x": ["pec", "pml"], "y": "pml", "z": "pec"},
            "mesh": {"cells_per_wavelength": 20 * fine, "max_step": {"septum": 0.025 / fine},
                     "min_cells": {"corner2": corner, "corner3": corner}}}


def iris_filter(fine: float = 1.0) -> dict:
    """From the PyAEDT example "iris_filter", in inches: a waveguide of 0.9
    by 0.4 with five pairs of silver irises, 0.15 thick. Their openings are 0.50013, 0.3642, 0.3458,
    0.3642 and 0.50013 wide, and their middles 0.7428, 0.82188, 0.82188 and 0.7428 apart; the walls of
    the waveguide are perfect. The ports lie 1.5 times 0.7428 beyond the outer irises."""
    t, l1, l2 = 0.15, 0.7428, 0.82188
    irises, end = {"c": (0, 0.3458)}, l1 + l2 - t / 2 + 1.5 * l1
    for side, sign in (("a", -1), ("b", 1)):
        irises |= {f"{side}1": (sign * (l1 + l2), 0.50013), f"{side}2": (sign * l2, 0.3642)}
    objects = [box(f"iris_{name}{half}", x, (-0.2, 0.2), (z - t / 2, z + t / 2), "silver")
               for name, (z, w) in irises.items()
               for half, x in (("-", (-0.45, -w / 2)), ("+", (w / 2, 0.45)))]
    return {"title": "iris_filter", "unit": "in",
            "frequency": {"min": 9.5, "max": 10.5, "unit": "GHz", "points": 501},
            "materials": {"silver": {"conductivity": 6.1e7}}, "objects": objects,
            "ports": [_wave("1", (0, 0, -end), (0.9, 0.4, 0), "+"),
                      _wave("2", (0, 0, end), (0.9, 0.4, 0), "-")],
            "drive": "1", "domain": {"center": [0, 0, 0], "size": [0.9, 0.4, 2 * end]},
            "boundaries": {"x": "pec", "y": "pec", "z": "pml"},
            "mesh": {"cells_per_wavelength": 20 * fine,
                     "max_step": {o["name"]: 0.04 / fine for o in objects}}}


#: One half of the outline of the combiner, in mil; the other one is its image in y = 0.
COMBINER = [(0, -53), (-147, -53), (-474, -367), (-474, -710), (-944, -710), (-944, -1130), (-369, -1130),
            (-27, -792), (-27, -467), (83, -467), (146, -433), (255, -433), (337, -411), (427, -411),
            (506, -523), (682, -523), (915, -683), (1562, -683), (1562, -263), (1073, -263), (858, -53),
            (612, -53)]


def combiner(fine: float = 1.0, conformal: bool = False, loss: bool = True) -> dict:
    """From "20 GHz Waveguide Combiner", in mil: four waveguides of 420 by 170 that meet, cut in half at the
    middle of their height, where the electric field stands on the plane. The walls are aluminum, or
    perfect without ``loss``. Ports 1 and 2 lie at the two ends of the half in y < 0, ports 3 and 4 are
    their images."""
    inside = {"name": "inside", "shape": "polygon", "axis": "z", "range": [0, 85], "material": "air",
              "vertices": [[x, y] for x, y in COMBINER] + [[x, -y] for x, y in COMBINER[::-1]]}
    # the straight pieces at the ports once more, for the grid lines on their walls
    arms = [box(f"arm{n}", x, sorted((sign * low, sign * (low + 420))), (0, 85), "air")
            for n, x, low, sign in ((1, (-944, -474), -1130, 1), (2, (1073, 1562), -683, 1),
                                    (3, (-944, -474), -1130, -1), (4, (1073, 1562), -683, -1))]
    return {"title": "combiner", "unit": "mil",
            "frequency": {"min": 19.5, "max": 20.4, "unit": "GHz", "points": 91},
            "materials": {"aluminum": {"conductivity": 3.8e7}},
            "objects": [box("block", (-BIG, BIG), (-BIG, BIG), (-BIG, BIG), "aluminum" if loss else "pec"),
                        inside, *arms],
            "ports": [_wave(name, (x, y, 40), (0, 440, 90), "+" if x < 0 else "-") for name, x, y in (
                ("1", -944, -920), ("2", 1562, -473), ("3", -944, 920), ("4", 1562, 473))],
            "drive": "all", "domain": {"center": [309, 0, 37.5], "size": [2506, 2300, 95]},
            "boundaries": {"x": "pml", "y": "pec", "z": "pec"},
            "mesh": {"cells_per_wavelength": 30 * fine, "conformal": conformal}}


#: The boards of the two lines below; the permittivity and loss of the library material FR4_epoxy.
FR4 = {"permittivity": 4.4, "loss_tangent": 0.02}
COPPER = {"conductivity": 5.8e7}


def _bar(name: str, x0: float, x1: float, low: float, height: float, length: float) -> dict:
    """An etched strip along y: as wide as given at its foot, narrower by its height at the top."""
    return {"name": name, "shape": "polygon", "axis": "y", "range": [-length, length], "material": "copper",
            "vertices": [[x0, low], [x1, low],
                         [x1 - height / 2, low + height], [x0 + height / 2, low + height]]}


def _line_model(title: str, fine: float, objects: list, materials: dict, size, x_low: str = "pec") -> dict:
    """A piece of line along y between two wave ports, in micrometres; the walls beside it are
    conductors, which ties the ground conductors together as the quasi-static solver does. The band ends
    at 20 GHz, not at the 5 of the examples: the cells are thin, and a low band takes millions of steps.
    The losses hold over the whole band, which gives copper the reactance of its surface as well: the
    field inside it makes the inductance of such a line 1 % larger. The loss of the boards is left out: it
    changes the impedance by the square of the loss tangent only, and a loss tangent that holds over a
    band comes with a permittivity that falls along it."""
    (x0, x1), (z0, z1) = size
    half, middle, across = 5000, ((x0 + x1) / 2, (z0 + z1) / 2), (x1 - x0, 0, z1 - z0)
    return {"title": title, "unit": "um", "frequency": {"min": 4, "max": 20, "unit": "GHz", "points": 17},
            "loss": "wideband",
            "materials": {"copper": COPPER, "fr4": {"permittivity": FR4["permittivity"]}, **materials},
            "objects": objects,
            "ports": [_wave("1", (middle[0], -half, middle[1]), across, "+"),
                      _wave("2", (middle[0], half, middle[1]), across, "-")],
            "drive": "1",
            "domain": {"center": [middle[0], 0, middle[1]], "size": [x1 - x0, 2 * half, z1 - z0]},
            "boundaries": {"x": [x_low, "pec"], "y": "pml", "z": "pec"},
            "mesh": {"cells_per_wavelength": 20 * fine, "min_cells": {"fr4": many((0, 0, 6), fine)},
                     "max_step": {o["name"]: [v / fine, 400, v / fine] for o in objects
                                  for v in [{"signal": 10, "mask": 10, "gap": 10}.get(o["name"])] if v}}}


def coplanar_waveguide(fine: float = 1.0, mask: float = 3.1) -> dict:
    """From the PyAEDT example "coplanar_waveguide", a cross-section: a strip 150 wide at its foot
    and 100 at its top, 50 high, 150 away from two grounds of 500 on 150 of FR4 over a ground plane,
    under 20 of solder mask. The example takes the mask from the library of the program and the copper
    as rough; here ``mask`` is a guess of its permittivity, and the copper is smooth."""
    low, top, y = 200.0, 250.0, 2e4
    layers = [box("ground", (-BIG, BIG), (-BIG * 9, BIG * 9), (-50, 50), "copper"),
              box("fr4", (-BIG, BIG), (-BIG * 9, BIG * 9), (50, low), "fr4")]
    coat, strips = [], []
    for name, x0, x1 in (("signal", -75, 75), ("left", -725, -225), ("right", 225, 725)):
        bar = _bar(name, x0, x1, low, top - low, y)
        strips.append(bar)
        coat.append({**bar, "name": f"mask_{name}", "material": "mask",
                     "vertices": [[u, v + 20 if k > 1 else v] for k, (u, v) in enumerate(bar["vertices"])]})
        coat += [{**bar, "name": f"side_{name}{k}", "material": "mask",
                  "vertices": [[a, low], [b, top], [b, top + 20], [a, low + 20]]}
                 for k, (a, b) in enumerate(((x0, x0 + 25), (x1, x1 - 25)))]
    coat += [box(name, x, (-y, y), (low, low + 20), "mask")
             for name, x in (("gap", (-225, -75)), ("gap2", (75, 225)))]
    return _line_model("coplanar_waveguide", fine, [*layers, *coat, *strips],
                       {"mask": {"permittivity": mask}}, ((-725, 725), (0, 1000)))


def stripline(fine: float = 1.0, mode: str = "even") -> dict:
    """From the PyAEDT example "stripline", a cross-section: two strips 150 wide at their foot, 17
    high and 150 apart, in the middle of 317 of FR4 between two planes. Half of it, with a magnetic wall
    between the strips for the even mode and an electric one for the odd mode."""
    y = 2e4
    return _line_model("stripline", fine, [
        box("fr4", (-BIG, BIG), (-BIG * 9, BIG * 9), (-BIG, BIG), "fr4"),
        _bar("signal", 75, 225, 150, 17, y)], {}, ((0, 875), (0, 317)), {"even": "pmc", "odd": "pec"}[mode])


def flex_cable(fine: float = 1.0) -> dict:
    """From the PyAEDT example "flex_cable", in mil: a strip 3 wide and 300 long on 2 of FR4, 1.53
    away from two grounds of 10 beside it, over a ground as wide as all of them; the edges of the board
    are metal. The example bends its middle part by 120 degrees on a radius of 100, fifty times the
    thickness of the board; here the cable is straight. The copper, 0.1 thick, is a sheet with the loss of
    that thickness. The ports, wave ports in the example, are lumped ones between strip and ground. No
    result is published."""
    h, rim, half = 2.0, 13.03, 150.0
    foil = {"conductivity": 5.8e7, "thickness": 0.1}
    return {"title": "flex_cable", "unit": "mil",
            "frequency": {"min": 0.1, "max": 4, "unit": "GHz", "points": 101},
            "materials": {"fr4": FR4, "foil": foil},
            "objects": [box("board", (-half, half), (-rim, rim), (0, h), "fr4"),
                        box("below", (-half, half), (-rim, rim), (0, 0), "foil"),
                        box("signal", (-half, half), (-1.5, 1.5), (h, h), "foil"),
                        *[box(f"ground{k}", (-half, half), y, (h, h), "foil")
                          for k, y in (("1", (3.03, rim)), ("2", (-rim, -3.03)))],
                        *[box(f"rim{k}", (-half, half), (y, y), (0, h))
                          for k, y in (("1", rim), ("2", -rim))]],
            "ports": [port(n, (x, 0, h / 2), (0, 3, h)) for n, x in (("1", -half), ("2", half))],
            "drive": "1",
            "domain": {"center": [0, 0, h / 2], "size": [2 * half + 120, 2 * rim + 100, 100]},
            "loss": "wideband",
            "mesh": {"cells_per_wavelength": 20 * fine, "min_cells": {"board": many((0, 0, 6), fine)},
                     "max_step": {"board": [6 / fine, 1.53 / 5 / fine, BIG]}}}


def lumped_filter(fine: float = 1.0, scale: float = 0.2) -> dict:
    """From the PyAEDT example "lumped_element": a band-pass filter around 1 GHz as a list of
    inductors and capacitors. Here its three nodes are square pads of ``scale`` mm half as high above a
    ground plane, in a closed box. Two elements in series that no third one meets are one element here.
    The fields add what the list does not have, a few picofarads and nanohenries per metre, so the
    smaller the pads the closer the filter comes to the list."""
    h, pads = scale / 2, {"in": -1.5 * scale, "mid": 0.0, "out": 1.5 * scale}
    shunt = {"size": [0.5 * scale, 0, h], "voltage_axis": "z"}
    tank = {"inductance": 6.674e-9, "capacitance": 3.796e-12, "connection": "parallel"}
    elements = [{"name": f"tank_{n}", "center": [pads[n], y, h / 2], **shunt, **tank}
                for n, y in (("in", 0.5 * scale), ("out", 0.5 * scale))]
    elements += [{"name": f"trap{k}", "center": [0, y, h / 2], **shunt,
                  "inductance": henry, "capacitance": farad}
                 for k, y, henry, farad in ((1, 0.5 * scale, 8.53e-9, 7.775e-12),
                                            (2, -0.5 * scale, 3.258e-9, 2.97e-12))]
    elements += [{"name": f"arm{k}", "center": [x, 0, h], "size": [0.5 * scale, 0.5 * scale, 0],
                  "voltage_axis": "x", "inductance": 22.92e-9, "capacitance": 1.105e-12}
                 for k, x in ((1, -0.75 * scale), (2, 0.75 * scale))]
    half = 0.5 * scale
    return {"title": "lumped_filter", "unit": "mm",
            "frequency": {"min": 0.2, "max": 5, "unit": "GHz", "points": 961},
            "objects": [box("circuit", (-2 * scale, 2 * scale), (-half, half), (0, scale), "air"),
                        *[sheet(f"pad_{n}", [[x - half, -half], [x + half, -half], [x + half, half],
                                             [x - half, half]], h) for n, x in pads.items()]],
            "elements": elements,
            "ports": [port(n, (pads[node], -half, h / 2), (half, 0, h))
                      for n, node in (("1", "in"), ("2", "out"))],
            "drive": "1", "domain": {"center": [0, 0, 2 * scale], "size": [8 * scale, 5 * scale, 4 * scale]},
            "boundaries": {"x": "pec", "y": "pec", "z": "pec"},
            "mesh": {"cells_per_wavelength": 20 * fine, "max_step": {"circuit": 0.125 * scale / fine}}}


def coax_patch(fine: float = 1.0, feed: float = 0.2425, pin: float = 0.25, wall: bool = True) -> dict:
    """From the PyAEDT example "patch", in mm: a patch of 9.57 by 9.25 on 0.5 of RT/duroid 5880 over
    a ground plane as large as the board, 1.5 times the patch. The example ends the air 3 from the
    board, a tenth of a wavelength, in the absorbing wall of its solver (:func:`_region`); without
    ``wall`` it goes on to an absorber.

    The pin of the example hangs on two defaults of the library, its place "0.485" and its radius. Here
    the place is ``feed`` times the length from the middle (0.485 of the half length), and the port is a
    strip ``pin`` wide, which acts as a wire of a quarter of that as its radius."""
    h, x, y = 0.5, 9.57 / 2, 9.25 / 2
    parts = [box("substrate", (-1.5 * x, 1.5 * x), (-1.5 * y, 1.5 * y), (0, h), "board"),
             box("ground", (-1.5 * x, 1.5 * x), (-1.5 * y, 1.5 * y), (0, 0)),
             box("patch", (-x, x), (-y, y), (h, h))]
    out = {"title": "coax_patch", "unit": "mm",
           "frequency": {"min": 8, "max": 12, "unit": "GHz", "points": 401},
           "materials": {"board": DUROID}, "objects": parts,
           "ports": [port("feed", (2 * feed * x, 0, h / 2), (0, pin, h))],
           "domain": {"padding": "auto"},
           "mesh": {"cells_per_wavelength": 30 * fine, "min_cells": {"substrate": many((0, 0, 5), fine)},
                    "max_step": {"patch": [0.3 / fine, 0.3 / fine, h / 5 / fine]}}}
    if not wall:
        return {**out, "monitors": [_far(10)]}
    edge = (1.5 * x + 3, 1.5 * y + 3)
    return _region(out, (-edge[0], -edge[1], -3), (*edge, h + 3), 1e-3, 0.1)


def series_array(fine: float = 1.0) -> dict:
    """From the PyAEDT example "antenna_parametrics_5G", in mm: eight patches of 2.29 by 3.3 in a row
    on 0.5 of RT/duroid 5880, joined by lines 1.9 long and 0.2 wide, and a small one of 1.4 by 1.2 with a
    line of 2.4 by 0.3 before them, which is fed a quarter of its length from its end. The example shows
    no result. Its air ends 2.8 from the board; here it goes on to an absorber."""
    h, at, parts = 0.5, 3.8, [box("first", (0, 1.4), (-0.6, 0.6), (0.5, 0.5)),
                              box("lead", (1.4, 3.8), (-0.15, 0.15), (0.5, 0.5))]
    for k in range(8):
        parts.append(box(f"patch{k + 1}", (at, at + 2.29), (-1.65, 1.65), (h, h)))
        if k < 7:
            parts.append(box(f"line{k + 1}", (at + 2.29, at + 4.19), (-0.1, 0.1), (h, h)))
        at += 4.19
    end = at - 1.9
    strips = {o["name"]: many((0, 3, 0), fine) for o in parts if o["name"].startswith("l")}
    return {"title": "series_array", "unit": "mm",
            "frequency": {"min": 20, "max": 50, "unit": "GHz", "points": 601},
            "materials": {"board": DUROID},
            "objects": [box("substrate", (-1, end + 1), (-2.65, 2.65), (0, h), "board"),
                        box("ground", (-1, end + 1), (-2.65, 2.65), (0, 0)), *parts],
            "ports": [port("feed", (0.35, 0, h / 2), (0, 0.1, h))], "monitors": [_far(20)],
            "domain": {"padding": "auto"},
            "mesh": {"cells_per_wavelength": 20 * fine,
                     "min_cells": {"substrate": many((0, 0, 8), fine), **strips},
                     "max_step": {o["name"]: [0.15 / fine, 0.15 / fine, h / 8 / fine] for o in parts}}}


def wire_dipole(fine: float = 1.0, radius: float = 2.0, gap: float = 2.0) -> dict:
    """From the PyAEDT example "dipole", in mm: a straight wire of 102 with a port in its middle. The
    example takes it from the library of the program and does not print its radius and its gap; here they
    are guesses, so that only the gain can be compared."""
    step = radius / 3 / fine
    return {"title": "wire_dipole", "unit": "mm",
            "frequency": {"min": 1, "max": 2, "unit": "GHz", "points": 201},
            "objects": [_tube("upper", "z", gap / 2, 51, radius, "pec"),
                        _tube("lower", "z", -51, -gap / 2, radius, "pec")],
            "ports": [port("feed", (0, 0, 0), (radius, radius, gap))], "monitors": [_far(1.5)],
            "domain": {"padding": "auto"},
            "mesh": {"cells_per_wavelength": 30 * fine,
                     "max_step": {"upper": [step, step, 3 / fine], "lower": [step, step, 3 / fine]}}}


def _ribbon(path, width: float) -> list:
    """The outline of a strip of one width around a broken line, with mitred corners."""
    path = np.asarray(path, dtype=float)
    along = np.diff(path, axis=0)
    along /= np.linalg.norm(along, axis=1)[:, None]
    left = np.stack([-along[:, 1], along[:, 0]], axis=1)
    before, after = left[[0, *range(len(left))]], left[[*range(len(left)), -1]]
    miter = (before + after) / (1 + np.sum(before * after, axis=1))[:, None] * width / 2
    return [*(path + miter).tolist(), *(path - miter)[::-1].tolist()]


def octagon_spiral(fine: float = 1.0, inside: int = 4) -> dict:
    """From the PyAEDT example "spiral", in micrometres: ten turns with eight sides each, of copper
    2 wide, 1 thick and 1 apart, from an inner radius of 10; a bridge 3 lower leads from the inner end to
    port 1. The example has port 2 at the outer end and plots 1 / Y11, the impedance with that port shorted;
    here it is shorted, which saves half of a long run. Silicon 6 thick without loss lies under the spiral and
    around the bridge, over a ground plane. The corners follow the rule by which the library of the
    example draws a spiral: every side is longer than the last by the same amount.

    As in :func:`spiral`, the copper is about a skin depth thick, so the grid has ``inside`` cells through
    it and the field in it is solved; with 0 it has the surface impedance of a thick conductor."""
    turn, side = math.pi / 4, 20 * math.tan(math.pi / 8)
    grow = 3 / sum(k * math.cos(math.pi / 2 + k * turn) for k in range(1, 9))
    path, angle = [(10.0, 0.0), (10.0, side / 2)], math.pi / 2
    for _ in range(75):
        side, angle = side + grow, angle + turn
        path.append((path[-1][0] + side * math.cos(angle), path[-1][1] + side * math.sin(angle)))
    end = path[-1][0]
    path[-1:] = [path[-1], (end, 0.0)]
    low, out, step = -6.5, -end + 5, 0.25 / fine
    return {"title": "octagon_spiral", "unit": "um", "loss": "wideband",
            "frequency": {"min": 1, "max": 50, "unit": "GHz", "points": 491},
            "materials": {"silicon": {"permittivity": 11.9},
                          "copper": {**COPPER, **({"solve_inside": True} if inside else {})}},
            "objects": [box("substrate", (-BIG, BIG), (-BIG, BIG), (low, -0.5), "silicon"),
                        box("around", (end - 1, 1 - end), (end - 1, 1 - end), (-0.5, 0.5), "air"),
                        {"name": "spiral", "shape": "polygon", "axis": "z", "range": [-0.5, 0.5],
                         "vertices": _ribbon(path, 2.0), "material": "copper"},
                        box("lead", (-out, end + 1), (-1, 1), (-0.5, 0.5), "copper"),
                        box("via", (9, 11), (-1, 1), (-3.5, 0.5), "copper"),
                        box("bridge", (9, out), (-1, 1), (-3.5, -2.5), "copper"),
                        box("short", (-out, -out), (-1, 1), (low, -0.5))],
            "ports": [port("1", (out, 0, (low - 3.5) / 2), (0, 2, -3.5 - low))],
            "domain": {"center": [0, 0, low + 25], "size": [2 * (20 - end), 2 * (20 - end), 50]},
            "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]},
            "mesh": {"cells_per_wavelength": 20 * fine, "max_step": {"around": [step, step, 2 * step]},
                     "min_cells": {"bridge": [0, math.ceil(8 * fine), inside or math.ceil(4 * fine)],
                                   "lead": [0, 0, inside], "via": [0, 0, 3 * inside]}}}


#: All models by name; :data:`MODELS` at the end holds those that the common runner can do.
DESCRIPTIONS = {f.__name__: f for f in (
    band_stop, low_pass, spiral, cube, array_cell, screen, resonator, slot_patch, probe_patch, sleeve_dipole,
    coax_tee, coax_bend, cavity_filter, waveguide_tee, iris_filter, combiner, coplanar_waveguide, stripline,
    flex_cable, lumped_filter, octagon_spiral, coax_patch, series_array, wire_dipole)}


# ----------------------------------------------------------------------------------------------
# The models that need a run of their own
# ----------------------------------------------------------------------------------------------

def _result(which: str, options: dict, values: dict, built=None, seconds: float = 0.0, **more) -> dict:
    """What a run keeps: under ``values`` the numbers that :data:`PUBLISHED` has under the same names."""
    from validation import run as cases

    return {"case": "commercial", "which": which, "options": {"which": which, **options},
            **({**cases._grid(built), "warnings": built.warnings} if built else {}),
            "seconds": round(seconds, 2), "values": values, "exact": {}, **more}


def _inductor(which: str, out, options: dict):
    """A run of a spiral, and 1 / Y11: its impedance at port 1, with port 2 shorted if there is one."""
    from validation import run as cases

    built, data, seconds = cases.solve(DESCRIPTIONS[which](**options), out)
    one = np.eye(data.s.shape[1])
    return built, seconds, data.freqs, data.s, 50.0 / np.array([np.linalg.solve(one + m, one - m)[0, 0]
                                                                for m in data.s])


def measure_spiral(out, **options) -> dict:
    """The inductance Im(1 / Y11) / omega and the quality factor Im(1 / Y11) / Re(1 / Y11) of the guide.
    Below 0.5 GHz the run is too short for the inductance, which comes out too large there."""
    from validation import run as cases

    built, seconds, f, s, z = _inductor("spiral", out, options)
    henry, quality = z.imag / (2 * np.pi * f), z.imag / z.real
    low = (f >= 0.5e9) & (f <= 7.25e9)
    at, peak = cases._minimum(f, -quality, 1e9, 8e9)
    result = _result("spiral", options, {
        "L of zero GHz": cases._crossing(f, henry, 0.0) / 1e9, "highest Q": -peak, "at GHz": at / 1e9,
        "L from 0.5 to 7.25 GHz, least nH": 1e9 * float(henry[low].min()),
        "L from 0.5 to 7.25 GHz, most nH": 1e9 * float(henry[low].max())}, built, seconds)
    return cases._save(out, result, freq=f, s=s, l_nh=1e9 * henry, q=quality)


def measure_octagon_spiral(out, **options) -> dict:
    """The two curves of the example: Im(1 / Y11) / omega, and Im(Y11) / Re(Y11), which is the quality
    factor with the other sign."""
    from validation import run as cases

    built, seconds, f, s, z = _inductor("octagon_spiral", out, options)
    henry, quality = z.imag / (2 * np.pi * f), -z.imag / z.real
    at, lowest = cases._minimum(f, quality, 2e9, 13e9)
    result = _result("octagon_spiral", options, {
        "L of zero GHz": cases._crossing(f, henry, 0.0) / 1e9, "lowest Q": lowest, "at GHz": at / 1e9,
        **{f"L at {g} GHz nH": 1e9 * float(np.interp(1e9 * g, f, henry)) for g in (2, 5, 10)}},
        built, seconds)
    return cases._save(out, result, freq=f, s=s, l_nh=1e9 * henry, q=quality)


def measure_cube(out, **options) -> dict:
    """The radar cross-section over the square of the wavelength in the plane across the electric field,
    against the angle from the direction the wave comes from: the field that leaves the box with the
    incident wave, less the little the box lets out without the cube."""
    from openem import em, farfield
    from openem import spec as sp
    from openem.nb import backend
    from validation import run as cases

    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    description = cube(**options)
    built = sp.build(description)
    sim, freqs = built.sim, np.asarray(built.freqs)
    wave, half = sim.sources[0], 1e3 * description["sources"][0]["position"]        # um
    held = em.TFSF(center=(0, 0, 0), size=(2 * half,) * 3, source_time=wave.source_time, injection_axis=2,
                   direction="-", pol_angle=wave.pol_angle)
    record, faces = sp.far_field_box("scattered", freqs, built.spec, -half * np.ones(3), half * np.ones(3),
                                     *(np.array(c) for c in sim.bounds), 1.0)
    across = em.FieldMonitor(center=(0, 0, 0), size=(half, half, 0), freqs=list(freqs), name="incident")
    backend.WORK_DIR = out / "work"
    start = time.time()
    with_it = backend.run(sim.updated_copy(sources=[held], monitors=faces), task_name="cube", verbose=False)
    without = backend.run(sim.updated_copy(sources=[held], structures=[], monitors=[*faces, across]),
                          task_name="empty", verbose=False)
    seconds = time.time() - start
    mid = len(freqs) // 2
    f, origin = float(freqs[mid]), np.asarray(record["origin"], dtype=float) * 1e-6
    incident = complex(without["incident"].Ey.mean(dim=("x", "y", "z")).values[mid]) * 1e6           # V/m
    fields = []
    for data in (with_it, without):
        theta, *parts = farfield.cut_field(farfield.faces_of(data, record)[mid], f, 0.0, origin)
        fields.append(np.stack(parts))
    sigma = 4 * np.pi * np.sum(np.abs(fields[0] - fields[1]) ** 2, axis=0) / abs(incident) ** 2
    db = 10 * np.log10(sigma * (f / C0) ** 2)
    if options.get("angle"):
        values = {f"backward from {options['angle']:g} deg dB": float(db[0])}
    else:
        values = {"backward dB": float(db[0]), "forward dB": float(db[-1]),
                  "smallest dB": cases._minimum(np.degrees(theta), db, 60, 95)[1]}
    result = _result("cube", options, values, built, seconds)
    return cases._save(out, result, theta=np.degrees(theta), rcs_db=db)


SCAN = (0.5, 5, 10, 15, 17.5, 20, 22, 24, 25, 26, 26.5, 27, 27.5, 28, 28.5, *range(30, 81, 2))      # degrees


def measure_array_cell(out, angles=SCAN, **options) -> dict:
    """The S-parameters of the guide over the scan angle, from one run per angle with the wave that
    arrives from there.

    With t(angle) the magnitude of the transmission between the waveguide and that wave, the scanned
    array sends t(angle) into its beam. From 29 degrees on the order (0, -1) travels too, and it gets
    what the waveguide would pick up from there: t at the angle whose sine is the wavelength over the
    period less that of the scan angle. The rest comes back.

    The scan starts at half a degree: at 0 the flux is that of fields brought to common points, which
    loses half a cell of the waveguide at each wall, 2 to 3 % of the power."""
    from validation import periodic
    from validation import run as cases

    t, off, seconds, cells = [], [], 0.0, 0
    for angle in angles:
        info, res, _ = periodic._run(array_cell(angle=float(angle), **options),
                                     pathlib.Path(out) / f"{angle:g}")
        picked = -np.array(res["flux"][0]["value"])
        back = sum(power for power, _ in periodic._orders(res)["back"].values())
        mid = picked.size // 2
        t.append(math.sqrt(picked[mid]))
        off.append(float(picked[mid] + back[mid] - 1))
        seconds, cells = seconds + info["seconds"], info["cells"]
    sine, t = np.sin(np.radians(angles)), np.array(t)
    other = C0 / ARRAY_HZ / (PERIOD * 1e-3) - sine
    lobe = np.where(other < 1, np.interp(other, sine, t, right=np.nan), 0.0)
    s11 = np.sqrt(np.maximum(1 - t ** 2 - lobe ** 2, 0))
    k = list(angles).index(15)
    result = _result("array_cell", options, {
        "S11 head on": float(s11[0]), "beam head on": float(t[0]), "S11 at 15 deg": float(s11[k]),
        "beam at 15 deg": float(t[k]),
        "blind angle deg": float(cases._minimum(np.array(angles, dtype=float), t, 20, 30)[0])},
        seconds=seconds, cells=cells, power_off_max=float(np.max(np.abs(off))))
    return cases._save(out, result, angle=np.array(angles, dtype=float), beam=t, lobe=lobe, s11=s11,
                       power_off=np.array(off))


def _mean(field, period: dict) -> np.ndarray:
    """The average of a field over a periodic cell, one number per frequency: every sample counts with
    half the distance between its two neighbours, and the last one lies next to the first."""
    for axis, length in period.items():
        at = np.asarray(field.coords[axis].values, dtype=float)
        if at[-1] - at[0] > length * (1 - 1e-9):                       # both ends of the cell: once
            field, at = field.isel({axis: slice(0, -1)}), at[:-1]
        ahead = np.diff(np.append(at, at[0] + length))
        weight = 0.5 * (ahead + np.roll(ahead, 1)) / length
        field = (field * field[axis].copy(data=weight)).sum(dim=axis)
    return np.asarray(field.squeeze().values)


def measure_screen(out, **options) -> dict:
    """What the screen sends back and lets through, against the wave without it: the averages of the
    field over the cell on a plane on each side, which hold the order (0, 0) alone. The phase is that
    from the plane of the screen to itself, with the sign of the guide, where a delay counts as
    negative.

    Beside them stands a solution of the same screen in the modes of a round waveguide in the hole and
    the orders of the lattice outside. It has -2.70 dB of reflection at 12 GHz, where the guide reads
    -2.37, and nothing is reflected at 18.10 GHz."""
    from openem import em
    from validation import run as cases

    description = screen(**options)
    low, high, points = (description["frequency"][k] for k in ("min", "max", "points"))
    f = 1e9 * np.linspace(low, high, points)
    size = [1e3 * v for v in SCREEN]
    end = 1e3 * description["domain"]["size"][2] / 2
    planes = [em.FieldMonitor(center=(0, 0, z), size=(*size, 0), freqs=list(f), name=name)
              for name, z in (("before", 2e3 - end), ("behind", end - 5e3))]
    fields, seconds = {}, 0.0
    for name, holes in (("plate", True), ("empty", False)):
        built, data, took = cases.fields(screen(**options, holes=holes), pathlib.Path(out) / name, planes)
        seconds += took
        for side in ("before", "behind"):
            fields[name, side] = _mean(data[side].Ex, dict(zip("xy", size)))
    s21 = fields["plate", "behind"] / fields["empty", "behind"]
    s11 = np.abs(fields["plate", "before"] / fields["empty", "behind"])
    phase = -np.degrees(np.unwrap(np.angle(s21)))
    phase -= 360 * round(phase[0] / 360)
    result = _result("screen", options, {
        "lowest S11 GHz": cases._minimum(f, cases._db(s11), 16e9, 19.5e9)[0] / 1e9,
        "phase of zero GHz": cases._crossing(f, phase, 0.0) / 1e9}, built, seconds,
                     power_off_max=float(np.max(np.abs(s11 ** 2 + np.abs(s21) ** 2 - 1))))
    result["exact"] = {"lowest S11 GHz": 18.10, "phase of zero GHz": 18.10}
    return cases._save(out, result, freq=f, s11=cases._db(s11), s21=cases._db(s21), phase=phase)


def _coax_fed(which: str, out, line: float, index: float, length: float, options: dict) -> dict:
    """The reflection in 50 ohm of an antenna at the end of a coaxial line of ``line`` ohm, ``length``
    metres farther along the line than the port of the model is, and the gain."""
    from openem import rf
    from validation import run as cases

    description, gain = DESCRIPTIONS[which](**options), {}
    if description["monitors"]:
        _, overview = cases._radiation(description, out)
        data = rf.PortData.load(pathlib.Path(out) / "ports.npz")
        far = next(m for m in overview["monitors"] if m["type"] == "far_field")["summary"][0]
        gain = {"gain dBi": far["gain_dbi"], "directivity dBi": far["directivity_dbi"]}
        built, seconds = None, 0.0
        z = data.z_in("feed")
        wave = (z - line) / (z + line)
    else:
        built, data, seconds = cases.solve(description, out)
        wave = data.s[:, 0, 0]                  # a wave port: that of the line itself
    f = data.freqs
    wave = wave * np.exp(4j * np.pi * f * index / C0 * length)
    z = line * (1 + wave) / (1 - wave)
    s = (z - 50) / (z + 50)
    at, value = cases._minimum(f, cases._db(s), f[0], f[-1])
    read = [k for k in PUBLISHED[which]["values"] if k.startswith("S11 at")]
    result = _result(which, options, {
        "lowest S11 GHz": at / 1e9, "lowest S11 dB": value, **gain,
        **{k: float(np.interp(1e9 * float(k.split()[2]), f, np.abs(s))) for k in read}}, built, seconds)
    return cases._save(out, result, freq=f, s=s[:, None, None], z=z)


def measure_probe_patch(out, **options) -> dict:
    """The reflection as the guide has it, 5 mm below the ground plane in a line of 33 ohm."""
    at_port = options.get("feed", "line") == "line"
    return _coax_fed("probe_patch", out, 60 / 1.5 * math.log(0.16 / 0.07), 1.5,
                     0.0 if at_port else -0.5e-2, options)


def measure_sleeve_dipole(out, **options) -> dict:
    """The reflection at the ground plane, where the guide has its port."""
    below = options.get("feed", "line") == "line"
    return _coax_fed("sleeve_dipole", out, 60 * math.log(3.1), 1.0, 0.5 * 0.0254 * below, options)


def measure_slot_patch(out, **options) -> dict:
    """The reflection, and the gain straight up at its lowest: from the electric field on a plane 1 mm
    above the patch, as boards and ground plane without an end leave no closed box around the antenna.

    A plane that ends at a distance R leaves out a wave of the relative size height / R, whose sign goes
    round with R; so the plane lies low, and the field counts less and less towards its rim."""
    from openem import em, farfield
    from validation import run as cases

    description = slot_patch(**options)
    side, freqs = 1e4 * description["domain"]["size"][0], np.linspace(2.2e9, 2.4e9, 41)
    plane = em.FieldMonitor(center=(0, 0, 0.42e4), size=(side, side, 0), freqs=list(freqs),
                            fields=["Ex", "Ey", "Hx", "Hy"], name="above")
    built, data, seconds = cases.solve(description, out, [plane])
    s = data.s[:, 0, 0]
    at, value = cases._minimum(data.freqs, cases._db(s), 2e9, 2.6e9)
    fields = data.sim_data["feed"]["above"]
    across = {c: getattr(fields, c) for c in ("Ex", "Ey", "Hx", "Hy")}
    whole = []                                                                                           # V m
    for c in ("Ex", "Ey"):
        share = np.clip(2 * np.hypot(across[c].x, across[c].y) / side, 0.3, 1)     # of the way to the rim
        fade = np.cos(0.5 * np.pi * (share - 0.3) / 0.7) ** 2
        whole.append((across[c] * fade).integrate(("x", "y")).squeeze().values * 1e-6)
    up = (across["Ex"] * across["Hy"].conj() - across["Ey"] * across["Hx"].conj()).integrate(("x", "y"))
    wave = 2 * np.pi * freqs / C0
    intensity = wave ** 2 / (8 * np.pi ** 2 * farfield.ETA0) * sum(np.abs(v) ** 2 for v in whole)
    power = np.interp(freqs, data.freqs, data.power_accepted("feed"))
    gain = 10 * np.log10(4 * np.pi * intensity / power)
    result = _result("slot_patch", options, {
        "lowest S11 GHz": at / 1e9, "lowest S11 dB": value,
        "gain dBi": float(np.interp(at, freqs, gain))}, built, seconds,
                     share_up=float(np.interp(at, freqs, 0.5 * up.squeeze().values.real / power)))
    return cases._save(out, result, freq=data.freqs, s=data.s, gain_freq=freqs, gain_db=gain)


def _measure_line(which: str, out, name: str, times: float, exact: float, strip, floor: float, foot: float,
                  options: dict) -> dict:
    """The impedance of a strip along y, from its voltage to the plane below and the current around it on
    the middle half of the line, for the wave that runs forward. At 5 GHz it is kept as ``name``, with the
    factor ``times``. ``exact`` is that of the static fields of the same cross-section on fine grids,
    carried on to cells of no size, with the copper of the model, which is smooth here, set back by half a
    skin depth for the inductance. The planes of the stripline are perfect conductors in the model."""
    from openem import em
    from validation import lines
    from validation import run as cases

    description = DESCRIPTIONS[which](**options)
    (width, length, height), middle = (description["domain"][k] for k in ("size", "center"))
    freqs = 1e9 * np.linspace(*(description["frequency"][k] for k in ("min", "max", "points")))
    record = em.FieldMonitor(center=tuple(middle), size=(width, length / 2, height), freqs=list(freqs),
                             fields=["Ez", "Hx", "Hz"], colocate=False, name="line")
    built, data, seconds = cases.solve(description, out, [record])
    side = (strip[1] - strip[0]) / 4
    y_v, v, y_i, current = lines.voltage_current(data.sim_data["1"]["line"], strip, floor, foot,
                                                 (strip[0] - side, strip[1] + side))
    index = math.sqrt(4.4) if which == "stripline" else 1.75
    fits = [lines.fit_line(1e-6 * y_v, v[:, n], 1e-6 * y_i, current[:, n], 2j * np.pi * f / C0 * index)
            for n, f in enumerate(freqs)]
    z0 = np.array([fit["z0"] for fit in fits])
    n_eff = np.array([fit["gamma"].imag for fit in fits]) * C0 / (2 * np.pi * freqs)
    result = _result(which, options, {name: times * float(np.interp(5e9, freqs, z0.real))}, built, seconds,
                     misfit=max(fit["residual"] for fit in fits), index=float(np.interp(5e9, freqs, n_eff)))
    result["exact"] = {name: exact}
    return cases._save(out, result, freq=freqs, z0=z0, index=n_eff)


def measure_coplanar_waveguide(out, **options) -> dict:
    """The impedance of the strip."""
    return _measure_line("coplanar_waveguide", out, "Z0 ohm", 1.0, 57.90, (-75, 75), 50, 200, options)


def measure_stripline(out, **options) -> dict:
    """The common impedance of the pair, half of that of one strip in the even mode, or the differential
    one, twice that of a strip in the odd mode."""
    name, times, exact = (("differential Z0 ohm", 2.0, 82.35) if options.get("mode") == "odd"
                          else ("common Z0 ohm", 0.5, 24.43))
    return _measure_line("stripline", out, name, times, exact, (75, 225), 0, 150, options)


#: The models with a run of their own, and the others, which need their S-parameters and far field only.
MEASURES = {"spiral": measure_spiral, "octagon_spiral": measure_octagon_spiral, "cube": measure_cube,
            "array_cell": measure_array_cell, "screen": measure_screen, "probe_patch": measure_probe_patch,
            "sleeve_dipole": measure_sleeve_dipole, "slot_patch": measure_slot_patch,
            "coplanar_waveguide": measure_coplanar_waveguide, "stripline": measure_stripline}
MODELS = {name: f for name, f in DESCRIPTIONS.items() if name not in MEASURES}
#: The mesh factors of a model where the usual ones are too coarse or too slow.
FINE = {"spiral": (0.7, 1.0), "octagon_spiral": (0.5, 0.7, 1.0), "array_cell": (1.0, 1.5, 2.0),
        "screen": (1.0, 1.4, 2.0, 2.8), "sleeve_dipole": (1.0, 1.4, 2.0, 2.8), "resonator": (1.0, 1.2, 1.5),
        "coax_bend": (0.7, 1.0, 1.4), "cavity_filter": (1.0, 1.5, 2.0), "combiner": (1.0, 2.0, 3.0),
        "iris_filter": (1.0, 2.0, 4.0), "stripline": (1.0, 2.0, 3.0), "coplanar_waveguide": (1.0, 2.0),
        "flex_cable": (0.7, 1.0, 1.4)}
#: The options of the runs of a model beside ``fine``, where there is more than one.
SWEEP = {"cube": [{"angle": 0.0}, {"angle": 45.0}], "waveguide_tee": [{"offset": 0.0}, {"offset": 0.2}],
         "probe_patch": [{"feed": "line"}, {"feed": "gap"}],
         "sleeve_dipole": [{"feed": "line"}, {"feed": "gap"}],
         "stripline": [{"mode": "even"}, {"mode": "odd"}],
         "combiner": [{}, {"loss": False, "conformal": True}]}
