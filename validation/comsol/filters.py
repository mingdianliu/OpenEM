# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Filters in cavities and on boards, and the lines and connectors that join circuits. ``validation.comsol``
tells what the models share."""

from __future__ import annotations

import pathlib
import time

import numpy as np

from openem import em
from validation.comsol.lines import _result
from validation.comsol.shapes import (
    BOARD, PERMITTIVITY, box, circuit, guide, lofted, many, port, rod, sheet, wave)

THIN = 0.508                            # 20 mil
ETA0 = 376.730313668

#: What the pages report: in their text or read off their plots.
PUBLISHED = {
    # the text: 49.5 and about 97 ohm; with the source beside it the single line has more than -15 dB of
    # reflection and passes less than -2 dB, and the pair does not change
    "microstrip_line_tem_differential": {"values": {"impedance, one line": 49.5, "impedance, pair": 97.0}},
    "gcpw_numeric_tem_port": {"s11_below_db": -30.0, "s21_above_db": -0.05},
    "sma_connectorized_gcpw": {"s11_below_db": -20.0},
    # the largest and the smallest field of its figure 2
    "coaxial_cable_circuit": {"values": {"field at the inner conductor": 730.0,
                                         "field at the outer conductor": 351.0}},
    # read off its figure 3
    "two_port_network_touchstone": {"values": {"S21 at 1 GHz": -5.9, "S21 at 2 GHz": -29.5}},
    # read off its figure 3
    "waveguide_adapter": {"s11_db": [[6.6, -11.0], [6.95, -49.0], [7.8, -32.7], [9.0, -33.8]]},
    # the text of its table; the quality factor is the frequency over twice its imaginary part
    "cpw_resonator": {"values": {"resonance, GHz": 4.9951, "resonance, quality factor": 6625.0}},
    "pcb_microwave_filter_with_stress": {"s21_db": [[1.0, -1.8], [1.1, -10.4], [1.5, -35.1]]},
    "pcb_microwave_filter_with_stress_ecad": {"s21_db": [[1.0, -1.8], [1.1, -10.4], [1.5, -35.1]]},
    # read off its figure 4
    "cavity_filter_thermal_expansion": {"values": {
        "at 0 degrees": 1.02673, "at 100 degrees": 1.02499, "at 100 degrees, steel post": 1.02605}},
    # read off its figure 2
    "cpw_bandpass_filter": {"values": {"lower end of the band": 7.49, "upper end of the band": 7.735,
                                       "dip 0": 7.567, "dip 1": 7.636}},
    # the gain from the text, the angle read off its figure 3
    "siw_leaky_wave_antenna": {"values": {"realized gain": 9.01, "beam above the horizon": 24.2}},
    # read off its figure 4, in steps of 2.5 MHz
    # its two frequencies, 3.0125 and 3.05 GHz, are not listed: one length is set by them, see the function
    "tunable_cavity_filter": {"values": {"tunes by, MHz": 37.5}},
    "cavity_filter_5g": {"us": [26.35, 29.9], "eu": [24.1, 27.6]},
}


# --------------------------------------------------------------------------------- lines and their ends

def _quiet(sim_data, name: str, at: tuple) -> complex:
    """Ez (V/m) of a point monitor, with the time dependence exp(+j w t)."""
    return complex(np.conj(np.asarray(sim_data[name].Ez.values).ravel()[0])) * 1e6


def microstrip_line_tem_differential(out, fine: float = 1.0) -> dict:
    """"Modeling of a Differential Microstrip Line": one line, and a pair of them with opposite voltages, on a
    thin board in a metal box; at 1 GHz with and without a dipole of 0.5 mA m beside them. What the dipole
    sends into a port is, by reciprocity, a quarter of its moment times the field of 1 W from that port."""
    from openem import waveports
    from validation import run as cases

    h, w, length, y = THIN, 1.13, 20.0, 1.5
    values, kept = {}, {}
    for name, lines, mode in (("one line", (1,), 0), ("pair", (1, -1), 1)):
        description = {
            "title": "microstrip_line_tem_differential", "unit": "mm",
            "frequency": {"min": 0.5, "max": 2, "unit": "GHz", "points": 31},
            "materials": {"board": {"permittivity": PERMITTIVITY}},
            "objects": [box("substrate", (0, length), (-5, 5), (0, h), "board"),
                        *(box(f"line{s}", (0, length), (s * y - w / 2, s * y + w / 2), (h, h))
                          for s in lines)],
            "ports": [{**wave(n, (x, 0, 3), (0, 10, 6), d), "mode": mode}
                      for n, x, d in (("1", 0, "+"), ("2", length, "-"))], "drive": "1",
            "domain": {"center": [length / 2, 0, 3], "size": [length, 10, 6]},
            "boundaries": {"x": "pml", "y": "pec", "z": "pec"},
            "mesh": {"cells_per_wavelength": 20, "min_cells": {
                "substrate": many((40, 50, 8), fine), **{f"line{s}": many((0, 12, 0), fine) for s in lines}}}}
        mm = 1e3
        under = em.FieldMonitor(center=(0, y * mm, h / 2 * mm), size=(0, 0, 0), freqs=[1e9], name="under")
        beside = em.FieldMonitor(center=(length / 2 * mm, 0, h * mm), size=(0, 0, 0), freqs=[1e9],
                                 name="beside")
        upright = em.FieldMonitor(center=(length / 2 * mm, y * mm, h / 2 * mm), size=(0, 0, h * mm),
                                  freqs=[1e9], name="upright", colocate=False)
        built, data, seconds = cases.solve(description, pathlib.Path(out) / name.split()[-1],
                                           monitors=[under, beside, upright])
        run = data.sim_data["1"]
        sent = waveports.waves(run, built.ports[0])[0]
        sent = np.interp(1e9, data.freqs, np.abs(sent))
        # the voltage of 1 W from the ground to the strip, and that between the two strips of the pair
        ez, z = run["upright"].Ez, run["upright"].Ez.z.values
        lines_z = np.asarray(run.simulation.grid.boundaries.z)
        step = np.diff(lines_z)[np.searchsorted(lines_z, z) - 1]
        below = (z > 0) & (z < h * mm)
        volts = abs(np.sum(np.asarray(ez.values).ravel()[below] * step[below])) / sent * len(lines)
        values[f"impedance, {name}"] = float(volts ** 2 / 2)
        s = [complex(np.interp(1e9, data.freqs, data.s_param(o, "1").real),
                     np.interp(1e9, data.freqs, data.s_param(o, "1").imag)) for o in "12"]
        # 1 W with the strip positive: its field under the strip points down at the port
        there = _quiet(run, "beside", ()) / _quiet(run, "under", ())
        size = abs(_quiet(run, "under", ())) / sent
        into = -0.25 * (-5e-4) * (-size * there)
        for key, amplitude in (("reflection", s[0]), ("passed", s[1])):
            for more, what in (("", 0), (" with the dipole", into)):
                values[f"{key}{more}, {name}, dB"] = float(20 * np.log10(max(abs(amplitude + what), 1e-9)))
        kept[f"s_{name.split()[-1]}"] = data.s
    # the impedances of the same cross-section by a solution of its static field, with cells down to 5 um
    static = {"impedance, one line": 50.95, "impedance, pair": 99.42}
    return _result(out, "microstrip_line_tem_differential", fine, built, seconds, values, static, None,
                   freq=data.freqs, **kept)


def gcpw_numeric_tem_port(fine: float = 1.0) -> dict:
    """"Modeling of a Grounded CPW Using Numeric TEM Ports": a strip of 0.12 mm between slots of 0.125 mm on
    0.2 mm of a material with a permittivity of 12.9, over a ground that two rows of vias join to the planes.
    The ports of the page cut the first and the last vias in half: here these go on as walls behind the
    ports. The run goes on until 1e-8 of the energy is left: one that ends at the usual 1e-6 gives S21 up to
    0.0023 dB above 1 on the finest mesh."""
    w, slot, h, wide, end, r = 0.12, 0.125, 0.2, 1.5, 6.0, 0.05
    far, back = w / 2 + slot + 0.08, 0.05                         # the axes of the vias; the ports
    ends = (-back, end + back)
    vias = [rod(f"via{s}{i}", (0.3 * i,) * 2, (s * far,) * 2, (0, h), r, "z")
            for s in (1, -1) for i in range(21)]
    walls = [box(f"wall{s}{t}", x, sorted((s * (far - r), s * (far + r))), (0, h))
             for s in (1, -1) for t, x in (("a", (-back, 0)), ("b", (end, end + back)))]
    return {"title": "gcpw_numeric_tem_port", "unit": "mm",
            "frequency": {"min": 5, "max": 15, "unit": "GHz", "points": 41},
            "materials": {"board": {"permittivity": 12.9}},
            "objects": [box("substrate", ends, (-wide, wide), (0, h), "board"),
                        box("under", ends, (-0.34, 0.34), (0, h), "board"),         # these two for the cells
                        box("over", ends, (-0.34, 0.34), (h, 1.5 * h), "air"),
                        box("strip", ends, (-w / 2, w / 2), (h, h)),
                        *(box(f"plane{s}", ends, sorted((s * (w / 2 + slot), s * wide)), (h, h))
                          for s in (1, -1)),
                        *vias, *walls],
            "ports": [wave("1", (-back, 0, 1), (0, 3.9, 2), "+"),
                      wave("2", (end + back, 0, 1), (0, 3.9, 2), "-")],
            "drive": "1", "domain": {"center": [end / 2, 0, 1], "size": [end + 2 * back, 4, 2]},
            "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]}, "run": {"shutoff": 1e-8},
            "mesh": {"cells_per_wavelength": 20 * fine,
                     "max_step": {k: [0.02 / fine, 0.01 / fine, 0.02 / fine] for k in ("under", "over")}}}


def sma_connectorized_gcpw(out, fine: float = 1.0) -> dict:
    """"An SMA Connector on a Grounded Coplanar Waveguide": a strip of 2.8 mm between slots of 1.5 mm with two
    rows of vias, on a cable with a flange at one end, and with 50 ohm at the other in three ways: flat across
    the end, up to a bridge over the strip, and as two halves across the slots. The reflection at 1 GHz. The
    flange, of which the page tells no size, is a square of half an inch."""
    from validation import run as cases

    h, w, wide, y, axis = BOARD, 2.8, 5.8, 15.0, BOARD + 0.635
    values, curves = {}, {}
    for end in ("flat", "bridge", "halves"):
        side = [(y - 15, y - wide / 2), (y + wide / 2, y + 15)]
        stop = 55 if end == "halves" else 54                     # where the strip ends
        objects = [box("substrate", (0, 60), (0, 30), (0, h), "board"),
                   *(box(f"plane{i}", (0, 60), s, (h, h)) for i, s in enumerate(side)),
                   box("strip", (0, stop), (y - w / 2, y + w / 2), (h, h)),
                   *(rod(f"via{i}{k}", (5 * i,) * 2, (b, b), (0, h), 1.0, "z")
                     for i in range(1, 12) for k, b in enumerate((7, 23))),
                   box("flange", (-1.6, 0), (y - 6.35, y + 6.35), (0, axis + 6.35)),
                   rod("jacket", (-8, 0), (y, y), (axis, axis), 2.7, "x"),
                   {**rod("filling", (-8, 0), (y, y), (axis, axis), 2.05, "x"), "material": "ptfe"},
                   rod("pin", (-8, 2), (y, y), (axis, axis), 0.635, "x"),
                   box("solder", (0, 2), (y, y), (h, axis))]
        if end != "halves":
            objects.append(box("closed", (55, 60), (y - wide / 2, y + wide / 2), (h, h)))
            objects += [box("over", (54, 54), (y - 3.4, y + 3.4), (h + 1, h + 1.6)),
                        *(box(f"leg{s}", (54, 54), sorted((y + s * 2.9, y + s * 3.4)), (h, h + 1.6))
                          for s in (1, -1))]
        half = (wide - w) / 2
        load = {"flat": [((54.5, y, h), (1, w, 0), "x", 50)],
                "bridge": [((54, y, h + 0.5), (0, w, 1), "z", 50)],
                "halves": [((54.5, y + s * (w + half) / 2, h), (1, half, 0), "y", 100) for s in (1, -1)]}[end]
        ports = [wave("1", (-8, y, axis), (0, 4.3, 4.3), "+"),
                 *(port(f"load{i}", *place) for i, place in enumerate(load))]
        description = {
            "title": "sma_connectorized_gcpw", "unit": "mm",
            "frequency": {"min": 0.5, "max": 3, "unit": "GHz", "points": 51},
            "materials": {"board": {"permittivity": PERMITTIVITY}, "ptfe": {"permittivity": 2.1}},
            "objects": objects, "ports": ports, "drive": "1",
            "domain": {"center": [26, 15, 10], "size": [68, 40, 20]},
            "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]}, "run": {"time": 2e-8},
            "mesh": {"cells_per_wavelength": 60, "conformal": True, "min_cells": {
                "substrate": many((0, 0, 5), fine), "strip": many((0, 9, 0), fine)},
                "max_step": {"filling": (np.array([0.5, 0.2, 0.2]) / fine).tolist(),
                             "flange": (np.array([0.5, 0.5, 0.5]) / fine).tolist(),
                             **({"leg1": [1, 0.25 / fine, 0.2 / fine], "leg-1": [1, 0.25 / fine, 0.2 / fine]}
                                if end != "halves" else {})}}}
        built, data, seconds = cases.solve(description, pathlib.Path(out) / end)
        db = 20 * np.log10(np.abs(data.s_param("1", "1")))
        values[f"reflection, {end}, dB"] = float(np.interp(1e9, data.freqs, db))
        curves[end] = db
    return _result(out, "sma_connectorized_gcpw", fine, built, seconds, values, {}, None, freq=data.freqs,
                   **curves)


def coaxial_cable_circuit(out, fine: float = 1.0) -> dict:
    """"Connecting a 3D Electromagnetic Wave Model to an Electrical Circuit": 20 mm of an air line with radii
    of 1 and 2 mm at 10 GHz, between a source of 1 V behind the impedance of the line and a resistor of the
    same. The circuit sends V^2 / 8 Z into the line, the power of a wave of half the voltage."""
    from openem import waveports
    from validation import run as cases

    a, b, length = 1.0, 2.0, 20.0
    description = guide(
        "coaxial_cable_circuit",
        [box("block", (-2.2, 2.2), (-2.2, 2.2), (0, length)),
         {**rod("bore", (0, 0), (0, 0), (0, length), b, "z"), "material": "air"},
         rod("pin", (0, 0), (0, 0), (0, length), a, "z")],
        [wave("1", (0, 0, 0), (4.4, 4.4, 0), "+"), wave("2", (0, 0, length), (4.4, 4.4, 0), "-")],
        8, 12, 41, ("pec", "pec", "pml"), fine=fine, time=3e-9, conformal=True,
        max_step={"bore": [0.1 / fine, 0.1 / fine, 0.4 / fine]})
    cut = em.FieldMonitor(center=(1.5e3, 0, 1e4), size=(1e3, 0, 0), freqs=[1e10], name="cut", colocate=False)
    built, data, seconds = cases.solve(description, out, monitors=[cut])
    run = data.sim_data["1"]
    sent = np.interp(1e10, data.freqs, np.abs(waveports.waves(run, built.ports[0])[0]))
    r = run["cut"].Ex.x.values / 1e3
    inside = (r > 1.15 * a) & (r < 0.95 * b)                      # clear of the cells that the surfaces cut
    e_r = np.abs(np.asarray(run["cut"].Ex.values).ravel())[inside] * r[inside] * 1e6 / sent      # V of 1 W
    volts = float(np.mean(e_r)) * 1e-3 * np.log(b / a)
    z = volts ** 2 / 2
    size = 0.5 / np.log(b / a) * 1e3
    exact = ETA0 / (2 * np.pi) * np.log(b / a)
    field = float(np.mean(e_r)) * np.sqrt(1 / (8 * exact))        # times the radius in mm, for that source
    return _result(out, "coaxial_cable_circuit", fine, built, seconds, {
        "impedance": z, "field at the inner conductor": field / a, "field at the outer conductor": field / b,
        "reflection dB": float(20 * np.log10(np.abs(data.s_param("1", "1")).max()))},
        {"impedance": exact, "field at the inner conductor": size / a,
         "field at the outer conductor": size / b}, data)


def two_port_network_touchstone(out, fine: float = 1.0) -> dict:
    """"Filter Characterized by Imported S-Parameters via a Touchstone File": the low-pass filter of
    :func:`validation.comsol.circuits.lumped_element_filter`, its S-parameters written to a file and read back
    from it, between two pieces of cable of 5 mm."""
    from openem.network import Network, read_touchstone
    from validation import run as cases
    from validation.comsol.circuits import lumped_element_filter

    description = {**lumped_element_filter(fine), "drive": "all"}
    built, data, seconds = cases.solve(description, out)
    freqs, s, ohm = read_touchstone(data.to_touchstone(pathlib.Path(out) / "filter.s2p"))
    net, index = Network(), np.sqrt(2.1)
    net.block(["a", "b"], freqs, s, ohm)
    for start, stop in (("in", "a"), ("b", "out")):
        net.line(start, stop, 5000, impedance=ETA0 / (2 * np.pi * index) * np.log(2.05 / 0.635), index=index)
    s = net.s(freqs, {"in": 50, "out": 50})
    db = 20 * np.log10(np.abs(s))
    return _result(out, "two_port_network_touchstone", fine, built, seconds, {
        f"S21 at {f} GHz": float(np.interp(f * 1e9, freqs, db[:, 1, 0])) for f in (1, 2)}, {}, None,
                   freq=freqs, s=s)


def waveguide_adapter(fine: float = 1.0, conformal: bool = True) -> dict:
    """"Waveguide Adapter": a guide of 22.86 mm x 10.16 mm that turns into an elliptical one over 80 mm. The
    page reads the shape from a file; here it is measured in the page's figure 2, with the camera that the
    known end of the guide gives: straight up to 30 mm and from 110 to 140 mm, half axes of 15.1 and 9.1 mm
    (each to 0.1 mm). The lowest frequency is 0.7 % above the cut-off of the first guide, where waves are
    slow: with the run of 20 ns that the usual shutoff gives it is off by 0.023, with one of 60 ns by 0.0003
    on the usual mesh and by 0.0018 on one twice as fine."""
    a, b, big, small = 11.43, 5.08, 15.1, 9.1
    turn = np.linspace(0, 2 * np.pi, 145)[:-1]
    oval = np.stack([small * np.cos(turn), big * np.sin(turn)], axis=1)
    flat = oval / np.max(np.abs(oval) / [b, a], axis=1)[:, None]  # where its rays meet the rectangle
    rings = [[(x, y, z) for x, y in ring] for ring, z in ((flat, 30), (oval, 110))]
    return guide(
        "waveguide_adapter",
        [box("block", (-10, 10), (-16, 16), (0, 140)), box("first", (-b, b), (-a, a), (0, 30), "air"),
         lofted("bore", rings, "air"),
         {**sheet("second", oval, 110), "range": [110, 140], "material": "air"}],
        [wave("1", (0, 0, 0), (19, 31, 0), "+"), wave("2", (0, 0, 140), (19, 31, 0), "-")],
        6.6, 10, 69, ("pec", "pec", "pml"), fine=fine, time=6e-8, conformal=conformal,
        max_step={k: [0.5 / fine, 0.5 / fine, 0.7 / fine] for k in ("first", "bore", "second")}
    ) | {"run": {"time": 6e-8, "shutoff": 1e-7}}


def _ribbon(path, before: float, after: float | None = None) -> list:
    """The outline of a ribbon along ``path``, from ``before`` on its left to ``after`` on its right."""
    path = np.array(path, dtype=float)
    along = np.gradient(path, axis=0)
    left = np.stack([-along[:, 1], along[:, 0]], axis=1) / np.linalg.norm(along, axis=1)[:, None]
    return [*(path + before * left).tolist(),
            *(path - (before if after is None else after) * left)[::-1].tolist()]


def cpw_resonator(out, fine: float = 1.0, ringing: float = 8.2e-10) -> dict:
    """"CPW Resonator for Circuit Quantum Electrodynamics": a quarter-wave line with a strip of 7 um between
    slots of 4 um on silicon, laid in six bends beside a feed line. It keeps its energy for 6600 periods, and
    a run sees ``ringing`` seconds: enough for the frequency, not for how fast it fades. So the quality factor
    is the energy, from the voltage V at the open end, over the power that leaves along the feed line, from
    its voltages V1 and V2. Both lines have one impedance, and a line of n quarters of a wave then has
    Q = n pi/4 V^2/(V1^2 + V2^2). The second resonance, of three quarters, fades fast enough to be fitted as
    well, which checks this. In the 2.3 periods that are seen Q of the first one is good to some 20 %. The
    resonance rises with the mesh, to 5.00 GHz on the finest one: the bends are drawn in steps, which make
    each half turn of 291 um longer, by 25, 13 and 10 um with cells of 2, 1.33 and 1 um. Without them it
    would be near 5.05 GHz."""
    from openem import resonance
    from validation import run as cases

    r, strip, slot = 92.5, 3.5, 7.5
    bend = np.linspace(0, np.pi, 33)
    path = [(1032, 442.5), (636, 442.5)]                                        # the open end, in micrometres
    path += [(636 - r * np.sin(t), 350 + r * np.cos(t)) for t in bend[1:17]] + [(543.5, 250)]
    for i in range(6):                                                           # down, round, and up again
        x, side = 543.5 + 2 * r * i, -1 if i % 2 == 0 else 1
        path += [(x + r - r * np.cos(t), side * 250 + side * r * np.sin(t)) for t in bend]
    path.append((1653.5, -250))
    # of the feed line, from its middle
    half = [(0, 7, 15), (700, 7, 15), (750, 7, 15), (950, 35, 75), (1000, 35, 75)]
    edge = [(-y, a, b) for y, a, b in half[:0:-1]] + half[1:]
    middle = 515
    feed = [(middle - a, y) for y, a, _ in edge] + [(middle + a, y) for y, a, _ in edge[::-1]]
    left = [(0, -1000), *((middle - b, y) for y, _, b in edge), (0, 1000)]
    right = [(2000, -1000), *((middle + b, y) for y, _, b in edge), (2000, 1000)]
    around = [(1036, 442.5), *path[1:]]  # its slot goes round the open end
    bridges = []
    for s in (1, -1):
        y = sorted((s * 590, s * 600))
        bridges += [box(f"bridge{s}", (500, 530), y, (10, 10)),
                    *(box(f"leg{s}{i}", (x, x), y, (0, 10)) for i, x in enumerate((500, 530)))]
    step = 1 / fine
    description = {
        "title": "cpw_resonator", "unit": "um",
        # so wide a band makes a pulse that is over after 0.35 ns
        "frequency": {"min": 1, "max": 19, "unit": "GHz", "points": 37},
        "materials": {"silicon": {"permittivity": 11.7}},
        "objects": [box("wafer", (0, 2000), (-1000, 1000), (-200, 0), "silicon"),
                    box("top", (490, 1680), (240, 460), (0, 8), "air"),           # four for the cells
                    box("bottom", (490, 1680), (-350, -240), (0, 8), "air"),
                    box("under", (490, 1680), (-350, 460), (-8, 0), "silicon"),
                    box("beside", (430, 600), (-1000, 1000), (0, 8), "air"),
                    sheet("left", left, 0), sheet("right", right, 0, [_ribbon(around, slot)]),
                    sheet("feed", feed, 0), sheet("line", _ribbon(path, strip), 0), *bridges],
        "ports": [wave("1", (middle, -1000, 50), (600, 0, 400), "+"),
                  wave("2", (middle, 1000, 50), (600, 0, 400), "-")], "drive": "1",
        "domain": {"center": [1000, 0, 100], "size": [2000, 2000, 600]},
        "boundaries": {"x": "pml", "y": "pml", "z": "pml"}, "run": {"time": ringing},
        # every edge lies on a whole micrometre
        "mesh": {"cells_per_wavelength": 142, "edge_correction": False, "max_step": {
            "top": [step, step, 2 * step], "bottom": [step, step, 2 * step], "under": [step, 30, 2 * step],
            "beside": [step, 30, 2 * step]}}}
    # the voltages across the slots, from the field on the edges of the cells
    slots = {"open end": ((1000, 448), "y", 4), "one way": ((middle + 11, -700), "x", 8),
             "other way": ((middle + 11, 700), "x", 8)}
    watch = [em.FieldTimeMonitor(
        name=k, center=(*at, 0), size=(wide * (q == "x"), wide * (q == "y"), 0), fields=["E" + q],
        start=3.6e-10, interval=10, colocate=False) for k, (at, q, wide) in slots.items()]
    built, data, seconds = cases.solve(description, out, monitors=watch)
    volts = []
    for k, (at, q, wide) in slots.items():
        field = getattr(data.sim_data["1"][k], "E" + q)
        inside = np.abs(field[q].values - at["xy".index(q)]) < wide / 2
        volts.append(wide * np.asarray(field.isel({q: inside}).mean(q).values).ravel())
    times = np.asarray(field.t.values)
    # two and a half periods are told apart only in a wide band, which holds the next resonances as well
    found = resonance.find(times, volts, (1e9, 46e9), weakest=1e-3)
    values = {}
    for name, n, low, high in (("resonance", 1, 3e9, 7e9), ("second resonance", 3, 13e9, 17e9)):
        size = np.abs(found.amplitude) * ((found.freq > low) & (found.freq < high))
        k = int(np.argmax(size[0]))
        values[f"{name}, GHz"] = 1e-9 * float(found.freq[k])
        values[f"{name}, quality factor"] = float(n * np.pi / 4 * size[0, k] ** 2 / np.sum(size[1:, k] ** 2))
        values[f"{name}, quality factor of the fit"] = float(found.q[k])
    return _result(out, "cpw_resonator", fine, built, seconds, values, {}, None, t=times,
                   volts=np.array(volts))


# ------------------------------------------------------------------------------------------- filters

def pcb_microwave_filter_with_stress(fine: float = 1.0) -> dict:
    """"Microwave Filter on PCB with Stress", before the board is bent: four stubs on lines of 0.1 mm, on a
    board with a permittivity of 10.8 and a conductivity of 4 mS/m."""
    h, mid = 1.27, 44.745
    half = [(0, 13.88, 1.125), (13.88, 18.88, 5.86), (18.88, 32.2, 0.1), (32.2, 37.2, 9.54)]
    strips = [(a, b, high) for a, b, high in half] + [(2 * mid - b, 2 * mid - a, high) for a, b, high in half]
    strips.append((37.2, 52.29, 0.1))
    out = circuit(
        "pcb_microwave_filter_with_stress",
        [box("substrate", (0, 2 * mid), (-10, 19.54), (0, h), "board"),
         box("ground", (0, 2 * mid), (-10, 19.54), (0, 0)),
         box("under", (18, 72), (-0.1, 0.2), (h - 0.1, h), "board"),                     # two for the cells
         box("over", (18, 72), (-0.1, 0.2), (h, h + 0.1), "air"),
         *(box(f"strip{i}", (a, b), (0, high), (h, h)) for i, (a, b, high) in enumerate(strips))],
        [port("1", (0, 0.5625, h / 2), (0, 1.125, h)), port("2", (2 * mid, 0.5625, h / 2), (0, 1.125, h))],
        0.7, 1.6, 181, [(-5, 95), (-15, 25), (-10, 5)], fine=fine, drive="1", sides="pml", cells=30,
        min_cells={"substrate": (0, 0, 8)})
    out["materials"]["board"] = {"permittivity": 10.8, "conductivity": 0.004}
    out["boundaries"]["z"] = "pml"
    out["mesh"]["max_step"] = {
        **{f"strip{i}": [0.4 / fine, 0.3 / fine, 100] for i in (0, 1, 3, 4, 5, 7)},
        **{k: [0.4 / fine, 0.025 / fine, 0.025 / fine] for k in ("under", "over")}}
    return out


def pcb_microwave_filter_with_stress_ecad(fine: float = 1.0) -> dict:
    """"Microwave Filter on PCB with Stress, Using the ECAD Import Module": the same filter, whose layout
    the page reads from a file."""
    return {**pcb_microwave_filter_with_stress(fine), "title": "pcb_microwave_filter_with_stress_ecad"}


def tunable_cavity_filter(out, fine: float = 1.0, gap: float = 0.15, deflection: float = 0.09) -> dict:
    """"Tunable Evanescent Mode Cavity Filter Using a Piezo Actuator": a cavity of 100 mm x 50 mm x 50 mm with
    a post of 15 mm x 15 mm under a disk of 42 mm that bends by ``deflection`` mm in its middle, down with 300
    V and up with -300 V. The disk is held along its lower rim alone and wants to grow evenly: the pull of the
    rim, half a thickness below its middle, bends it to a parabola. By the theory of thin plates that is 0.092
    mm for 0.5 mm of PZT-5H, where the page says about 0.09. The slots and the lines over them come from the
    page's figure 2, to 0.3 mm, for the page keeps them in a file. Neither its text nor a picture gives
    ``gap``, between the post and the flat disk. This one length is adjusted: it is set to bring the middle of
    the two resonances to the page's 3.03 GHz, so the frequencies themselves are no comparison. What is
    compared is how far the filter tunes."""
    from validation import run as cases

    h, top, slot, line = BOARD, 25.0, (32.1, 0.65, 20.3), (11.0, 1.6)
    r = np.linspace(0.05, 21, 22)
    values, curves, seconds = {}, {}, 0.0
    for name, bend in (("300 V", -deflection), ("-300 V", deflection)):
        under = top + bend * (1 - (r / 21) ** 2)
        ring = np.linspace(0, 2 * np.pi, 73)[:-1]
        disk = [[(q * np.cos(a), q * np.sin(a), z) for a in ring]
                for q, z in [*zip(r, under), (21, top + 1)]]
        x, w, reach = slot
        objects = [box("block", (-80, 80), (-50, 50), (-top, top)),
                   box("cavity", (-50, 50), (-25, 25), (-top, top), "air"),
                   sheet("lid", [(-50, -25), (50, -25), (50, 25), (-50, 25)], top, [
                       *([(s * x - w, -reach), (s * x + w, -reach), (s * x + w, reach), (s * x - w, reach)]
                         for s in (-1, 1)), [(21 * np.cos(a), 21 * np.sin(a)) for a in ring]]),
                   box("between", (-9, 9), (-9, 9), (top - gap, top), "air"),  # for the cells
                   lofted("disk", disk), box("post", (-7.5, 7.5), (-7.5, 7.5), (-top, top - gap))]
        ports = []
        for n, s in (("1", -1), ("2", 1)):
            far, near = s * (x + line[0]), s * (x - w)
            objects += [box(f"board{n}", sorted((25 * s, 50 * s)), (-25, 25), (top, top + h), "board"),
                        box(f"strip{n}", sorted((far, near)), (-line[1], line[1]), (top + h, top + h)),
                        box(f"short{n}", (near, near), (-line[1], line[1]), (top, top + h))]
            ports.append(port(n, (far, 0, top + h / 2), (0, 2 * line[1], h)))
        description = {
            "title": "tunable_cavity_filter", "unit": "mm",
            "frequency": {"min": 2.9, "max": 3.16, "unit": "GHz", "points": 521},
            "materials": {"board": {"permittivity": PERMITTIVITY}}, "objects": objects, "ports": ports,
            "drive": "1", "domain": {"center": [0, 0, 8], "size": [112, 62, 66]},
            "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]}, "run": {"time": 1.5e-7},
            "mesh": {"cells_per_wavelength": 30 * fine, "conformal": True, "max_step": {
                "between": [0.75 / fine, 0.75 / fine, gap / 5 / fine],
                **{f"{k}{n}": [0.4 / fine, 0.4 / fine, 0.3 / fine] for k in ("strip", "short")
                   for n in "12"}}}}
        built, data, took = cases.solve(description, pathlib.Path(out) / name.replace(" ", ""))
        db = 20 * np.log10(np.abs(data.s[:, :, 0]))
        best = int(np.argmin(db[:, 0]))
        passed = data.freqs[db[:, 1] > db[:, 1].max() - 3]
        values |= {f"resonance, {name}": float(data.freqs[best]) / 1e9, f"S11, {name}": float(db[best, 0]),
                   f"S21, {name}": float(db[best, 1]), f"width, {name}, MHz": float(np.ptp(passed)) / 1e6}
        curves[f"s_{name.replace(' ', '')}"] = data.s
        seconds += took
    values["tunes by, MHz"] = 1e3 * (values["resonance, -300 V"] - values["resonance, 300 V"])
    return _result(out, "tunable_cavity_filter", fine, built, seconds, values, {}, None, freq=data.freqs,
                   **curves)


def cpw_bandpass_filter(out, fine: float = 1.0) -> dict:
    """"Coplanar Waveguide Bandpass Filter": two comb capacitors and the stubs that go with them, as slots in
    the metal on a wafer of 0.2 mm, with 50 ohm across the two slots at each end. The page reads the layout
    from a file; here it is measured in the page's figure 1, whose lines all lie within 0.005 mm of a grid of
    0.025 mm when the fingers are 0.1 mm as the text says. The metal box is measured in the picture of the
    geometry with its axes, to 0.01 mm: it touches the wafer's back and its long sides, stands 0.25 mm from
    its ends and is 0.8 mm high."""
    from validation import run as cases

    unit, long, wide, h = 0.1, 85.0, 15.0, 0.2
    # the slots, in units of 0.1 mm from the left end and from the middle line
    feed = [(0, 1), (7, 1), (7, 10), (5, 10), (5, 2.25), (0, 2.25)]
    comb = [(8, 1), (8, 10), (10, 10), (10, 2.25), (14.75, 2.25), (14.75, 7), (22.5, 7), (22.5, 10),
            (24.5, 10), (24.5, 5.5), (18.5, 5.5), (18.5, 4.5), (32.5, 4.5), (32.5, 1.5), (18.5, 1.5),
            (18.5, 0.5), (32.5, 0.5), (32.5, -2.5), (18.5, -2.5), (18.5, -3.5), (32.5, -3.5), (32.5, -5.5),
            (33.5, -5.5), (33.5, -1), (42, -1), (42, -2.1), (35.25, -2.1), (35.25, -7), (27.5, -7),
            (27.5, -10), (25.5, -10), (25.5, -5.5), (31.5, -5.5), (31.5, -4.5), (17.5, -4.5), (17.5, -1.5),
            (31.5, -1.5), (31.5, -0.5), (17.5, -0.5), (17.5, 2.5), (31.5, 2.5), (31.5, 3.5), (17.5, 3.5),
            (17.5, 5.5), (16.5, 5.5), (16.5, 1)]
    low = [(8, -1), (16.5, -1), (16.5, -5.5), (24.5, -5.5), (24.5, -10), (22.5, -10), (22.5, -7), (14.75, -7),
           (14.75, -2.25), (10, -2.25), (10, -10), (8, -10)]
    high = [(42, 1), (33.5, 1), (33.5, 5.5), (25.5, 5.5), (25.5, 10), (27.5, 10), (27.5, 7), (35.25, 7),
            (35.25, 2.1), (42, 2.1)]

    def put(points, over=False):
        """In mm, from the other end for the second half of the filter."""
        return [(unit * (long - x if over else x), unit * y) for x, y in points]

    # the slots of the feeds are open at the edge, so they belong to the outline
    left, right = put(feed[1:-1]), put(feed[1:-1], True)
    a, b, c = unit * long, unit * wide, unit
    outline = [(0, -c), *[(x, -y) for x, y in left], (0, -2.25 * c), (0, -b), (a, -b), (a, -2.25 * c),
               *[(x, -y) for x, y in right[::-1]], (a, -c), (a, c), *right, (a, 2.25 * c), (a, b), (0, b),
               (0, 2.25 * c), *left[::-1], (0, c)]
    holes = [put(h_, over) for over in (False, True) for h_ in (comb, low, high)]
    ports = [port(f"{n}{s}", (x, y * unit * 1.625, 0), (0.05, 0.125, 0), "y", 100)
             for n, x in (("1", 0.025), ("2", a - 0.025)) for s, y in (("t", 1), ("b", -1))]
    description = {
        "title": "cpw_bandpass_filter", "unit": "mm",
        "frequency": {"min": 6.5, "max": 8.7, "unit": "GHz", "points": 441},
        "materials": {"wafer": {"permittivity": 12.9}},
        "objects": [box("wafer", (0, a), (-b, b), (-h, 0), "wafer"), sheet("metal", outline, 0, holes),
                    box("over", (0, a), (-1.1, 1.1), (0, 0.1), "air"),                     # two for the cells
                    box("under", (0, a), (-1.1, 1.1), (-h, 0), "wafer")],
        "ports": ports, "drive": ["1t", "1b"],
        "domain": {"center": [a / 2, 0, 0.4 - h], "size": [a + 0.5, 2 * b, 0.8]},
        "boundaries": {"x": "pec", "y": "pec", "z": "pec"}, "run": {"time": 2.5e-8},
        "mesh": {"cells_per_wavelength": 20 * fine, "max_step": {
            k: [0.025 / fine, 0.025 / fine, 0.025 / fine] for k in ("over", "under")}}}
    built, data, seconds = cases.solve(description, out)
    # the voltage of the line points away from its strip in both slots: the upper one counts up, the lower
    # down
    s = np.stack([sum(u * v * data.s_param(f"{n}{i}", f"1{k}") for i, u in (("t", 1), ("b", -1))
                      for k, v in (("t", 1), ("b", -1))) / 2 for n in "12"], axis=1)
    db = 20 * np.log10(np.abs(s))
    f = data.freqs / 1e9
    passed = f[db[:, 1] > db[:, 1].max() - 3]
    dips = [float(f[i]) for i in range(1, f.size - 1) if db[i - 1, 0] > db[i, 0] < db[i + 1, 0]
            and db[i, 0] < -10]
    result = _result(out, "cpw_bandpass_filter", fine, built, seconds, {
        "lower end of the band": float(passed[0]), "upper end of the band": float(passed[-1]),
        "middle of the band": float(passed[0] + passed[-1]) / 2,
        **{f"dip {i}": v for i, v in enumerate(dips)}}, {}, None, freq=data.freqs, s=s)
    return result


def siw_leaky_wave_antenna(out, fine: float = 1.0, at: float = 12.25) -> dict:
    """"Substrate-Integrated Waveguide Leaky Wave Antenna": two rows of 43 vias on a board of 1.524 mm with
    six slots in its top, at ``at`` GHz. The page reads the pattern from a file; here it is measured in the
    page's figure 1 with the help of the size of the board, and rounded to 0.05 mm."""
    from openem import farfield
    from validation import run as cases

    h, end, side = BOARD, 32.25, 7.0
    half, turn = 1.65, np.linspace(0, 2 * np.pi, 91)[:-1]
    quarter = [(41.5, half), (35.0, half), (end, 3.1), (end, side)]                        # of the metal
    outline = [*quarter, *[(-x, y) for x, y in quarter[::-1]], *[(-x, -y) for x, y in quarter],
               *[(x, -y) for x, y in quarter[::-1]]]
    slot = [(0, -4.15), (1.5, -4.15), (1.5, 4.15), (0, 4.15), (0, 3.65), (1, 3.65), (1, -3.65), (0, -3.65)]
    holes = [[(x - 20 + 7.5 * i, y) for x, y in slot] for i in range(6)]
    holes += [[(s * 29 + 3 * np.cos(t), 3 * np.sin(t)) for t in turn] for s in (-1, 1)]
    description = {
        "title": "siw_leaky_wave_antenna", "unit": "mm",
        "frequency": {"min": 10, "max": 14, "unit": "GHz", "points": 81},
        "materials": {"board": {"permittivity": PERMITTIVITY}},
        "objects": [box("substrate", (-41.5, 41.5), (-10.5, 10.5), (-h, 0), "board"),
                    box("ground", (-41.5, 41.5), (-10.5, 10.5), (-h, -h)), sheet("metal", outline, 0, holes),
                    *(rod(f"via{s}{i}", (1.5 * i - 31.5,) * 2, (6 * s,) * 2, (-h, 0), 0.5, "z")
                      for s in (1, -1) for i in range(43))],
        "ports": [port("1", (-41.5, 0, -h / 2), (0, 2 * half, h)),
                  port("2", (41.5, 0, -h / 2), (0, 2 * half, h))],
        "drive": "1", "monitors": [{"type": "far_field", "name": "far", "frequencies": [at]}],
        "domain": {"padding": 12}, "boundaries": {"x": "pml", "y": "pml", "z": "pml"},
        "mesh": {"cells_per_wavelength": 20 * fine, "min_cells": {"substrate": many((0, 0, 6), fine)},
                 "max_step": {"metal": [0.16 / fine, 0.16 / fine, 100]}}}
    built, data, seconds = cases.solve(description, out)
    pattern = farfield.from_data(data.sim_data["1"], built.far_fields[0], 1.0)[0]
    k = int(np.argmin(np.abs(data.freqs - 1e9 * at)))
    numbers = farfield.summary(pattern, 1e9 * at, data.power_available("1"), data.power_accepted("1")[k])
    angle, cut = pattern.cut("xz")
    up = 90 - np.abs(angle[np.argmax(cut)])
    db = 20 * np.log10(np.abs(data.s[k, :, 0]))
    return _result(out, "siw_leaky_wave_antenna", fine, built, seconds, {
        "realized gain": numbers["realized_gain_dbi"], "beam above the horizon": float(up),
        "S11": float(db[0]), "S21": float(db[1])}, {}, data, angle=angle, cut=cut)


def cavity_filter_thermal_expansion(out, fine: float = 1.0) -> dict:
    """"Thermal Drift in a Microwave Cavity Filter": a cavity of 20 mm x 20 mm x 70 mm with a post of 4 mm of
    radius and 67 mm of height. Its lowest resonance, cold, and 100 degrees warmer in copper alone and with a
    post of steel: every part has grown by its coefficient of expansion, 17e-6 and 12.3e-6 per degree."""
    from openem import resonance
    from openem.nb import backend
    from validation import run as cases

    started, values, low, high = time.time(), {}, 0.7e9, 1.35e9
    backend.WORK_DIR = pathlib.Path(out) / "work"
    for name, walls, metal in (("at 0 degrees", 0.0, 0.0), ("at 100 degrees", 17e-4, 17e-4),
                               ("at 100 degrees, steel post", 17e-4, 12.3e-4)):
        half, high_box = 1e4 * (1 + walls), 7e4 * (1 + walls)
        radius, top = 4e3 * (1 + metal), 6.7e4 * (1 + metal)
        x = np.linspace(-half, half, 2 * round(40 * fine) + 1)
        z = np.concatenate([np.linspace(0, 0.9 * top, round(60 * fine) + 1)[:-1],
                            np.linspace(0.9 * top, top, round(14 * fine) + 1)[:-1],
                            np.linspace(top, high_box, round(8 * fine) + 1)])
        lines = {f"grid_{a}": em.CustomGridBoundaries(coords=v) for a, v in zip("xyz", (x, x, z))}
        sim = em.Simulation(
            center=(0, 0, high_box / 2), size=(2 * half, 2 * half, high_box), symmetry=(1, 1, 0),
            run_time=5e-8, shutoff=0, medium=em.Medium(), grid_spec=em.GridSpec(**lines),
            subpixel=em.SubpixelSpec(pec=em.PECConformal()),
            structures=[em.Structure(medium=em.PECMedium(), geometry=em.Cylinder(
                center=(0, 0, 0), radius=radius, length=2 * top, axis=2))],
            sources=[em.PointDipole(center=(0, 0, 0.5 * (top + high_box)), polarization="Ez",
                                    source_time=em.GaussianPulse(freq0=1.03e9, fwidth=0.2e9))],
            monitors=[em.FieldTimeMonitor(name="ring", center=(6e3, 0, 0.8 * top), size=(0, 0, 0),
                                          fields=["Ex"], start=9e-9)],
            boundary_spec=em.BoundarySpec.all_sides(boundary=em.PECBoundary()),
            attrs={"openem": {"conformal": True}})
        data = backend.run(sim, task_name="cavity", verbose=False)
        ring = data["ring"].Ex
        found = resonance.find(ring.t.values, [ring.values.ravel()], (low, high), weakest=1e-2)
        values[name] = 1e-9 * float(found.freq[np.argmax(np.abs(found.amplitude[0]))])
    return cases._save(out, {
        "case": "commercial", "which": "cavity_filter_thermal_expansion",
        "options": {"which": "cavity_filter_thermal_expansion", "fine": fine},
        "cells": int(np.prod(sim.grid.num_cells)), "values": values, "exact": {},
        "seconds": round(time.time() - started, 2)})


#: The two sets of dimensions of the filter for two bands, in mm: the width and height of a cavity, the irises
#: between the cavities, the cable and its pin, and the pin between the two floors with its hole.
BANDS = {"us": {"a": 6.63, "h": 4.0, "w": 0.89, "pin": 5.35, "iris": (0.675, 0.625), "through": 3.22,
                "hole": 1.16, "band": (25.5, 30.5)},
         "eu": {"a": 7.19, "h": 4.2, "w": 0.9, "pin": 5.24, "iris": (0.674, 0.63), "through": 3.48,
                "hole": 1.3, "band": (23.25, 28.5)}}


def cavity_filter_5g(fine: float = 1.0, band: str = "us", conformal: bool = True) -> dict:
    """"Thermo-Structural Effects on a Cavity Filter", without them: two floors of three cavities, joined by
    irises and by a pin through the floor between them, with a cable into the first and the last, for 28 or 26
    GHz. The walls, of silver on the page, are perfect conductors here. The cavities give their last energy
    back slowly, so the run goes on until 1e-8 of it is left: at the usual 1e-6 the S-parameters are off by up
    to 0.006 and 0.009 in the two bands, and with this by 0.0015."""
    d = BANDS[band]
    a, h, w = d["a"], d["h"], d["w"]
    pitch, end = a + w, 8.5
    low = w / 2
    parts = [box("block", (-a / 2 - 0.5, 2 * pitch + a / 2 + 0.5), (-a / 2 - 0.5, a / 2 + 0.5), (-end, end))]
    for s in (1, -1):
        floor = sorted((s * low, s * (low + h)))
        parts += [box(f"cavity{s}{i}", (i * pitch - a / 2, i * pitch + a / 2), (-a / 2, a / 2), floor, "air")
                  for i in range(3)]
        parts += [box(f"iris{s}{i}", (i * pitch + a / 2, i * pitch + a / 2 + w),
                      (-a * part / 2, a * part / 2), floor, "air") for i, part in enumerate(d["iris"])]
        parts += [{**rod(f"filling{s}", (0, 0), (0, 0), sorted((s * (low + h), s * end)), 1.46, "z"),
                   "material": "ptfe"},
                  rod(f"pin{s}", (0, 0), (0, 0), sorted((s * end, s * (end - d["pin"]))), 0.435, "z")]
    parts += [{**rod("hole", (2 * pitch,) * 2, (0, 0), (-low, low), d["hole"], "z"), "material": "ptfe"},
              rod("through", (2 * pitch,) * 2, (0, 0), (-d["through"] / 2, d["through"] / 2), 0.4, "z")]
    lo, hi = d["band"]
    step = {**{f"filling{s}": 0.1 for s in (1, -1)}, **{f"pin{s}": 0.1 for s in (1, -1)},
            "hole": 0.1, "through": 0.1}
    return guide(
        "cavity_filter_5g", parts,
        [wave("1", (0, 0, -end), (3.2, 3.2, 0), "+"), wave("2", (0, 0, end), (3.2, 3.2, 0), "-")],
        lo, hi, int(round((hi - lo) / 0.025)) + 1, ("pec", "pec", "pml"), fine=fine, time=3e-8, cells=40,
        conformal=conformal, materials={"ptfe": {"permittivity": 2.1}},
        max_step={k: [v / fine] * 3 for k, v in step.items()}
    ) | {"drive": "1", "run": {"time": 3e-8, "shutoff": 1e-8}}


SWEEP = {"cavity_filter_5g": [{"band": "us"}, {"band": "eu"}]}
MODELS = (gcpw_numeric_tem_port, pcb_microwave_filter_with_stress, pcb_microwave_filter_with_stress_ecad,
          cavity_filter_5g, waveguide_adapter)
MEASURES = (microstrip_line_tem_differential, sma_connectorized_gcpw, coaxial_cable_circuit,
            two_port_network_touchstone, cavity_filter_thermal_expansion, cpw_bandpass_filter,
            siw_leaky_wave_antenna, cpw_resonator, tunable_cavity_filter)
