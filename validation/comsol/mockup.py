# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A circuit board with a chip, in a shielded case and beside a discharge. ``validation.comsol`` tells what
the models share. Both pages read the copper of the board from a file. Here it is measured in the drawing of
the page of ``circuit_emiemc`` that shows the board from above beside a scale in mm, where nearly all of it
lies on multiples of half a millimetre. The thin strips and the small disks at their ends, which carry no
signal, are moved or made smaller by up to 0.12 mm, so that the lines of the grid serve several of them. The
drawing is turned by 180 degrees against the model."""

from __future__ import annotations

import numpy as np

from openem import em, transient
from validation.comsol.lines import _result
from validation.comsol.shapes import box, circle, port, rod, sheet, wire

#: What the pages report, read off their plots: figures 4, 5 and 6 of the first, which have five points, and
#: figure 4 of the second.
PUBLISHED = {
    "circuit_emiemc": {"values": {f"{what} at {f} GHz, %": v for what, row in (
        ("leaves the case", (0.002, 0.018, 0.06, 1.465, 0.30)),
        ("reaches the next line", (0.60, 0.243, 1.355, 1.415, 0.382)),
        ("comes in from the dipole", (0.0006, 0.0085, 0.0032, 0.0402, 0.0001)))
        for f, v in zip(range(2, 7), row)}},
    "esd_test_pcb": {"values": {
        "pin 1, highest, V": 0.98, "pin 1, lowest, V": -0.75, "pin 2, highest, V": 1.79,
        "pin 2 after 10 ns, V": 0.755}},
}

H = 0.508                                                           # of the board, mm

#: Flat rectangles of copper, mm: the middle of each, and its size.
PADS = (*(((-20.5, y), (5, 3)) for y in (15.5, 10.5, 3.5, -1.5)),
        *(((-15 + 3 * k, -2), (2, 4)) for k in range(6)),
        *(((x, 17), (2, 3)) for x in (-12.5, -9.5)),
        *(((-16.25 + 2.5 * k, -17.5), (1.5, 3)) for k in range(8)),
        ((10, 3), (4, 6)), ((20, 3), (4, 6)))
#: Strips of copper: the width and the corners of the middle line.
TRACKS = ((1, ((-15, 0), (-15, 11.3), (-12.5, 13.8), (-12.5, 15.6))),
          (1, ((-12, 0), (-12, 11.3), (-9.5, 13.8), (-9.5, 15.6))),
          (1, ((-9, 0), (-9, 5.8), (-4.5, 10.3), (-4.5, 16.5))),
          (1, ((-6, 0), (-6, 5.8), (-1.5, 10.3), (-1.5, 16.5))),
          (1, ((-3, 0), (-3, 2.8), (6.7, 12.5), (20, 12.5))),
          (1, ((0, 0), (0, 2.8), (6.7, 9.5), (20, 9.5))),
          (1, ((6.5, 16.5), (20, 16.5))),
          (0.5, ((-18, 15.5), (-16.5, 15.5), (-15.75, 16.25), (-15.75, 18))),
          (0.5, ((-20.5, 5), (-20.5, 7))), (0.5, ((-20.5, -3), (-20.5, -7.75))),
          (0.5, ((-20.5, -12.75), (-20.5, -15.25), (-18.25, -17.5), (-17, -17.5))),
          (0.5, ((2, -17.5), (3, -17.5), (5.25, -15.25), (5.25, -12.75))),
          (0.5, ((5.25, -10), (5.25, -5), (2.75, -2.5), (2.75, 2.25), (5.25, 4.75))),
          (0.5, ((4.75, -2), (4.75, 1.25), (6.5, 3), (8, 3))))
#: Round copper with a hole, by the radii outside and inside: what a tube of metal joins to the ground.
JOINED = {(1.3, 0.75): ((-4.5, 16.5), (-1.5, 16.5), (6.5, 16.5), (20, 9.5)),
          (1.5, 0.9): tuple((x, y) for x in (9, 13, 17, 21) for y in (-12, -16)),
          (0.5, 0.3): ((-15.75, 18), (-20.5, 7), (-20.5, -7.75), (-20.5, -12.75), (5.25, -12.75), (5.25, -10),
                       (5.25, 4.75), (4.75, -2))}
#: And the others.
LOOSE = {(1.3, 0.75): ((20, 12.5), (20, 16.5)),
         (1.5, 0.9): tuple((x, y) for x in (9, 13, 17, 21) for y in (-4, -8))}
#: Bridges of round wire between two of them, half circles: the two ends and the radius of the wire.
BRIDGES = (((20, 12.5), (20, 16.5), 0.35), ((9, -4), (9, -8), 0.75))


def _track(width: float, points) -> list:
    """The outline of a strip along ``points``, with its corners drawn to a point."""
    p = np.array(points, dtype=float)
    along = np.diff(p, axis=0)
    along /= np.linalg.norm(along, axis=1)[:, None]
    across = np.stack([-along[:, 1], along[:, 0]], axis=1)
    shift = np.array([across[0], *((a + b) / (1 + a @ b) for a, b in zip(across, across[1:])), across[-1]])
    return [*(p + width / 2 * shift).tolist(), *(p - width / 2 * shift)[::-1].tolist()]


def board(metal: str = "pec", terminated=()) -> list:
    """The board on its ground at z = 0, with the chip: 50 x 40 mm. The holes at ``terminated``, in the axes
    of the drawing, have no tube, so that a port fits between the copper and the ground."""
    def copper(name, outline, holes=()):
        turned = [[(-u, -v) for u, v in line] for line in (outline, *holes)]
        return {**sheet(name, turned[0], H, turned[1:]), "material": metal}

    out = [box("substrate", (-25, 25), (-20, 20), (0, H), "FR4"), box("ground", (-25, 25), (-20, 20), (0, 0)),
           box("chip", (-3, 18), (5, 15), (H, H + 1.5), "chip")]
    for i, ((u, v), (a, b)) in enumerate(PADS):
        out.append(copper(f"pad {i}", [(u + s * a / 2, v + q * b / 2)
                                       for s, q in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
    out += [copper(f"track {i}", _track(*t)) for i, t in enumerate(TRACKS)]
    for (outer, inner), places in JOINED.items():
        for u, v in places:
            out.append(copper(f"disk {u:g} {v:g}", circle(outer, (u, v), 48)))
            if (u, v) not in terminated:
                out.append(rod(f"via {u:g} {v:g}", (-u, -u), (-v, -v), (0, H), inner, "z"))
    for (outer, inner), places in LOOSE.items():
        out += [copper(f"ring {u:g} {v:g}", circle(outer, (u, v), 48), [circle(inner, (u, v), 48)])
                for u, v in places]
    turn = np.linspace(0, np.pi, 25)
    for i, ((u, v), (_, end), radius) in enumerate(BRIDGES):
        middle, reach = (v + end) / 2, abs(end - v) / 2
        path = [(-u, -middle + reach * np.cos(q), H + reach * np.sin(q)) for q in turn]
        out.append(wire(f"bridge {i}", path, radius))
    return out


def circuit_emiemc(out, fine: float = 1.0) -> dict:
    """"Basic Emission and Immunity Analysis of a Circuit Board": the board in a case of ABS, 1 mm thick and
    shielded inside, with a window of 48 x 14 mm in its top. In a first run a line of the board is driven at
    its pad: the shares of the power that leave the case and that reach the end of the next line. In a second
    one a dipole outside the case is driven and the pad is open: the share that reaches the end of the
    line."""
    from validation import run as cases

    line, following, window = (6.5, 16.5), (20, 9.5), [(-24, -18), (24, -18), (24, -4), (-24, -4)]
    top = sheet("lid", [(-25, -20), (25, -20), (25, 20), (-25, 20)], 20, [window])
    case = [box("case", (-26, 26), (-21, 21), (-1, 21), "ABS"),
            box("inside", (-25, 25), (-20, 20), (0, 20), "air"),
            box("near", (-25, 25), (-20, 20), (0, H + 0.5), "air"),
            *(box(f"wall x{s}", (25 * s, 25 * s), (-20, 20), (0, 20)) for s in (-1, 1)),
            *(box(f"wall y{s}", (-25, 25), (20 * s, 20 * s), (0, 20)) for s in (-1, 1)), top,
            *board("copper", (line, following))]
    ends = [port("end", (-line[0], -line[1], H / 2), (1.5, 0, H)),
            port("next", (-following[0], -following[1], H / 2), (1.5, 0, H))]
    common = {
        "title": "circuit_emiemc", "unit": "mm",
        "frequency": {"min": 1.5, "max": 6.5, "unit": "GHz", "points": 501},
        "materials": {"FR4": {"permittivity": 4.5, "conductivity": 0.004}, "ABS": {"permittivity": 2.9},
                      "chip": {"permittivity": 12}, "copper": {"conductivity": 5.998e7, "thickness": 0.038}},
        "domain": {"center": [0, 0, 20], "size": [80, 90, 70]},
        "boundaries": {"x": "pml", "y": "pml", "z": "pml"},
        "run": {"time": 6e-8}, "mesh": {"cells_per_wavelength": 20 * fine, "max_step": {
            "near": [0.25 / fine, 0.25 / fine, H / 4 / fine]}}}
    points = 1e9 * np.arange(2.0, 7.0)
    leaves = em.FluxMonitor(center=(0, 0, 2e4), size=(7.6e4, 8.6e4, 6.6e4), freqs=points, name="leaves")
    emission = {**common, "objects": case, "drive": "line",
                "ports": [port("line", (3, 4, H / 2), (2, 0, H)), *ends]}
    built, data, seconds = cases.solve(emission, f"{out}/emission", monitors=[leaves])
    share = data.sim_data["line"]["leaves"].flux.values / data.power_available("line")
    dipole = [box("strip 1", (0, 0), (-33.5, -32.5), (-7.5, 19.5)),
              box("strip 2", (0, 0), (-33.5, -32.5), (20.5, 47.5))]
    immunity = {**common, "objects": [*case, *dipole], "drive": "dipole",
                "ports": [port("dipole", (0, -33, 20), (0, 1, 1)), *ends]}
    immunity["mesh"] = {**common["mesh"], "max_step": {
        **common["mesh"]["max_step"], "strip 1": [0.5 / fine, 0.25 / fine, 1 / fine],
        "strip 2": [0.5 / fine, 0.25 / fine, 1 / fine]}}
    _, second, more = cases.solve(immunity, f"{out}/immunity")
    passed = [np.interp(points, d.freqs, 100 * np.abs(d.s_param(to, of)) ** 2)
              for d, to, of in ((data, "next", "line"), (second, "end", "dipole"))]
    values = {f"{what} at {f / 1e9:g} GHz, %": float(v) for what, row in (
        ("leaves the case", 100 * share), ("reaches the next line", passed[0]),
        ("comes in from the dipole", passed[1])) for f, v in zip(points, row)}
    return _result(out, "circuit_emiemc", fine, built, seconds + more, values, {}, data,
                   immunity=second.s)


def _discharge(t) -> np.ndarray:
    """The current of a discharge in the page's formula, in A, with ``t`` in s."""
    t = np.asarray(t) * 1e9
    first, second = np.exp(-t) - np.exp(-t / 0.5), np.exp(-t / 150) - np.exp(-t / 5)
    return np.where(t < 0, 0.0, 30 * first + 5 * second)


def esd_test_pcb(out, fine: float = 1.0) -> dict:
    """"Electrostatic Discharge (ESD) Test of a PCB": the same board on four spacers over a plane of copper,
    and beside it a strip of 1 x 60 mm that stands on the plane, with a current of up to 8 A in its lowest
    millimetre. The voltages of two pads of the chip against the ground of the board, across 50 ohm each. The
    run gives the voltage per current over frequency, and that gives the voltage in time."""
    from validation import run as cases

    description = {
        "title": "esd_test_pcb", "unit": "mm",
        # below 0.1 GHz a pad gets some 1e-5 of the wave at the strip, too little for single precision
        "frequency": {"min": 0.1, "max": 8, "unit": "GHz", "points": 159},
        "materials": {"FR4": {"permittivity": 4.5, "conductivity": 0.004}, "spacer": {"permittivity": 2.9},
                      "chip": {"permittivity": 12}},
        "objects": [box("near", (-25.5, 25.5), (-20.5, 20.5), (-0.25, H + 0.5), "air"),
                    box("plane", (-50, 50), (-30, 30), (-5, -5)),
                    *(box(f"spacer {x} {y}", (x - 2.5, x + 2.5), (y - 2.5, y + 2.5), (-5, 0), "spacer")
                      for x in (-20, 20) for y in (-15, 15)),
                    *board(), box("rod", (35, 35), (0, 1), (-4, 55))],
        "ports": [port("rod", (35, 0.5, -4.5), (0, 1, 1)), port("pin 1", (3, 4, H / 2), (2, 0, H)),
                  port("pin 2", (15, 4, H / 2), (2, 0, H))], "drive": "rod",
        "domain": {"center": [0, 0, 20], "size": [150, 150, 100]},
        "boundaries": {"x": "pml", "y": "pml", "z": "pml"},
        # to its end: nearly all of the energy is beside the rod, and gone long before the board is at rest
        "run": {"time": 1e-7, "shutoff": 0.0},
        "mesh": {"cells_per_wavelength": 20 * fine, "max_step": {
            "near": [0.25 / fine, 0.25 / fine, H / 4 / fine], "rod": [1 / fine, 0.25 / fine, 1 / fine]}}}
    built, data, seconds = cases.solve(description, out)
    times = np.linspace(0, 10e-9, 1001)
    volts, current = data.v["rod"], data.i["rod"][data.index("rod")]
    first, second = (transient.response(data.freqs, volts[data.index(pin)] / current, times, _discharge)
                     for pin in ("pin 1", "pin 2"))
    return _result(out, "esd_test_pcb", fine, built, seconds, {
        "pin 1, highest, V": float(first.max()), "pin 1, lowest, V": float(first.min()),
        "pin 2, highest, V": float(second.max()), "pin 2 after 10 ns, V": float(second[-1])}, {}, data,
        times=times, pin_1=first, pin_2=second)


MODELS = ()
MEASURES = (circuit_emiemc, esd_test_pcb)
