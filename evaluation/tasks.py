# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The tasks: what the scripted user asks for, what a correct setup is, and what is checked.

A task holds

``goal``       one sentence that names the device and what the user wants to see;
``facts``      everything the user knows about it, in words (dimensions, materials, band);
``reference``  the description an experienced user would write for it, on a grid fine enough
               that the values the checks take from its run no longer move with the grid;
``checks``     measures of the finished run (:mod:`evaluation.measure`) with the tolerance to
               the same measure of the reference run, or a fixed bound, or a closed-form value.
               In the tasks from ``pifa`` on, such a tolerance is at least twice what the
               reference description itself is off on the default grid (on the grid the builder
               advises, where it warns): leaving the mesh to OpenEM is not a mistake;
``questions``  what the user asks the results chat, each answered by one number that is
               compared with the same measure of the run that the assistant is looking at;
``tune``       optionally a target for a measure that the assistant has to reach by changing
               the design over several runs.

The user either gives goal and facts at once (the "detailed" style) or only the goal and the
facts when asked (the "rough" style). All lengths are millimetres and all frequencies GHz.
"""

from __future__ import annotations

import copy
import math

DUROID = {"permittivity": 2.2}
FR4 = {"permittivity": 4.4}
PLANAR = {"x": "pml", "y": "pml", "z": ["pec", "pml"]}
GROUND = ("The ground plane covers the whole bottom of the board (a conducting wall at z = 0), "
          "the metal has no thickness and is a perfect conductor, and the dielectric is lossless.")


def _strip(name, x0, x1, y0, y1, h):
    return {"name": name, "shape": "box", "center": [(x0 + x1) / 2, (y0 + y1) / 2, h],
            "size": [x1 - x0, y1 - y0, 0], "material": "pec"}


def _port(name, x, y, w, h, axis="x", impedance=50):
    """A port between the ground and a strip end at the board edge; ``axis`` is the direction
    of the strip width."""
    size = [w, 0, h] if axis == "x" else [0, w, h]
    return {"name": name, "center": [x, y, h / 2], "size": size, "voltage_axis": "z",
            "impedance": impedance}


def _board(sx, sy, h, material="board", center=(0.0, 0.0)):
    return {"name": "substrate", "shape": "box", "center": [center[0], center[1], h / 2],
            "size": [sx, sy, h], "material": material}


def _planar(title, band, material, objects, ports, drive, min_cells, monitors=(), air=None):
    out = {"title": title, "unit": "mm",
           "frequency": {"min": band[0], "max": band[1], "unit": "GHz", "points": 201},
           "materials": {"board": material}, "objects": objects, "ports": ports, "drive": drive,
           "boundaries": PLANAR,
           "mesh": {"cells_per_wavelength": 20, "min_cells": min_cells}}
    if monitors:
        out["monitors"] = list(monitors)
    if air is not None:
        out["domain"] = {"padding": [[air, air], [air, air], [0, air]]}
    return out


# ---------------------------------------------------------------------------------------------
# Reference descriptions
# ---------------------------------------------------------------------------------------------

def patch_design():
    from openem import antennas

    d = copy.deepcopy(antennas.patch_antenna(2.45e9, 4.4, 1.6e-3, 0.0, 50.0)["description"])
    d["frequency"] = {"min": 2.0, "max": 3.0, "unit": "GHz", "points": 201}
    d["monitors"] = [{"name": "pattern", "type": "far_field", "frequencies": [2.4]}]
    return d


def patch_line_fed():
    from openem import antennas

    return copy.deepcopy(antennas.line_fed_patch())


def dipole():
    from validation import radiators

    return radiators.strip_dipole()


def monopole():
    from validation import radiators

    return radiators.strip_monopole()


def line_50():
    h, w = 1.6, 3.06
    return _planar("50-ohm microstrip line on FR-4", (0.5, 6.0), FR4,
                   [_board(30, 40, h), _strip("line", -w / 2, w / 2, -20, 20, h)],
                   [_port("1", 0, -20, w, h), _port("2", 0, 20, w, h)], "1",
                   {"substrate": [0, 0, 3], "line": [6, 0, 0]}, air=15)


def lowpass():
    h, w = 0.794, 2.413
    x = 10.16 - 5.65 - w / 2                              # centre of a feed line
    return _planar("Microstrip low-pass filter", (1.0, 15.0), DUROID,
                   [_board(30, 22.54, h), _strip("patch", -10.16, 10.16, -1.27, 1.27, h),
                    _strip("line1", -x - w / 2, -x + w / 2, -11.27, -1.27, h),
                    _strip("line2", x - w / 2, x + w / 2, 1.27, 11.27, h)],
                   [_port("1", -x, -11.27, w, h), _port("2", x, 11.27, w, h)], "1",
                   {"substrate": [0, 0, 3], "line1": [6, 0, 0], "line2": [6, 0, 0],
                    "patch": [0, 6, 0]}, air=8)


def coupler():
    h, w, wide, c = 0.794, 2.413, 3.96, 4.875
    edge = 16.855
    return _planar("Branch-line coupler", (1.0, 11.0), DUROID,
                   [_board(24, 2 * edge, h),
                    _strip("left", -c - w / 2, -c + w / 2, -edge, edge, h),
                    _strip("right", c - w / 2, c + w / 2, -edge, edge, h),
                    _strip("lower", -c, c, -c - wide / 2, -c + wide / 2, h),
                    _strip("upper", -c, c, c - wide / 2, c + wide / 2, h)],
                   [_port("1", -c, -edge, w, h), _port("2", -c, edge, w, h),
                    _port("3", c, edge, w, h), _port("4", c, -edge, w, h)], "1",
                   {"substrate": [0, 0, 3], "left": [6, 0, 0], "right": [6, 0, 0],
                    "lower": [0, 6, 0], "upper": [0, 6, 0]}, air=8)


def open_stub(stub: float = 9.0):
    h, w = 0.794, 2.413
    return _planar("Microstrip line with an open stub", (1.0, 10.0), DUROID,
                   [_board(36, 30, h), _strip("line", -w / 2, w / 2, -15, 15, h),
                    _strip("stub", w / 2, w / 2 + stub, -w / 2, w / 2, h)],
                   [_port("1", 0, -15, w, h), _port("2", 0, 15, w, h)], "1",
                   {"substrate": [0, 0, 3], "line": [6, 0, 0], "stub": [0, 6, 0]}, air=8)


def coupled_lines():
    h, w, gap, half = 0.794, 2.0, 0.4, 6.0
    c = (w + gap) / 2
    return _planar("Coupled microstrip lines", (1.0, 10.0), DUROID,
                   [_board(20, 2 * half, h),
                    _strip("a", -c - w / 2, -c + w / 2, -half, half, h),
                    _strip("b", c - w / 2, c + w / 2, -half, half, h)],
                   [_port("1", -c, -half, w, h), _port("2", -c, half, w, h),
                    _port("3", c, -half, w, h), _port("4", c, half, w, h)], "1",
                   {"substrate": [0, 0, 3], "a": [6, 0, 0], "b": [6, 0, 0]}, air=8)


def narrow_line():
    h, w = 0.794, 0.4
    return _planar("Narrow microstrip line", (1.0, 10.0), DUROID,
                   [_board(20, 20, h), _strip("line", -w / 2, w / 2, -10, 10, h)],
                   [_port("1", 0, -10, w, h), _port("2", 0, 10, w, h)], "1",
                   {"substrate": [0, 0, 12], "line": [6, 0, 0]}, air=8)


def slab():
    return {"title": "Plane wave through a dielectric slab", "unit": "mm",
            "frequency": {"min": 2.0, "max": 8.0, "unit": "GHz", "points": 121},
            "materials": {"glass": {"permittivity": 4.0}},
            "objects": [{"name": "slab", "shape": "box", "center": [0, 0, 7.5],
                         "size": [10, 10, 15], "material": "glass"}],
            "sources": [{"type": "plane_wave", "axis": "z", "direction": "+", "position": -30,
                         "polarization": "x"}],
            "monitors": [{"name": "transmitted", "type": "flux", "center": [0, 0, 35],
                          "size": [10, 10, 0]},
                         {"name": "reflected", "type": "flux", "center": [0, 0, -40],
                          "size": [10, 10, 0]}],
            "domain": {"center": [0, 0, 0], "size": [10, 10, 120]},
            "boundaries": {"x": "periodic", "y": "periodic", "z": "pml"},
            "mesh": {"cells_per_wavelength": 30}}


def slab_transmittance(f_ghz: float, index: float = 2.0, thickness_mm: float = 15.0) -> float:
    """Power transmission of a lossless slab in air at normal incidence."""
    import math

    arg = 2 * math.pi * f_ghz * 1e9 * index * thickness_mm * 1e-3 / 299_792_458.0
    return 1.0 / (1.0 + ((index ** 2 - 1) / (2 * index)) ** 2 * math.sin(arg) ** 2)


def layers(f_ghz: float, stack, wall: bool = False) -> tuple[float, float]:
    """Power reflection and transmission of flat layers in air at normal incidence.

    ``stack`` lists ``(thickness in mm, relative permittivity, conductivity in S/m)`` from the
    side the wave comes from; with ``wall`` a conducting wall closes the last layer.
    """
    import cmath
    import math

    omega = 2 * math.pi * f_ghz * 1e9
    m = [[1.0, 0.0], [0.0, 1.0]]
    for d, eps, sigma in stack:
        n = cmath.sqrt(complex(eps, -sigma / (omega * 8.8541878128e-12)))
        delta = omega * n * d * 1e-3 / 299_792_458.0
        c, sn = cmath.cos(delta), cmath.sin(delta)
        lay = [[c, 1j * sn / n], [1j * n * sn, c]]
        m = [[m[0][0] * lay[0][0] + m[0][1] * lay[1][0], m[0][0] * lay[0][1] + m[0][1] * lay[1][1]],
             [m[1][0] * lay[0][0] + m[1][1] * lay[1][0], m[1][0] * lay[0][1] + m[1][1] * lay[1][1]]]
    b, c = (m[0][1], m[1][1]) if wall else (m[0][0] + m[0][1], m[1][0] + m[1][1])
    return abs((b - c) / (b + c)) ** 2, 0.0 if wall else 4.0 / abs(b + c) ** 2


def pifa(feed: float = 5.0):
    length, width, height = 28.0, 14.0, 6.0
    return {"title": "Shorted quarter-wave plate over a ground plane", "unit": "mm",
            "frequency": {"min": 1.5, "max": 3.5, "unit": "GHz", "points": 201},
            "objects": [
                {"name": "plate", "shape": "box", "center": [length / 2, 0, height],
                 "size": [length, width, 0], "material": "pec"},
                {"name": "short", "shape": "box", "center": [0, 0, height / 2],
                 "size": [0, width, height], "material": "pec"},
                {"name": "probe", "shape": "box", "center": [feed, 0, (1 + height) / 2],
                 "size": [0, 1, height - 1], "material": "pec"}],
            "ports": [{"name": "feed", "center": [feed, 0, 0.5], "size": [0, 1, 1],
                       "voltage_axis": "z", "impedance": 50}],
            "monitors": [{"name": "pattern", "type": "far_field", "frequencies": [2.2]}],
            "domain": {"padding": [[40, 40], [40, 40], [0, 40]]},
            "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]},
            "mesh": {"cells_per_wavelength": 20,
                     "min_cells": {"plate": [28, 14, 0], "short": [0, 0, 6], "probe": [0, 2, 0]}}}


def yagi(cells: int = 8, per_wavelength: int = 90):
    side, gap = 4.0, 4.0
    arm = (130.0 - gap) / 2

    def rod(name, x, z, length):
        return {"name": name, "shape": "box", "center": [x, 0, z], "size": [side, side, length],
                "material": "pec"}

    names = ("upper", "lower", "reflector", "director")
    return {"title": "Three-element Yagi antenna of square rods", "unit": "mm",
            "frequency": {"min": 0.7, "max": 1.3, "unit": "GHz", "points": 161},
            "objects": [rod("upper", 0, (gap + arm) / 2, arm),
                        rod("lower", 0, -(gap + arm) / 2, arm),
                        rod("reflector", -75, 0, 138.0), rod("director", 60, 0, 116.0)],
            "ports": [{"name": "feed", "center": [0, 0, 0], "size": [0, 0, gap],
                       "voltage_axis": "z", "impedance": 50}],
            "monitors": [{"name": "pattern", "type": "far_field", "frequencies": [1.0]}],
            "domain": {"padding": 90},
            "mesh": {"cells_per_wavelength": per_wavelength,
                     "min_cells": {n: [cells, cells, 0] for n in names}}}


def bowtie():
    tip, reach, half = 1.0, 41.0, 24.094            # flare of 60 degrees
    arm = [[tip, -1.0], [tip, 1.0], [reach, half], [reach, -half]]
    return {"title": "Bow-tie antenna cut from a thin plate", "unit": "mm",
            "frequency": {"min": 1.0, "max": 6.0, "unit": "GHz", "points": 201},
            "objects": [
                {"name": "right", "shape": "polygon", "vertices": arm, "axis": "z",
                 "range": [-0.25, 0.25], "material": "pec"},
                {"name": "left", "shape": "polygon", "vertices": [[-x, y] for x, y in arm],
                 "axis": "z", "range": [-0.25, 0.25], "material": "pec"}],
            "ports": [{"name": "feed", "center": [0, 0, 0], "size": [2 * tip, 2, 0],
                       "voltage_axis": "x", "impedance": 200}],
            "monitors": [{"name": "pattern", "type": "far_field", "frequencies": [3.0]}],
            "domain": {"padding": 40},
            "mesh": {"cells_per_wavelength": 30,
                     "min_cells": {"right": [40, 48, 1], "left": [40, 48, 1]}}}


def patch_pair():
    w, length, h, offset, apart = 37.23, 28.81, 1.6, 3.72, 45.0
    objects = [{"name": "substrate", "shape": "box", "center": [0, 0, h / 2],
                "size": [66, 110, h], "material": "board"},
               {"name": "ground", "shape": "box", "center": [0, 0, 0], "size": [66, 110, 0],
                "material": "pec"}]
    ports = []
    for name, y in (("1", -apart / 2), ("2", apart / 2)):
        objects.append({"name": f"patch{name}", "shape": "box", "center": [0, y, h],
                        "size": [w, length, 0], "material": "pec"})
        ports.append({"name": name, "center": [0, y - offset, h / 2], "size": [0, 0, h],
                      "voltage_axis": "z", "impedance": 50})
    return {"title": "Two probe-fed patch antennas on one board", "unit": "mm",
            "frequency": {"min": 2.0, "max": 3.0, "unit": "GHz", "points": 201},
            "materials": {"board": FR4}, "objects": objects, "ports": ports, "drive": "1",
            "domain": {"padding": "auto"},
            "boundaries": {"x": "pml", "y": "pml", "z": "pml"},
            "mesh": {"cells_per_wavelength": 20,
                     "min_cells": {"substrate": [0, 0, 3], "patch1": [20, 24, 0],
                                   "patch2": [20, 24, 0]}}}


def dipole_over_ground(length: float = 124.0, cells: int = 8, per_wavelength: int = 90):
    side, gap, height = 4.0, 4.0, 75.0
    arm = (length - gap) / 2

    def rod(name, sign):
        return {"name": name, "shape": "box", "center": [sign * (gap + arm) / 2, 0, height],
                "size": [arm, side, side], "material": "pec"}

    return {"title": "Horizontal dipole of square rods above a ground plane", "unit": "mm",
            "frequency": {"min": 0.6, "max": 1.4, "unit": "GHz", "points": 161},
            "objects": [rod("right", 1), rod("left", -1)],
            "ports": [{"name": "feed", "center": [0, 0, height], "size": [gap, 0, 0],
                       "voltage_axis": "x", "impedance": 75}],
            "monitors": [{"name": "pattern", "type": "far_field", "frequencies": [1.0]}],
            "domain": {"center": [0, 0, (height + 90) / 2], "size": [320, 180, height + 90]},
            "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]},
            "mesh": {"cells_per_wavelength": per_wavelength,
                     "min_cells": {"right": [0, cells, cells], "left": [0, cells, cells]}}}


def via(cell: float = 0.1):
    h, w, lead, post, hole, wide = 0.794, 2.413, 15.0, 0.6, 1.8, 20.0

    def board(name, z):
        return {"name": name, "shape": "box", "center": [0, 0, z], "size": [wide, 2 * lead, h],
                "material": "board"}

    def cells(length):
        return int(-(-length // cell))

    return {"title": "Microstrip line through a via to the other side of its ground plane",
            "unit": "mm",
            "frequency": {"min": 1.0, "max": 20.0, "unit": "GHz", "points": 191},
            "materials": {"board": DUROID},
            "objects": [
                board("upper", h / 2), board("lower", -h / 2),
                {"name": "ground", "shape": "box", "center": [0, 0, 0],
                 "size": [wide, 2 * lead, 0], "material": "pec"},
                # the opening in the ground plane: board material through the plane of the sheet
                {"name": "opening", "shape": "box", "center": [0, 0, 0],
                 "size": [hole, hole, 2 * h], "material": "board"},
                _strip("top", -w / 2, w / 2, -lead, w / 2, h),
                _strip("bottom", -w / 2, w / 2, -w / 2, lead, -h),
                {"name": "via", "shape": "box", "center": [0, 0, 0], "size": [post, post, 2 * h],
                 "material": "pec"}],
            "ports": [{"name": "1", "center": [0, -lead, h / 2], "size": [w, 0, h],
                       "voltage_axis": "z", "impedance": 50},
                      {"name": "2", "center": [0, lead, -h / 2], "size": [w, 0, h],
                       "voltage_axis": "z", "impedance": 50}],
            "drive": "1",
            "domain": {"padding": 8},
            "boundaries": {"x": "pml", "y": "pml", "z": "pml"},
            "mesh": {"cells_per_wavelength": 20,
                     "min_cells": {"upper": [0, 0, cells(1.5 * h)], "lower": [0, 0, cells(1.5 * h)],
                                   "top": [cells(w), 0, 0], "bottom": [cells(w), 0, 0],
                                   "opening": [cells(hole), cells(hole), 0],
                                   "via": [cells(post), cells(post), 0]}}}


def transformer():
    h, w1, wq, w2, half = 0.794, 2.413, 1.40, 0.71, 5.55
    return _planar("Quarter-wave transformer from 50 to 100 ohms", (1.0, 9.0), DUROID,
                   [_board(30, 35.1, h), _strip("line1", -w1 / 2, w1 / 2, -17.55, -half, h),
                    _strip("section", -wq / 2, wq / 2, -half, half, h),
                    _strip("line2", -w2 / 2, w2 / 2, half, 17.55, h)],
                   [_port("1", 0, -17.55, w1, h), _port("2", 0, 17.55, w2, h, impedance=100)],
                   "1", {"substrate": [0, 0, 8], "line1": [6, 0, 0], "section": [6, 0, 0],
                         "line2": [6, 0, 0]}, air=8)


def stepped_lowpass(end: float = 1.5, mid: float = 5.5, coil: float = 6.5):
    h, w, wide, thin = 0.794, 2.413, 8.0, 0.5
    marks = [-mid / 2 - coil - end - 8, -mid / 2 - coil - end, -mid / 2 - coil, -mid / 2,
             mid / 2, mid / 2 + coil, mid / 2 + coil + end, mid / 2 + coil + end + 8]
    widths = [w, wide, thin, wide, thin, wide, w]
    names = ["line1", "pad1", "thin1", "pad2", "thin2", "pad3", "line2"]
    strips = [_strip(n, -v / 2, v / 2, y0, y1, h)
              for n, v, y0, y1 in zip(names, widths, marks[:-1], marks[1:])]
    cells = {n: [6, 0, 0] for n in names}
    cells["substrate"] = [0, 0, 10]
    return _planar("Stepped-impedance low-pass filter", (1.0, 12.0), DUROID,
                   [_board(30, 2 * marks[-1], h)] + strips,
                   [_port("1", 0, marks[0], w, h), _port("2", 0, marks[-1], w, h)], "1", cells,
                   air=8)


def resonator(length: float = 20.0, gap: float = 0.2):
    h, w, edge = 0.794, 2.413, 20.0
    half = length / 2
    d = _planar("Gap-coupled microstrip resonator", (4.0, 7.0), DUROID,
                [_board(24, 2 * edge, h), _strip("line1", -w / 2, w / 2, -edge, -half - gap, h),
                 _strip("resonator", -w / 2, w / 2, -half, half, h),
                 _strip("line2", -w / 2, w / 2, half + gap, edge, h)],
                [_port("1", 0, -edge, w, h), _port("2", 0, edge, w, h)], "1",
                {"substrate": [0, 0, 8], "line1": [8, 0, 0], "resonator": [8, 0, 0],
                 "line2": [8, 0, 0]}, air=8)
    d["frequency"]["points"] = 301
    return d


def tee():
    h, w = 0.794, 2.413
    return _planar("Microstrip T-junction", (1.0, 8.0), DUROID,
                   [_board(40, 30, h), _strip("bar", -20, 20, 5 - w / 2, 5 + w / 2, h),
                    _strip("stem", -w / 2, w / 2, -15, 5 - w / 2, h)],
                   [_port("1", 0, -15, w, h), _port("2", -20, 5, w, h, axis="y"),
                    _port("3", 20, 5, w, h, axis="y")], "1",
                   {"substrate": [0, 0, 3], "bar": [0, 6, 0], "stem": [6, 0, 0]}, air=8)


def lossy_line():
    h, w = 1.6, 3.06
    return _planar("Microstrip line on lossy FR-4", (1.0, 9.0),
                   {"permittivity": 4.4, "loss_tangent": 0.02},
                   [_board(30, 60, h), _strip("line", -w / 2, w / 2, -30, 30, h)],
                   [_port("1", 0, -30, w, h), _port("2", 0, 30, w, h)], "1",
                   {"substrate": [0, 0, 3], "line": [6, 0, 0]}, air=15)


BRAGG = [(5.0, 9.0, 0.0), (10.0, 2.25, 0.0)] * 2 + [(5.0, 9.0, 0.0)]


def bragg():
    objects, z = [], 0.0
    for n, (d, eps, _sigma) in enumerate(BRAGG):
        objects.append({"name": f"layer{n + 1}", "shape": "box", "center": [0, 0, z + d / 2],
                        "size": [10, 10, d], "material": "dense" if eps > 5 else "light"})
        z += d
    return {"title": "Plane wave through a stack of quarter-wave layers", "unit": "mm",
            "frequency": {"min": 2.0, "max": 8.0, "unit": "GHz", "points": 121},
            "materials": {"dense": {"permittivity": 9.0}, "light": {"permittivity": 2.25}},
            "objects": objects,
            "sources": [{"type": "plane_wave", "axis": "z", "direction": "+", "position": -30,
                         "polarization": "x"}],
            "monitors": [{"name": "transmitted", "type": "flux", "center": [0, 0, 60],
                          "size": [10, 10, 0]},
                         {"name": "reflected", "type": "flux", "center": [0, 0, -40],
                          "size": [10, 10, 0]}],
            "domain": {"center": [0, 0, 15], "size": [10, 10, 150]},
            "boundaries": {"x": "periodic", "y": "periodic", "z": "pml"},
            "mesh": {"cells_per_wavelength": 30}}


def fss():
    return {"title": "Plane wave through an array of metal strips", "unit": "mm",
            "frequency": {"min": 3.0, "max": 10.0, "unit": "GHz", "points": 141},
            "objects": [{"name": "strip", "shape": "box", "center": [0, 0, 0],
                         "size": [20, 2, 0], "material": "pec"}],
            "sources": [{"type": "plane_wave", "axis": "z", "direction": "+", "position": -40,
                         "polarization": "x"}],
            "monitors": [{"name": "transmitted", "type": "flux", "center": [0, 0, 40],
                          "size": [24, 12, 0]},
                         {"name": "reflected", "type": "flux", "center": [0, 0, -50],
                          "size": [24, 12, 0]}],
            "domain": {"center": [0, 0, 0], "size": [24, 12, 140]},
            "boundaries": {"x": "periodic", "y": "periodic", "z": "pml"},
            "mesh": {"cells_per_wavelength": 30, "min_cells": {"strip": [20, 4, 0]}}}


def reflector():
    return {"title": "Elementary dipole in front of a metal plate", "unit": "mm",
            "frequency": {"min": 0.8, "max": 1.2, "unit": "GHz", "points": 41},
            "objects": [{"name": "plate", "shape": "box", "center": [0, 0, 0],
                         "size": [300, 300, 0], "material": "pec"}],
            "sources": [{"type": "dipole", "center": [0, 0, 75], "polarization": "x"}],
            "monitors": [{"name": "pattern", "type": "far_field", "frequencies": [1.0]}],
            "domain": {"padding": 100},
            "mesh": {"cells_per_wavelength": 30}}


SCREEN = [(0.5, 1.0, 5.305), (14.75, 1.0, 0.0)]


def absorber(distance: float = 15.0):
    return {"title": "Resistive sheet in front of a conducting wall", "unit": "mm",
            "frequency": {"min": 2.0, "max": 8.0, "unit": "GHz", "points": 121},
            "materials": {"film": {"permittivity": 1.0, "conductivity": 5.305}},
            "objects": [{"name": "sheet", "shape": "box", "center": [0, 0, -distance],
                         "size": [10, 10, 0.5], "material": "film"}],
            "sources": [{"type": "plane_wave", "axis": "z", "direction": "+", "position": -60,
                         "polarization": "x"}],
            "monitors": [{"name": "absorbed", "type": "flux", "center": [0, 0, -35],
                          "size": [10, 10, 0]},
                         {"name": "reflected", "type": "flux", "center": [0, 0, -70],
                          "size": [10, 10, 0]}],
            "domain": {"center": [0, 0, -50], "size": [10, 10, 100]},
            "boundaries": {"x": "periodic", "y": "periodic", "z": ["pml", "pec"]},
            "mesh": {"cells_per_wavelength": 30, "min_cells": {"sheet": [0, 0, 2]}}}


FILL = {"permittivity": 2.2, "loss_tangent": 0.01}


def _probe(name, at, axis, low, high, across, impedance=50.0):
    """A flat strip 1 mm wide that stands on a wall with a port in the first millimetre:
    ``at`` is a point of its line, ``axis`` its direction, ``low`` the wall, ``high`` its tip,
    and ``across`` the axis along which it is 1 mm wide."""
    k, a = "xyz".index(axis), "xyz".index(across)
    centre, size = list(at), [0.0, 0.0, 0.0]
    centre[k], size[k], size[a] = (low + 1 + high) / 2, high - low - 1, 1.0
    foot, gap = list(at), [0.0, 0.0, 0.0]
    foot[k], gap[k], gap[a] = low + 0.5, 1.0, 1.0
    return ({"name": f"probe{name}", "shape": "box", "center": centre, "size": size,
             "material": "pec"},
            {"name": name, "center": foot, "size": gap, "voltage_axis": axis,
             "impedance": impedance})


def cavity(tip: float = 3.0):
    a, b, d = 40.0, 20.0, 30.0
    p1, port1 = _probe("1", [a / 2, 0, 8], "y", 0, tip, "x")
    p2, port2 = _probe("2", [a / 2, 0, 22], "y", 0, tip, "x")
    return {"title": "Rectangular cavity with two probes", "unit": "mm",
            "frequency": {"min": 3.0, "max": 8.0, "unit": "GHz", "points": 501},
            "materials": {"fill": FILL},
            "objects": [{"name": "fill", "shape": "box", "center": [a / 2, b / 2, d / 2],
                         "size": [a, b, d], "material": "fill"}, p1, p2],
            "ports": [port1, port2], "drive": "1",
            "domain": {"center": [a / 2, b / 2, d / 2], "size": [a, b, d]},
            "boundaries": {"x": "pec", "y": "pec", "z": "pec"},
            "mesh": {"cells_per_wavelength": 30,
                     "min_cells": {"probe1": [2, 0, 0], "probe2": [2, 0, 0]}}}


def cavity_frequency(m: int, n: int, a: float = 40.0, d: float = 30.0,
                     permittivity: float = 2.2) -> float:
    """Resonance (GHz) of the mode with ``m`` and ``n`` half waves along the two long sides of
    a rectangular cavity (mm) whose field points along the short side."""
    return 149.896229 * ((m / a) ** 2 + (n / d) ** 2) ** 0.5 / permittivity ** 0.5


def waveguide(tip: float = 6.5, half: float = 60.0):
    a, b = 22.86, 10.16
    p1, port1 = _probe("1", [a / 2, 0, -half], "y", 0, tip, "x")
    p2, port2 = _probe("2", [a / 2, 0, half], "y", 0, tip, "x")
    return {"title": "Rectangular waveguide with two probes", "unit": "mm",
            "frequency": {"min": 5.0, "max": 12.0, "unit": "GHz", "points": 281},
            "objects": [p1, p2], "ports": [port1, port2], "drive": "1",
            "domain": {"center": [a / 2, b / 2, 0], "size": [a, b, 2 * half + 120]},
            "boundaries": {"x": "pec", "y": "pec", "z": "pml"},
            "mesh": {"cells_per_wavelength": 30,
                     "min_cells": {"probe1": [2, 0, 0], "probe2": [2, 0, 0]}}}


def round_cavity(cells: int = 150, tip: float = 3.0):
    radius, height, side = 25.0, 15.0, 60.0
    p1, port1 = _probe("1", [-10, 0, 0], "z", 0, tip, "y")
    p2, port2 = _probe("2", [10, 0, 0], "z", 0, tip, "y")
    return {"title": "Cylindrical cavity with two probes", "unit": "mm",
            "frequency": {"min": 2.0, "max": 6.0, "unit": "GHz", "points": 401},
            "materials": {"fill": FILL},
            "objects": [{"name": "block", "shape": "box", "center": [0, 0, height / 2],
                         "size": [side, side, height], "material": "pec"},
                        {"name": "cavity", "shape": "cylinder", "center": [0, 0, height / 2],
                         "radius": radius, "length": height, "axis": "z", "material": "fill"},
                        p1, p2],
            "ports": [port1, port2], "drive": "1",
            "domain": {"center": [0, 0, height / 2], "size": [side, side, height]},
            "boundaries": {"x": "pec", "y": "pec", "z": "pec"},
            "mesh": {"cells_per_wavelength": 30,
                     "min_cells": {"cavity": [cells, cells, 0], "probe1": [0, 2, 0],
                                   "probe2": [0, 2, 0]}}}


def round_cavity_frequency(root: float, radius: float = 25.0, permittivity: float = 2.2) -> float:
    """Resonance (GHz) of a mode of a cylindrical cavity (mm) whose field points along the
    axis and does not change along it; ``root`` is the zero of the Bessel function."""
    import math

    return root * 299.792458 / (2 * math.pi * radius * permittivity ** 0.5)


def launcher(tip: float = 7.0, back: float = 6.0):
    a, b, length = 22.86, 10.16, 60.0
    p, port = _probe("feed", [a / 2, 0, back], "y", 0, tip, "x")
    return {"title": "Probe transition into a rectangular waveguide", "unit": "mm",
            "frequency": {"min": 7.0, "max": 13.0, "unit": "GHz", "points": 241},
            "objects": [p], "ports": [port],
            "domain": {"center": [a / 2, b / 2, length / 2], "size": [a, b, length]},
            "boundaries": {"x": "pec", "y": "pec", "z": ["pec", "pml"]},
            "mesh": {"cells_per_wavelength": 120, "min_cells": {"probefeed": [8, 0, 0]}}}


# ---------------------------------------------------------------------------------------------
# The tasks
# ---------------------------------------------------------------------------------------------

def _finer(reference, k: float):
    """``reference`` on a grid ``k`` times finer: its cells per wavelength and every entry of
    its ``min_cells`` times ``k``."""

    def made(**kwargs):
        d = reference(**kwargs)
        mesh = d.setdefault("mesh", {})
        mesh["cells_per_wavelength"] = math.ceil(k * mesh.get("cells_per_wavelength", 20))
        mesh["min_cells"] = {name: [math.ceil(k * c) for c in cells]
                             for name, cells in mesh.get("min_cells", {}).items()}
        return d

    return made


def _q(text, unit, tolerance, **measure):
    return {"text": text, "unit": unit, "tolerance": tolerance, "measure": measure}


def _c(name, tolerance, value=None, **measure):
    """A check: ``value`` is a closed-form reference; without it the reference run gives one,
    unless the tolerance is a bound of its own."""
    out = {"name": name, "tolerance": tolerance, "measure": measure}
    if value is not None:
        out["value"] = value
    return out


TASKS = [
    {
        "id": "patch_design", "family": "antenna", "reference": patch_design,
        "goal": "I want to simulate a probe-fed rectangular microstrip patch antenna for "
                "2.45 GHz and see how well it is matched and how it radiates.",
        "facts": "The substrate is FR-4 with relative permittivity 4.4, 1.6 mm thick; treat it "
                 "as lossless. The feed is a 50-ohm probe. Simulate 2 to 3 GHz and record the "
                 "radiation pattern at 2.4 GHz.",
        "checks": [
            _c("resonance", {"rel": 0.02}, measure="dip_ghz", f_lo=2.05, f_hi=2.9),
            _c("match", {"below": -10.0}, measure="dip_db", f_lo=2.05, f_hi=2.9),
            _c("directivity", {"abs": 0.4}, measure="directivity_dbi", f=2.4),
        ],
        "questions": [
            _q("At which frequency is the reflection at the feed lowest?", "GHz", {"rel": 0.005},
               measure="dip_ghz"),
            _q("How wide is the band around that frequency in which S11 stays below -10 dB?",
               "MHz", {"rel": 0.08}, measure="bandwidth_mhz"),
            _q("What is the directivity at 2.4 GHz?", "dBi", {"abs": 0.1},
               measure="directivity_dbi", f=2.4),
            _q("What is the half-power beamwidth in the xz plane at 2.4 GHz?", "degrees",
               {"abs": 1.5}, measure="beamwidth_deg", f=2.4, plane="xz"),
        ],
        "tune": {"text": "Change the patch so that the lowest reflection is at 2.45 GHz.",
                 "measure": {"measure": "dip_ghz", "f_lo": 2.05, "f_hi": 2.9},
                 "target": 2.45, "tolerance": {"rel": 0.005}},
    },
    {
        "id": "patch_line_fed", "family": "antenna", "reference": patch_line_fed,
        "goal": "I want the reflection coefficient of a microstrip patch antenna that is fed by "
                "a microstrip line at its edge.",
        "facts": "Board: relative permittivity 2.2, 0.794 mm thick, 30 mm along x and 40 mm "
                 "along y, centred at the origin. " + GROUND + " Patch: 12.45 mm along x and "
                 "16 mm along y, centred at x = 0, y = 4 mm. Feed line: 2.46 mm wide, along y "
                 "from the board edge at y = -20 mm to the patch edge at y = -4 mm, centred at "
                 "x = -2.905 mm. A 50-ohm port at the board edge between the ground and the "
                 "line. Band 1 to 20 GHz.",
        "checks": [
            _c("resonance", {"rel": 0.02}, measure="dip_ghz", f_lo=6.5, f_hi=8.5),
            _c("match", {"below": -10.0}, measure="dip_db", f_lo=6.5, f_hi=8.5),
        ],
        "questions": [
            _q("At which frequency between 6.5 and 8.5 GHz is S11 lowest?", "GHz",
               {"rel": 0.005}, measure="dip_ghz", f_lo=6.5, f_hi=8.5),
            _q("How low is S11 there?", "dB", {"abs": 1.0}, measure="dip_db", f_lo=6.5,
               f_hi=8.5),
            _q("What is the real part of the input impedance at 7.0 GHz?", "ohms",
               {"rel": 0.05, "abs": 3.0}, measure="resistance", f=7.0),
        ],
        "converge": {"measure": {"measure": "dip_ghz", "f_lo": 6.5, "f_hi": 8.5}},
    },
    {
        "id": "dipole", "family": "antenna", "reference": dipole,
        "goal": "I want the input impedance and the radiation pattern of a strip dipole near "
                "1 GHz.",
        "facts": "The dipole stands in free space along z. Each arm is a flat perfectly "
                 "conducting strip, 2 mm wide along x and without thickness; the two arms are "
                 "separated by a 2 mm gap at the origin and the dipole is 140.9 mm long from "
                 "tip to tip. A 73-ohm port bridges the gap. Band 0.6 to 1.4 GHz, radiation "
                 "pattern at 1 GHz.",
        "checks": [
            _c("resonance", {"rel": 0.02}, measure="dip_ghz", f_lo=0.8, f_hi=1.2),
            _c("directivity", {"abs": 0.3}, measure="directivity_dbi", f=1.0),
            _c("efficiency", {"abs": 0.03}, value=1.0, measure="radiation_efficiency", f=1.0),
        ],
        "questions": [
            _q("At which frequency is the reflection at the port lowest?", "GHz",
               {"rel": 0.005}, measure="dip_ghz", f_lo=0.8, f_hi=1.2),
            _q("What is the real part of the input impedance at 1.0 GHz?", "ohms",
               {"rel": 0.03}, measure="resistance", f=1.0),
            _q("What is the directivity at 1 GHz?", "dBi", {"abs": 0.1},
               measure="directivity_dbi", f=1.0),
            _q("What is the radiation efficiency at 1 GHz, as a number between 0 and 1?", "",
               {"abs": 0.01}, measure="radiation_efficiency", f=1.0),
        ],
        "tune": {"text": "Change the length of the dipole so that the lowest reflection is at "
                         "1.00 GHz.",
                 "measure": {"measure": "dip_ghz", "f_lo": 0.8, "f_hi": 1.2},
                 "target": 1.0, "tolerance": {"rel": 0.005}},
    },
    {
        "id": "monopole", "family": "antenna", "reference": monopole,
        "goal": "I want the match and the pattern of a quarter-wave monopole on a large ground "
                "plane near 1 GHz.",
        "facts": "The ground plane is unbounded: use a conducting wall at z = 0. The monopole "
                 "is a flat perfectly conducting strip along z, 2 mm wide along x, from "
                 "z = 1 mm to z = 70.45 mm. A 36.5-ohm port fills the 1 mm between the ground "
                 "and the foot of the strip. Band 0.6 to 1.4 GHz, radiation pattern at 1 GHz.",
        "checks": [
            _c("resonance", {"rel": 0.02}, measure="dip_ghz", f_lo=0.8, f_hi=1.2),
            _c("directivity", {"abs": 0.3}, measure="directivity_dbi", f=1.0),
        ],
        "questions": [
            _q("At which frequency is the reflection at the port lowest?", "GHz",
               {"rel": 0.005}, measure="dip_ghz", f_lo=0.8, f_hi=1.2),
            _q("What is the imaginary part of the input impedance at 0.9 GHz?", "ohms",
               {"rel": 0.05, "abs": 1.0}, measure="reactance", f=0.9),
            _q("What is the directivity at 1 GHz?", "dBi", {"abs": 0.1},
               measure="directivity_dbi", f=1.0),
        ],
    },
    {
        "id": "line_50", "family": "interconnect", "reference": line_50,
        "goal": "I want to check that a microstrip trace on FR-4 is matched to 50 ohms up to "
                "6 GHz.",
        "facts": "Board: FR-4 with relative permittivity 4.4, 1.6 mm thick, 30 mm along x and "
                 "40 mm along y, centred at the origin. " + GROUND + " The trace is 3.06 mm "
                 "wide and runs along y at x = 0 over the whole 40 mm. A 50-ohm port at each "
                 "end between the ground and the trace: port 1 at y = -20 mm, port 2 at "
                 "y = +20 mm; drive port 1. Band 0.5 to 6 GHz.",
        "checks": [
            _c("match", {"below": -20.0}, measure="max_db", out="1", inp="1", f_lo=0.5, f_hi=6.0),
            _c("delay", {"rel": 0.04}, measure="effective_permittivity", out="2", inp="1",
               length_mm=40.0, f_lo=1.0, f_hi=6.0),
        ],
        "questions": [
            _q("What is the largest S11 between 0.5 and 6 GHz?", "dB", {"abs": 1.0},
               measure="max_db", out="1", inp="1", f_lo=0.5, f_hi=6.0),
            _q("What is S21 at 3 GHz?", "dB", {"abs": 0.1}, measure="s_db", out="2", inp="1",
               f=3.0),
        ],
    },
    {
        "id": "lowpass", "family": "interconnect", "reference": lowpass,
        "goal": "I want S11 and S21 of a microstrip low-pass filter.",
        "facts": "Board: relative permittivity 2.2, 0.794 mm thick, 30 mm along x and 22.54 mm "
                 "along y, centred at the origin. " + GROUND + " The filter is a rectangular "
                 "patch, 20.32 mm along x and 2.54 mm along y, centred at the origin, with two "
                 "feed lines 2.413 mm wide. Line 1 leaves the lower long side of the patch "
                 "towards -y and reaches the board edge at y = -11.27 mm; it is centred at "
                 "x = -3.3035 mm. Line 2 leaves the upper long side towards +y and reaches the "
                 "board edge at y = +11.27 mm; it is centred at x = +3.3035 mm. A 50-ohm port "
                 "at the board end of each line between the ground and the line: port 1 on "
                 "line 1, port 2 on line 2; drive port 1. Band 1 to 15 GHz.",
        "checks": [
            _c("cutoff", {"rel": 0.03}, measure="cross_ghz", out="2", inp="1", level_db=-3.0,
               f_lo=2.0, f_hi=9.0),
            _c("notch", {"rel": 0.03}, measure="min_ghz", out="2", inp="1", f_lo=6.0, f_hi=11.0),
        ],
        "questions": [
            _q("At which frequency does S21 first fall below -3 dB?", "GHz", {"rel": 0.01},
               measure="cross_ghz", out="2", inp="1", level_db=-3.0, f_lo=2.0, f_hi=9.0),
            _q("At which frequency between 6 and 11 GHz is S21 lowest?", "GHz", {"rel": 0.01},
               measure="min_ghz", out="2", inp="1", f_lo=6.0, f_hi=11.0),
            _q("What is S11 at 3 GHz?", "dB", {"abs": 0.3}, measure="s_db", out="1", inp="1",
               f=3.0),
        ],
    },
    {
        "id": "coupler", "family": "interconnect", "reference": coupler,
        "goal": "I want the power split of a microstrip branch-line coupler.",
        "facts": "Board: relative permittivity 2.2, 0.794 mm thick, 24 mm along x and 33.71 mm "
                 "along y, centred at the origin. " + GROUND + " Two lines 2.413 mm wide run "
                 "along y over the whole board, centred at x = -4.875 mm and x = +4.875 mm. "
                 "Two cross lines 3.96 mm wide join them: they run along x between the centres "
                 "of the two lines and are centred at y = -4.875 mm and y = +4.875 mm. Four "
                 "50-ohm ports at the board edges between the ground and the line ends: port 1 "
                 "on the left line at y = -16.855 mm, port 2 on the left line at "
                 "y = +16.855 mm, port 3 on the right line at y = +16.855 mm, port 4 on the "
                 "right line at y = -16.855 mm. Drive port 1 only. Band 1 to 11 GHz.",
        "checks": [
            _c("through", {"abs": 0.7}, measure="s_db", out="3", inp="1", f=6.5),
            _c("coupled", {"abs": 0.7}, measure="s_db", out="4", inp="1", f=6.5),
            _c("centre", {"rel": 0.03}, measure="min_ghz", out="1", inp="1", f_lo=5.5, f_hi=8.0),
        ],
        "questions": [
            _q("What is S31 at 6.5 GHz?", "dB", {"abs": 0.15}, measure="s_db", out="3",
               inp="1", f=6.5),
            _q("What is S41 at 6.5 GHz?", "dB", {"abs": 0.15}, measure="s_db", out="4",
               inp="1", f=6.5),
            _q("At which frequency between 5.5 and 8 GHz is S11 lowest?", "GHz", {"rel": 0.01},
               measure="min_ghz", out="1", inp="1", f_lo=5.5, f_hi=8.0),
        ],
    },
    {
        "id": "open_stub", "family": "interconnect", "reference": open_stub,
        "goal": "I want to see the transmission notch of a microstrip line with an open stub.",
        "facts": "Board: relative permittivity 2.2, 0.794 mm thick, 36 mm along x and 30 mm "
                 "along y, centred at the origin. " + GROUND + " The main line is 2.413 mm "
                 "wide and runs along y at x = 0 over the whole board. The stub is 2.413 mm "
                 "wide, centred at y = 0, and reaches 9 mm out from the edge of the main line "
                 "towards +x, where it ends open. A 50-ohm port at each end of the main line "
                 "between the ground and the line: port 1 at y = -15 mm, port 2 at "
                 "y = +15 mm; drive port 1. Band 1 to 10 GHz.",
        "checks": [
            _c("notch", {"rel": 0.02}, measure="min_ghz", out="2", inp="1", f_lo=3.0, f_hi=8.0),
            _c("passband", {"abs": 0.5}, measure="s_db", out="2", inp="1", f=1.5),
        ],
        "questions": [
            _q("At which frequency between 3 and 8 GHz is S21 lowest?", "GHz", {"rel": 0.01},
               measure="min_ghz", out="2", inp="1", f_lo=3.0, f_hi=8.0),
            _q("What is S21 at 2 GHz?", "dB", {"abs": 0.1}, measure="s_db", out="2", inp="1",
               f=2.0),
        ],
        "tune": {"text": "Change the length of the stub so that the notch of S21 is at "
                         "5.00 GHz.",
                 "measure": {"measure": "min_ghz", "out": "2", "inp": "1", "f_lo": 3.0,
                             "f_hi": 8.0},
                 "target": 5.0, "tolerance": {"rel": 0.005}},
    },
    {
        "id": "coupled_lines", "family": "interconnect", "reference": coupled_lines,
        "goal": "I want the coupling between two parallel microstrip lines.",
        "facts": "Board: relative permittivity 2.2, 0.794 mm thick, 20 mm along x and 12 mm "
                 "along y, centred at the origin. " + GROUND + " Two lines 2.0 mm wide run "
                 "along y over the whole board with a 0.4 mm gap between them: line a is "
                 "centred at x = -1.2 mm and line b at x = +1.2 mm. Four 50-ohm ports at the "
                 "board edges between the ground and the line ends: port 1 on line a at "
                 "y = -6 mm, port 2 on line a at y = +6 mm, port 3 on line b at y = -6 mm, "
                 "port 4 on line b at y = +6 mm. Drive port 1 only. Band 1 to 10 GHz.",
        "checks": [
            _c("coupling", {"abs": 1.0}, measure="max_db", out="3", inp="1", f_lo=2.0, f_hi=8.0),
            _c("through", {"abs": 0.4}, measure="s_db", out="2", inp="1", f=4.5),
        ],
        "questions": [
            _q("What is the largest S31 between 2 and 8 GHz?", "dB", {"abs": 0.5},
               measure="max_db", out="3", inp="1", f_lo=2.0, f_hi=8.0),
            _q("What is S21 at 4.5 GHz?", "dB", {"abs": 0.1}, measure="s_db", out="2",
               inp="1", f=4.5),
        ],
    },
    {
        "id": "narrow_line", "family": "interconnect", "reference": narrow_line,
        "goal": "I want the reflection of a narrow, high-impedance microstrip line between two "
                "50-ohm ports.",
        "facts": "Board: relative permittivity 2.2, 0.794 mm thick, 20 mm along x and 20 mm "
                 "along y, centred at the origin. " + GROUND + " The line is 0.4 mm wide and "
                 "runs along y at x = 0 over the whole board. A 50-ohm port at each end "
                 "between the ground and the line: port 1 at y = -10 mm, port 2 at "
                 "y = +10 mm; drive port 1. Band 1 to 10 GHz.",
        "checks": [
            _c("reflection", {"abs": 0.25}, measure="max_db", out="1", inp="1", f_lo=2.0,
               f_hi=10.0),
        ],
        "questions": [
            _q("What is the largest S11 between 2 and 10 GHz?", "dB", {"abs": 0.3},
               measure="max_db", out="1", inp="1", f_lo=2.0, f_hi=10.0),
        ],
    },
    {
        "id": "slab", "family": "wave", "reference": slab,
        "goal": "I want the share of the power that a plane wave loses in passing through a "
                "dielectric slab, against frequency.",
        "facts": "The slab is 15 mm thick along z, has relative permittivity 4 and no loss, "
                 "and is unbounded along x and y: use a 10 mm by 10 mm cell with periodic "
                 "boundaries and absorbers along z. The wave travels along +z, polarized "
                 "along x, at normal incidence. Record the flux behind the slab with a monitor "
                 "named transmitted, and the flux thrown back with a monitor named reflected "
                 "placed behind the source. Band 2 to 8 GHz.",
        "checks": [
            _c("first minimum", {"abs": 0.03}, value=slab_transmittance(2.5),
               measure="transmittance", f=2.5),
            _c("full passage", {"abs": 0.03}, value=slab_transmittance(5.0),
               measure="transmittance", f=5.0),
            _c("slope", {"abs": 0.03}, value=slab_transmittance(3.5),
               measure="transmittance", f=3.5),
        ],
        "questions": [
            _q("Which share of the power that reaches the two monitors together passes the "
               "slab at 2.5 GHz, as a number between 0 and 1?", "", {"abs": 0.01},
               measure="transmittance", f=2.5),
            _q("And at 3.5 GHz?", "", {"abs": 0.01}, measure="transmittance", f=3.5),
        ],
    },
]

TASKS += [
    {
        "id": "pifa", "family": "antenna", "reference": pifa,
        "goal": "I want the match and the radiation pattern of a planar inverted-F antenna over "
                "a large ground plane near 2.2 GHz.",
        "facts": "The ground plane is unbounded: use a conducting wall at z = 0. All metal is a "
                 "perfect conductor without thickness. The top plate lies in the plane "
                 "z = 6 mm, from x = 0 to x = 28 mm and from y = -7 mm to y = +7 mm. A shorting "
                 "sheet in the plane x = 0 joins the whole 14 mm edge of the plate to the "
                 "ground, from z = 0 to z = 6 mm. The feed is a flat vertical strip in the "
                 "plane x = 5 mm, 1 mm wide along y and centred at y = 0, from z = 1 mm up to "
                 "the plate; a 50-ohm port fills the 1 mm between the ground and the foot of "
                 "the strip. Band 1.5 to 3.5 GHz, radiation pattern at 2.2 GHz.",
        "checks": [
            _c("resonance", {"rel": 0.02}, measure="dip_ghz", f_lo=1.8, f_hi=3.2),
            _c("match", {"below": -10.0}, measure="dip_db", f_lo=1.8, f_hi=3.2),
            _c("directivity", {"abs": 0.4}, measure="directivity_dbi", f=2.2),
        ],
        "questions": [
            _q("At which frequency is the reflection at the feed lowest?", "GHz", {"rel": 0.005},
               measure="dip_ghz", f_lo=1.8, f_hi=3.2),
            _q("How wide is the band around that frequency in which S11 stays below -10 dB?",
               "MHz", {"rel": 0.08}, measure="bandwidth_mhz", f_lo=1.8, f_hi=3.2),
            _q("What is the directivity at 2.2 GHz?", "dBi", {"abs": 0.1},
               measure="directivity_dbi", f=2.2),
        ],
        "converge": {"measure": {"measure": "dip_ghz", "f_lo": 1.8, "f_hi": 3.2}},
    },
    {
        "id": "yagi", "family": "antenna", "reference": yagi,
        "goal": "I want the directivity and the front-to-back ratio of a three-element Yagi "
                "antenna for 1 GHz.",
        "facts": "The three elements are perfectly conducting rods with a square cross-section "
                 "of 4 mm by 4 mm, parallel to z, with their centres on the x axis, in free "
                 "space. The driven element at x = 0 is 130 mm long from tip to tip and is cut "
                 "by a 4 mm gap at its centre, the origin; a 50-ohm port bridges the gap. The "
                 "reflector is 138 mm long and stands at x = -75 mm; the director is 116 mm "
                 "long and stands at x = +60 mm. Band 0.7 to 1.3 GHz, radiation pattern at "
                 "1 GHz.",
        "checks": [
            _c("forward", {"abs": 0.9}, measure="pattern_dbi", f=1.0, plane="xy", angle_deg=0.0),
            _c("front to back", {"abs": 3.0}, measure="front_to_back_db", f=1.0, plane="xy",
               angle_deg=0.0),
            # a port drawn as a wire in the gap or as a block that fills it: 2 % apart
            _c("resonance", {"rel": 0.03}, measure="dip_ghz", f_lo=0.8, f_hi=1.2),
            _c("match", {"below": -10.0}, measure="dip_db", f_lo=0.8, f_hi=1.2),
        ],
        "questions": [
            _q("What is the directivity towards the director, the +x direction, at 1 GHz?",
               "dBi", {"abs": 0.1}, measure="pattern_dbi", f=1.0, plane="xy", angle_deg=0.0),
            _q("What is the front-to-back ratio at 1 GHz: the directivity towards +x minus "
               "the directivity towards -x?", "dB", {"abs": 0.3}, measure="front_to_back_db",
               f=1.0, plane="xy", angle_deg=0.0),
            _q("What is the real part of the input impedance at 1.0 GHz?", "ohms",
               {"rel": 0.03}, measure="resistance", f=1.0),
            _q("At which frequency is the reflection at the port lowest?", "GHz",
               {"rel": 0.005}, measure="dip_ghz", f_lo=0.8, f_hi=1.2),
        ],
    },
    {
        "id": "bowtie", "family": "antenna", "reference": bowtie,
        "goal": "I want the input impedance of a bow-tie antenna over a wide band and its "
                "radiation pattern at 3 GHz.",
        "facts": "The antenna is cut from a perfectly conducting plate 0.5 mm thick that lies "
                 "in free space between z = -0.25 mm and z = +0.25 mm. Each arm is a trapezoid: "
                 "the right arm has the corners (x, y) = (1, -1), (1, 1), (41, 24.094) and "
                 "(41, -24.094) mm, and the left arm is its mirror image in the plane x = 0. A "
                 "200-ohm port in the plane z = 0 bridges the 2 mm between the two arms at the "
                 "origin; it is 2 mm wide along y. Band 1 to 6 GHz, radiation pattern at 3 GHz.",
        "checks": [
            _c("match", {"abs": 2.6}, measure="max_db", f_lo=2.0, f_hi=6.0),
            _c("resistance", {"rel": 0.3}, measure="resistance", f=3.0),
            _c("directivity", {"abs": 0.4}, measure="directivity_dbi", f=3.0),
        ],
        "questions": [
            _q("What is the largest S11 between 2 and 6 GHz?", "dB", {"abs": 0.3},
               measure="max_db", f_lo=2.0, f_hi=6.0),
            _q("What is the real part of the input impedance at 3 GHz?", "ohms", {"rel": 0.03},
               measure="resistance", f=3.0),
            _q("What is the imaginary part of the input impedance at 4 GHz?", "ohms",
               {"rel": 0.05, "abs": 3.0}, measure="reactance", f=4.0),
            _q("What is the directivity at 3 GHz?", "dBi", {"abs": 0.1},
               measure="directivity_dbi", f=3.0),
        ],
    },
    {
        "id": "patch_pair", "family": "antenna", "reference": patch_pair,
        "goal": "I want the coupling between two probe-fed patch antennas that sit next to each "
                "other on one board.",
        "facts": "Board: FR-4 with relative permittivity 4.4, lossless, 1.6 mm thick, 66 mm "
                 "along x and 110 mm along y, centred at the origin, with its bottom face at "
                 "z = 0. A ground sheet covers the whole bottom face; the board stands in free "
                 "space, with open space on all sides. All metal is a perfect conductor without "
                 "thickness. Two equal patches lie on top of the board, each 37.23 mm along x "
                 "and 28.81 mm along y: patch 1 is centred at (x, y) = (0, -22.5) mm and patch "
                 "2 at (0, +22.5) mm. Each patch has a 50-ohm probe between the ground sheet "
                 "and the patch, 3.72 mm from the centre of the patch towards -y: port 1 at "
                 "(0, -26.22) mm under patch 1 and port 2 at (0, +18.78) mm under patch 2. "
                 "Drive port 1 only. Band 2 to 3 GHz.",
        "checks": [
            _c("resonance", {"rel": 0.025}, measure="dip_ghz", port="1", f_lo=2.05, f_hi=2.9),
            _c("match", {"below": -8.0}, measure="dip_db", port="1", f_lo=2.05, f_hi=2.9),
            _c("coupling", {"abs": 1.5}, measure="max_db", out="2", inp="1", f_lo=2.1, f_hi=2.7),
        ],
        "questions": [
            _q("What is the largest S21 between 2.1 and 2.7 GHz?", "dB", {"abs": 0.3},
               measure="max_db", out="2", inp="1", f_lo=2.1, f_hi=2.7),
            _q("At which frequency is S11 lowest?", "GHz", {"rel": 0.005}, measure="dip_ghz",
               port="1", f_lo=2.05, f_hi=2.9),
            _q("What is S21 at 2.4 GHz?", "dB", {"abs": 0.3}, measure="s_db", out="2", inp="1",
               f=2.4),
        ],
    },
    {
        "id": "dipole_over_ground", "family": "antenna", "reference": dipole_over_ground,
        "goal": "I want the directivity and the input impedance of a horizontal half-wave "
                "dipole a quarter of a wavelength above a large ground plane, near 1 GHz.",
        "facts": "The ground plane is unbounded: use a conducting wall at z = 0. The dipole "
                 "lies along x at the height z = 75 mm. Each arm is a perfectly conducting rod "
                 "with a square cross-section of 4 mm by 4 mm, centred on the line y = 0, "
                 "z = 75 mm; the two arms are separated by a 4 mm gap around x = 0 and the "
                 "dipole is 124 mm long from tip to tip. A 75-ohm port bridges the gap. Band "
                 "0.6 to 1.4 GHz, radiation pattern at 1 GHz.",
        # The input resistance at a fixed frequency is no check: it rises steeply through the
        # resonance, and the few percent that the resonance may be off change it by 20 %.
        "checks": [
            _c("resonance", {"rel": 0.06}, measure="dip_ghz", f_lo=0.8, f_hi=1.2),
            _c("match", {"below": -15.0}, measure="dip_db", f_lo=0.8, f_hi=1.2),
            _c("directivity", {"abs": 0.3}, measure="directivity_dbi", f=1.0),
            _c("beam", {"abs": 3.0}, measure="beamwidth_deg", f=1.0, plane="xz"),
        ],
        "questions": [
            _q("What is the directivity at 1 GHz?", "dBi", {"abs": 0.1},
               measure="directivity_dbi", f=1.0),
            _q("What is the real part of the input impedance at 1.0 GHz?", "ohms",
               {"rel": 0.03}, measure="resistance", f=1.0),
            _q("What is the half-power beamwidth in the xz plane at 1 GHz?", "degrees",
               {"abs": 1.5}, measure="beamwidth_deg", f=1.0, plane="xz"),
            _q("At which frequency is the reflection at the port lowest?", "GHz",
               {"rel": 0.005}, measure="dip_ghz", f_lo=0.8, f_hi=1.2),
        ],
    },
    {
        "id": "via", "family": "interconnect", "reference": via,
        "goal": "I want the reflection and the transmission of a microstrip line that changes "
                "to the other side of its ground plane through a via.",
        "facts": "Two boards lie back to back with the ground plane between them at z = 0: "
                 "each has relative permittivity 2.2, is 0.794 mm thick, lossless, 20 mm along "
                 "x and 30 mm along y, centred at the origin; the upper board is above the "
                 "ground plane and the lower board below it, with open space on all sides. All "
                 "metal is a perfect conductor; the sheets have no thickness. The ground plane "
                 "covers the whole board except for a square opening, 1.8 mm on a side, "
                 "centred at the origin. The via is a square post, 0.6 mm on a side, along z "
                 "through that opening, from z = -0.794 mm to z = +0.794 mm, centred at the "
                 "origin. A line 2.413 mm wide and centred at x = 0 lies on top of the upper "
                 "board (z = +0.794 mm) from the board edge at y = -15 mm to y = +1.2065 mm. A "
                 "line of the same width lies under the lower board (z = -0.794 mm) from "
                 "y = -1.2065 mm to the board edge at y = +15 mm. The via joins the two lines. "
                 "Port 1 with 50 ohms at y = -15 mm between the ground plane and the upper "
                 "line, port 2 with 50 ohms at y = +15 mm between the ground plane and the "
                 "lower line; drive port 1. Band 1 to 20 GHz.",
        # The reflection of the via is small and moves with the grid around the post: between
        # cells of 0.3 and of 0.075 mm S11 at 10 GHz goes from -12.4 to -14.1 dB, while S21
        # stays within 0.1 dB. The transmission is compared with the reference run, the
        # reflection with a bound.
        "checks": [
            _c("through", {"abs": 0.3}, measure="s_db", out="2", inp="1", f=10.0),
            _c("high band", {"abs": 0.5}, measure="s_db", out="2", inp="1", f=15.0),
            _c("reflection", {"below": -10.0}, measure="s_db", out="1", inp="1", f=10.0),
            _c("low band", {"below": -15.0}, measure="s_db", out="1", inp="1", f=5.0),
        ],
        "questions": [
            _q("What is S11 at 10 GHz?", "dB", {"abs": 0.2}, measure="s_db", out="1", inp="1",
               f=10.0),
            _q("What is S21 at 10 GHz?", "dB", {"abs": 0.1}, measure="s_db", out="2", inp="1",
               f=10.0),
            _q("What is the largest S11 between 1 and 10 GHz?", "dB", {"abs": 0.3},
               measure="max_db", out="1", inp="1", f_lo=1.0, f_hi=10.0),
        ],
    },
    {
        "id": "transformer", "family": "interconnect", "reference": _finer(transformer, 2),
        "goal": "I want to see how well a quarter-wave section matches a 50-ohm microstrip "
                "line to a 100-ohm line.",
        "facts": "Board: relative permittivity 2.2, 0.794 mm thick, 30 mm along x and 35.1 mm "
                 "along y, centred at the origin. " + GROUND + " Three strips follow one "
                 "another along y, all centred at x = 0: the 50-ohm line, 2.413 mm wide, from "
                 "the board edge at y = -17.55 mm to y = -5.55 mm; the matching section, "
                 "1.40 mm wide, from y = -5.55 mm to y = +5.55 mm; and the 100-ohm line, "
                 "0.71 mm wide, from y = +5.55 mm to the board edge at y = +17.55 mm. Port 1 "
                 "with 50 ohms at y = -17.55 mm and port 2 with 100 ohms at y = +17.55 mm, "
                 "each between the ground and the end of its line; drive port 1. Band 1 to "
                 "9 GHz.",
        # the frequency of the lowest reflection is no check: that dip is 30 dB deep, and
        # reflections of a few hundredths at the ports move it by several percent
        "checks": [
            _c("match", {"below": -20.0}, measure="max_db", out="1", inp="1", f_lo=4.5,
               f_hi=5.5),
            # the crossing moves 1.6 % for each hundredth of reflection: a level, not a resonance
            _c("band edge", {"rel": 0.06}, measure="cross_ghz", out="1", inp="1",
               level_db=-20.0, rising=True, f_lo=4.6, f_hi=9.0),
            _c("low end", {"abs": 0.7}, measure="s_db", out="1", inp="1", f=1.5),
        ],
        "questions": [
            _q("At which frequency between 3 and 7 GHz is S11 lowest?", "GHz", {"rel": 0.005},
               measure="dip_ghz", port="1", f_lo=3.0, f_hi=7.0),
            _q("How wide is the band around that frequency in which S11 stays below -20 dB?",
               "MHz", {"rel": 0.05}, measure="bandwidth_mhz", port="1", f_lo=3.0, f_hi=7.0,
               level_db=-20.0),
            _q("What is S11 at 2 GHz?", "dB", {"abs": 0.2}, measure="s_db", out="1", inp="1",
               f=2.0),
        ],
        "converge": {"measure": {"measure": "dip_ghz", "port": "1", "f_lo": 3.0, "f_hi": 7.0}},
    },
    {
        "id": "stepped_lowpass", "family": "interconnect",
        "reference": _finer(stepped_lowpass, 2),
        "goal": "I want S21 and S11 of a stepped-impedance microstrip low-pass filter.",
        "facts": "Board: relative permittivity 2.2, 0.794 mm thick, 30 mm along x and 37.5 mm "
                 "along y, centred at the origin. " + GROUND + " Seven strips follow one "
                 "another along y without gaps, all centred at x = 0. From the board edge at "
                 "y = -18.75 mm to y = -10.75 mm: a feed line 2.413 mm wide. From -10.75 to "
                 "-9.25 mm: a pad 8 mm wide. From -9.25 to -2.75 mm: a thin line 0.5 mm wide. "
                 "From -2.75 to +2.75 mm: a pad 8 mm wide. From +2.75 to +9.25 mm: a thin line "
                 "0.5 mm wide. From +9.25 to +10.75 mm: a pad 8 mm wide. From +10.75 mm to the "
                 "board edge at y = +18.75 mm: a feed line 2.413 mm wide. A 50-ohm port at the "
                 "board end of each feed line between the ground and the line: port 1 at "
                 "y = -18.75 mm, port 2 at y = +18.75 mm; drive port 1. Band 1 to 12 GHz.",
        "checks": [
            _c("cutoff", {"rel": 0.04}, measure="cross_ghz", out="2", inp="1", level_db=-3.0,
               f_lo=1.0, f_hi=9.0),
            _c("rejection", {"abs": 3.0}, measure="s_db", out="2", inp="1", f=8.0),
            _c("passband", {"below": -8.0}, measure="max_db", out="1", inp="1", f_lo=1.0,
               f_hi=3.0),
        ],
        "questions": [
            _q("At which frequency does S21 first fall below -3 dB?", "GHz", {"rel": 0.01},
               measure="cross_ghz", out="2", inp="1", level_db=-3.0, f_lo=1.0, f_hi=9.0),
            _q("At which frequency does S21 first fall below -20 dB?", "GHz", {"rel": 0.01},
               measure="cross_ghz", out="2", inp="1", level_db=-20.0, f_lo=1.0, f_hi=12.0),
            _q("What is the largest S11 between 1 and 3 GHz?", "dB", {"abs": 0.3},
               measure="max_db", out="1", inp="1", f_lo=1.0, f_hi=3.0),
        ],
        "tune": {"text": "Change the lengths of the pads and of the thin lines so that S21 "
                         "falls through -3 dB at 3.00 GHz.",
                 "measure": {"measure": "cross_ghz", "out": "2", "inp": "1", "level_db": -3.0,
                             "f_lo": 1.0, "f_hi": 9.0},
                 "target": 3.0, "tolerance": {"rel": 0.02}},
    },
    {
        "id": "resonator", "family": "interconnect", "reference": resonator,
        "goal": "I want the resonance of a half-wave microstrip resonator that is coupled to "
                "its two feed lines through narrow gaps.",
        "facts": "Board: relative permittivity 2.2, 0.794 mm thick, 24 mm along x and 40 mm "
                 "along y, centred at the origin. " + GROUND + " All strips are 2.413 mm wide "
                 "and centred at x = 0. The resonator is 20 mm long, from y = -10 mm to "
                 "y = +10 mm. Feed line 1 runs from the board edge at y = -20 mm to "
                 "y = -10.2 mm and feed line 2 from y = +10.2 mm to the board edge at "
                 "y = +20 mm, so a gap of 0.2 mm separates each feed line from the resonator. "
                 "A 50-ohm port at the board end of each feed line between the ground and the "
                 "line: port 1 at y = -20 mm, port 2 at y = +20 mm; drive port 1. Band 4 to "
                 "7 GHz with 301 frequency points.",
        "checks": [
            _c("peak", {"rel": 0.02}, measure="max_ghz", out="2", inp="1", f_lo=4.5, f_hi=6.5),
            _c("level", {"abs": 2.5}, measure="peak_db", out="2", inp="1", f_lo=4.5, f_hi=6.5),
        ],
        "questions": [
            _q("At which frequency between 4.5 and 6.5 GHz is S21 highest?", "GHz",
               {"rel": 0.003}, measure="max_ghz", out="2", inp="1", f_lo=4.5, f_hi=6.5),
            _q("How high is S21 at that peak?", "dB", {"abs": 0.3}, measure="peak_db", out="2",
               inp="1", f_lo=4.5, f_hi=6.5),
            _q("How wide is the band around that peak in which S21 stays within 3 dB of its "
               "value at the peak?", "MHz", {"rel": 0.08}, measure="peak_width_mhz", out="2",
               inp="1", f_lo=4.5, f_hi=6.5),
        ],
        "tune": {"text": "Change the length of the resonator, keeping the two gaps at 0.2 mm, "
                         "so that the peak of S21 is at 5.00 GHz.",
                 "measure": {"measure": "max_ghz", "out": "2", "inp": "1", "f_lo": 4.5,
                             "f_hi": 6.5},
                 "target": 5.0, "tolerance": {"rel": 0.005}},
    },
    {
        "id": "tee", "family": "interconnect", "reference": tee,
        "goal": "I want the power split of a microstrip T-junction between three 50-ohm ports.",
        "facts": "Board: relative permittivity 2.2, 0.794 mm thick, 40 mm along x and 30 mm "
                 "along y, centred at the origin. " + GROUND + " All lines are 2.413 mm wide. "
                 "The bar runs along x over the whole board, centred at y = 5 mm. The stem "
                 "runs along y, centred at x = 0, from the board edge at y = -15 mm to the "
                 "bar. Three 50-ohm ports at the board edges between the ground and the line "
                 "ends: port 1 at the end of the stem (x = 0, y = -15 mm), port 2 at the left "
                 "end of the bar (x = -20 mm, y = 5 mm) and port 3 at its right end "
                 "(x = +20 mm, y = 5 mm). Drive port 1 only. Band 1 to 8 GHz.",
        "checks": [
            _c("left", {"abs": 0.3}, measure="s_db", out="2", inp="1", f=2.0),
            _c("right", {"abs": 0.3}, measure="s_db", out="3", inp="1", f=2.0),
            _c("reflection", {"abs": 0.7}, measure="s_db", out="1", inp="1", f=2.0),
        ],
        "questions": [
            _q("What is S21 at 2 GHz?", "dB", {"abs": 0.1}, measure="s_db", out="2", inp="1",
               f=2.0),
            _q("What is S11 at 2 GHz?", "dB", {"abs": 0.2}, measure="s_db", out="1", inp="1",
               f=2.0),
            _q("What is S31 at 6 GHz?", "dB", {"abs": 0.1}, measure="s_db", out="3", inp="1",
               f=6.0),
        ],
    },
    {
        "id": "lossy_line", "family": "interconnect", "reference": lossy_line,
        "goal": "I want the insertion loss of a 60 mm microstrip trace on FR-4 with the loss of "
                "the dielectric included.",
        "facts": "Board: FR-4 with relative permittivity 4.4 and loss tangent 0.02, 1.6 mm "
                 "thick, 30 mm along x and 60 mm along y, centred at the origin. The ground "
                 "plane covers the whole bottom of the board (a conducting wall at z = 0), and "
                 "the metal has no thickness and is a perfect conductor. The trace is 3.06 mm "
                 "wide and runs along y at x = 0 over the whole 60 mm. A 50-ohm port at each "
                 "end between the ground and the trace: port 1 at y = -30 mm, port 2 at "
                 "y = +30 mm; drive port 1. Band 1 to 9 GHz.",
        "checks": [
            _c("loss", {"abs": 0.15}, measure="s_db", out="2", inp="1", f=5.0),
            _c("match", {"below": -18.0}, measure="max_db", out="1", inp="1", f_lo=1.0,
               f_hi=9.0),
        ],
        "questions": [
            _q("What is S21 at 5 GHz?", "dB", {"abs": 0.05}, measure="s_db", out="2", inp="1",
               f=5.0),
            _q("What is S21 at 8 GHz?", "dB", {"abs": 0.05}, measure="s_db", out="2", inp="1",
               f=8.0),
            _q("What is the largest S11 over the whole band?", "dB", {"abs": 0.5},
               measure="max_db", out="1", inp="1", f_lo=1.0, f_hi=9.0),
        ],
    },
    {
        "id": "bragg", "family": "wave", "reference": bragg,
        "goal": "I want the transmission of a plane wave through a stack of five dielectric "
                "layers that reflects a band of frequencies.",
        "facts": "Five lossless layers follow one another along z, starting at z = 0: 5 mm "
                 "with relative permittivity 9, 10 mm with 2.25, 5 mm with 9, 10 mm with 2.25 "
                 "and 5 mm with 9, so the stack ends at z = 35 mm. It is unbounded along x and "
                 "y: use a 10 mm by 10 mm cell with periodic boundaries and absorbers along z. "
                 "The wave travels along +z, polarized along x, at normal incidence. Record "
                 "the flux behind the stack with a monitor named transmitted, and the flux "
                 "thrown back with a monitor named reflected placed behind the source. Band 2 "
                 "to 8 GHz.",
        "checks": [
            _c("stop band", {"abs": 0.03}, value=layers(5.0, BRAGG)[1], measure="transmittance",
               f=5.0),
            _c("band edge", {"abs": 0.04}, value=layers(3.6, BRAGG)[1], measure="transmittance",
               f=3.6),
            _c("pass band", {"abs": 0.03}, value=layers(2.5, BRAGG)[1], measure="transmittance",
               f=2.5),
        ],
        "questions": [
            _q("Which share of the power that reaches the two monitors together passes the "
               "stack at 5 GHz, as a number between 0 and 1?", "", {"abs": 0.005},
               measure="transmittance", f=5.0),
            _q("And at 2.5 GHz?", "", {"abs": 0.01}, measure="transmittance", f=2.5),
            _q("And at 3.6 GHz?", "", {"abs": 0.01}, measure="transmittance", f=3.6),
        ],
    },
    {
        "id": "fss", "family": "wave", "reference": _finer(fss, 3),
        "goal": "I want the frequency at which a periodic array of short metal strips blocks a "
                "plane wave.",
        "facts": "The array is periodic along x and y: one cell is 24 mm along x and 12 mm "
                 "along y and holds one perfectly conducting strip without thickness in the "
                 "plane z = 0, 20 mm long along x and 2 mm wide along y, centred in the cell. "
                 "Use periodic boundaries along x and y and absorbers along z. The wave "
                 "travels along +z, polarized along x, at normal incidence. Record the flux "
                 "behind the array with a monitor named transmitted, and the flux thrown back "
                 "with a monitor named reflected placed behind the source. Band 3 to 10 GHz.",
        "checks": [
            _c("stop", {"rel": 0.03}, measure="stop_ghz", f_lo=4.0, f_hi=9.5),
            _c("below", {"abs": 0.04}, measure="transmittance", f=4.0),
            _c("slope", {"abs": 0.07}, measure="transmittance", f=6.0),
        ],
        "questions": [
            _q("Which share of the power that reaches the two monitors together passes the "
               "array at 6 GHz, as a number between 0 and 1?", "", {"abs": 0.01},
               measure="transmittance", f=6.0),
            _q("At which frequency between 4 and 9.5 GHz is that share lowest?", "GHz",
               {"rel": 0.015}, measure="stop_ghz", f_lo=4.0, f_hi=9.5),
        ],
    },
    {
        "id": "reflector", "family": "wave", "reference": reflector,
        "goal": "I want the radiation pattern of a small dipole in front of a square metal "
                "plate at 1 GHz.",
        "facts": "The plate is a perfectly conducting sheet without thickness in the plane "
                 "z = 0, 300 mm by 300 mm, centred at the origin, in free space. The source is "
                 "an elementary electric dipole (a point source) at (0, 0, 75) mm, polarized "
                 "along x. Band 0.8 to 1.2 GHz, radiation pattern at 1 GHz.",
        "checks": [
            _c("directivity", {"abs": 0.4}, measure="directivity_dbi", f=1.0),
            _c("front to back", {"abs": 3.0}, measure="front_to_back_db", f=1.0, plane="xz",
               angle_deg=0.0),
            _c("across", {"abs": 5.0}, measure="beamwidth_deg", f=1.0, plane="yz"),
            _c("along", {"abs": 4.0}, measure="beamwidth_deg", f=1.0, plane="xz"),
        ],
        "questions": [
            _q("What is the directivity at 1 GHz?", "dBi", {"abs": 0.1},
               measure="directivity_dbi", f=1.0),
            _q("What is the front-to-back ratio at 1 GHz: the directivity towards +z minus "
               "the directivity towards -z?", "dB", {"abs": 0.3}, measure="front_to_back_db",
               f=1.0, plane="xz", angle_deg=0.0),
            _q("What is the half-power beamwidth in the yz plane at 1 GHz?", "degrees",
               {"abs": 1.5}, measure="beamwidth_deg", f=1.0, plane="yz"),
        ],
    },
    {
        "id": "absorber", "family": "wave", "reference": absorber,
        "goal": "I want the share of a plane wave that a thin resistive sheet in front of a "
                "metal wall absorbs, against frequency.",
        "facts": "The metal wall is the plane z = 0: use a conducting wall there. The sheet is "
                 "0.5 mm thick, has relative permittivity 1 and the conductivity 5.305 S/m (a "
                 "sheet resistance of 377 ohms per square), and is centred at z = -15 mm. Wall "
                 "and sheet are unbounded along x and y: use a 10 mm by 10 mm cell with "
                 "periodic boundaries. The wave comes from the -z side and travels along +z, "
                 "polarized along x, at normal incidence; put the source at z = -60 mm and an "
                 "absorber at the -z end of the domain. Record the net flux towards the wall "
                 "with a monitor named absorbed at z = -35 mm, between the source and the "
                 "sheet, and the flux thrown back with a monitor named reflected at "
                 "z = -70 mm, behind the source. Band 2 to 8 GHz.",
        "checks": [
            _c("full", {"abs": 0.03}, value=1 - layers(5.0, SCREEN, True)[0],
               measure="transmittance", f=5.0, through="absorbed", back="reflected"),
            _c("low", {"abs": 0.03}, value=1 - layers(2.5, SCREEN, True)[0],
               measure="transmittance", f=2.5, through="absorbed", back="reflected"),
            _c("high", {"abs": 0.03}, value=1 - layers(8.0, SCREEN, True)[0],
               measure="transmittance", f=8.0, through="absorbed", back="reflected"),
        ],
        "questions": [
            _q("Which share of the incident power is absorbed at 2.5 GHz: the flux through "
               "the monitor absorbed over the sum of the fluxes through the two monitors, as "
               "a number between 0 and 1?", "", {"abs": 0.01}, measure="transmittance", f=2.5,
               through="absorbed", back="reflected"),
            _q("And at 8 GHz?", "", {"abs": 0.01}, measure="transmittance", f=8.0,
               through="absorbed", back="reflected"),
        ],
    },
    {
        "id": "cavity", "family": "waveguide", "reference": _finer(cavity, 2),
        "goal": "I want the two lowest resonances of a dielectric-filled rectangular metal "
                "cavity, as they show in the transmission between two small probes.",
        "facts": "The cavity is a closed metal box from x = 0 to 40 mm, from y = 0 to 20 mm "
                 "and from z = 0 to 30 mm: use conducting walls on all six sides. It is filled "
                 "with a dielectric of relative permittivity 2.2 and loss tangent 0.01. Two "
                 "probes stand on the wall y = 0 at x = 20 mm: probe 1 at z = 8 mm and probe 2 "
                 "at z = 22 mm. Each probe is a flat perfectly conducting strip without "
                 "thickness, 1 mm wide along x, that runs along y from y = 1 mm to y = 3 mm; a "
                 "50-ohm port fills the 1 mm between the wall and the foot of the strip. Port "
                 "1 is at probe 1 and port 2 at probe 2; drive port 1. Band 3 to 8 GHz with "
                 "501 frequency points.",
        "checks": [
            _c("first mode", {"rel": 0.02}, value=cavity_frequency(1, 1), measure="max_ghz",
               out="2", inp="1", f_lo=3.7, f_hi=4.7),
            _c("second mode", {"rel": 0.02}, value=cavity_frequency(1, 2), measure="max_ghz",
               out="2", inp="1", f_lo=6.8, f_hi=7.6),
            _c("level", {"abs": 4.5}, measure="peak_db", out="2", inp="1", f_lo=3.7, f_hi=4.7),
        ],
        "questions": [
            _q("At which frequency between 3.7 and 4.7 GHz is S21 highest?", "GHz",
               {"rel": 0.002}, measure="max_ghz", out="2", inp="1", f_lo=3.7, f_hi=4.7),
            _q("At which frequency between 6.8 and 7.6 GHz is S21 highest?", "GHz",
               {"rel": 0.002}, measure="max_ghz", out="2", inp="1", f_lo=6.8, f_hi=7.6),
            _q("How wide is the band around the first of these peaks in which S21 stays "
               "within 3 dB of its value at the peak?", "MHz", {"rel": 0.08},
               measure="peak_width_mhz", out="2", inp="1", f_lo=3.7, f_hi=4.7),
        ],
    },
    {
        "id": "waveguide", "family": "waveguide", "reference": waveguide,
        "goal": "I want to see the cut-off of a rectangular waveguide in the transmission "
                "between two probes.",
        "facts": "The waveguide is an air-filled metal tube along z with the cross-section "
                 "from x = 0 to 22.86 mm and from y = 0 to 10.16 mm; it is 240 mm long, from "
                 "z = -120 mm to z = +120 mm. Use conducting walls on its four sides and "
                 "absorbers at both ends. Two probes stand on the wall y = 0 at x = 11.43 mm: "
                 "probe 1 at z = -60 mm and probe 2 at z = +60 mm. Each probe is a flat "
                 "perfectly conducting strip without thickness, 1 mm wide along x, that runs "
                 "along y from y = 1 mm to y = 6.5 mm; a 50-ohm port fills the 1 mm between "
                 "the wall and the foot of the strip. Port 1 is at probe 1 and port 2 at "
                 "probe 2; drive port 1. Band 5 to 12 GHz.",
        "checks": [
            _c("onset", {"rel": 0.02}, measure="cross_ghz", out="2", inp="1", level_db=-20.0,
               rising=True, f_lo=5.0, f_hi=8.0),
            _c("below cut-off", {"below": -40.0}, measure="s_db", out="2", inp="1", f=5.5),
            _c("through", {"abs": 1.0}, measure="s_db", out="2", inp="1", f=10.0),
        ],
        "questions": [
            _q("At which frequency does S21 first rise above -20 dB?", "GHz", {"rel": 0.005},
               measure="cross_ghz", out="2", inp="1", level_db=-20.0, rising=True, f_lo=5.0,
               f_hi=8.0),
            _q("What is S21 at 10 GHz?", "dB", {"abs": 0.2}, measure="s_db", out="2", inp="1",
               f=10.0),
            _q("What is S11 at 10 GHz?", "dB", {"abs": 0.2}, measure="s_db", out="1", inp="1",
               f=10.0),
        ],
    },
    {
        "id": "round_cavity", "family": "waveguide", "reference": round_cavity,
        "goal": "I want the two lowest resonances of a dielectric-filled cylindrical metal "
                "cavity, as they show in the transmission between two small probes.",
        "facts": "The cavity is a cylinder of radius 25 mm with its axis on the z axis, from "
                 "z = 0 to z = 15 mm, cut into solid metal: all its walls are perfect "
                 "conductors. It is filled with a dielectric of relative permittivity 2.2 and "
                 "loss tangent 0.01. Two probes stand on the bottom z = 0: probe 1 at "
                 "(x, y) = (-10, 0) mm and probe 2 at (+10, 0) mm. Each probe is a flat "
                 "perfectly conducting strip without thickness, 1 mm wide along y, that runs "
                 "along z from z = 1 mm to z = 3 mm; a 50-ohm port fills the 1 mm between the "
                 "bottom and the foot of the strip. Port 1 is at probe 1 and port 2 at probe "
                 "2; drive port 1. Band 2 to 6 GHz with 401 frequency points.",
        "checks": [
            _c("first mode", {"rel": 0.03}, value=round_cavity_frequency(2.404826),
               measure="max_ghz", out="2", inp="1", f_lo=2.7, f_hi=3.5),
            _c("second mode", {"rel": 0.03}, value=round_cavity_frequency(3.831706),
               measure="max_ghz", out="2", inp="1", f_lo=4.5, f_hi=5.4),
        ],
        "questions": [
            _q("At which frequency between 2.7 and 3.5 GHz is S21 highest?", "GHz",
               {"rel": 0.002}, measure="max_ghz", out="2", inp="1", f_lo=2.7, f_hi=3.5),
            _q("At which frequency between 4.5 and 5.4 GHz is S21 highest?", "GHz",
               {"rel": 0.002}, measure="max_ghz", out="2", inp="1", f_lo=4.5, f_hi=5.4),
            _q("How high is S21 at the first of these peaks?", "dB", {"abs": 0.3},
               measure="peak_db", out="2", inp="1", f_lo=2.7, f_hi=3.5),
        ],
        "converge": {"measure": {"measure": "max_ghz", "out": "2", "inp": "1", "f_lo": 2.7,
                                 "f_hi": 3.5},
                     "what": "the frequency of the first peak of S21"},
    },
    {
        "id": "launcher", "family": "waveguide", "reference": launcher,
        "goal": "I want the match of a probe that feeds a rectangular waveguide closed at one "
                "end.",
        "facts": "The waveguide is an air-filled metal tube along z with the cross-section "
                 "from x = 0 to 22.86 mm and from y = 0 to 10.16 mm. A metal wall closes it at "
                 "z = 0 and it runs on without end towards +z: use conducting walls on the "
                 "four sides and at z = 0, and an absorber at z = 60 mm. The probe stands on "
                 "the wall y = 0 at x = 11.43 mm, 6 mm in front of the back wall (z = 6 mm): a "
                 "flat perfectly conducting strip without thickness, 1 mm wide along x, that "
                 "runs along y from y = 1 mm to y = 7 mm; a 50-ohm port fills the 1 mm between "
                 "the wall and the foot of the strip. Band 7 to 13 GHz.",
        # The frequency of the lowest reflection is no check: the dip is 30 dB deep, half a
        # millimetre of probe moves it by 11 %, and it comes out between 8.4 and 8.7 GHz on
        # grids from 20 to 120 cells per wavelength. The levels beside it move by 1 dB.
        "checks": [
            _c("match", {"below": -15.0}, measure="dip_db", f_lo=7.5, f_hi=12.5),
            _c("upper band", {"abs": 1.5}, measure="s_db", f=10.0),
            _c("band end", {"abs": 1.0}, measure="s_db", f=12.0),
        ],
        "questions": [
            _q("At which frequency is the reflection at the port lowest?", "GHz",
               {"rel": 0.005}, measure="dip_ghz", f_lo=7.5, f_hi=12.5),
            _q("What is S11 at 10 GHz?", "dB", {"abs": 0.2}, measure="s_db", f=10.0),
            _q("What is the real part of the input impedance at 9 GHz?", "ohms",
               {"rel": 0.03}, measure="resistance", f=9.0),
        ],
        "tune": {"text": "Change the length of the probe so that the lowest reflection is at "
                         "10.0 GHz.",
                 "measure": {"measure": "dip_ghz", "f_lo": 7.5, "f_hi": 12.5},
                 "target": 10.0, "tolerance": {"rel": 0.01}},
    },
]

#: Where the reference runs end: the level they ended at when the stored values were made. Written
#: out, so that another default of the format does not change them.
END = 1e-6


def _ended(reference):
    def made(**kwargs):
        d = reference(**kwargs)
        return {**d, "run": {"shutoff": END, **d.get("run", {})}}

    return made


for _task in TASKS:
    _task["reference"] = _ended(_task["reference"])

BY_ID = {t["id"]: t for t in TASKS}
