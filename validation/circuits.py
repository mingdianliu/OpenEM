# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Simulation descriptions of the planar circuits used for validation, in millimetres.

The three circuits of Sheen, Ali, Abouzahra and Kong, "Application of the three-dimensional
finite-difference time-domain method to the analysis of planar microstrip circuits", IEEE Trans.
Microwave Theory Tech. 38, 849-857 (1990), all on 0.794 mm of permittivity 2.2:

- the line-fed patch antenna is :func:`openem.antennas.line_fed_patch`;
- :func:`lowpass_filter`, a wide patch between two offset 50 ohm lines;
- :func:`branch_coupler`, a branch-line coupler centred near 6.5 GHz.

two transmission lines: :func:`microstrip_line`, whose characteristic impedance and effective
permittivity are compared with the closed forms of Hammerstad and Jensen, and
:func:`coupled_microstrip`, two lines side by side, whose even- and odd-mode quantities are
compared with the closed forms of Kirschning and Jansen and with a static solution;

and :func:`via_transition`, a line that changes sides of its ground plane through a via.

In every description but the last the ground plane is the conducting wall under the board. Each
line ends in a lumped port between the ground plane and the strip, and the board reaches into
the absorber on the open sides so that it acts as an unbounded board.
"""

from __future__ import annotations

import math

SHEEN_BOARD = {"permittivity": 2.2, "thickness": 0.794}
BIG = 1000.0          # mm; larger than any domain here, for a board that fills it


def _mesh(cells_w: int, cells_h: int, strips: list, cells_per_wavelength: int = 20,
          edge_correction: bool = True, gap_cells: int | None = None) -> dict:
    least = {"board": [0, 0, cells_h]}
    for name, axis in strips:
        least[name] = [cells_w if a == axis else 0 for a in "xyz"]
    out = {"cells_per_wavelength": cells_per_wavelength, "min_cells": least,
           "edge_correction": edge_correction}
    if gap_cells is not None:
        out["gap_cells"] = gap_cells
    return out


def lowpass_filter(cells_w: int = 6, cells_h: int = 3, lead: float = 10.0,
                   edge_correction: bool = True, points: int = 381) -> dict:
    """The low-pass filter of Sheen et al.: a 20.32 x 2.54 mm patch, with a 2.413 mm line
    entering 5.65 mm from one end on one side and leaving 5.65 mm from the other end on the
    other side. ``lead`` is the length of each line from the patch to its port."""
    h = SHEEN_BOARD["thickness"]
    w, lp, wp, off = 2.413, 20.32, 2.54, 5.65
    x1 = -lp / 2 + off + w / 2            # centre of the line of port 1
    y_end = wp / 2 + lead
    return {
        "title": "Low-pass filter (Sheen et al. 1990)",
        "unit": "mm",
        "frequency": {"min": 0.5, "max": 20, "unit": "GHz", "points": points},
        "materials": {"duroid": {"permittivity": SHEEN_BOARD["permittivity"]}},
        "objects": [
            {"name": "board", "shape": "box", "center": [0, 0, h / 2], "size": [BIG, BIG, h],
             "material": "duroid"},
            {"name": "patch", "shape": "box", "center": [0, 0, h], "size": [lp, wp, 0],
             "material": "pec"},
            {"name": "line1", "shape": "box", "center": [x1, -(wp / 2 + lead / 2), h],
             "size": [w, lead, 0], "material": "pec"},
            {"name": "line2", "shape": "box", "center": [-x1, wp / 2 + lead / 2, h],
             "size": [w, lead, 0], "material": "pec"},
        ],
        "ports": [
            {"name": "1", "center": [x1, -y_end, h / 2], "size": [w, 0, h],
             "voltage_axis": "z", "impedance": 50},
            {"name": "2", "center": [-x1, y_end, h / 2], "size": [w, 0, h],
             "voltage_axis": "z", "impedance": 50},
        ],
        "drive": "all",
        "domain": {"center": [0, 0, 6 * h], "size": [lp + 16, 2 * y_end + 12, 12 * h]},
        "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]},
        "mesh": _mesh(cells_w, cells_h, [("line1", "x"), ("line2", "x"), ("patch", "y")],
                      edge_correction=edge_correction),
    }


def branch_coupler(cells_w: int = 6, cells_h: int = 3, lead: float = 10.0,
                   edge_correction: bool = True, points: int = 201) -> dict:
    """The branch-line coupler of Sheen et al.: two 2.413 mm (50 ohm) lines 9.75 mm apart,
    centre to centre, joined by two 3.96 mm (35 ohm) lines that are also 9.75 mm apart.

    Ports: 1 is driven; 2 is at the other end of the 50 ohm branch that leaves port 1 (the
    isolated port); 3 is diagonally opposite and 4 is at the other end of the 35 ohm line of
    port 1 (the two outputs, 3 dB each and 90 degrees apart).
    """
    h = SHEEN_BOARD["thickness"]
    w50, w35, pitch = 2.413, 3.96, 9.75
    a = pitch / 2
    y_end = a + w35 / 2 + lead
    strips = [
        {"name": "left", "shape": "box", "center": [-a, 0, h], "size": [w50, 2 * y_end, 0],
         "material": "pec"},
        {"name": "right", "shape": "box", "center": [a, 0, h], "size": [w50, 2 * y_end, 0],
         "material": "pec"},
        {"name": "lower", "shape": "box", "center": [0, -a, h], "size": [pitch, w35, 0],
         "material": "pec"},
        {"name": "upper", "shape": "box", "center": [0, a, h], "size": [pitch, w35, 0],
         "material": "pec"},
    ]
    where = {"1": (-a, -y_end), "2": (-a, y_end), "3": (a, y_end), "4": (a, -y_end)}
    return {
        "title": "Branch-line coupler (Sheen et al. 1990)",
        "unit": "mm",
        "frequency": {"min": 1, "max": 11, "unit": "GHz", "points": points},
        "materials": {"duroid": {"permittivity": SHEEN_BOARD["permittivity"]}},
        "objects": [{"name": "board", "shape": "box", "center": [0, 0, h / 2],
                     "size": [BIG, BIG, h], "material": "duroid"}] + strips,
        "ports": [{"name": n, "center": [x, y, h / 2], "size": [w50, 0, h],
                   "voltage_axis": "z", "impedance": 50} for n, (x, y) in where.items()],
        "drive": "1",
        "domain": {"center": [0, 0, 6 * h], "size": [pitch + w50 + 16, 2 * y_end + 12, 12 * h]},
        "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]},
        "mesh": _mesh(cells_w, cells_h, [("left", "x"), ("right", "x"), ("lower", "y"),
                                         ("upper", "y")], edge_correction=edge_correction),
    }


def flux_box(low, high, frequencies, skip=()) -> list:
    """Flux monitors on the faces of the box from ``low`` to ``high``, named ``box_x0`` (the
    face at the low end of x) to ``box_z1``. ``skip`` leaves faces out: ``("z0",)`` for a box
    that stands on a conducting wall."""
    out = []
    for n, axis in enumerate("xyz"):
        for end, position in enumerate((low[n], high[n])):
            if f"{axis}{end}" in skip:
                continue
            center = [0.5 * (a + b) for a, b in zip(low, high)]
            size = [b - a for a, b in zip(low, high)]
            center[n], size[n] = position, 0
            out.append({"name": f"box_{axis}{end}", "type": "flux", "center": center,
                        "size": size, "frequencies": list(frequencies)})
    return out


def microstrip_line(width: float, thickness: float, permittivity: float, length: float = 60.0,
                    loss_tangent: float = 0.0, f_min: float = 1.0, f_max: float = 10.0,
                    cells_w: int = 6, cells_h: int = 3, cells_per_wavelength: int = 20,
                    edge_correction: bool = True, points: int = 91, box: bool = False,
                    conductivity: float = 0.0, lossy: str = "both", foil: float = 0.0,
                    block: int = 0) -> dict:
    """A straight microstrip line along y between two 50 ohm ports.

    The air above the board is 12 board thicknesses high and the board reaches 10 thicknesses
    (and at least 3 strip widths) to either side of the strip before the absorber starts.
    With ``box``, five flux monitors close a box that stands on the ground plane around the
    line and its ports, at every whole GHz of the band (see :func:`flux_box`).
    With ``conductivity`` (S/m) the strip is of that metal, and so is the ground plane: a sheet
    on the conducting wall under the board. ``lossy`` may name one of the two, "strip" or
    "ground", and the other one stays a perfect conductor. With ``foil`` (mm) the metal is a
    foil of that thickness, which is what stops the current at the two rims of the strip.
    With ``block`` the strip is not a sheet but the foil drawn with its thickness: a box
    ``foil`` thick that stands on the board, with that many cells across its thickness.
    """
    h = thickness
    side = max(10 * h, 3 * width)
    material = {"permittivity": permittivity}
    if loss_tangent:
        material["loss_tangent"] = loss_tangent
    metal = {"conductivity": conductivity, **({"thickness": foil} if foil else {})}
    out = {
        "title": f"Microstrip line, w/h = {width / h:.3g}, permittivity {permittivity:g}",
        "unit": "mm",
        "frequency": {"min": f_min, "max": f_max, "unit": "GHz", "points": points},
        "materials": {"substrate": material},
        "objects": [
            {"name": "board", "shape": "box", "center": [0, 0, h / 2], "size": [BIG, BIG, h],
             "material": "substrate"},
            {"name": "strip", "shape": "box", "center": [0, 0, h], "size": [width, length, 0],
             "material": metal if conductivity and lossy != "ground" else "pec"},
        ],
        "ports": [
            {"name": "1", "center": [0, -length / 2, h / 2], "size": [width, 0, h],
             "voltage_axis": "z", "impedance": 50},
            {"name": "2", "center": [0, length / 2, h / 2], "size": [width, 0, h],
             "voltage_axis": "z", "impedance": 50},
        ],
        "drive": "1",
        "domain": {"center": [0, 0, 6.5 * h], "size": [width + 2 * side, length + 2 * side, 13 * h]},
        "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]},
        "mesh": _mesh(cells_w, cells_h, [("strip", "x")], cells_per_wavelength, edge_correction),
    }
    if block:
        strip = out["objects"][1]
        strip["center"][2], strip["size"][2] = h + foil / 2, foil
        out["mesh"]["min_cells"]["strip"][2] = block
    if conductivity and lossy != "strip":
        out["objects"].append({"name": "ground", "shape": "box", "center": [0, 0, 0],
                               "size": [BIG, BIG, 0], "material": metal})
    if box:
        reach = [0.75 * (width / 2 + side), length / 2 + 3.0, 9 * h]
        out["monitors"] = flux_box([-reach[0], -reach[1], 0.0], reach,
                                   range(math.ceil(f_min), math.floor(f_max) + 1), skip=("z0",))
    return out


def coupled_microstrip(width: float, gap: float, thickness: float, permittivity: float,
                       length: float = 40.0, f_min: float = 1.0, f_max: float = 10.0,
                       cells_w: int = 6, cells_h: int = 3, gap_cells: int | None = None,
                       cells_per_wavelength: int = 20, points: int = 91,
                       conductivity: float = 0.0, lossy: str = "both", foil: float = 0.0) -> dict:
    """Two equal microstrip lines side by side along y, ``gap`` apart, between four 50 ohm
    ports: 1 and 2 at the two ends of line a (x < 0), 3 and 4 at the ends of line b, with 1 and
    3 at the same end. Port 1 is driven, so 3 is the near end of the other line and 4 its far
    end.

    The air and the board around the lines are as for :func:`microstrip_line`. ``gap_cells`` is
    the number of cells across the gap (the default of the mesh generator when None).
    ``conductivity``, ``lossy`` and ``foil`` make the two strips and the ground plane of a real
    metal as they do there.
    """
    h = thickness
    side = max(10 * h, 3 * width)
    c = 0.5 * (width + gap)
    metal = {"conductivity": conductivity, **({"thickness": foil} if foil else {})}
    strips = metal if conductivity and lossy != "ground" else "pec"
    ports = [{"name": name, "center": [x, y, h / 2], "size": [width, 0, h], "voltage_axis": "z",
              "impedance": 50}
             for name, x, y in (("1", -c, -length / 2), ("2", -c, length / 2),
                                ("3", c, -length / 2), ("4", c, length / 2))]
    out = {
        "title": f"Coupled microstrip lines, w/h = {width / h:.3g}, s/h = {gap / h:.3g}, "
                 f"permittivity {permittivity:g}",
        "unit": "mm",
        "frequency": {"min": f_min, "max": f_max, "unit": "GHz", "points": points},
        "materials": {"substrate": {"permittivity": permittivity}},
        "objects": [
            {"name": "board", "shape": "box", "center": [0, 0, h / 2], "size": [BIG, BIG, h],
             "material": "substrate"},
            {"name": "a", "shape": "box", "center": [-c, 0, h], "size": [width, length, 0],
             "material": strips},
            {"name": "b", "shape": "box", "center": [c, 0, h], "size": [width, length, 0],
             "material": strips},
        ],
        "ports": ports,
        "drive": "1",
        "domain": {"center": [0, 0, 6.5 * h],
                   "size": [2 * width + gap + 2 * side, length + 2 * side, 13 * h]},
        "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]},
        "mesh": _mesh(cells_w, cells_h, [("a", "x"), ("b", "x")], cells_per_wavelength,
                      gap_cells=gap_cells),
    }
    if conductivity and lossy != "strip":
        out["objects"].append({"name": "ground", "shape": "box", "center": [0, 0, 0],
                               "size": [BIG, BIG, 0], "material": metal})
    return out


def coplanar_line(width: float, gap: float, thickness: float, permittivity: float,
                  side: float = 1.5, length: float = 40.0, f_min: float = 1.0,
                  f_max: float = 10.0, cells_w: int = 6, cells_h: int = 3,
                  gap_cells: int | None = None, cells_per_wavelength: int = 20, points: int = 91,
                  conductivity: float = 0.0, lossy: str = "all", foil: float = 0.0) -> dict:
    """A coplanar line over a ground plane, along y between two 50 ohm ports: a strip between
    two sheets on the same face of the board, ``gap`` away from it. The sheets are ``side``
    wide and end on the two conducting walls of the domain, which join them to the ground plane
    under the board: the strip is one conductor of the line and everything else the other.

    The walls stand where the rows of vias of such a line stand on a board, and for the same
    reason. The sheets, the walls and the ground plane enclose the board as a waveguide does,
    whose first mode runs along the line above c / (2 a sqrt(permittivity)), with ``a`` from
    wall to wall. The ports drive it, it is not matched at the ends of the sheets, and it rings
    for a long time. With 1.5 mm beside gaps of 0.1 to 0.4 mm it starts at 17 to 24 GHz, where
    a pulse for 1 to 10 GHz has little left; with 3 mm it starts at 11.5 to 14 GHz, and what is
    left of it when the run stops shows in the attenuation along the line. For that attenuation
    the run also goes on until the energy has fallen to 1e-10 of its peak: at the default of
    1e-6 the end of the run is seen as a ripple of 0.004 to 0.02 Np/m over the band.

    The ports stand between the ground plane and the two ends of the strip, the sheets are as
    long as the strip, and the air above and the board beyond the ports are as for
    :func:`microstrip_line`. ``gap_cells`` is the number of cells across each gap (the default
    of the mesh generator when None). With ``conductivity`` (S/m) the strip, the sheets and the
    ground plane are of that metal and the two walls stay perfect conductors; ``lossy`` may
    name one of the three, "strip", "sheets" or "ground". With ``foil`` (mm) the metal is a
    foil of that thickness.
    """
    h = thickness
    reach = 0.5 * width + gap
    metal = {"conductivity": conductivity, **({"thickness": foil} if foil else {})}

    def of(part: str):
        return metal if conductivity and lossy in ("all", part) else "pec"

    out = {
        "title": f"Coplanar line over a ground plane, w/h = {width / h:.3g}, "
                 f"s/h = {gap / h:.3g}, permittivity {permittivity:g}",
        "unit": "mm",
        "frequency": {"min": f_min, "max": f_max, "unit": "GHz", "points": points},
        "materials": {"substrate": {"permittivity": permittivity}},
        "objects": [
            {"name": "board", "shape": "box", "center": [0, 0, h / 2], "size": [BIG, BIG, h],
             "material": "substrate"},
            {"name": "strip", "shape": "box", "center": [0, 0, h], "size": [width, length, 0],
             "material": of("strip")},
            {"name": "left", "shape": "box", "center": [-(reach + side), 0, h],
             "size": [2 * side, length, 0], "material": of("sheets")},
            {"name": "right", "shape": "box", "center": [reach + side, 0, h],
             "size": [2 * side, length, 0], "material": of("sheets")},
        ],
        "ports": [
            {"name": "1", "center": [0, -length / 2, h / 2], "size": [width, 0, h],
             "voltage_axis": "z", "impedance": 50},
            {"name": "2", "center": [0, length / 2, h / 2], "size": [width, 0, h],
             "voltage_axis": "z", "impedance": 50},
        ],
        "drive": "1",
        "domain": {"center": [0, 0, 6.5 * h],
                   "size": [2 * (reach + side), length + 2 * max(10 * h, 3 * width), 13 * h]},
        "boundaries": {"x": "pec", "y": "pml", "z": ["pec", "pml"]},
        "mesh": _mesh(cells_w, cells_h, [("strip", "x")], cells_per_wavelength,
                      gap_cells=gap_cells),
        "run": {"shutoff": 1e-10},
    }
    if conductivity and lossy in ("all", "ground"):
        out["objects"].append({"name": "ground", "shape": "box", "center": [0, 0, 0],
                               "size": [BIG, BIG, 0], "material": metal})
    return out


def stripline(width: float, thickness: float, permittivity: float, side: float = 1.0,
              length: float = 40.0, loss_tangent: float = 0.0, f_min: float = 1.0,
              f_max: float = 10.0, cells_w: int = 6, cells_h: int = 6,
              cells_per_wavelength: int = 20, points: int = 91, conductivity: float = 0.0,
              lossy: str = "all", foil: float = 0.0) -> dict:
    """A stripline along y between two 50 ohm ports: a strip in the middle of a board of two
    layers, each ``thickness`` thick, between two ground planes. Two conducting walls ``side``
    beside the strip join the planes, where the rows of vias of such a line stand.

    Planes and walls enclose the board as a waveguide does, whose first mode starts at
    c / (2 a sqrt(permittivity)) with ``a`` from wall to wall (see :func:`coplanar_line`). The
    box is closed, so what a pulse leaves in that mode near its start stays for long. With
    1 mm beside a strip of 1.3 mm in a board of 2.2 it starts at 30.6 GHz, and a run for 1 to
    10 GHz on 12 x 6 cells is over after 4,000 steps; with 1.5 mm it starts at 23.5 GHz, the
    energy then falls by a factor of ten in 50,000 steps, and a line of perfect conductors
    seems to gain up to 0.007 Np/m: below its start the mode falls off along the line from each
    port, the more slowly the nearer the band comes to it.

    The lower plane is the conducting wall under the board. The upper plane is a sheet on the
    board, under half a layer of air that no field reaches: a wall that is to lose power is
    drawn as a metal, and a sheet can lie on the low wall of its axis but not on the high one.
    The ports stand between the lower plane and the two ends of the strip, and the board
    beyond them is as for :func:`microstrip_line`. ``cells_h`` is the number of cells across
    each layer. With ``conductivity`` (S/m) the strip and the two planes are of that metal and
    the two walls stay perfect conductors; ``lossy`` may name one of the two, "strip" or
    "planes". With ``foil`` (mm) the metal is a foil of that thickness.
    """
    h = thickness
    material = {"permittivity": permittivity}
    if loss_tangent:
        material["loss_tangent"] = loss_tangent
    metal = {"conductivity": conductivity, **({"thickness": foil} if foil else {})}

    def of(part: str):
        return metal if conductivity and lossy in ("all", part) else "pec"

    out = {
        "title": f"Stripline, w/b = {width / (2 * h):.3g}, permittivity {permittivity:g}",
        "unit": "mm",
        "frequency": {"min": f_min, "max": f_max, "unit": "GHz", "points": points},
        "materials": {"substrate": material},
        "objects": [
            {"name": "board", "shape": "box", "center": [0, 0, h], "size": [BIG, BIG, 2 * h],
             "material": "substrate"},
            {"name": "strip", "shape": "box", "center": [0, 0, h], "size": [width, length, 0],
             "material": of("strip")},
            {"name": "top", "shape": "box", "center": [0, 0, 2 * h], "size": [BIG, BIG, 0],
             "material": of("planes")},
        ],
        "ports": [
            {"name": "1", "center": [0, -length / 2, h / 2], "size": [width, 0, h],
             "voltage_axis": "z", "impedance": 50},
            {"name": "2", "center": [0, length / 2, h / 2], "size": [width, 0, h],
             "voltage_axis": "z", "impedance": 50},
        ],
        "drive": "1",
        "domain": {"center": [0, 0, 1.25 * h],
                   "size": [width + 2 * side, length + 2 * max(10 * h, 3 * width), 2.5 * h]},
        "boundaries": {"x": "pec", "y": "pml", "z": "pec"},
        "mesh": _mesh(cells_w, 2 * cells_h, [("strip", "x")], cells_per_wavelength),
        "run": {"shutoff": 1e-10},
    }
    if conductivity and lossy in ("all", "planes"):
        out["objects"].append({"name": "ground", "shape": "box", "center": [0, 0, 0],
                               "size": [BIG, BIG, 0], "material": metal})
    return out


def via_transition(cell: float = 0.2, lead: float = 15.0, via: float = 0.6,
                   antipad: float = 1.8, round_via: bool = False, edge_correction: bool = True,
                   points: int = 191) -> dict:
    """A 50 ohm microstrip line that changes sides of its ground plane through a via.

    Two boards of the laminate of Sheen et al. lie back to back with the ground plane between
    them. A 2.413 mm line on the upper board comes from port 1 and ends half its width beyond
    the via; a line under the lower board starts half its width before the via and goes on in the
    same direction to port 2. The via is a square post of side ``via`` (a cylinder of that
    diameter with ``round_via``) through a square opening of side ``antipad`` in the ground
    plane. ``lead`` is the length of each line from the axis of the via to its port.

    ``cell`` is the size of the cells around the via, across the strips and, at two thirds of
    it, across the boards. The edge of the opening and the edge of the strip above it are
    0.31 mm apart: the cells there have to be about 0.27 mm or smaller for the mesh generator to
    treat both as free edges (:func:`openem.mesh.grid_lines`); with larger cells it puts a grid
    line on each, and the strips then act wider than they are along their whole length.

    The voltage of both ports is counted along +z, so port 1 counts from the ground plane to its
    strip and port 2 from its strip to the ground plane: S21 comes out with the opposite sign of
    the one that refers both voltages to the ground plane.

    Six flux monitors close a box around the transition and its two ports, at every whole GHz
    of the band (see :func:`flux_box`). Nothing in the model absorbs power but the ports, so
    what they do not get back has to leave through that box.
    """
    h = SHEEN_BOARD["thickness"]
    w, a = 2.413, antipad
    side = max(10 * h, 3 * w)
    around = w + 1.2                       # the square around the via that gets cells of its own
    reach = [0.75 * (w / 2 + side), lead + 3.0, 9 * h]
    box = flux_box([-v for v in reach], reach, range(1, 21))
    post = ({"name": "via", "shape": "cylinder", "center": [0, 0, 0], "radius": via / 2,
             "length": 2 * h, "axis": "z", "material": "pec"} if round_via else
            {"name": "via", "shape": "box", "center": [0, 0, 0], "size": [via, via, 2 * h],
             "material": "pec"})
    far = 0.5 * (BIG + a / 2)             # centre of a sheet from the opening to far outside
    ground = [
        {"name": "ground_left", "shape": "box", "center": [-far, 0, 0],
         "size": [BIG - a / 2, 2 * BIG, 0], "material": "pec"},
        {"name": "ground_right", "shape": "box", "center": [far, 0, 0],
         "size": [BIG - a / 2, 2 * BIG, 0], "material": "pec"},
        {"name": "ground_front", "shape": "box", "center": [0, -far, 0],
         "size": [2 * BIG, BIG - a / 2, 0], "material": "pec"},
        {"name": "ground_back", "shape": "box", "center": [0, far, 0],
         "size": [2 * BIG, BIG - a / 2, 0], "material": "pec"},
    ]
    across = math.ceil(h / (2 * cell / 3) - 1e-9)
    return {
        "title": "Microstrip line through a via to the other side of its ground plane",
        "unit": "mm",
        "frequency": {"min": 1, "max": 20, "unit": "GHz", "points": points},
        "materials": {"duroid": {"permittivity": SHEEN_BOARD["permittivity"]}},
        "objects": [
            {"name": "upper", "shape": "box", "center": [0, 0, h / 2], "size": [BIG, BIG, h],
             "material": "duroid"},
            {"name": "lower", "shape": "box", "center": [0, 0, -h / 2], "size": [BIG, BIG, h],
             "material": "duroid"},
            # the board again, around the via: it changes nothing but can be given cells
            {"name": "around_via", "shape": "box", "center": [0, 0, 0],
             "size": [around, around, 2 * h], "material": "duroid"},
            *ground,
            {"name": "top", "shape": "box", "center": [0, 0.5 * (w / 2 - lead), h],
             "size": [w, lead + w / 2, 0], "material": "pec"},
            {"name": "bottom", "shape": "box", "center": [0, 0.5 * (lead - w / 2), -h],
             "size": [w, lead + w / 2, 0], "material": "pec"},
            post,
        ],
        "ports": [
            {"name": "1", "center": [0, -lead, h / 2], "size": [w, 0, h],
             "voltage_axis": "z", "impedance": 50},
            {"name": "2", "center": [0, lead, -h / 2], "size": [w, 0, h],
             "voltage_axis": "z", "impedance": 50},
        ],
        "drive": "1",
        "monitors": box,
        "domain": {"center": [0, 0, 0], "size": [w + 2 * side, 2 * lead + 12, 26 * h]},
        "boundaries": {"x": "pml", "y": "pml", "z": "pml"},
        "mesh": {"cells_per_wavelength": 20, "edge_correction": edge_correction,
                 "min_cells": {"upper": [0, 0, across], "lower": [0, 0, across],
                               "top": [math.ceil(w / cell - 1e-9), 0, 0],
                               "bottom": [math.ceil(w / cell - 1e-9), 0, 0],
                               "around_via": [math.ceil(around / cell - 1e-9)] * 2 + [0],
                               "via": [math.ceil(via / cell - 1e-9)] * 2 + [0]}},
    }
