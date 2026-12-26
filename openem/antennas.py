# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Starting dimensions for common microstrip structures, from the textbook design formulas, and a
complete simulation description built from them.

    from openem import antennas, spec

    d = antennas.patch_antenna(2.45e9, permittivity=4.4, thickness=1.6e-3)
    built = spec.build(d["description"])

The formulas give a starting point, good to a few per cent; the simulation then tells where the
resonance really is. Lengths are in metres and frequencies in hertz unless a name says otherwise.

References: C. A. Balanis, *Antenna Theory*, 3rd ed., Sec. 14.2 (the transmission-line model of a
rectangular patch); D. M. Pozar, *Microwave Engineering*, 4th ed., Sec. 3.8 (microstrip line).
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["effective_permittivity", "line_fed_patch", "microstrip_width", "patch_antenna",
           "patch_dimensions"]

C0 = 299_792_458.0


def microstrip_width(impedance: float, permittivity: float, thickness: float) -> float:
    """Width of a microstrip line of characteristic impedance ``impedance`` (ohms) on a substrate
    of the given relative permittivity and thickness."""
    z0, er = float(impedance), float(permittivity)
    if not (z0 > 0 and er >= 1 and thickness > 0):
        raise ValueError("impedance and thickness must be positive, the permittivity at least 1")
    a = z0 / 60.0 * math.sqrt((er + 1) / 2) + (er - 1) / (er + 1) * (0.23 + 0.11 / er)
    ratio = 8 * math.exp(a) / (math.exp(2 * a) - 2)
    if ratio >= 2:
        b = 377 * math.pi / (2 * z0 * math.sqrt(er))
        ratio = 2 / math.pi * (b - 1 - math.log(2 * b - 1)
                               + (er - 1) / (2 * er) * (math.log(b - 1) + 0.39 - 0.61 / er))
    return ratio * float(thickness)


def effective_permittivity(permittivity: float, width: float, thickness: float) -> float:
    """Effective permittivity of a microstrip of the given width."""
    er = float(permittivity)
    return (er + 1) / 2 + (er - 1) / 2 / math.sqrt(1 + 12 * thickness / width)


def _slot_conductances(k0: float, width: float, length: float) -> tuple[float, float]:
    """Self and mutual conductance of the two radiating slots of a patch, in siemens."""
    from scipy.special import j0

    theta = np.linspace(0.0, math.pi, 4001)
    cos, sin = np.cos(theta), np.sin(theta)
    x = 0.5 * k0 * width * cos
    # sin(x) / cos(theta), with its limit k0 W / 2 where cos(theta) = 0
    ratio = 0.5 * k0 * width * np.sinc(x / math.pi)
    step = theta[1] - theta[0]

    def integral(y):                      # trapezoid rule; the integrand vanishes at both ends
        return float(np.sum(y) * step)

    g1 = integral(ratio ** 2 * sin ** 3) / (120 * math.pi ** 2)
    g12 = integral(ratio ** 2 * j0(k0 * length * sin) * sin ** 3) / (120 * math.pi ** 2)
    return g1, g12


def patch_dimensions(frequency: float, permittivity: float, thickness: float,
                     impedance: float = 50.0) -> dict:
    """A rectangular patch that resonates at ``frequency`` in its lowest mode.

    Returns:
        ``width`` (along the radiating edges), ``length`` (the resonant length), ``eps_eff``,
        ``extension`` (how much the fringing field lengthens each end), ``edge_resistance`` (the
        input resistance at a radiating edge, ohms), and ``feed_offset``: the distance from a
        radiating edge, along the length, at which the input resistance is ``impedance``.
    """
    f, er, h = float(frequency), float(permittivity), float(thickness)
    if not (f > 0 and er >= 1 and h > 0):
        raise ValueError("frequency and thickness must be positive, the permittivity at least 1")
    width = C0 / (2 * f) * math.sqrt(2 / (er + 1))
    eps_eff = effective_permittivity(er, width, h)
    ext = 0.412 * h * (eps_eff + 0.3) * (width / h + 0.264) / (
        (eps_eff - 0.258) * (width / h + 0.8))
    length = C0 / (2 * f * math.sqrt(eps_eff)) - 2 * ext
    if not length > 0:
        raise ValueError("the substrate is too thick for a patch at this frequency")
    g1, g12 = _slot_conductances(2 * math.pi * f / C0, width, length)
    r_edge = 1.0 / (2 * (g1 + g12))
    offset = (length / math.pi * math.acos(math.sqrt(impedance / r_edge))
              if r_edge > impedance else 0.0)
    return {"width": width, "length": length, "eps_eff": eps_eff, "extension": ext,
            "edge_resistance": r_edge, "feed_offset": offset}


def _mm(value: float) -> float:
    return round(value * 1e3, 4)


def patch_antenna(frequency: float, permittivity: float, thickness: float,
                  loss_tangent: float = 0.0, impedance: float = 50.0,
                  title: str | None = None) -> dict:
    """A probe-fed rectangular patch antenna on a finite board, ready to simulate.

    The patch lies in the xy plane with its resonant length along y, on a board that reaches past
    it by half the patch length (or six substrate thicknesses, whichever is more), over a ground
    sheet of the same size. The feed is a lumped port from the ground to the patch at the point
    where the design formula puts ``impedance``.

    Returns:
        ``{"description": the simulation description (millimetres, GHz; see :mod:`openem.spec`),
        "design": the numbers of :func:`patch_dimensions` in millimetres, plus ``board``}``.
    """
    dim = patch_dimensions(frequency, permittivity, thickness, impedance)
    w, ln, h = dim["width"], dim["length"], float(thickness)
    margin = max(6 * h, 0.5 * ln)
    board = (w + 2 * margin, ln + 2 * margin)
    ghz = frequency / 1e9
    material = {"permittivity": float(permittivity)}
    if loss_tangent:
        material["loss_tangent"] = float(loss_tangent)
    description = {
        "title": title or f"Patch antenna at {ghz:g} GHz",
        "unit": "mm",
        "frequency": {"min": round(0.6 * ghz, 6), "max": round(1.4 * ghz, 6), "unit": "GHz",
                      "points": 201},
        "materials": {"board": material},
        "objects": [
            {"name": "substrate", "shape": "box", "center": [0, 0, _mm(h / 2)],
             "size": [_mm(board[0]), _mm(board[1]), _mm(h)], "material": "board"},
            {"name": "ground", "shape": "box", "center": [0, 0, 0],
             "size": [_mm(board[0]), _mm(board[1]), 0], "material": "pec"},
            {"name": "patch", "shape": "box", "center": [0, 0, _mm(h)],
             "size": [_mm(w), _mm(ln), 0], "material": "pec"},
        ],
        "ports": [{"name": "feed", "center": [0, _mm(-ln / 2 + dim["feed_offset"]), _mm(h / 2)],
                   "size": [0, 0, _mm(h)], "voltage_axis": "z", "impedance": float(impedance)}],
        "domain": {"padding": "auto"},
        "boundaries": {"x": "pml", "y": "pml", "z": "pml"},
        "mesh": {"cells_per_wavelength": 20,
                 "min_cells": {"substrate": [0, 0, 3], "patch": [20, 24, 0]}},
    }
    design = {k: (_mm(v) if k in ("width", "length", "extension", "feed_offset") else
                  round(v, 4)) for k, v in dim.items()}
    design["board"] = [_mm(board[0]), _mm(board[1])]
    return {"description": description, "design": design}


def line_fed_patch() -> dict:
    """The line-fed rectangular patch antenna of Sheen, Ali, Abouzahra and Kong (IEEE Trans.
    Microwave Theory Tech. 38, 849, 1990), as a simulation description in millimetres.

    A 12.45 x 16 mm patch on 0.794 mm of permittivity 2.2, fed by a 2.46 mm microstrip line that
    meets its edge 2.09 mm from a corner. The measured antenna resonates near 7.5 GHz, which
    makes it a standard check of a time-domain solver. Here the line runs to the edge of a
    30 x 40 mm board and ends in a 50 ohm port; the ground plane is the conducting wall under
    the board.
    """
    return {
        "title": "Line-fed patch antenna (Sheen et al. 1990)",
        "unit": "mm",
        "frequency": {"min": 1, "max": 20, "unit": "GHz", "points": 381},
        "materials": {"duroid": {"permittivity": 2.2}},
        "objects": [
            {"name": "substrate", "shape": "box", "center": [0, 0, 0.397],
             "size": [30, 40, 0.794], "material": "duroid"},
            {"name": "patch", "shape": "box", "center": [0, 4, 0.794], "size": [12.45, 16, 0],
             "material": "pec"},
            {"name": "line", "shape": "box", "center": [-2.905, -12, 0.794],
             "size": [2.46, 16, 0], "material": "pec"},
        ],
        "ports": [{"name": "feed", "center": [-2.905, -20, 0.397], "size": [2.46, 0, 0.794],
                   "voltage_axis": "z", "impedance": 50}],
        "domain": {"padding": [[6, 6], [6, 6], [0, 10]]},
        "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]},
        "mesh": {"cells_per_wavelength": 20,
                 "min_cells": {"substrate": [0, 0, 3], "line": [6, 0, 0]}},
    }
