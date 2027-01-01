# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The parts of which the descriptions of ``validation.comsol`` are made. Lengths are in mm."""

from __future__ import annotations

import numpy as np

PERMITTIVITY = 3.38                     # of the boards of most circuits
BOARD = 1.524                           # their thickness: 60 mil


def box(name, x, y, z, material="pec") -> dict:
    """A box between two corners; equal ends along one axis make a sheet."""
    ends = np.array([x, y, z], dtype=float)
    return {"name": name, "shape": "box", "center": ends.mean(axis=1).tolist(),
            "size": (ends[:, 1] - ends[:, 0]).tolist(), "material": material}


def sheet(name, outline, z, holes=()) -> dict:
    out = {"name": name, "shape": "polygon", "axis": "z", "range": [z, z],
           "vertices": [[float(u), float(v)] for u, v in outline], "material": "pec"}
    return {**out, "holes": [[[float(u), float(v)] for u, v in h] for h in holes]} if holes else out


def circle(radius, center=(0.0, 0.0), corners=180) -> list:
    """A polygon with the area of the circle."""
    turn = 2 * np.pi * (np.arange(corners) + 0.5) / corners
    r = radius * np.sqrt(np.pi / (corners / 2 * np.sin(2 * np.pi / corners)))
    return np.stack([center[0] + r * np.cos(turn), center[1] + r * np.sin(turn)], axis=1).tolist()


def rod(name, x, y, z, radius, axis) -> dict:
    ends = np.array([x, y, z], dtype=float)
    w = "xyz".index(axis)
    return {"name": name, "shape": "cylinder", "axis": axis, "radius": radius,
            "length": float(ends[w, 1] - ends[w, 0]), "center": ends.mean(axis=1).tolist(), "material": "pec"}


def port(name, center, size, axis="z", impedance=50, turn=0) -> dict:
    """A lumped port, turned by ``turn`` degrees about the axis of its voltage."""
    return {"name": name, "center": [float(c) for c in center], "size": [float(s) for s in size],
            "voltage_axis": axis, "impedance": impedance, **({"turn": float(turn)} if turn else {})}


def wave(name, center, size, direction) -> dict:
    """A port on the cross-section of a guide; ``direction`` leads into the structure."""
    return {"name": name, "type": "wave", "center": [float(c) for c in center],
            "size": [float(s) for s in size], "direction": direction}


def many(cells, fine) -> list:
    return [int(np.ceil(c * fine)) for c in cells]


def circuit(name, objects, ports, low, high, points, domain, *, fine, min_cells, cells=20, z_top="pec",
             sides="pec", **more) -> dict:
    """A circuit on a board whose ground is the floor of the domain."""
    return {"title": name, "unit": "mm",
            "frequency": {"min": low, "max": high, "unit": "GHz", "points": points},
            "materials": {"board": {"permittivity": PERMITTIVITY}}, "objects": objects, "ports": ports,
            "domain": {"center": [(a + b) / 2 for a, b in domain], "size": [b - a for a, b in domain]},
            "boundaries": {"x": sides, "y": sides, "z": ["pec", z_top]},
            "mesh": {"cells_per_wavelength": cells * fine,
                     "min_cells": {k: many(v, fine) for k, v in min_cells.items()}}, **more}


def guide(name, objects, ports, low, high, points, boundaries, *, fine, time, shutoff=1e-6, cells=20,
           conformal=False, materials=None, domain=None, **mesh) -> dict:
    """A hollow guide in a block of metal, with wave ports at its ends."""
    return {"title": name, "unit": "mm",
            "frequency": {"min": low, "max": high, "unit": "GHz", "points": points},
            "materials": materials or {}, "objects": objects, "ports": ports, "drive": "all",
            "domain": {"padding": 0} if domain is None else {
                "center": [(a + b) / 2 for a, b in domain], "size": [b - a for a, b in domain]},
            "boundaries": dict(zip("xyz", boundaries)), "run": {"time": time, "shutoff": shutoff},
            "mesh": {"cells_per_wavelength": cells * fine, "conformal": conformal, **mesh}}


def lofted(name, rings, material="pec") -> dict:
    """The body through outlines with equal numbers of corners, one after another in space, with flat
    ends: a cone between two circles, a horn between two rectangles, a bent wire."""
    rings = np.array(rings, dtype=float)
    m, n = rings.shape[:2]
    at = np.arange(m * n).reshape(m, n)
    a, b = at[:-1].ravel(), np.roll(at, -1, axis=1)[:-1].ravel()
    sides = np.concatenate([np.stack([a, b, b + n], axis=1), np.stack([a, b + n, a + n], axis=1)])
    fan = np.stack([np.zeros(n - 2, dtype=int), np.arange(1, n - 1), np.arange(2, n)], axis=1)
    return {"name": name, "shape": "mesh", "vertices": rings.reshape(-1, 3).tolist(),
            "faces": np.concatenate([sides, fan, fan + (m - 1) * n]).tolist(), "material": material}


def cone(name, center, radii, z, material="pec", corners=72) -> dict:
    """A cone along z, cut off at both ends: the ``radii`` at the two heights ``z``."""
    return lofted(name, [[(*p, h) for p in circle(r, center, corners)] for r, h in zip(radii, z)], material)


def wire(name, path, radius, material="pec", corners=16) -> dict:
    """A round wire along the points ``path``."""
    path = np.array(path, dtype=float)
    along = np.gradient(path, axis=0)
    along /= np.linalg.norm(along, axis=1)[:, None]
    u = np.cross(along[0], np.eye(3)[np.argmin(np.abs(along[0]))])
    flat, rings = np.array(circle(radius, corners=corners)), []
    for point, t in zip(path, along):
        u = u - t * (u @ t)                         # the last direction across, brought across again
        u /= np.linalg.norm(u)
        rings.append(point + flat[:, :1] * u + flat[:, 1:] * np.cross(t, u))
    return lofted(name, rings, material)


def cable(top, end, into, center=(0.0, 0.0), inner=0.635, outer=2.05, gap=0.5, wall=0.5) -> tuple:
    """A coaxial cable filled with PTFE that comes from below to the plane ``top``, as its objects and
    the port that feeds it. It begins at ``end``, and its inner conductor goes on to ``into``. Behind
    its end the outer conductor is closed, and the port stands in the gap between the two."""
    x, y = center
    floor = end - gap

    def along(name, low, high, radius, material):
        return {"name": name, "shape": "cylinder", "axis": "z", "radius": radius, "length": high - low,
                "center": [x, y, (low + high) / 2], "material": material}

    return ([along("jacket", floor - wall, top, outer + wall, "pec"),
             along("filling", floor, top, outer, "ptfe"), along("pin", end, into, inner, "pec")],
            port("feed", (x, y, end - gap / 2), (0, 0, gap)))


def antenna(name, objects, feed, low, high, points, far, padding, *, fine, max_step, cells=20,
            conformal=False, **more) -> dict:
    """An antenna in open air with one port; ``far`` are the frequencies of its patterns in GHz."""
    return {"title": name, "unit": "mm",
            "frequency": {"min": low, "max": high, "unit": "GHz", "points": points},
            "materials": {"board": {"permittivity": PERMITTIVITY}, "ptfe": {"permittivity": 2.1}},
            "objects": objects, "ports": [feed],
            "monitors": [{"type": "far_field", "name": "far", "frequencies": list(far)}],
            "domain": {"padding": padding}, "boundaries": {"x": "pml", "y": "pml", "z": "pml"},
            "mesh": {"cells_per_wavelength": cells * fine, "conformal": conformal,
                     "max_step": {k: (np.array(v) / fine).tolist() for k, v in max_step.items()}}, **more}
