# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Simulation descriptions of the antennas whose radiation is known in closed form, in
millimetres: a strip dipole in open space and a strip monopole on a ground plane."""

from __future__ import annotations

import numpy as np

C0 = 299_792_458.0


def thin_dipole_directivity(length_in_wavelengths: float) -> float:
    """Directivity (a plain ratio) of a thin centre-fed dipole with a sinusoidal current: 1.5 for
    a short one, 1.641 (2.15 dBi) for half a wavelength."""
    half = np.pi * length_in_wavelengths                 # k l / 2
    theta = np.linspace(1e-6, np.pi - 1e-6, 20001)
    f = ((np.cos(half * np.cos(theta)) - np.cos(half)) / np.sin(theta)) ** 2
    total = float(np.sum(0.5 * (f[1:] * np.sin(theta[1:]) + f[:-1] * np.sin(theta[:-1]))
                         * np.diff(theta)))
    return 2.0 * float(f.max()) / total


def strip_dipole(frequency_ghz: float = 1.0, length_in_wavelengths: float = 0.47,
                 width: float = 2.0, gap: float = 2.0, cells_per_wavelength: int = 30,
                 cells_w: int = 2) -> dict:
    """A centre-fed dipole made of a flat strip along z, in open space.

    A strip of width ``w`` acts like a wire of radius ``w / 4``. A thin half-wave dipole has a
    directivity of 2.15 dBi with a pattern that follows ``cos(pi/2 cos(theta)) / sin(theta)``,
    and it resonates a few percent below half a wavelength with close to 70 ohms.
    """
    wavelength = C0 / (frequency_ghz * 1e9) * 1e3
    arm = 0.5 * (length_in_wavelengths * wavelength - gap)
    z_arm = 0.5 * gap + 0.5 * arm
    return {
        "title": f"Strip dipole, {length_in_wavelengths:g} wavelengths at {frequency_ghz:g} GHz",
        "unit": "mm",
        "frequency": {"min": 0.6 * frequency_ghz, "max": 1.4 * frequency_ghz, "unit": "GHz",
                      "points": 161},
        "objects": [
            {"name": "upper", "shape": "box", "center": [0, 0, z_arm], "size": [width, 0, arm],
             "material": "pec"},
            {"name": "lower", "shape": "box", "center": [0, 0, -z_arm], "size": [width, 0, arm],
             "material": "pec"},
        ],
        "ports": [{"name": "feed", "center": [0, 0, 0], "size": [width, 0, gap],
                   "voltage_axis": "z", "impedance": 73}],
        "monitors": [{"name": "pattern", "type": "far_field",
                      "frequencies": [0.9 * frequency_ghz, frequency_ghz, 1.1 * frequency_ghz]}],
        "domain": {"padding": 0.3 * wavelength},
        "mesh": {"cells_per_wavelength": cells_per_wavelength,
                 "min_cells": {"upper": [cells_w, 0, 0], "lower": [cells_w, 0, 0]}},
    }


def strip_monopole(frequency_ghz: float = 1.0, length_in_wavelengths: float = 0.235,
                   width: float = 2.0, gap: float = 1.0, cells_per_wavelength: int = 30,
                   cells_w: int = 2) -> dict:
    """A strip monopole on an unbounded ground plane (the conducting wall under it), fed between
    the wall and its foot.

    It is the upper half of the dipole of twice its length: the same pattern above the ground,
    half the impedance (about 36 ohms at resonance) and 3 dB more directivity (5.16 dBi).
    """
    wavelength = C0 / (frequency_ghz * 1e9) * 1e3
    arm = length_in_wavelengths * wavelength - gap
    return {
        "title": f"Strip monopole, {length_in_wavelengths:g} wavelengths at {frequency_ghz:g} GHz",
        "unit": "mm",
        "frequency": {"min": 0.6 * frequency_ghz, "max": 1.4 * frequency_ghz, "unit": "GHz",
                      "points": 161},
        "objects": [{"name": "rod", "shape": "box", "center": [0, 0, gap + 0.5 * arm],
                     "size": [width, 0, arm], "material": "pec"}],
        "ports": [{"name": "feed", "center": [0, 0, 0.5 * gap], "size": [width, 0, gap],
                   "voltage_axis": "z", "impedance": 36.5}],
        "monitors": [{"name": "pattern", "type": "far_field",
                      "frequencies": [0.9 * frequency_ghz, frequency_ghz, 1.1 * frequency_ghz]}],
        "domain": {"padding": [[0.3 * wavelength] * 2, [0.3 * wavelength] * 2,
                               [0, 0.3 * wavelength]]},
        "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]},
        "mesh": {"cells_per_wavelength": cells_per_wavelength,
                 "min_cells": {"rod": [cells_w, 0, 0]}},
    }
