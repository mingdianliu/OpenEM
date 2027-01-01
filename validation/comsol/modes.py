# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Transmission lines and optical waveguides that are the same all along: what their pages report are the
modes of a cross-section, so nothing is stepped in time here. Each function runs its example in the folder
``out``, with ``fine`` times the cells of its usual mesh, and returns the numbers under ``values`` and under
``exact`` what a closed form gives for them; those of the pages are in :data:`PUBLISHED`, under the same
names. ``validation.comsol`` tells what the models share."""

from __future__ import annotations

import time

import numpy as np

from openem import em

C0 = em.C_0                                                             # um/s
ETA0 = 376.730313668

PUBLISHED = {
    "coaxial_cable_impedance": {"values": {"impedance": 74.65}},
    "parallel_wires_impedance": {"values": {"impedance": 255.8}},
    "lossy_circular_waveguide": {"values": {
        "TE11": 0.9844, "TM01": 0.9733, "TE21": 0.9566, "TE01": 0.9308}},
    "step_index_fiber": {"values": {"HE11": 1.4444}},
    # the shares are read off its figure 5
    "slot_waveguide": {"values": {
        "index at 50 nm": 1.8247, "in the slot at 30 nm": 0.2597, "in the slot at 50 nm": 0.2952,
        "in the slot at 90 nm": 0.3109, "in the slot at 140 nm": 0.3029}},
    "microstructured_optical_fiber": {"values": {
        "HE11": 1.44539464, "TE01": 1.43858017, "HE21": 1.43844305, "TM01": 1.43836454,
        "TE01 loss": 5.33455430e-7, "HE21 loss": 9.69173128e-7, "TM01 loss": 1.40665012e-6}},
}


def _lines(*marks) -> np.ndarray:
    """Grid lines through ``marks``, pairs of a place and the size of the cells from there to the next one."""
    out = [marks[0][0]]
    for (a, step), (b, _) in zip(marks, marks[1:]):
        out += list(np.linspace(a, b, max(1, round((b - a) / step)) + 1)[1:])
    return np.array(out)


def _both(*marks) -> np.ndarray:
    """:func:`_lines` from the middle outwards, and the same on the other side."""
    half = _lines(*marks)
    return np.concatenate([-half[:0:-1], half])


def _modes(x, y, medium, structures: list, freq: float, number: int, target=None, pml=(0, 0),
           symmetry=(0, 0), subpixel=True):
    """The modes of a guide along z on the lines ``x`` and ``y``, in um, between conducting walls. An axis of
    one cell is one along which nothing varies; ``pml`` cells at the ends of each axis absorb."""
    dz = 1e-3 * C0 / freq                    # E and H stand half a cell apart along z: a short one
    size = [float(a[-1] - a[0]) if a.size > 2 else 0.0 for a in (x, y)]
    sim = em.Simulation(
        size=(*size, 4 * dz), medium=medium, structures=structures, run_time=1e-12, symmetry=(*symmetry, 0),
        subpixel=subpixel,
        grid_spec=em.GridSpec(grid_x=em.CustomGridBoundaries(coords=x),
                              grid_y=em.CustomGridBoundaries(coords=y), grid_z=em.UniformGrid(dl=dz)),
        boundary_spec=em.BoundarySpec(**{a: em.Boundary.pec() if n else em.Boundary.periodic()
                                         for a, n in zip("xyz", (*size, 1))}))
    return em.ModeSolver(simulation=sim, plane=em.Box(size=(em.inf, em.inf, 0)), freqs=[freq], colocate=False,
                         mode_spec=em.ModeSpec(num_modes=number, target_neff=target, num_pml=pml)).solve()


def _index(modes) -> np.ndarray:
    return modes.n_complex.values[0]


def _impedance(modes, start: float, stop: float) -> float:
    """V^2 / 2 P of the first mode, with the voltage along x from ``start`` to ``stop`` at y = 0."""
    ex = modes.Ex.isel(z=0, f=0, mode_index=0)
    x, line = ex.x.values, ex.sel(y=0.0, method="nearest").values
    step = np.gradient(x)
    inside = (x > start) & (x < stop)
    return float(abs(np.sum(line[inside] * step[inside])) ** 2 / 2)


def _power(modes, x, y, half: tuple) -> np.ndarray:
    """The share of the power of every mode that passes within ``half`` of the middle."""
    dx, dy = np.diff(x), np.diff(y)
    wide = [np.concatenate([d[:1], 0.5 * (d[1:] + d[:-1])]) for d in (dx, dy)]

    def flow(e, h, size):
        w = np.real(e.values * np.conj(h.values))[:, :, 0, 0] * size[..., None]
        cut = (np.abs(e.x.values) < half[0] + 1e-9)[:, None] & (np.abs(e.y.values) < half[1] + 1e-9)[None]
        # a line on the edge of the area counts with the half of its cell that lies within
        edge = np.where(np.isclose(np.abs(e.x.values), half[0]), 0.5, 1.0)[:, None] * np.where(
            np.isclose(np.abs(e.y.values), half[1]), 0.5, 1.0)[None]
        return np.sum(w * (cut * edge)[..., None], axis=(0, 1)), np.sum(w, axis=(0, 1))

    a = flow(modes.Ex, modes.Hy, np.outer(dx, wide[1]))
    b = flow(modes.Ey, modes.Hx, np.outer(wide[0], dy))
    return (a[0] - b[0]) / (a[1] - b[1])


def _result(out, which, options, modes, started, values, exact=None) -> dict:
    from validation import run as cases

    return cases._save(out, {
        "case": "commercial", "which": which, "options": {"which": which, **options},
        "cells": int(modes.Ex.shape[0] * modes.Ex.shape[1]), "time_steps": 0,
        "seconds": round(time.perf_counter() - started, 2), "values": values, "exact": exact or {}})


def _round(name_x: float, radius: float, medium):
    return em.Structure(geometry=em.Cylinder(center=(name_x, 0, 0), radius=radius, length=em.inf, axis=2),
                        medium=medium)


BLOCK = em.Structure(geometry=em.Box(size=(em.inf,) * 3), medium=em.PECMedium())


# ------------------------------------------------------------------------- lines of metal

def coaxial_cable_impedance(out, fine: float = 1.0) -> dict:
    """"Finding the Impedance of a Coaxial Cable": radii of 0.5 mm and 3.43 mm, permittivity 2.4, 1 GHz."""
    started, a, b, eps = time.perf_counter(), 500.0, 3430.0, 2.4
    near, far = a / 16 / fine, b / 50 / fine
    x = _both((0, near), (1.3 * a, 0.5 * (near + far)), (2.5 * a, far), (b * 1.05, far))
    line = [BLOCK, _round(0, b, em.Medium(permittivity=eps)), _round(0, a, em.PECMedium())]
    modes = _modes(x, x, em.Medium(), line, 1e9, 1, np.sqrt(eps), symmetry=(1, 1))
    return _result(out, "coaxial_cable_impedance", {"fine": fine}, modes, started,
                   {"impedance": _impedance(modes, 0, b * 1.05), "index": float(_index(modes)[0].real)},
                   {"impedance": ETA0 / (2 * np.pi * np.sqrt(eps)) * np.log(b / a), "index": np.sqrt(eps)})


def parallel_wires_impedance(out, fine: float = 1.0) -> dict:
    """"Finding the Impedance of a Parallel-Wire Transmission Line": wires of 1 mm of radius, 8 mm from middle
    to middle, 1 GHz. The magnetic wall of the page at 20 mm adds 8 ohm; the walls here are at 200 mm."""
    started, r, d = time.perf_counter(), 1000.0, 4000.0
    near = r / 12 / fine
    x = _both((0, 2 * near), (d - 1.4 * r, near), (d + 1.4 * r, 3 * near), (3 * d, 12 * near), (50 * d, 1))
    y = _both((0, near), (1.4 * r, 3 * near), (3 * d, 12 * near), (50 * d, 1))
    modes = _modes(x, y, em.Medium(), [_round(s * d, r, em.PECMedium()) for s in (1, -1)], 1e9, 1, 1.0,
                   symmetry=(-1, 1))
    return _result(out, "parallel_wires_impedance", {"fine": fine}, modes, started,
                   {"impedance": _impedance(modes, -d, d), "index": float(_index(modes)[0].real)},
                   {"impedance": ETA0 / np.pi * np.arccosh(d / r), "index": 1.0})


def lossy_circular_waveguide(out, fine: float = 1.0) -> dict:
    """"Lossy Circular Waveguide": a guide of 0.5 m of radius at 1 GHz. The indices, without the loss."""
    started, r, f = time.perf_counter(), 0.5e6, 1e9
    x = _both((0, r / 24 / fine), (1.05 * r, 1))
    modes = _modes(x, x, em.Medium(), [BLOCK, _round(0, r, em.Medium())], f, 8, 0.96)
    found = np.sort(_index(modes).real)[::-1]
    roots = {"TE11": 1.841184, "TM01": 2.404826, "TE21": 3.054237, "TE01": 3.831706}
    exact = {k: float(np.sqrt(1 - (v * C0 / (2 * np.pi * f * r)) ** 2)) for k, v in roots.items()}
    values = {k: float(found[np.argmin(np.abs(found - v))]) for k, v in exact.items()}
    return _result(out, "lossy_circular_waveguide", {"fine": fine}, modes, started, values, exact)


# ------------------------------------------------------------------------- fibres and waveguides of light

def fibre_index(radius: float, core: float, clad: float, wavelength: float, order: int = 1, count: int = 1):
    """The index of the mode ``count`` of a step-index fibre (Snyder and Love, chapter 12)."""
    from scipy.optimize import brentq
    from scipy.special import jv, jvp, kv, kvp

    k = 2 * np.pi / wavelength

    def f(n):
        u, w = radius * k * np.sqrt(core ** 2 - n ** 2), radius * k * np.sqrt(n ** 2 - clad ** 2)
        j, q = jvp(order, u) / (u * jv(order, u)), kvp(order, w) / (w * kv(order, w))
        return ((j + q) * (core ** 2 * j + clad ** 2 * q) - (order * n * (1 / u ** 2 + 1 / w ** 2)) ** 2) * (
            u * jv(order, u)) ** 2

    n = np.linspace(clad, core, 4001)[1:-1]
    v = np.array([f(x) for x in n])
    at = np.flatnonzero(np.sign(v[1:]) != np.sign(v[:-1]))[::-1]
    return brentq(f, n[at[count - 1]], n[at[count - 1] + 1])


def step_index_fiber(out, fine: float = 1.0) -> dict:
    """"Step-Index Fiber": a core of 8 um of radius, indices of 1.4457 and 1.4378, at 1.55 um."""
    started, r, n1, n2, wl = time.perf_counter(), 8.0, 1.4457, 1.4378, 1.55
    x = _both((0, 0.4 / fine), (10, 0.8 / fine), (30, 1))
    modes = _modes(x, x, em.Medium(permittivity=n2 ** 2), [_round(0, r, em.Medium(permittivity=n1 ** 2))],
                   C0 / wl, 1, n1, symmetry=(-1, 1))
    return _result(out, "step_index_fiber", {"fine": fine}, modes, started,
                   {"HE11": float(_index(modes)[0].real)}, {"HE11": fibre_index(r, n1, n2, wl)})


def slot_waveguide(out, fine: float = 1.0) -> dict:
    """"Slot Waveguide": two strips of silicon of 180 nm x 300 nm with a slot between them, in silica, at
    1.55 um; the share of the power in the slot for four widths."""
    started, values = time.perf_counter(), {}
    clad, silicon = em.Medium(permittivity=1.44 ** 2), em.Medium(permittivity=3.48 ** 2)
    step = 0.01 / fine
    for nm in (30, 50, 90, 140):
        half = nm / 2000
        x = _both((0, half / max(2, round(half / step))), (half, step), (half + 0.18, 1.5 * step),
                  (half + 0.4, 3 * step), (1.0, 1))
        y = _both((0, step), (0.15, 1.5 * step), (0.4, 3 * step), (1.0, 1))
        strips = [em.Structure(geometry=em.Box(center=(s * (half + 0.09), 0, 0), size=(0.18, 0.3, em.inf)),
                               medium=silicon) for s in (1, -1)]
        modes = _modes(x, y, clad, strips, C0 / 1.55, 1, 2.0, symmetry=(-1, 1))
        if nm == 50:
            values["index at 50 nm"] = float(_index(modes)[0].real)
        values[f"in the slot at {nm} nm"] = float(_power(modes, x, y, (half, 0.15))[0])
    return _result(out, "slot_waveguide", {"fine": fine}, modes, started, values)


def microstructured_optical_fiber(out, fine: float = 1.0) -> dict:
    """"Leaky Modes in a Microstructured Optical Fiber": silica with six holes of 5 um, 6.75 um from the
    middle, at 1.45 um. The modes leak through the ring; the loss is the imaginary part of the index."""
    started, wl, pitch = time.perf_counter(), 1.45, 6.75
    step = 0.3 / fine
    x = _both((0, step), (22.5, 1))
    holes = [em.Structure(geometry=em.Cylinder(center=(pitch * np.sin(t), -pitch * np.cos(t), 0), radius=2.5,
                                               length=em.inf, axis=2), medium=em.Medium())
             for t in np.arange(6) * np.pi / 3]
    values = {}
    told = PUBLISHED["microstructured_optical_fiber"]["values"]
    layers = round(12.5 / step)
    for walls, names in (((-1, 1), ("HE11",)), ((-1, -1), ("TE01", "HE21")), ((1, 1), ("TM01",))):
        modes = _modes(x, x, em.Medium(permittivity=1.45 ** 2), holes, C0 / wl, len(names), told[names[0]],
                       pml=(layers, layers), symmetry=walls)
        n = _index(modes)
        for name in names:
            i = int(np.argmin(np.abs(n.real - told[name])))
            values[name] = float(n[i].real)
            if name != "HE11":
                values[f"{name} loss"] = float(abs(n[i].imag))
    return _result(out, "microstructured_optical_fiber", {"fine": fine}, modes, started, values)


MEASURES = (coaxial_cable_impedance, parallel_wires_impedance, lossy_circular_waveguide, step_index_fiber,
            slot_waveguide, microstructured_optical_fiber)
