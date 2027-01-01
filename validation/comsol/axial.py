# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Cables, cavities and horns that are the same all around an axis, which the pages model in the plane of the
radius and the axis. Here they stand in all three dimensions. ``validation.comsol`` tells what the models
share."""

from __future__ import annotations

import pathlib
import time

import numpy as np

from openem import em
from validation.comsol.lines import _result
from validation.comsol.shapes import box, rod, wave

C0 = em.C_0                                                             # um/s

PUBLISHED = {
    # the eigenvalues of its table 1 as frequencies, c / 2 pi times the root of k^2 in 1/m^2
    "axisymmetric_cavity_resonator": {"values": {f"{name}, GHz": 0.0477134516 * k2 ** 0.5 for name, k2 in (
        ("TEM01", 986.96), ("TE11", 1257.42), ("TM00", 1679.10), ("TE21", 1892.57), ("TM10", 1978.03),
        ("TM01", 2666.07), ("TM20", 2830.10))}},
    # from the text, and the height of the curves in its figure 2
    "coaxial_cable_transient": {"values": {
        "until the echo, ns": 0.27, "echo of a short": -1.0, "echo of an open end": 1.0,
        "echo of a matched load": 0.0}},
    # from the text, and read off its figure 2
    "coaxial_low_pass_filter_transient": {"values": {
        "passes half, GHz": 24.5, "dip 1, GHz": 7.2, "dip 2, GHz": 12.5, "dip 3, GHz": 19.0,
        "dip 4, GHz": 22.5}},
}


# ------------------------------------------------------------------------------------- a cavity

def ring_resonances(inner: float, outer: float, height: float, below: float) -> list:
    """Frequencies of the resonances between two cylinders and two flat ends, all perfectly conducting, as
    ``(frequency, name)``. The name is TEM, TM or TE with the number of waves around and that of half waves
    along. Lengths in um."""
    from scipy.optimize import brentq
    from scipy.special import jv, jvp, yv, yvp

    k_most, out = 2 * np.pi * below / C0, []

    def add(kind, m, across, along):
        for p in along:
            f = C0 / (2 * np.pi) * np.hypot(across, p * np.pi / height)
            if f < below:
                out.append((float(f), f"{kind}{m}{p}"))

    halves = range(1, int(k_most * height / np.pi) + 1)
    add("TEM", 0, 0.0, halves)
    k = np.linspace(1e-3, 1, 4001) * k_most
    for m in range(int(k_most * outer) + 2):
        for kind, a, b, along in (("TM", jv, yv, (0, *halves)), ("TE", jvp, yvp, halves)):
            def ends(q, m=m, a=a, b=b):
                return a(m, q * inner) * b(m, q * outer) - a(m, q * outer) * b(m, q * inner)
            value = ends(k)
            for i in np.nonzero(value[1:] * value[:-1] < 0)[0]:
                add(kind, m, brentq(ends, k[i], k[i + 1], xtol=1e-14), along)
    return sorted(out)


def axisymmetric_cavity_resonator(out, fine: float = 1.0) -> dict:
    """"Axisymmetric Cavity Resonator": the space between two cylinders of 2.5 and 10 cm of radius and 10 cm
    of height. A few dipoles at places without symmetry ring all of its resonances."""
    from openem import resonance
    from openem.nb import backend
    from validation import run as cases

    started, a, b, h, low, high = time.time(), 2.5e4, 1e5, 1e5, 1.4e9, 2.59e9
    step = b / 30 / fine
    cylinder = {"center": (0, 0, 0), "length": em.inf, "axis": 2}
    spots = ((5.1e4, 1.3e4, -1.9e4, "Ex", 0.0), (-3.3e4, 4.7e4, 1.1e4, "Ez", 1.0),
             (1.7e4, -6.1e4, 2.9e4, "Ey", 2.2))
    # listened to 35 degrees further around, where no pattern of up to three waves around is small
    cos, sin = np.cos(np.radians(35)), np.sin(np.radians(35))
    backend.WORK_DIR = pathlib.Path(out) / "work"
    sim = em.Simulation(
        size=(2.1 * b, 2.1 * b, h), run_time=2.5e-7, shutoff=0, medium=em.Medium(),
        grid_spec=em.GridSpec.uniform(dl=step), subpixel=em.SubpixelSpec(pec=em.PECConformal()),
        structures=[em.Structure(geometry=em.Box(size=(em.inf,) * 3), medium=em.PECMedium()),
                    em.Structure(geometry=em.Cylinder(radius=b, **cylinder), medium=em.Medium()),
                    em.Structure(geometry=em.Cylinder(radius=a, **cylinder), medium=em.PECMedium())],
        sources=[em.PointDipole(center=(x, y, z), polarization=p, source_time=em.GaussianPulse(
            freq0=0.5 * (low + high), fwidth=0.5 * (high - low), phase=phase))
            for x, y, z, p, phase in spots],
        monitors=[em.FieldTimeMonitor(name=f"m{i}", center=(cos * x - sin * y, sin * x + cos * y, z),
                                      size=(0, 0, 0), fields=[p], start=2.5 / (high - low))
                  for i, (x, y, z, p, _) in enumerate(spots)],
        boundary_spec=em.BoundarySpec.all_sides(boundary=em.PECBoundary()),
        attrs={"openem": {"conformal": True}})
    data = backend.run(sim, task_name="cavity", verbose=False)
    signals = [getattr(data[f"m{i}"], spot[3]) for i, spot in enumerate(spots)]
    rings = resonance.find(signals[0].t.values, [s.values.ravel() for s in signals], (low, high),
                           weakest=1e-3)
    exact = {f"{name}, GHz": 1e-9 * f for f, name in ring_resonances(a, b, h, high)}
    values = {}
    for name, f in exact.items():
        near = rings.freq[abs(rings.freq / (1e9 * f) - 1) < 0.01]
        values[name] = 1e-9 * float(near[np.argmin(abs(near - 1e9 * f))]) if near.size else None
    return cases._save(out, {"case": "commercial", "which": "axisymmetric_cavity_resonator",
                             "options": {"which": "axisymmetric_cavity_resonator", "fine": fine},
                             "cells": int(np.prod(sim.grid.num_cells)), "values": values, "exact": exact,
                             "seconds": round(time.time() - started, 2)}, rings=rings.freq)


# ------------------------------------------------------------------------------------- cables

def _cable(name, rings, ports, low, high, points, end, *, fine, time) -> dict:
    """An air line of 40 mm between radii of 1 and 2 mm. ``rings`` stand on its outer wall."""
    (z0, z1), wide = (0.0, 40.0), (-2.2, 2.2)
    return {"title": name, "unit": "mm",
            "frequency": {"min": low, "max": high, "unit": "GHz", "points": points}, "ports": ports,
            "objects": [box("block", wide, wide, (z0, z1)),
                        {**rod("bore", (0, 0), (0, 0), (z0, z1), 2.0, "z"), "material": "air"},
                        *(part for n, (at, deep) in enumerate(rings) for part in (
                            rod(f"ring{n}", (0, 0), (0, 0), (at, at + 0.2), 2.0, "z"),
                            {**rod(f"hole{n}", (0, 0), (0, 0), (at, at + 0.2), 2.0 - deep, "z"),
                             "material": "air"})),
                        rod("pin", (0, 0), (0, 0), (z0, z1), 1.0, "z")],
            "drive": "all", "domain": {"center": [0, 0, 20], "size": [4.4, 4.4, 40]},
            "boundaries": {"x": "pec", "y": "pec", "z": ["pml", end]}, "run": {"time": time},
            "mesh": {"cells_per_wavelength": 15 * fine, "conformal": True,
                     "max_step": {"pin": [0.1 / fine, 0.1 / fine, 0.5 / fine],
                                  "bore": [0.1 / fine, 0.1 / fine, 0.5 / fine],
                                  **{f"ring{n}": [0.1 / fine, 0.1 / fine, 0.05 / fine]
                                     for n in range(len(rings))}}}}


def coaxial_cable_transient(out, fine: float = 1.0) -> dict:
    """"Transient Modeling of a Coaxial Cable": 40 mm of an air line that ends in a short, open, or in its own
    impedance, and a pulse of 20 GHz. The echoes as multiples of the pulse, from the S-parameters."""
    from validation import run as cases

    period = 1 / 20e9
    t = np.linspace(0, 5e-10, 2001)

    def pulse(t):
        return np.exp(-0.5 * ((t - 2 * period) / (period / 2)) ** 2) * np.sin(2 * np.pi * t / period)

    near, far = wave("1", (0, 0, 0), (4.4, 4.4, 0), "+"), wave("2", (0, 0, 40), (4.4, 4.4, 0), "-")
    values, curves = {}, {"time": t, "sent": pulse(t)}
    for name, end, ports in (("a short", "pec", [near]), ("an open end", "pmc", [near]),
                             ("a matched load", "pml", [near, far])):
        built, data, seconds = cases.solve(
            _cable("coaxial_cable_transient", [], ports, 0.5, 60, 120, end, fine=fine, time=4e-9), out)
        back = data.response("1", "1", t, pulse)
        curves[name.split()[-1]] = back
        late = np.linspace(2.4e-10, 3.0e-10, 1201)
        like = np.array([np.sum(back * pulse(t - d)) for d in late]) / np.sum(pulse(t) ** 2)
        at = int(np.argmax(np.abs(like)))
        values[f"echo of {name}"] = float(like[at])
        if end == "pec":
            values["until the echo, ns"] = 1e9 * float(late[at])
    return _result(out, "coaxial_cable_transient", fine, built, seconds, values, {
        "until the echo, ns": 2 * 40 / 299.792458, "echo of a short": -1.0, "echo of an open end": 1.0,
        "echo of a matched load": 0.0}, data, **curves)


def coaxial_low_pass_filter_transient(out, fine: float = 1.0) -> dict:
    """"Time-to-Frequency Fast Fourier Transform of a Coaxial Low-Pass Filter": the same line with five thin
    rings on its outer wall."""
    from validation import run as cases

    rings = [(40 - 27.9 - 0.2, 0.75), (40 - 23.9 - 0.2, 0.82), (19.9, 0.86), (23.9, 0.82), (27.9, 0.75)]
    built, data, seconds = cases.solve(_cable(
        "coaxial_low_pass_filter_transient", rings,
        [wave("1", (0, 0, 0), (4.4, 4.4, 0), "+"), wave("2", (0, 0, 40), (4.4, 4.4, 0), "-")],
        3, 57, 541, "pml", fine=fine, time=2e-8), out)
    f, s11, s21 = 1e-9 * data.freqs, np.abs(data.s_param("1", "1")), np.abs(data.s_param("2", "1"))
    k = int(np.argmax(s21 ** 2 < 0.5))
    half = float(np.interp(-0.5, -s21[[k - 1, k]] ** 2, f[[k - 1, k]]))
    dips = [float(f[i]) for i in range(1, f.size - 1)
            if s11[i] < min(s11[i - 1], s11[i + 1]) and f[i] < half]
    return _result(out, "coaxial_low_pass_filter_transient", fine, built, seconds,
                   {"passes half, GHz": half, **{f"dip {n}, GHz": d for n, d in enumerate(dips, 1)}},
                   {}, data)


MEASURES = (axisymmetric_cavity_resonator, coaxial_cable_transient, coaxial_low_pass_filter_transient)
