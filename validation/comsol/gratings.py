# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Light on layers and gratings, one wavelength and one angle a run: the share of its power in every
order that returns and that goes on. ``validation.comsol`` tells what the models share."""

from __future__ import annotations

import pathlib
import time

import numpy as np

C0 = 299_792_458.0

#: What the pages report, read off their plots.
PUBLISHED = {
    "spp_otto_kretschmann": {"values": {
        "otto, angle of the dip deg": 48.87, "otto, reflected there": 0.055,
        "kretschmann, angle of the dip deg": 49.0, "kretschmann, reflected there": 0.065}},
    "plasmonic_wire_grating": {"values": {
        "s, passed at 0 deg": 0.515, "s, reflected at 0 deg": 0.05,
        "p, passed at 0 deg": 0.34, "p, passed at 58.5 deg": 0.31}},
    "hexagonal_grating": {"values": {
        "s, reflected at 0.9 um": 0.65, "s, reflected at 1.0 um": 0.5, "s, reflected at 1.1 um": 0.94,
        "p, order (-1,-1) at 0.9 um": 0.33, "p, order (-1,-1) at 1.1 um": 0.88}},
}


def orders(folder, name, structures, cell, z, heights, wavelength, step, angle, pol, azimuth=0.0,
           above=None, layers=12, floor=None, subpixel=True) -> tuple:
    """A plane wave from above on one cell of a periodic structure.

    Args:
        cell: Period along x and y in um; 0 along y where nothing changes along it.
        z: Lowest and highest coordinate of the domain.
        heights: Where the wave starts, and where the orders are taken that return and that go on
            (None when nothing goes on).
        step: Size of the cells of the grid in um, one number or one per axis.
        angle: Between the direction of the wave and the normal in degrees, in the medium ``above``.
        azimuth: Direction it is tilted towards, in degrees from +x.
        pol: "s", the electric field across the plane of incidence, or "p", in it.
        floor: The boundary below, where it is not an absorber.
        subpixel: ``Simulation.subpixel``, how cells that hold two media are treated.

    Returns the shares ``{"back": {(m, n): (in s, in p)}, "on": {...}}`` and the number of cells."""
    from openem import em
    from openem.nb import backend

    backend.WORK_DIR = pathlib.Path(folder) / "work"
    f0, above = C0 / wavelength * 1e6, above or em.Medium()
    everywhere = (em.inf, em.inf, 0)
    wave = em.PlaneWave(
        center=(0, 0, heights[0]), size=everywhere, direction="-",
        source_time=em.GaussianPulse(freq0=f0, fwidth=f0 / 15), angle_theta=np.radians(angle),
        angle_phi=np.radians(azimuth) + np.pi,            # a wave that goes down is turned the other way
        pol_angle={"p": 0.0, "s": np.pi / 2}[pol])
    sides = [em.Boundary.bloch_from_source(wave, d, axis, above) if d else em.Boundary.periodic()
             for axis, d in enumerate(cell)]
    edge = em.PML(num_layers=layers)
    faces = [("back", heights[1], "+"), ("on", heights[2], "-")]
    steps = np.broadcast_to(step, 3)
    sim = em.Simulation(
        center=(0, 0, sum(z) / 2), size=(*cell, z[1] - z[0]), structures=structures, run_time=3e-12,
        shutoff=1e-9, subpixel=subpixel, sources=[wave], medium=above,
        grid_spec=em.GridSpec(**{f"grid_{a}": em.UniformGrid(dl=float(d)) for a, d in zip("xyz", steps)}),
        monitors=[em.DiffractionMonitor(name=n, center=(0, 0, at), size=everywhere, freqs=[f0], normal_dir=d)
                  for n, at, d in faces if at is not None],
        boundary_spec=em.BoundarySpec(x=sides[0], y=sides[1], z=em.Boundary(minus=floor or edge, plus=edge)))
    data = backend.run(sim, task_name=name, verbose=False)
    shares = {"on": {}}
    for d in data.data:
        power = abs(d.amps.isel(f=0)) ** 2
        shares[d.monitor.name] = {
            (int(m), int(n)): tuple(float(power.sel(orders_x=m, orders_y=n, polarization=q)) for q in "sp")
            for m in power.orders_x.values for n in power.orders_y.values}
    return shares, int(np.prod(sim.grid.num_cells))


def transfer(wavelength, index, pol, permittivities, thicknesses) -> tuple:
    """The matrix that takes the two waves behind layers to those before them, and the admittances of all
    the media. The first and the last permittivity are those of the half spaces, and the waves go along the
    layers with the ``index``."""
    k0 = 2 * np.pi / wavelength
    eps = np.asarray(permittivities, dtype=complex)
    kz = k0 * np.sqrt(eps - index ** 2 + 0j)
    kz = np.where(kz.imag < 0, -kz, kz)
    q = kz if pol == "s" else kz / eps                    # of the field along the faces: E for s, H for p
    m = np.eye(2, dtype=complex)
    for i in range(eps.size - 1):
        ratio = q[i + 1] / q[i]
        m = m @ (0.5 * np.array([[1 + ratio, 1 - ratio], [1 - ratio, 1 + ratio]]))
        if i < len(thicknesses):
            turn = 1j * kz[i + 1] * thicknesses[i]
            m = m @ np.diag([np.exp(-turn), np.exp(turn)])
    return m, q


def stack(wavelength, angle, pol, permittivities, thicknesses) -> tuple[float, float]:
    """Shares of the power that layers reflect and pass. The wave comes from the first half space at
    ``angle`` degrees."""
    index = np.sqrt(complex(permittivities[0])) * np.sin(np.radians(angle))
    m, q = transfer(wavelength, index, pol, permittivities, thicknesses)
    return float(abs(m[1, 0] / m[0, 0]) ** 2), float(abs(1 / m[0, 0]) ** 2 * (q[-1] / q[0]).real)


def _result(out, which, fine, cells, started, values, exact=None, **curves) -> dict:
    from validation import run as cases

    return cases._save(out, {
        "case": "commercial", "which": which, "options": {"which": which, "fine": fine}, "cells": cells,
        "seconds": round(time.time() - started, 2), "values": values, "exact": exact or {}}, **curves)


def spp_otto_kretschmann(out, fine: float = 1.0) -> dict:
    """Light of 500 nm from a prism with an index of 1.4 on silver, behind 500 nm of air (Otto), and on
    50 nm of silver with air behind it (Kretschmann). The angle at which it turns into a wave along the
    silver, and what is reflected there."""
    from openem import em

    lam, n, k = 0.5, 0.05, 3.130884
    silver = em.medium_from_nk(n, k, C0 / lam * 1e6)
    prism = em.Medium(permittivity=1.4 ** 2)
    silver_eps = (n + 1j * k) ** 2
    angle = np.array([45, 46, 47, 48, 48.4, 48.6, 48.7, 48.8, 48.9,
                      49, 49.1, 49.2, 49.4, 49.7, 50, 51, 53, 55])
    wide, step = 0.02, 0.005 / fine
    setups = {
        "otto": ([(-5.0, -0.5, silver), (-0.5, 0.0, em.Medium())], [1.96, 1.0, silver_eps], [lam]),
        "kretschmann": ([(-5.0, -0.05, em.Medium()), (-0.05, 0.0, silver)], [1.96, silver_eps, 1.0], [0.05])}
    values, exact, curves, started = {}, {}, {"angle": angle}, time.time()
    for name, (slabs, eps, thick) in setups.items():
        structures = [em.Structure(geometry=em.Box.from_bounds((-1, -1, a), (1, 1, b)), medium=m)
                      for a, b, m in slabs]
        back = []
        for i, v in enumerate(angle):
            shares, cells = orders(out, f"{name}{i}", structures, (wide, 0), (-1.2, 1.0), (0.4, 0.7, None),
                                   lam, (wide / 4, 1, step), v, "p", above=prism, layers=24,
                                   subpixel=em.SubpixelSpec(metal=em.VolumetricAveraging()))
            back.append(sum(shares["back"][0, 0]))
        true = np.array([stack(lam, v, "p", eps, thick)[0] for v in angle])
        curves |= {f"{name}_reflected": np.array(back), f"{name}_exact": true}
        for into, curve in ((values, np.array(back)), (exact, true)):
            j = int(np.clip(curve.argmin(), 1, angle.size - 2))
            p = np.polyfit(angle[j - 1:j + 2] - angle[j], curve[j - 1:j + 2], 2)
            at = -p[1] / (2 * p[0])
            into[f"{name}, angle of the dip deg"] = float(angle[j] + at)
            into[f"{name}, reflected there"] = float(np.polyval(p, at))
    return _result(out, "spp_otto_kretschmann", fine, cells, started, values, exact, **curves)


def plasmonic_wire_grating(out, fine: float = 1.0) -> dict:
    """"Plasmonic Wire Grating": silver wires of 80 nm radius every 400 nm, half sunk into a glass with an
    index of 1.2, under light of 441 nm from the air, at angles from 0 to 81 degrees."""
    from openem import em

    lam, period, step = 0.441, 0.4, 0.004 / fine
    wire = em.medium_from_nk(1.401, 1.927, C0 / lam * 1e6)
    glass = em.Box.from_bounds((-1, -1, -5), (1, 1, 0))
    structures = [
        em.Structure(geometry=glass, medium=em.Medium(permittivity=1.44)),
        em.Structure(geometry=em.Cylinder(center=(0, 0, 0), radius=0.08, length=em.inf, axis=1), medium=wire)]
    angle, started = np.arange(0, 82, 4.5), time.time()
    values, curves = {}, {"angle": angle}
    for pol in "sp":
        for i, v in enumerate(angle):
            shares, cells = orders(out, f"{pol}{i}", structures, (period, 0), (-0.8, 0.9), (0.5, 0.7, -0.5),
                                   lam, step, v, pol, layers=40)
            for side, label in (("back", "r"), ("on", "t")):
                for m in (-1, 0, 1):
                    row = curves.setdefault(f"{pol}_{label}{m}", np.zeros(angle.size))
                    row[i] = sum(shares[side].get((m, 0), (0.0,)))
        for v, label in ((0, "0"), (58.5, "58.5")):
            i = int(np.argmin(abs(angle - v)))
            values |= {f"{pol}, passed at {label} deg": float(curves[f"{pol}_t0"][i]),
                       f"{pol}, reflected at {label} deg": float(curves[f"{pol}_r0"][i])}
    return _result(out, "plasmonic_wire_grating", fine, cells, started, values, **curves)


def hexagonal_grating(out, fine: float = 1.0) -> dict:
    """"Hexagonal Grating": half spheres of 250 nm radius on a conducting floor, 866 nm apart in a hexagonal
    pattern, under light of 0.9 to 1.1 um, 60 degrees from the normal and 12 degrees from the line
    between two corners of a hexagon. The orders are counted along the two shortest steps of the pattern."""
    from openem import em

    long, short, step = 1.5, 0.75 ** 0.5, 0.02 / fine
    structures = [em.Structure(geometry=em.Sphere(center=(x, y, 0), radius=0.25), medium=em.PEC)
                  for x, y in [(0, 0)] + [(a * long / 2, b * short / 2) for a in (-1, 1) for b in (-1, 1)]]
    # of the rectangular cell with two of them only the orders with an even sum carry power
    named = {"(0,0)": (0, 0), "(-1,-1)": (-2, 0), "(0,-1)": (-1, -1)}
    lam, started = np.round(np.arange(0.9, 1.101, 0.02), 3), time.time()
    values, curves = {}, {"wavelength": lam}
    steps = (long / round(long / step), short / round(short / step), step)
    for pol in "sp":
        for i, w in enumerate(lam):
            shares, cells = orders(out, f"{pol}{i}", structures, (long, short), (0, 1.9), (1.0, 1.4, None),
                                   w, steps, 60, pol, azimuth=12, layers=24, floor=em.PECBoundary())
            for label, at in named.items():
                for q, share in zip("sp", shares["back"].get(at, (0.0, 0.0))):
                    curves.setdefault(f"{pol}_{label}_{q}", np.zeros(lam.size))[i] = share
            curves.setdefault(f"{pol}_all", np.zeros(lam.size))[i] = sum(map(sum, shares["back"].values()))
        for w in (0.9, 1.0, 1.1):
            i = int(np.argmin(abs(lam - w)))
            values |= {f"{pol}, reflected at {w} um": float(curves[f"{pol}_(0,0)_{pol}"][i]),
                       f"{pol}, order (-1,-1) at {w} um": float(curves[f"{pol}_(-1,-1)_p"][i])}
    return _result(out, "hexagonal_grating", fine, cells, started, values, **curves)


MODELS = ()
MEASURES = (spp_otto_kretschmann, plasmonic_wire_grating, hexagonal_grating)
