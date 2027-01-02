# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""People near antennas: what a head takes of the power. ``validation.comsol`` tells what the models share."""

from __future__ import annotations

import numpy as np

from openem import em, sar
from validation.comsol.lines import _result
from validation.comsol.shapes import antenna, box, circle, lofted, port, sheet

#: What the pages report: in their text or read off their plots.
PUBLISHED = {
    # the largest value that is written at the scale of figure 2, and the upper end of the scale of figure 3
    "sar_wifi_antenna": {"values": {"largest SAR, W/kg": 0.0157, "largest SAR of 1 g, W/kg": 0.0113}},
    # the largest value that is written at the scale of the last picture of the instructions
    "sar_in_human_head": {"values": {"largest SAR, W/kg": 2.17}},
    # read off figures 4 and 5
    "mri_coil": {"values": {
        **{f"circularity at {c:g} pF, m": v for c, v in (
            (26, 2.6), (27, 2.17), (28, 2.01), (28.5, 2.015), (29, 2.065), (30, 2.3))},
        **{f"spread of the field at {c:g} pF, V/m": v for c, v in (
            (26, 170), (27, 79), (28, 20), (28.5, 21), (29, 35), (30, 61))}}},
    # the red line of figure 4
    "mri_implant_heating": {"values": {"SAR at the reference point, W/kg": 1.065}},
}

#: The head of the standards for telephones, at 60 % of its size and in mm: heights, and for each the front
#: (the nose is left out), the back, half of the width, and how far forward the head is widest. At the lower
#: end it is cut off along a slope, which has a height for the front and one for the back. The pages read the
#: shape from a file; here it is measured in the two flat views of the page of ``sar_wifi_antenna``, to 1 mm.
HEAD = ((74.3, 74.3, -8, -3, 2.5, -5.5), (72.5, 72.5, -24, 13, 16, -5.5), (70, 70, -31.5, 20.5, 22.5, -6),
        (64, 64, -43.7, 31, 31.5, -7), (55, 55, -53, 42.5, 39, -6), (45, 45, -59, 49.5, 44, -5),
        (33.5, 33.5, -64, 54, 47.5, -3), (13, 13, -71, 57, 48.5, -12), (0, 0, -69, 55.3, 48, -17),
        (-13, -13, -69, 51, 47, -20), (-25, -25, -68, 43.7, 46.3, -22), (-40, -40, -71.5, 38.5, 44, -22),
        (-50, -46, -71, 38.5, 42, -18), (-65, -49.5, -66, 38.5, 39.5, -8), (-78, -52, -45.5, 38.5, 38.5, 0))


def head(scale: float = 1.0, material: str = "head") -> dict:
    """The head, ``scale`` times as large as :data:`HEAD` says: a stack of rounded outlines."""
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    s, c = (np.sign(f(a)) * np.abs(f(a)) ** 0.9 for f in (np.sin, np.cos))
    rings = []
    for at_front, at_back, front, back, half, widest in HEAD:
        y = widest + np.where(c < 0, c * (widest - front), c * (back - widest))
        z = at_front + (y - front) / (back - front) * (at_back - at_front)
        rings.append(np.stack([half * s, y, z], axis=1) * scale)
    return lofted("head", rings, material)


def _exposure(out, description: dict, f0: float, name: str, watts: float, weigh, reach, averages=()) -> tuple:
    """Run an antenna beside tissue and return the largest local SAR for ``watts`` sent to its port, the
    largest means over the masses ``averages`` in kg, and what the run says. ``weigh`` gives the density of
    the tissue from the permittivity in the middle of a cell, and ``reach`` the box that holds the tissue, in
    mm."""
    from validation import run as cases

    low, high = 1e3 * np.array(reach, dtype=float)
    where = dict(center=tuple((low + high) / 2), size=tuple(high - low), freqs=[f0])
    built, data, seconds = cases.solve(description, out, monitors=[
        em.FieldMonitor(name="heat", fields=("Ex", "Ey", "Ez"), colocate=False, **where),
        em.PermittivityMonitor(name="tissue", **where)])
    run = data.sim_data[name]
    power, edges = sar.absorbed(run["heat"], run["tissue"], run.simulation.grid)
    power = power * watts / data.power_available(name)                                # of a lumped port
    middle = [0.5 * (e[:-1] + e[1:]) for e in edges]
    cells = em.Grid(boundaries=em.Coords(**dict(zip("xyz", edges))))
    rho = weigh(run.simulation.epsilon_on_grid(cells, "centers", f0).real)
    local = np.where(rho > 0, power / np.maximum(rho, 1.0), 0.0)
    k = np.unravel_index(local.argmax(), local.shape)
    volume = np.diff(edges[0])[:, None, None] * np.diff(edges[1])[:, None] * np.diff(edges[2]) * 1e-18
    numbers = {"largest SAR, W/kg": float(local.max()),
               **{f"largest SAR of {1e3 * m:g} g, W/kg": float(sar.averaged(power, edges, rho, m).max())
                  for m in averages},
               "taken by the head, W": float((power * volume)[rho > 0].sum())}
    spot = [round(float(m[i]) / 1e3, 1) for m, i in zip(middle, k)]
    return numbers, spot, built, data, seconds


def sar_wifi_antenna(out, fine: float = 1.0) -> dict:
    """"SAR of a Human Head Next to a Wi-Fi Antenna": a patch on a board of 4 mm, fed by a line of 3.9 mm
    with two slots beside it, 50 mm beside a head of bone with a brain in it, at 2.45 GHz. The page drives its
    port of 50 ohm with 1 V, which is 10 mW to a matched antenna."""
    f0, a, notch = 2.45e9, 13.75, 1.95
    patch = [(-a, a), (-a, -a), (-7.95, -a), (-7.95, -4.5), (-notch, -4.5), (-notch, -25), (notch, -25),
             (notch, -4.5), (7.95, -4.5), (7.95, -a), (a, -a), (a, a)]
    brain = [[(35 * np.cos(t) * np.cos(p), -5 + 45 * np.cos(t) * np.sin(p), 40 + 25 * np.sin(t))
              for p in np.linspace(0, 2 * np.pi, 48, endpoint=False)]
              for t in np.radians(np.linspace(-87, 87, 30))]
    description = antenna(
        "sar_wifi_antenna", [
            head(), lofted("brain", brain, "brain"), box("board", (98, 102), (-25, 25), (-25, 25), "fr4"),
            {"name": "patch", "shape": "polygon", "axis": "x", "range": [98, 98], "material": "pec",
             "vertices": [list(p) for p in patch]}, box("ground", (102, 102), (-25, 25), (-25, 25))],
        port("feed", (100, 0, -25), (4, 2 * notch, 0), "x"), 2.0, 3.0, 101, [2.45], 32, fine=fine,
        max_step={"board": [0.5, 0.5, 0.5], "brain": [1.0] * 3, "head": [2.0] * 3})
    description["materials"] = {"fr4": {"permittivity": 4.5, "conductivity": 0.004},
                                "brain": {"permittivity": 54.7, "conductivity": 2.09},
                                "head": {"permittivity": 11.35, "conductivity": 0.4}}
    numbers, spot, built, data, seconds = _exposure(
        out, description, f0, "feed", 1 / 100, lambda e: np.select([e > 33, e > 6], [1000.0, 2000.0]),
        ((-50, -73, -80), (50, 59, 77)), (1e-3,))
    result = _result(out, "sar_wifi_antenna", fine, built, seconds, numbers, {}, data)
    return {**result, "hottest at, mm": spot}


def sar_in_human_head(out, fine: float = 1.0) -> dict:
    """"Specific Absorption Rate (SAR) in the Human Brain": a patch of 60 mm on a board of 4 mm beside a head,
    at 835 MHz. The page takes the tissue from pictures of a real head, in a file; here the whole head has the
    permittivity that its figure 1 shows along the outside, 33, and the conductivity that its formulas give
    along with it. The page drives its port of 75 ohm with 45.5 V."""
    f0 = 835e6
    there = (33 + 50 - 58.13) / (58.13 * 4e-4)                     # the value in the file that gives 33
    patch = [(-30, 20), (-2.5, 20), (-2.5, 10), (2.5, 10), (2.5, 20), (30, 20), (30, 80), (-30, 80)]
    description = antenna(
        "sar_in_human_head", [
            head(1 / 0.6), box("board", (98, 102), (-40, 40), (10, 90), "pcb"),
            {"name": "patch", "shape": "polygon", "axis": "x", "range": [98, 98], "material": "pec",
             "vertices": [list(p) for p in patch]}, box("ground", (102, 102), (-40, 40), (10, 90))],
        port("feed", (100, 0, 10), (4, 5, 0), "x", 75), 0.7, 1.0, 61, [0.835], 90, fine=fine,
        max_step={"board": [0.7, 1.0, 1.0], "head": [2.5] * 3})
    description["materials"] = {"pcb": {"permittivity": 5.23},
                                "head": {"permittivity": 33, "conductivity": 1.15 * (1 + 2e-4 * there) - 1}}
    numbers, spot, built, data, seconds = _exposure(
        out, description, f0, "feed", 45.5 ** 2 / 150, lambda e: np.where(e > 17, 1050.0, 0.0),
        ((-83, -122, -134), (83, 98, 127)), (1e-3, 1e-2))
    result = _result(out, "sar_in_human_head", fine, built, seconds, numbers, {}, data)
    return {**result, "hottest at, mm": spot}


def _birdcage(name: str, radius: float, height: float, capacitance: float, ends, cell: float, size: float, *,
              fine: float, **more) -> dict:
    """A coil like a birdcage around the z axis, in mm: two rings 15 mm high at its ends, and eight strips of
    6 degrees between them, the first along x, each with gaps of 10 mm at both ends and in the middle. The
    gaps hold capacitors in pF, but for the two in the middle of the strips ``ends``, which are ports. Around
    it stands a tube that is 100 mm wider and 100 mm longer. A strip at an angle to the grid is a staircase,
    so each capacitor is split into wires side by side, one a cell, and strips and rings are two cells thick,
    so that the staircase has no holes. The coil of the page is a surface, to which this one comes only as the
    cells shrink. The domain is a cube of ``size``."""
    def tube(name, r, low, high):
        return {**sheet(name, circle(r + cell), low, [circle(r - cell)]), "range": [low, high]}

    top, low = height / 2, height / 2 - 15
    gaps, arc = (5 - low, 0, low - 5), np.radians(3)
    objects = [tube("shield", radius + 100 + cell, -top - 50, top + 50), tube("top", radius, low, top),
               tube("bottom", radius, -top, -low)]
    elements = []
    for k in range(8):
        middle = np.pi / 4 * k
        turns = middle + np.linspace(-arc, arc, 7)
        outline = [(r * np.cos(q), r * np.sin(q)) for r, qs in ((radius + cell, turns),
                                                                (radius - cell, turns[::-1])) for q in qs]
        objects += [{**sheet(f"strip {k} {part}", outline, a), "range": [a, b]}
                    for part, a, b in (("below", 10 - low, -5), ("above", 5, low - 10))]
        along = np.array([-np.sin(middle), np.cos(middle)])
        step = cell / np.abs(along).max()
        n = max(int(2 * radius * arc / step), 1)
        for i, z in enumerate(gaps):
            for m in range(0 if (i == 1 and k in ends) else n):
                x, y = radius * np.array([np.cos(middle), np.sin(middle)]) + (m - (n - 1) / 2) * step * along
                elements.append({"name": f"c{k}-{i}-{m}", "center": [float(x), float(y), float(z)],
                                 "size": [0.0, 0.0, 10.0], "voltage_axis": "z",
                                 "capacitance": capacitance * 1e-12 / n})
    wide, reach = 2 * (radius + cell) * np.sin(arc), radius + 10                      # as wide as it is drawn
    ports = []
    for number, k in enumerate(ends, start=1):
        x, y = (round(float(v), 9) for v in (np.cos(np.pi / 4 * k), np.sin(np.pi / 4 * k)))
        ports.append(port(str(number), (radius * x, radius * y, 0), (wide * abs(y), wide * abs(x), 10)))
    # heights where the metal changes
    zones = {"low": (5 - top, 30), "middle": (0, 15), "high": (top - 5, 30)}
    steps = {"shield": [2 * cell, 2 * cell, 20 / fine],
             **{f"zone {zone}": [cell, cell, 2.5 / fine] for zone in zones}}
    return {
        "title": name, "unit": "mm", "frequency": {"min": 54, "max": 74, "unit": "MHz", "points": 201},
        "objects": [*(box(f"zone {zone}", (-reach, reach), (-reach, reach), (z - d / 2, z + d / 2), "air")
                      for zone, (z, d) in zones.items()), *objects],
        "elements": elements, "ports": ports, "domain": {"center": [0, 0, 0], "size": [size] * 3},
        "boundaries": {"x": "pml", "y": "pml", "z": "pml"}, "run": {"time": 12e-6},  # 4 suffice at 28 pF
        "mesh": {"cells_per_wavelength": 20 * fine, "max_step": steps}, **more}


def _for_volts(data, name: str, volts: float) -> float:
    """What turns the field of a run into V/m for a port of 50 ohm with an incident wave of ``volts``."""
    return 1e6 * np.sqrt(volts ** 2 / 100 / data.power_available(name))


def mri_coil(out, fine: float = 1.0, capacitance: float = 28.0) -> dict:
    """"MRI Birdcage Coil", with nothing in the coil, which has a radius of 240 mm and a height of 300 mm. Two
    ports of 200 V, 90 degrees and a quarter of a period apart. The coil is turned here so that both lie along
    the grid, and one port is run: turned by 90 degrees, its field is that of the other. How round the
    magnetic field turns and how even the electric field is, along a circle of 150 mm in the middle."""
    import xarray as xr

    from validation import run as cases

    f0 = 63.87e6
    description = _birdcage("mri_coil", 240, 300, capacitance, (0, 2), 4 / fine, 1000, fine=fine, drive="1")
    cut = em.FieldMonitor(center=(0, 0, 0), size=(3.3e5, 3.3e5, 0), freqs=[f0], name="cut")
    built, data, seconds = cases.solve(description, out, monitors=[cut], verbose=True)
    run, size = data.sim_data["1"]["cut"], _for_volts(data, "1", 200)
    angle = np.radians(np.arange(360.0))

    def both(kind, radius):
        """A field of both ports along a circle, its three components."""
        at = {"x": xr.DataArray(1e3 * radius * np.cos(angle), dims="a"),
              "y": xr.DataArray(1e3 * radius * np.sin(angle), dims="a")}
        x, y, z = (size * getattr(run, kind + c).isel(f=0, z=0).interp(**at).values for c in "xyz")
        return np.stack([x, y, z]) + 1j * np.roll(np.stack([-y, x, z]), 90, axis=1)

    flux, e = 4e-7 * np.pi * both("H", 150.0), np.linalg.norm(both("E", 150.0), axis=0)
    right, left = np.abs(flux[0] - 1j * flux[1]), np.abs(flux[0] + 1j * flux[1])
    ratio = np.abs(20 * np.log10((right + left) / np.abs(right - left)))
    middle = np.linalg.norm(4e-7 * np.pi * both("H", 1.0), axis=0).mean()
    result = _result(out, "mri_coil", fine, built, seconds, {
        f"circularity at {capacitance:g} pF, m": float(ratio.mean() * 2 * np.pi * 0.15),
        f"spread of the field at {capacitance:g} pF, V/m": float(np.std(e)),
        f"flux density in the middle at {capacitance:g} pF, uT": float(1e6 * middle)}, {}, data)
    result["options"]["capacitance"] = capacitance
    return result


def _sheet_coil(radius: float, height: float, ends, turn: float) -> tuple[list, list]:
    """The coil of :func:`_birdcage` as the page has it, of metal without a thickness, for :mod:`openem.fem`:
    its structures, and a port of 50 ohm in every gap, two of which ``ends`` names. Rings, strips and shield
    are flat pieces between points of the circles, and the first strip lies ``turn`` degrees from the x axis.
    The ports are those of the upper half: by symmetry the lower gaps are driven as the upper ones are."""
    from openem.rf import LumpedPort

    def piece(name, r, start, stop, low, high):
        middle, half = np.radians((start + stop) / 2), np.radians((stop - start) / 2)
        at = 1e3 * r * np.cos(half) * np.array([np.cos(middle), np.sin(middle)])
        flat = em.Box(size=(0, 2e3 * r * np.sin(half), 1e3 * (high - low))).rotated(middle, 2)
        return em.Structure(name=name, medium=em.PECMedium(),
                            geometry=flat.translated(*at, 500 * (high + low)))

    top, low, pieces, ports = height / 2, height / 2 - 15, [], []
    for k in range(8):
        middle = turn + 45 * k
        turns = [middle - 3, *np.linspace(middle + 3, middle + 42, 7)]
        for z0, z1 in ((low, top), (-top, -low)):
            pieces += [piece("coil", radius, a, b, z0, z1) for a, b in zip(turns[:-1], turns[1:])]
        pieces += [piece("coil", radius, *turns[:2], a, b) for a, b in ((5, low - 10), (10 - low, -5))]
        at, half = np.radians(middle), np.radians(3)
        x, y = 1e3 * radius * np.cos(half) * np.array([np.cos(at), np.sin(at)])
        ports += [LumpedPort(name, (x, y, 1e3 * z), (0, 2e3 * radius * np.sin(half), 1e4), 2, turn=middle)
                  for name, z in ((ends.get(k, f"middle {k}"), 0), (f"top {k}", low - 5))]
    return pieces + [piece("shield", radius + 100, a, a + 3.75, -top - 50, top + 50)
                     for a in turn + np.arange(0, 360, 3.75)], ports


def mri_implant_heating(out, fine: float = 1.0) -> dict:
    """"RF Implant Heating in MRI", without the implant and the vertebrae, which the page reads from files:
    the SAR of the brick of jelly alone, at the reference point 20 mm from its wall, opposite the place of the
    implant. The brick of 90 x 420 x 650 mm stands in a coil with a radius of 420 mm and a height of 975 mm,
    with capacitors of 29.5 pF and ports of 540 V, a quarter of a period apart.

    The coil is solved by :mod:`openem.fem` as the page draws it, of metal without a thickness: thicker walls
    move its resonances, and one of them lies within 1 % of the 63.87 MHz of the page. Every gap is a port,
    and the capacitors are put in afterwards: each sends back ``g = (z - R) / (z + R)`` of the wave
    ``b = S a`` that reaches it, so that the waves into the gaps are ``a = (1 - g S)^-1 a0``. With 50 ohm in
    the gaps nothing rings, and five solutions give the fields at every frequency between them."""
    import time

    from scipy.interpolate import CubicSpline

    from openem import fem

    f0, sigma, rho, started = 63.87e6, 0.47, 993.31 + 1.32 + 10, time.time()
    coil, ports = _sheet_coil(420, 975, {6: "1", 4: "2"}, -19.5)
    brick = em.Structure(name="brick", geometry=em.Box(size=(9e4, 4.2e5, 6.5e5)),
                         medium=em.Medium(permittivity=80, conductivity=1e-6 * sigma))
    solved = np.array([57e6, 60e6, f0, 66e6, 69e6])
    line = em.FieldMonitor(size=(0, 4.2e5, 0), fields=("Ex", "Ey", "Ez"), freqs=solved, name="line")
    sim = em.Simulation(size=(2.2e6,) * 3, structures=[brick, *coil], monitors=[line], run_time=1e-6,
                        symmetry=(0, 0, -1), grid_spec=em.GridSpec.uniform(dl=5e3),
                        boundary_spec=em.BoundarySpec.all_sides(boundary=em.PML()))
    info = {}
    data = fem.run(sim, ports, solved, order=3, density=fine, edges=1, finest=1e4, shell=8e5,
                   sizes={"brick": 3e4, "shield": 6e4}, info=info)
    along = [data.sim_data[p.name]["line"] for p in ports]
    places = {"reference point": -190e3, "place of the rod": 188.25e3}
    y = along[0].Ex.y.values
    field = np.array([[[np.interp(at, y, v) for v in getattr(run, c).values[0, :, 0].T] for c in line.fields]
                      for run in along for at in places.values()])
    field = field.reshape(len(ports), len(places), 3, len(solved))                   # of a source of 1 V
    s_at, field_at = CubicSpline(solved, data.s), CubicSpline(solved, np.moveaxis(field, -1, 0))

    feeds = [data.names.index(name) for name in "12"]
    held = ~np.isin(np.arange(len(ports)), feeds)

    def driven(f) -> tuple:
        """The part of the power of each port that is lost, and the SAR at the two places in W/kg."""
        z, s = 1 / (2j * np.pi * f * 29.5e-12), s_at(f)
        g = np.where(held, (z - 50) / (z + 50), 0)
        waves = np.linalg.solve(np.eye(len(ports)) - g[:, None] * s, np.eye(len(ports))[:, feeds])
        lost = 1 - np.sum(np.abs((s @ waves)[feeds]) ** 2, axis=0)
        # a source of 1 V sends a wave of 1/2 V; the phase of the fields runs the other way round in time
        size = 2 * 540 * 1e6 * np.conj(waves @ [1, 1j])
        e = np.einsum("p,pqc->qc", size, field_at(f))
        return lost, sigma * np.sum(np.abs(e) ** 2, axis=1) / (2 * rho)

    freqs = np.linspace(58e6, 68e6, 1001)
    lost, rates = (np.array(v) for v in zip(*(driven(f) for f in freqs)))
    values = {f"SAR at the {name}, W/kg": float(v) for name, v in zip(places, driven(f0)[1])}
    for name, low, high in (("lower", 61, 63.3), ("upper", 63.3, 66)):
        part = (freqs > 1e6 * low) & (freqs < 1e6 * high)
        values[f"{name} resonance, MHz"] = float(freqs[part][lost[part, 0].argmax()] / 1e6)
    values |= {f"SAR at the reference point at {f} MHz": float(driven(1e6 * f)[1][0]) for f in range(60, 67)}
    from validation import run as cases
    return cases._save(out, {
        "case": "commercial", "which": "mri_implant_heating",
        "options": {"which": "mri_implant_heating", "fine": fine},
        "cells": info["cells"], "unknowns": info["unknowns"], "warnings": [],
        "seconds": round(time.time() - started, 2), "values": values, "exact": {}},
        freq=freqs, lost=lost, rates=rates)


SWEEP = {"mri_coil": [{"capacitance": c} for c in (26.0, 27.0, 28.0, 28.5, 29.0, 30.0)]}
MODELS = ()
MEASURES = (sar_wifi_antenna, sar_in_human_head, mri_coil, mri_implant_heating)
