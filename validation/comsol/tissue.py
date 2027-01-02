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
              fine: float, body=(), **more) -> dict:
    """A coil like a birdcage around the z axis, in mm: two rings 15 mm high at its ends, and eight strips of
    6 degrees between them, the first along x, each with gaps of 10 mm at both ends and in the middle. The
    gaps hold capacitors in pF, but for the two in the middle of the strips ``ends``, which are ports. Around
    it stands a tube that is 100 mm wider and 100 mm longer. A strip at an angle to the grid is a staircase,
    so each capacitor is split into wires side by side, one a cell, and strips and rings are two cells thick,
    so that the staircase has no holes. The coil of the pages is a surface, to which this one comes only as
    the cells shrink. ``body`` lies in the coil; the domain is a cube of ``size``."""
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
             **{f"zone {zone}": [cell, cell, 2.5 / fine] for zone in zones}, **more.pop("max_step", {})}
    return {
        "title": name, "unit": "mm", "frequency": {"min": 54, "max": 74, "unit": "MHz", "points": 201},
        "objects": [*(box(f"zone {zone}", (-reach, reach), (-reach, reach), (z - d / 2, z + d / 2), "air")
                      for zone, (z, d) in zones.items()), *objects, *body],
        "elements": elements, "ports": ports, "domain": {"center": [0, 0, 0], "size": [size] * 3},
        "boundaries": {"x": "pml", "y": "pml", "z": "pml"}, "run": {"time": 4e-6},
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
    built, data, seconds = cases.solve(description, out, monitors=[cut])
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


def mri_implant_heating(out, fine: float = 1.0, capacitance: float = 29.5) -> dict:
    """"RF Implant Heating in MRI", without the implant and the vertebrae, which the page reads from files:
    the SAR of the brick of jelly alone, at the point that mirrors the rod of the implant, 21.75 mm from the
    far wall. The brick of 90 x 420 x 650 mm stands in a coil with a radius of 420 mm and a height of 975 mm,
    with capacitors of 29.5 pF and ports of 540 V, a quarter of a period apart. Everything is turned here by
    19.5 degrees, so that the ports lie along the grid. That the coil is built like that of ``mri_coil`` and
    which strips hold the ports is read from the page's pictures and from its numbers of the faces."""
    import pathlib
    import time

    from openem import rf
    from openem import spec as sp
    from openem.nb import backend

    f0, turn, rho, sigma = 63.87e6, np.radians(19.5), 993.31 + 1.32 + 10, 0.47
    c, s = np.cos(turn), np.sin(turn)
    brick = {**sheet("brick", [(c * x - s * y, s * x + c * y) for x, y in (
        (-45, -210), (45, -210), (45, 210), (-45, 210))], -325), "range": [-325, 325], "material": "jelly"}
    description = _birdcage(
        "mri_implant_heating", 420, 975, capacitance, (6, 4), 7 / fine, 2200, fine=fine, body=[brick],
        drive={"together": [{"port": "1"}, {"port": "2", "phase": 90}]},
        materials={"jelly": {"permittivity": 80, "conductivity": sigma}}, max_step={"brick": 7 / fine},
        run={"time": 12e-6})       # one of its resonances rings on: after 4 us S is still off by up to 0.13
    built = sp.build(description)
    cut = em.FieldMonitor(center=(0, 0, 0), size=(5e5, 5e5, 0), freqs=[f0], name="cut")
    backend.WORK_DIR, started = pathlib.Path(out) / "work", time.time()
    data = rf.solve_together(built.sim.updated_copy(monitors=[cut]), built.ports, built.freqs, **built.feeds)
    # an incident wave of 540 V at each of the two ports of 50 ohm
    power = data.power_available()[int(np.argmin(np.abs(data.freqs - f0)))]
    field, volts = data.sim_data["cut"], 1e6 * np.sqrt(2 * 540 ** 2 / 100 / power)

    def rate(x, y):
        """The SAR in W/kg at a point of the brick, in mm along its sides, in the middle of its height."""
        at = {"x": 1e3 * (c * x - s * y), "y": 1e3 * (s * x + c * y)}
        e = [complex(volts * getattr(field, "E" + q).isel(f=0, z=0).interp(**at)) for q in "xyz"]
        return sigma * np.sum(np.abs(e) ** 2) / (2 * rho)

    return _result(out, "mri_implant_heating", fine, built, time.time() - started, {
        "SAR at the reference point, W/kg": rate(0, 188.25),
        "SAR at the place of the rod, W/kg": rate(0, -188.25)}, {}, None)


SWEEP = {"mri_coil": [{"capacitance": c} for c in (26.0, 27.0, 28.0, 28.5, 29.0, 30.0)],
         "mri_implant_heating": [{"capacitance": c} for c in (29.5, 31.5)]}
MODELS = ()
MEASURES = (sar_wifi_antenna, sar_in_human_head, mri_coil, mri_implant_heating)
