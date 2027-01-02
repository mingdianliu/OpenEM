# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Bodies that a field heats: a potato in two ovens. ``validation.comsol`` tells what the models share."""

from __future__ import annotations

import numpy as np

from openem import em
from validation.comsol.lines import _result
from validation.comsol.shapes import box, rod, wave

EPS0 = 8.8541878128e-12

#: What the pages report: in their text or read off their plots.
PUBLISHED = {
    "microwave_oven": {"values": {"share taken by the potato": 0.631}},
    # read off the curve of figure 2
    "rf_heating": {"values": {"warmer after 15 s by, K": 2.65, "warmer after 30 s by, K": 4.5}},
    # the start, the end and the turning points of its figure 7 over the first half of a turn
    "rotating_microwave_oven": {"values": {
        "share that goes in, 0 degrees": 0.68, "share that goes in, 42 degrees": 0.545,
        "share that goes in, 55 degrees": 0.655, "share that goes in, 88 degrees": 0.495,
        "share that goes in, 143 degrees": 0.955, "share that goes in, 180 degrees": 0.665}},
}


def _oven(out, name, fine: float, size, guide, plate, potato, permittivity, f0: float = 2.45,
          metal: str = "pec", run: dict | None = None) -> tuple:
    """A box with a waveguide of 78 mm x 18 mm in the middle of one side under its roof, and in it a
    glass plate and a ball of a lossy material; lengths in mm. Returns the shares of the power of the
    waveguide that come back and that the ball takes, and what the run says."""
    from openem import waveports
    from validation import run as cases

    (x0, x1), deep, high = size
    (g0, g1), face = guide  # where it begins and ends along x; its outer end
    (px, py, low, top, radius, glass), (bx, by, bz, ball) = plate, potato
    wall = 6.0
    objects = [box("walls", (min(x0, g0) - wall * (g0 > x0), max(x1, g1) + wall * (g1 < x1)),
                   (-deep / 2 - wall, deep / 2 + wall), (-wall, high + wall), metal),
               box("oven", (x0, x1), (-deep / 2, deep / 2), (0, high), "air"),
               box("guide", (g0, g1), (-39, 39), (high - 18, high), "air"),
               {"name": "potato", "shape": "sphere", "center": [bx, by, bz], "radius": ball,
                "material": "potato"},
               {**rod("plate", (px, px), (py, py), (low, top), radius, "z"), "material": "glass"}]
    face_x = g0 if face == "low" else g1
    description = {
        "title": name, "unit": "mm", "frequency": {"min": 2.3, "max": 2.6, "unit": "GHz", "points": 61},
        "materials": {"potato": {"permittivity": permittivity.real,
                                 "conductivity": -permittivity.imag * 2 * np.pi * f0 * 1e9 * EPS0},
                      "glass": {"permittivity": glass}, "copper": {"conductivity": 5.998e7}},
        "objects": objects,
        "ports": [wave("1", (face_x, 0, high - 9), (0, 82, 22), "+" if face == "low" else "-")],
        "drive": "1", "run": run or {},
        "domain": {"center": [(min(x0, g0) + max(x1, g1)) / 2 + (-wall if g1 > x1 else wall) / 2, 0,
                              high / 2],
                   "size": [max(x1, g1) - min(x0, g0) + wall, deep + 2 * wall, high + 2 * wall]},
        "boundaries": {"x": ["pml", "pec"] if face == "low" else ["pec", "pml"], "y": "pec", "z": "pec"},
        "mesh": {"cells_per_wavelength": 20 * fine, "max_step": {
            "potato": [1.0 / fine] * 3, "guide": [2.0 / fine, 2.0 / fine, 1.5 / fine]}}}
    if metal == "pec":
        description["materials"].pop("copper")
    mm, side = 1e3, 2 * ball + 2
    taken = em.FluxMonitor(center=(bx * mm, by * mm, bz * mm), size=(side * mm, side * mm, side * mm),
                           freqs=[f0 * 1e9], name="taken")
    built, data, seconds = cases.solve(description, out, monitors=[taken])
    run = data.sim_data["1"]
    sent = np.interp(f0 * 1e9, data.freqs, np.abs(waveports.waves(run, built.ports[0])[0]) ** 2)
    back = np.interp(f0 * 1e9, data.freqs, np.abs(data.s_param("1", "1")) ** 2)
    return float(back), -float(np.asarray(run["taken"].flux.values).ravel()[0]) / sent, built, data, seconds


def microwave_oven(out, fine: float = 1.0, metal: str = "pec") -> dict:
    """"Microwave Oven": a box of 267 mm x 270 mm x 188 mm with a ball of 63 mm of potato on a plate of glass,
    at 2.45 GHz. The share of the power that the potato takes. Modes that hardly reach it ring for long: the
    share that comes back is 0.353 after the usual time of a run, 0.3608 after 400 ns and after 800 ns, on the
    usual mesh and at 2.45 GHz alone; at 2.475 GHz S11 still moves by 0.03 between the two."""
    back, taken, built, data, seconds = _oven(
        out, "microwave_oven", fine, ((0, 267), 270, 188), ((-50, 0), "low"), (133.5, 0, 15, 21, 113.5, 2.55),
        (133.5, 0, 52.5, 31.5), 65 - 20j, metal=metal, run={"time": 4e-7, "shutoff": 1e-9})
    return _result(out, "microwave_oven", fine, built, seconds, {
        "share taken by the potato": taken, "share that comes back": back,
        "the rest": 1 - back - taken}, {}, data)


def rotating_microwave_oven(out, fine: float = 1.0, turned: float = 0.0) -> dict:
    """"Rotating Microwave Oven with Phase Transition", while nothing in it boils: a box of 200 mm x 200 mm x
    100 mm with a ball of 40 mm of potato on the edge of a turning plate. The share of the power that goes
    in."""
    a = np.radians(turned)
    back, taken, built, data, seconds = _oven(
        out, "rotating_microwave_oven", fine, ((-100, 100), 200, 100), ((100, 150), "high"),
        (0, 0, 0, 5, 80, 4.2), (50 * np.cos(a), 50 * np.sin(a), 22.5, 20), 65 - 20j)
    result = _result(out, "rotating_microwave_oven", fine, built, seconds, {
        f"share that goes in, {turned:g} degrees": 1 - back, "share taken by the potato": taken}, {}, data)
    result["options"]["turned"] = turned
    return result


def _warmest(power, edges, conductivity: float, heat: float, times, cold) -> list[float]:
    """The highest rise in a block after each of ``times`` in s, in K: ``power`` in W/m^3 in cells between
    ``edges`` in m, ``heat`` in J/(m^3 K). The faces in ``cold``, as (axis, end), keep their temperature, the
    others let no heat through."""
    def shape(axis, v):
        return np.reshape(v, [-1 if a == axis else 1 for a in range(3)])

    size = [np.diff(e) for e in edges]
    limit = min(s.min() for s in size) ** 2 * heat / conductivity / 8
    rise, now, highest = np.zeros_like(power), 0.0, []
    for time in times:
        count = int(np.ceil((time - now) / limit))
        for _ in range(count):
            gained = power.copy()
            for axis, s in enumerate(size):
                ends = [np.take(rise, [e], axis) if (axis, e) in cold else 0 * np.take(rise, [e], axis)
                        for e in (0, -1)]
                between = np.diff(rise, axis=axis) / shape(axis, (s[1:] + s[:-1]) / 2)
                flow = np.concatenate([2 * ends[0] / s[0], between, -2 * ends[1] / s[-1]], axis)
                gained += conductivity * np.diff(flow, axis=axis) / shape(axis, s)
            rise += gained / heat * (time - now) / count
        now = time
        highest.append(float(rise.max()))
    return highest


def rf_heating(out, fine: float = 1.0) -> dict:
    """"RF Heating", while the walls are still cold: 100 W at 10 GHz through a bend of a guide of 20 mm x 10
    mm in copper, with a block behind the bend that fills three quarters of its height. The page reads the
    shape from a file; here it is measured in the page's picture with its axes, where all lengths come out
    within 0.5 mm of whole numbers: two straight pieces of 50 mm and a quarter of a circle whose middle has a
    radius of 40 mm. The hottest spot of the block after 15 s and 30 s, from the power it takes and the heat
    that flows in it, while the walls, of thick metal, are still as cold as at the start."""
    from openem import sar
    from validation import run as cases

    f0, heat = 10e9, 2200 * 1050.0  # the capacity in J/(m^3 K)
    a = np.radians(np.linspace(-90, 0, 46))
    inner, outer = (np.stack([50 + r * np.cos(a), 50 + r * np.sin(a)], axis=1).tolist() for r in (30, 50))
    hollow = [[-1, 0], *outer, [100, 101], [80, 101], *inner[::-1], [-1, 20]]
    description = {
        "title": "rf_heating", "unit": "mm", "frequency": {"min": 9.5, "max": 10.5, "unit": "GHz",
                                                           "points": 41},
        "materials": {"copper": {"conductivity": 5.998e7}, "block": {
            "permittivity": 2.1, "conductivity": 2.1 * 0.001 * 293.15 / 300 * 2 * np.pi * f0 * EPS0}},
        "objects": [box("walls", (-1, 105), (-5, 101), (-5, 15), "copper"),
                    {"name": "hollow", "shape": "polygon", "axis": "z", "range": [0, 10], "vertices": hollow,
                     "material": "air"},
                    box("block", (80, 100), (50, 70), (0, 7.5), "block")],
        "ports": [wave("1", (0, 10, 5), (0, 22, 12), "+"), wave("2", (90, 100, 5), (22, 0, 12), "-")],
        "drive": "1", "domain": {"center": [52, 48, 5], "size": [104, 104, 18]},
        "boundaries": {"x": ["pml", "pec"], "y": ["pec", "pml"], "z": "pec"},
        "mesh": {"cells_per_wavelength": 20 * fine, "max_step": {
            "hollow": [0.5 / fine] * 3, "block": [0.5 / fine] * 3}}}
    where = dict(center=(9e4, 6e4, 3.75e3), size=(2.1e4, 2.1e4, 8.5e3), freqs=[f0])
    built, data, seconds = cases.solve(description, out, monitors=[
        em.FieldMonitor(name="heat", fields=("Ex", "Ey", "Ez"), colocate=False, **where),
        em.PermittivityMonitor(name="eps", **where)])
    run = data.sim_data["1"]
    sent = np.interp(f0, data.freqs, data.power_available("1"))
    power, edges = sar.absorbed(run["heat"], run["eps"], run.simulation.grid)
    middle = [0.5 * (e[:-1] + e[1:]) / 1e3 for e in edges]
    inside = (((middle[0] > 80) & (middle[0] < 100))[:, None, None]
              & ((middle[1] > 50) & (middle[1] < 70))[:, None]
              & ((middle[2] > 0) & (middle[2] < 7.5)))
    volume = np.diff(edges[0])[:, None, None] * np.diff(edges[1])[:, None] * np.diff(edges[2]) * 1e-18
    s = [np.interp(f0, data.freqs, np.abs(data.s_param(n, "1"))) for n in "12"]
    taken = float((power * volume)[inside].sum() / sent)
    lines = [e[np.searchsorted(e, a - 1):np.searchsorted(e, b + 1)] * 1e-6
             for e, a, b in zip(edges, (8e4, 5e4, 0), (1e5, 7e4, 7.5e3))]
    block = power[inside].reshape([e.size - 1 for e in lines]) / sent * 100
    warm = _warmest(block, lines, 0.3 * 293.15 / 300, heat, (15, 30), {(0, 0), (0, -1), (2, 0)})
    return _result(out, "rf_heating", fine, built, seconds, {
        "warmer after 15 s by, K": warm[0], "warmer after 30 s by, K": warm[1],
        "share taken by the block": taken,
        "share taken by the walls": float(1 - s[0] ** 2 - s[1] ** 2 - taken),
        "S11, dB": float(20 * np.log10(s[0])), "S21, dB": float(20 * np.log10(s[1]))}, {}, data)


# The plate of the page turns by 4.5 degrees every 0.25 s, and its angle follows one step late: at the time t
# it is 18 (t - 0.25 s) degrees, which puts the last turning point of the curve at 180, where the oven is
# symmetric. These are the turning points of the curve itself, computed every 4.5 degrees.
SWEEP = {"rotating_microwave_oven": [{"turned": t} for t in (0.0, 42.0, 55.0, 88.0, 143.0, 180.0)]}
MODELS = ()
MEASURES = (microwave_oven, rotating_microwave_oven, rf_heating)
