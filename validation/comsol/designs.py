# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Structures whose shapes an optimization has found. The pages show the shapes as pictures; the corners and
the centres are read off them, to about 0.05 mm in the guides and 1 nm in the crystals. Nothing is fitted to
the results of the pages. ``validation.comsol`` tells what the examples share."""

from __future__ import annotations

import time

import numpy as np

from openem import em
from validation.comsol.beams import _field, _glass, _plate, _pulse, _rod, _slab
from validation.comsol.gratings import _result
from validation.comsol.optics import C0, _run
from validation.comsol.planar import LATTICE, SIDE, square_crystal
from validation.comsol.shapes import guide, many, wave

#: What the pages report: in their text, or read off their plots and the ends of their colour scales.
PUBLISHED = {
    **{name: {"s21_9ghz_db": -44.7, "s21_11ghz_db": -25.6, "half_power_hz": [9.745e9, 10.3e9],
              "s11_highest_from_9.85_to_10.15ghz_db": -20.6}
       for name in ("waveguide_filter_optimization_polynomial",
                    "waveguide_filter_optimization_transformation")},
    "photonic_crystal_filter_optimization": {"values": {
        "highest field at 1 um": 1.04, "lowest field at 1 um": -1.16,
        "highest field at 1.3 um": 2.01, "lowest field at 1.3 um": -1.21,
        "field at the output at 1.3 um, over that before": 0.001}},
    "photonic_crystal_demultiplexer_optimization": {"values": {
        "above at 0.995 um": 0.342, "above at 1 um": 0.342, "above at 1.005 um": 0.342,
        "below at 1.095 um": 0.342, "below at 1.1 um": 0.342, "below at 1.105 um": 0.342,
        "above at 1.1 um": 0.002, "below at 1 um": 0.014,
        "above, from um": 0.9881, "above, to um": 1.0102, "below, from um": 1.0897, "below, to um": 1.1086}},
}


# --------------------------------------------------------------------------------- guides

def _filter(name, corners, fine) -> dict:
    """Two pairs of walls on either side of the middle of a guide of 20 mm, 120 mm long. ``corners`` are those
    of one wall of each pair, where x < 0 and y > 0."""
    tall = (0.0, 4.0)
    walls = [{"name": f"wall{n}{'+-'[s < 0]}{'+-'[t < 0]}", "shape": "polygon", "axis": "z",
              "range": list(tall), "vertices": [[s * u, t * v] for u, v in wall], "material": "pec"}
             for n, wall in enumerate(corners) for s in (1, -1) for t in (1, -1)]
    return guide(name, walls,
                 [wave("1", (-60, 0, 2), (0, 20, 4), "+"), wave("2", (60, 0, 2), (0, 20, 4), "-")],
                 8.7, 11.3, 261, ("pml", "pec", "pec"), fine=fine, time=2e-7, cells=60, conformal=True,
                 domain=[(-60, 60), (-10, 10), tall],
                 min_cells={w["name"]: many((4, 0, 0), fine) for w in walls})


def waveguide_filter_optimization_polynomial(fine: float = 1.0) -> dict:
    """"Optimization of a Waveguide Iris Bandpass Filter - Polynomial Version": wedges from the side walls, as
    the optimization leaves them."""
    return _filter("waveguide_filter_optimization_polynomial", (
        ((-34.53, 10), (-32.04, 5.87), (-25.38, 10)), ((-15.88, 10), (-11.07, 4.04), (-6.50, 10))), fine)


def waveguide_filter_optimization_transformation(fine: float = 1.0) -> dict:
    """"Optimization of a Waveguide Iris Bandpass Filter - Transformation Version": plates from the side
    walls, as the optimization leaves them."""
    return _filter("waveguide_filter_optimization_transformation", [
        ((a, 10), (a, y), (b, y), (b, 10))
        for a, b, y in ((-30.83, -29.49, 5.72), (-11.57, -9.79, 4.25))], fine)


MODELS = (waveguide_filter_optimization_polynomial, waveguide_filter_optimization_transformation)


# --------------------------------------------------------------------------------- crystals

def _moves(rows) -> dict:
    """How far the rods have moved, nm, from rows of the first rod and the moves of it and those after it."""
    return {(first + n, j): move for j, parts in rows.items() for first, moves in parts
            for n, move in enumerate(moves)}


#: The rods that have moved by more than 1 nm, by their places on the lattice.
FILTER = _moves({
    1: [(1, ((1, -3), (-17, -6), (-5, 5), (-7, 0), (1, -3), (5, 2), (2, 0), (1, -1)))],
    2: [(8, ((-1, -2),))],
    3: [(1, ((-10, 17), (24, -31), (23, 11), (17, -10), (12, 11))), (8, ((-3, -3),))],
    4: [(1, ((-23, 32), (22, -29), (37, 24), (15, 39), (-17, 14), (-12, -12))), (8, ((3, -2),))],
    5: [(1, ((-24, 32), (25, -4), (33, 27), (-47, 23), (-49, -16), (16, -22))), (8, ((3, 5),))],
    6: [(1, ((-3, 31), (30, -14), (34, -18), (-28, -37), (-21, -26), (20, -35)))],
    7: [(1, ((7, 19), (28, -23), (6, -26), (-11, -13), (14, 11), (27, -21))), (8, ((6, 6),))],
    8: [(1, ((-1, 6), (-14, -10), (-26, 0), (-22, 22), (-21, 27), (-5, 2))), (8, ((-16, 7),))]})
DEMULTIPLEXER = _moves({
    -7: [(-1, ((3, -4), (-21, -9)))],
    -6: [(-2, ((3, 0), (-2, 2), (-2, -10), (0, -50), (-48, -14)))],
    -5: [(-4, ((1, -1), (0, 1), (1, 0), (-2, -1), (1, -7), (23, 49))), (3, ((42, 41),))],
    -4: [(-5, ((-9, 7), (0, -1), (-1, -3), (1, 4), (-5, -3), (2, 19), (-16, -9))),
         (3, ((-24, 11), (51, -48), (14, 13)))],
    -3: [(-6, ((35, 23), (-15, -13), (2, 7), (-3, -3), (-1, 0), (-6, -4), (28, 28))),
         (2, ((12, 19), (6, -3), (9, -2), (3, -4)))],
    -2: [(-5, ((-50, 29), (-15, -5), (19, 16), (-4, -4), (-49, -7), (-9, 7))),
         (2, ((-27, -15), (-8, 23), (4, 3), (2, 4)))],
    -1: [(-6, ((40, -20), (-49, -46), (21, 16), (50, -5), (-2, 9), (33, -17))),
         (1, ((51, 11), (23, 3), (11, 3), (1, -1), (1, -3)))],
    0: [(1, ((51, -50), (51, -27), (4, -1), (-2, 2), (1, 0)))],
    1: [(-6, ((41, 20), (-51, 47), (22, -20), (51, 2), (-50, 15), (-50, -38))),
        (1, ((-49, 16), (-39, 10), (2, 6), (2, 0), (2, 0)))],
    2: [(-5, ((-50, -29), (1, 4), (-18, 4), (31, 6), (50, -51), (49, -14))),
        (2, ((31, 25), (-7, 4), (0, 0), (-1, -1)))],
    3: [(-6, ((36, -24), (-14, 11), (-7, 1), (5, -6), (-4, 24), (41, -17), (-8, 39))),
        (2, ((3, -49), (-15, 22), (-27, 25), (-13, 19)))],
    4: [(-5, ((-9, -7), (-1, 1), (3, -4), (-6, 10), (25, -27), (4, 0), (-29, -44))),
        (3, ((-41, 50), (-44, 50), (-46, 9)))],
    5: [(-4, ((1, -1), (-1, 1), (3, -4), (1, 1), (29, -29), (52, -2))), (3, ((-34, -18),))],
    6: [(-2, ((1, -1), (0, -1), (42, -16), (51, -5), (0, -50)))],
    7: [(-1, ((23, -3), (27, -39)))]})


def photonic_crystal_filter_optimization(out, fine: float = 1.0) -> dict:
    """"Optimization of a Photonic Crystal for Signal Filtering": the square of ``photonic_crystal``, with
    those of its rods moved that are not on its sides, so that light of 1.3 um does not come through."""
    started, sent, values, curves = time.time(), {}, {}, {}
    moved = [(x + FILTER.get(k, (0, 0))[0] / 1e3, y + FILTER.get(k, (0, 0))[1] / 1e3)
             for k, (x, y) in LATTICE.items()]
    for name, rods in (("before", list(LATTICE.values())), ("after", moved)):
        for wl in (1.0, 1.3):
            field, cells = square_crystal(out, f"{name}{wl}", rods, wl, fine)
            leaves = field.interp(x=np.linspace(2.32, 2.93, 62), y=SIDE - 1e-3)
            sent[name, wl] = float(np.abs(leaves).mean())
            curves |= {f"field_{name}_{wl:g}": field.values, "x": field.x.values, "y": field.y.values}
            if name == "after":
                values |= {f"highest field at {wl:g} um": float(field.real.max()),
                           f"lowest field at {wl:g} um": float(field.real.min())}
    values |= {f"field at the output at {wl:g} um, over that before": sent["after", wl] / sent["before", wl]
               for wl in (1.0, 1.3)}
    return _result(out, "photonic_crystal_filter_optimization", fine, cells, started, values, **curves)


def photonic_crystal_demultiplexer_optimization(out, fine: float = 1.0, wide: float = 0.39) -> dict:
    """"Optimization of a Photonic Crystal for Demultiplexing": a hexagon with rods of gallium arsenide,
    390 nm apart, of which those along three paths to its middle are missing and the others have moved: light
    from the left leaves above around 1 um and below around 1.1 um. Powers in nW/m for a wave of 1 V/m that
    comes in, and leaves, over ``wide`` um: about one period, by the lines of the power in the plots. The
    sides take in only what meets them at a right angle: layers with the impedance of a plane wave in what is
    behind them, and magnetic walls. Four of the sides lean against the grid: their layers are 20 nm thick."""
    import xarray as xr

    started, a, r, thick = time.time(), 0.39, 0.076, 0.02
    high, half, step = a * np.sqrt(3) / 2, 6 * a, a / round(36 * fine)
    ways = {"above": np.array([0.5, np.sqrt(3) / 2]), "below": np.array([0.5, -np.sqrt(3) / 2])}
    along = {k: np.array([-v[1], v[0]]) for k, v in ways.items()}
    rods, cut = [], []
    for i in range(-7, 8):
        for j in range(-8, 9):
            x, y = (i + 0.5 * (j % 2)) * a, j * high
            out_of = max(abs(x), *(abs(x * u + y * v) for u, v in ways.values())) - half
            if out_of > 0.01 or (abs(y) < 0.01 and x < 0.01) or any(
                    x > -0.01 and abs(x * v - y * u) < 0.01 for u, v in ways.values()):
                continue                                            # outside, or on one of the three paths
            dx, dy = DEMULTIPLEXER.get((i, j), (0, 0))
            rods.append((x + dx / 1e3, y + dy / 1e3))
            if out_of > -0.01:
                cut.append((x, y))

    def leaning(way, line, off, reach, medium):
        ends = [way * o + line * s for o, s in ((off[0], reach[0]), (off[1], reach[0]), (off[1], reach[1]),
                                                (off[0], reach[1]))]
        return _plate([list(map(float, p)) for p in ends], medium)

    def upright(x, y, index):
        return _slab((x, x), y, em.Medium2D(**{
            k: em.Medium(conductivity=index / em.ETA_0) for k in ("ss", "tt")}))

    def layer(index):
        return em.Medium(permittivity=index ** 2, conductivity=index / em.ETA_0 / thick)

    values, curves, mouth = {}, {}, np.linspace(-wide / 2, wide / 2, 121)
    for centre, n, waves, asked in ((1.0, 3.4734, np.linspace(0.97, 1.03, 49), (0.995, 1.0, 1.005)),
                                    (1.1, 3.4392, np.linspace(1.07, 1.13, 49), (1.095, 1.1, 1.105))):
        parts = [_rod(x, y, r, _glass(n)) for x, y in rods]
        for way, line in ((s * ways[k], along[k]) for k in ways for s in (1, -1)):
            parts += [leaning(way, line, (half - thick / 2, half + thick / 2), (-1.5, 1.5), layer(1.0)),
                      *(leaning(way, line, (half - thick / 2, half + thick / 2), (s - r, s + r), layer(n))
                        for s in (np.dot(p, line) for p in cut if abs(np.dot(p, way) - half) < 0.01)),
                      leaning(way, line, (half + thick / 2, half + 3), (-5, 5), em.PMC)]
        for x in (-half, half):
            parts += [upright(x, (-4 * high, 4 * high), 1.0),
                      *(upright(x, (y - r, y + r), n) for u, y in cut if abs(u - x) < 0.01)]
        data, cells = _run(
            out, f"at{centre}", center=(0, 0, 0), size=(2 * half + 2 * step, 16 * high + 0.1, 0),
            structures=parts, run_time=4e-12, shutoff=1e-7, grid_spec=em.GridSpec.uniform(dl=step),
            boundary_spec=em.BoundarySpec(x=em.Boundary.pmc(), y=em.Boundary.pmc(), z=em.Boundary.periodic()),
            sources=[em.UniformCurrentSource(center=(-half, 0, 0), size=(0, wide, em.inf),
                                             polarization="Ez", source_time=_pulse(C0 / centre, 0.05))],
            monitors=[_field((0, 0, 0), (2 * half, 16 * high, 0), C0 / centre),
                      *(em.FieldMonitor(name=k, center=(*map(float, half * v), 0), size=(1, 1, 0),
                                        fields=["Ez"], freqs=list(C0 / waves)) for k, v in ways.items())])
        curves |= {f"wavelength_{centre:g}": waves, f"field_{centre:g}": data["e"].Ez.values.squeeze()}
        for k, v in ways.items():
            x, y = (xr.DataArray(half * v[m] + along[k][m] * mouth, dims="s") for m in (0, 1))
            size = np.abs(data[k].Ez.squeeze().interp(x=x, y=y).values) / (0.5 * em.ETA_0)
            size = size if size.shape[0] == mouth.size else size.T
            power = 1e3 * (size ** 2).mean(axis=0) * wide / (2 * em.ETA_0)
            curves[f"{k}_{centre:g}"] = power
            values |= {f"{k} at {w:g} um": float(np.interp(w, waves, power)) for w in asked}
            if (k == "above") == (centre == 1.0):
                over = np.flatnonzero(power > 0.171)
                for name, m, s in (("from", over[0], -1), ("to", over[-1], 1)) if over.size else ():
                    values[f"{k}, {name} um"] = float(
                        waves[m] + (power[m] - 0.171) / (power[m] - power[m + s]) * (waves[m + s] - waves[m]))
    return _result(out, "photonic_crystal_demultiplexer_optimization", fine, cells, started, values, **curves)


MEASURES = (photonic_crystal_filter_optimization, photonic_crystal_demultiplexer_optimization)
