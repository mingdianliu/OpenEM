# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Printed antennas: a patch on a better mesh, with parts that are not exact, and in an array; a bow tie
before and after its optimization; two antennas beside a periodic surface. ``validation.comsol`` tells what
the models share."""

from __future__ import annotations

import pathlib

import numpy as np

from validation.comsol.antennas import microstrip_patch_antenna_inset
from validation.comsol.lines import _result
from validation.comsol.shapes import BOARD, PERMITTIVITY, antenna, box, many, port, rod, sheet, wave

#: What the pages report: in their text or read off their plots.
PUBLISHED = {
    # the lowest reflection on the mesh that the program has refined; on the first mesh it is 1.5748 GHz
    "microstrip_patch_antenna_mesh_adaptation": {"resonance_hz": 1.5883e9, "s11_db": -17.7},
    "microstrip_patch_antenna_fem_bem": {"s11_below_db": -20.0},
    "microstrip_patch_antenna_surrogate": {"resonance_hz": 1.5745e9, "s11_db": -20.4},
    "microstrip_patch_antenna_uq": {"values": {
        "chance of less than -10 dB": 0.55, "chance with an etched patch": 0.86,
        "first index of the length": 0.62,
        "first index of the permittivity": 0.0, "total index of the length": 1.0,
        "total index of the permittivity": 0.38}},
    "microstrip_patch_antenna_periodic": {"values": {
        "realized gain, straight up": 19.5, "realized gain, 30 degrees aside": 19.0}},
    "bowtie_antenna_optimization": {"values": {"reflection, first": 0.645, "reflection, best": 0.2}},
    "antenna_ebg": {"values": {"lowest S21 at, GHz": 2.2, "S21 at 2.2 GHz": -34.2,
                               "S21 at 2.2 GHz, without": -23.9}},
    # the gain from the scale of its figure 5, the side lobe from the text, which has less than -10 dB for S11
    # and more than 20 dB from front to back
    "microstrip_patch_antenna_array": {"values": {"realized gain": 14.0, "side lobe, H-plane": -12.0}},
    # read off its figure 4, in steps of 20 MHz
    "patch_antenna": {"values": {"best at, GHz": 6.24, "efficiency there": 0.938,
                                 "efficiency 40 MHz below": 0.65,
                                 "efficiency 40 MHz above": 0.657}},
}


def microstrip_patch_antenna_mesh_adaptation(fine: float = 1.0) -> dict:
    """"Microstrip Patch Antenna with Mesh Adaptation": the patch of the inset feed once more, whose
    resonance the page moves up by 13 MHz with a better mesh."""
    return {**microstrip_patch_antenna_inset(fine), "title": "microstrip_patch_antenna_mesh_adaptation"}


def microstrip_patch_antenna_fem_bem(fine: float = 1.0) -> dict:
    """"Microstrip Patch Antenna, Using a Hybrid FEM-BEM": the same patch; only the way to open space is
    another one on the page."""
    return {**microstrip_patch_antenna_inset(fine), "title": "microstrip_patch_antenna_fem_bem"}


def microstrip_patch_antenna_surrogate(fine: float = 1.0) -> dict:
    """"Microstrip Patch Antenna Surrogate Model": the same patch, with which the page checks a neural
    network."""
    return {**microstrip_patch_antenna_inset(fine), "title": "microstrip_patch_antenna_surrogate"}


def microstrip_patch_antenna_uq(out, fine: float = 1.0) -> dict:
    """"Uncertainty Quantification Study for a Microstrip Patch Antenna": how likely the patch still has less
    than -10 dB of reflection at its frequency when its length and the permittivity of its board scatter by
    half a percent, and how much each of the two has to say. The reflection of a patch between the ones
    computed is that of the exact patch, moved to the resonance of the other one. The frequency is the
    resonance that the exact patch has on the same mesh. The page takes the indices from a polynomial through
    a few computed points. A parabola through many points of the curve here gives 0.53 and 0.04 for the first
    indices and 0.96 and 0.47 for the total ones: it cannot follow the sharp dip."""
    from validation import run as cases

    def patch(length: float = 52.0, permittivity: float = PERMITTIVITY, height: float = BOARD) -> dict:
        d = microstrip_patch_antenna_inset(fine)
        longer = length - 52
        d["title"] = "microstrip_patch_antenna_uq"
        d["materials"]["board"]["permittivity"] = permittivity
        for o in d["objects"]:
            if o["name"] == "substrate":
                o.update(box("substrate", (-50, 50), (-50, 50), (0, height), "board"))
            elif o["name"] == "patch":
                # the notch keeps its length, so that only the far edge moves
                o["vertices"] = [[x, y + longer if y > 0 else y] for x, y in o["vertices"]]
                o["range"] = [height, height]
        d["ports"] = [port("feed", (0, -26, height / 2), (3.2, 0, height))]
        d["monitors"] = []
        return d

    found, seconds = {}, 0.0
    for name, change in (("exact", {}), ("longer", {"length": 52.52}), ("denser", {"permittivity": 3.4307}),
                         ("higher", {"height": 1.07 * BOARD})):
        built, data, took = cases.solve(patch(**change), pathlib.Path(out) / name)
        s = data.s_param("feed", "feed")
        found[name] = (cases._minimum(data.freqs, cases._db(s), 1.5e9, 1.65e9)[0], s)
        seconds += took
    f0, exact = found["exact"]
    slope = {k: np.log(found[k][0] / f0) / (over - 1) for k, over in (
        ("longer", 1.01), ("denser", 3.4307 / 3.38), ("higher", 1.07))}

    def reflection(length, permittivity):
        """In decibels at the resonance of the exact patch; both as their relative deviation."""
        f = f0 * np.exp(-slope["longer"] * length - slope["denser"] * permittivity)
        s = np.interp(f, data.freqs, exact.real) + 1j * np.interp(f, data.freqs, exact.imag)
        return 20 * np.log10(np.abs(s))

    rng = np.random.default_rng(1)

    def draw(n: int = 200_000):
        """Normal deviations of 0.5 percent, cut at two of them for the length and at three for the board."""
        z = [rng.standard_normal(2 * n) for _ in range(2)]
        return [0.005 * v[np.abs(v) < cut][:n] for v, cut in zip(z, (2, 3))]

    a, b = draw(), draw()
    y, other = reflection(*a), reflection(*b)
    mixed = {"length": reflection(a[0], b[1]), "permittivity": reflection(b[0], a[1])}
    spread = np.var(y)
    values = {"chance of less than -10 dB": float(np.mean(y < -10)),
              "chance with an etched patch": float(np.mean(reflection(a[0] / 4, a[1]) < -10))}
    for name, rest in (("length", "permittivity"), ("permittivity", "length")):
        shared = np.mean(y * mixed[name]) - np.mean(y) * np.mean(other)
        values[f"first index of the {name}"] = float(shared / spread)
        values[f"total index of the {name}"] = float(0.5 * np.mean((y - mixed[rest]) ** 2) / spread)
    values |= {f"resonance, {k}": v[0] / 1e9 for k, v in found.items()}
    return _result(out, "microstrip_patch_antenna_uq", fine, built, seconds, values, {}, None,
                   freq=data.freqs,
                   **{f"s_{k}": v[1] for k, v in found.items()})


def microstrip_patch_antenna_periodic(out, fine: float = 1.0, aside: float = 0.0,
                                      whole: bool = True) -> dict:
    """"Modeling of a Phased Array Antenna": 8 x 4 of the patches, 0.48 of a wavelength apart, fed with a
    phase that grows along the eight so that the beam points ``aside`` degrees from straight up. All 32 at
    once, or (``whole`` false) one of them between walls that pass the phase on, as if there were no end to
    them: its gain is then 4 pi times the area it takes, as seen from the beam, less what comes back into its
    port."""
    from openem import farfield, rf
    from openem import spec as sp
    from openem.nb import backend
    from validation import run as cases

    f0, step = 1.575e9, 0.48 * 190.344
    turn = 360 * 0.48 * np.sin(np.radians(aside))                # degrees from one to the next
    one = microstrip_patch_antenna_inset(fine)
    patch = next(o for o in one["objects"] if o["name"] == "patch")
    columns, rows = (8, 4) if whole else (1, 1)
    wide, long = columns * step / 2, rows * step / 2
    at = [((i - (columns - 1) / 2) * step, (k - (rows - 1) / 2) * step, i) for i in range(columns)
          for k in range(rows)]
    description = {
        **one, "title": "microstrip_patch_antenna_periodic",
        "frequency": {"min": 1.5, "max": 1.65, "unit": "GHz", "points": 31},
        "objects": [box("substrate", (-wide, wide), (-long, long), (0, BOARD), "board"),
                    box("ground", (-wide, wide), (-long, long), (0, 0)),
                    *({**patch, "name": f"patch{n}",
                       "vertices": [[x + u, y + v] for u, v in patch["vertices"]]}
                      for n, (x, y, _) in enumerate(at))],
        "ports": [port(f"feed{n}", (x, y - 26, BOARD / 2), (3.2, 0, BOARD))
                  for n, (x, y, _) in enumerate(at)]}
    description["mesh"]["max_step"] = {f"patch{n}": one["mesh"]["max_step"]["patch"] for n in range(len(at))}
    name = f"{'whole' if whole else 'cell'}, {aside:g} degrees"
    if not whole:
        description |= {"monitors": [], "domain": {"center": [0, 0, 0], "size": [step, step, 140]},
                        "boundaries": {"x": "periodic", "y": "periodic", "z": "pml",
                                       **({"phase": {"x": float(turn)}} if turn else {})}}
        built, data, seconds = cases.solve(description, out)
        back = np.abs(data.s_param("feed0", "feed0")) ** 2
        area = 4 * np.pi * 0.48 ** 2 * np.cos(np.radians(aside)) * (data.freqs / f0) ** 2
        gain = 10 * np.log10(32 * area * (1 - back))
        k = int(np.argmin(np.abs(data.freqs - f0)))
        best = int(np.argmin(back))
        values = {"realized gain": float(gain[k]), "reflection dB": float(10 * np.log10(back[k])),
                  "lowest reflection at, GHz": data.freqs[best] / 1e9,
                  "realized gain there": float(gain[best])}
        return _options(_result(out, "microstrip_patch_antenna_periodic", fine, built, seconds, values, {},
                                data, gain=gain), out, aside=aside, whole=whole, name=name)
    description["monitors"][0]["frequencies"] = [1.575, 1.58, 1.585, 1.59, 1.595]
    built = sp.build(description)
    backend.WORK_DIR = pathlib.Path(out) / "work"
    import time

    started = time.time()
    data = rf.solve_together(built.sim, built.ports, built.freqs, verbose=False,
                             delays={f"feed{n}": i * turn / 360 / f0 for n, (_, _, i) in enumerate(at)})
    values, curves = {}, {}
    for i, pattern in enumerate(farfield.from_data(data.sim_data, built.far_fields[0], 1.0)):
        f = 1e9 * description["monitors"][0]["frequencies"][i]
        k = int(np.argmin(np.abs(data.freqs - f)))
        numbers = farfield.summary(pattern, f, data.power_available()[k], data.power_accepted()[k])
        tag = "" if i == 0 else f" at {f / 1e9:g} GHz"
        values |= {f"realized gain{tag}": numbers["realized_gain_dbi"], f"gain{tag}": numbers["gain_dbi"]}
        if i == 0:
            values |= {"directivity": numbers["directivity_dbi"],
                       "beam from straight up": numbers["peak_theta_deg"]}
        angle, cut = pattern.cut("xz")
        curves |= {"angle": angle, f"cut_{i}": cut}
    return _options(_result(out, "microstrip_patch_antenna_periodic", fine, built, time.time() - started,
                            values, {}, None, **curves), out, aside=aside, whole=whole, name=name)


def _options(result: dict, out, name: str = "", **options) -> dict:
    """Name a result by the options it was run with."""
    import json

    result["options"] |= options
    (pathlib.Path(out) / "result.json").write_text(json.dumps(result, indent=1, default=float))
    return result


def bowtie_antenna_optimization(out, fine: float = 1.0) -> dict:
    """"Bow-Tie Antenna Optimization": two triangles on a board of 0.16 mm, at 30 GHz: arms of 2 mm that open
    by 90 degrees, and the best ones the page finds, 1.429 mm and 30 degrees."""
    from validation import run as cases

    gap, rim, thick = 0.0999308, 0.16, 0.16
    values, curves, seconds = {}, {}, 0.0
    for name, arm, flare in (("first", 2.0, 90.0), ("best", 1.429, 30.0)):
        slope = np.tan(np.radians(flare / 2))
        half, tip = arm * slope, slope * gap / 2
        arms = [sheet(f"arm{s}", [(-tip, s * gap / 2), (tip, s * gap / 2), (half, s * arm), (-half, s * arm)],
                      0)
                for s in (1, -1)]
        description = antenna(
            "bowtie_antenna_optimization",
            [box("substrate", (-half - rim, half + rim), (-arm - rim, arm + rim), (-thick, 0), "fr4"), *arms],
            port("feed", (0, 0, 0), (2 * tip, gap, 0), "y"), 20, 40, 101, [30], 4, fine=fine,
            max_step={"arm1": [0.05, 0.05, 0.04], "arm-1": [0.05, 0.05, 0.04]}, cells=30)
        description["materials"] = {"fr4": {"permittivity": 4.5, "conductivity": 0.004}}
        description["mesh"]["min_cells"] = {"substrate": many((0, 0, 4), fine)}
        built, data, took = cases.solve(description, pathlib.Path(out) / name)
        s = np.abs(data.s_param("feed", "feed"))
        values[f"reflection, {name}"] = float(np.interp(30e9, data.freqs, s))
        curves[name] = data.s_param("feed", "feed")
        seconds += took
    return _result(out, "bowtie_antenna_optimization", fine, built, seconds, values, {}, None,
                   freq=data.freqs,
                   **curves)


def patch_antenna(out, fine: float = 1.0, h: float = 0.64, axis: float = 0.2) -> dict:
    """"Balanced Patch Antenna for 6 GHz": a square patch fed through two cables with opposite voltages on two
    of its sides. The page reads the shape from a file; here it is measured in the page's figure 2, with the
    camera that its axes give, and rounded to 0.05 mm (the edges scatter by 0.1 mm). The board is ``h`` mm
    thick, 0.64 mm by its lit side and 0.76 mm if the line drawn around it hides half of its width. The cables
    have their ``axis`` in mm above the face of the board, known to 0.2 mm. The efficiency is the share of the
    power of the two incident waves that goes in."""
    from validation import run as cases

    half, end, pin, bore = 25.0, 35.5, 0.5, 2.0
    objects = [box("substrate", (-half, half), (-half, half), (-h, 0), "board"),
               box("ground", (-half, half), (-half, half), (-h, -h)), box("patch", (-5, 5), (-5, 5), (0, 0))]
    step = {"patch": [0.5, 0.5, 100]}
    for n, turn in (("1", False), ("2", True)):
        def put(name, x, y, z, *material, turn=turn):
            return box(name, y if turn else x, x if turn else y, z, *material)
        cable = [("jacket", 2.5, (-end, -half), ()), ("filling", bore, (-end, -half), ("ptfe",)),
                 ("pin", pin, (-end, -half), ())]
        objects += [put(f"flange{n}", (-half - 1.6, -half), (-6.35, 6.35), (axis - 6.35, axis + 6.35)),
                    *(rod(f"{k}{n}", (0, 0) if turn else x, x if turn else (0, 0), (axis, axis), r,
                          "y" if turn else "x") | ({"material": m[0]} if m else {}) for k, r, x, m in cable),
                    put(f"line{n}", (-half, -14), (-0.4, 0.4), (0, 0)),
                    put(f"wide{n}", (-14, -10.2), (-2.6, 2.6), (0, 0)),
                    put(f"thin{n}", (-10.2, -5), (-0.15, 0.15), (0, 0)),
                    put(f"near{n}", (-10.2, -5), (-0.2, 0.2), (0, 0.1), "air"),                # for the cells
                    put(f"under{n}", (-10.2, -5), (-0.2, 0.2), (-0.1, 0), "board")]
        for name, size in ((f"line{n}", [0.3, 0.1, 100]), (f"wide{n}", [0.25, 0.3, 100]),
                           (f"near{n}", [0.3, 0.06, 0.06]), (f"filling{n}", [0.3, 0.15, 0.15])):
            step[name] = [v / fine for v in ([size[1], size[0], size[2]] if turn else size)]
    step["patch"] = [0.3 / fine, 0.3 / fine, 100]
    description = {
        "title": "patch_antenna", "unit": "mm",
        "frequency": {"min": 5.9, "max": 6.6, "unit": "GHz", "points": 141},
        "materials": {"board": {"permittivity": 5.23}, "ptfe": {"permittivity": 2.07}}, "objects": objects,
        "ports": [wave("1", (-end, 0, axis), (0, 4.4, 4.4), "+"),
                  wave("2", (0, -end, axis), (4.4, 0, 4.4), "+")],
        "drive": "1", "domain": {"center": [0.5, 0.5, 2], "size": [72, 72, 34]},
        "boundaries": {"x": "pml", "y": "pml", "z": "pml"}, "run": {"time": 2e-8},
        "mesh": {"cells_per_wavelength": 20 * fine, "min_cells": {"substrate": many((0, 0, 6), fine)},
                 "max_step": step}}
    built, data, seconds = cases.solve(description, out)
    share = 1 - np.abs(data.s_param("1", "1") - data.s_param("2", "1")) ** 2
    best = int(np.argmax(share))
    return _result(out, "patch_antenna", fine, built, seconds, {
        "best at, GHz": float(data.freqs[best]) / 1e9, "efficiency there": float(share[best]),
        "efficiency 40 MHz below": float(np.interp(data.freqs[best] - 4e7, data.freqs, share)),
        "efficiency 40 MHz above": float(np.interp(data.freqs[best] + 4e7, data.freqs, share))}, {}, None,
        freq=data.freqs, s=data.s)


def microstrip_patch_antenna_array(out, fine: float = 1.0) -> dict:
    """"Feasibility Study of Microstrip Patch Antenna Array Design": four by two patches over slots in a
    ground that lines on the other side of it feed, at 1.68 GHz. The page reads the shape from a file; here it
    is measured in the page's figure 3, drawn to scale, whose ground is 360 mm long if the patches are 88 mm
    apart as its distances of 0.49 wavelengths say: the edges to 0.2 mm, the widths of the lines to 0.1 mm."""
    from openem import farfield
    from validation import run as cases

    f0, h, d = 1.68, BOARD, 0.508
    columns, rows = (-132, -44, 44, 132), (43.9, -44.1)                     # the middles of the slots
    slots = [[(x - 6.8, y - 1.3), (x + 6.8, y - 1.3), (x + 6.8, y + 1.3), (x - 6.8, y + 1.3)]
             for x in columns for y in rows]
    objects = [box("substrate", (-180, 180), (-90, 90), (0, h), "board"),
               box("lower", (-180, 180), (-90, 90), (-d, 0), "board"),
               sheet("ground", [(-180, -90), (180, -90), (180, 90), (-180, 90)], 0, slots)]
    objects += [box(f"patch{i}{j}", (x - 25, x + 25), (y - 22.6, y + 22.6), (h, h))
                for i, x in enumerate(columns) for j, y in enumerate(rows)]
    w = 1.13 / 2

    def line(name, x, y, half):
        """A line between two points, along x or y."""
        (x0, x1), (y0, y1) = sorted(x), sorted(y)
        return box(name, (x0 - (half if x0 == x1 else 0), x1 + (half if x0 == x1 else 0)),
                   (y0 - (half if y0 == y1 else 0), y1 + (half if y0 == y1 else 0)), (-d, -d))
    for j, y in enumerate(rows):
        below = y - 24.3  # where the two lines of a pair meet
        objects += [line(f"stub{i}{j}", (x, x), (below - w, y + 36.1), w) for i, x in enumerate(columns)]
        objects += [line(f"pair{s}{j}", (s * 44, s * 132), (below, below), w) for s in (-1, 1)]
    objects += [line(f"trunk{s}", (s * 88, s * 88), (rows[0] - 24.3, rows[1] - 24.3), 0.66) for s in (-1, 1)]
    for s in (-1, 1):
        objects += [line(f"branch{s}", (s * 73.35, s * 88), (-24.3, -24.3), 1.05),
                    line(f"rise{s}", (s * 74.4, s * 74.4), (-24.3, 1.9), 1.05)]
    objects += [line("across", (-74.4, 74.4), (1.9, 1.9), w), line("middle", (0, 0), (-25, 1.9), 0.96),
                line("feed", (0, 0), (-30.7, -25), w)]
    step = {**{o["name"]: [1, 0.25, 100] if o["size"][0] > o["size"][1] else [0.25, 1, 100]
               for o in objects if "size" in o and min(o["size"][:2]) < 3},
            **{f"patch{i}{j}": [1, 1, 100] for i in range(4) for j in range(2)}}
    description = antenna("microstrip_patch_antenna_array", objects,
                          port("feed", (0, -30.7, -d / 2), (2 * w, 0, d)),
                          1.5, 1.9, 161, [f0], 45, fine=fine, max_step=step)
    description["mesh"]["min_cells"] = {"substrate": many((0, 0, 5), fine), "lower": many((0, 0, 4), fine)}
    built, data, seconds = cases.solve(description, out)
    k = int(np.argmin(np.abs(data.freqs - f0 * 1e9)))
    pattern = farfield.from_data(data.sim_data["feed"], built.far_fields[0], 1.0)[0]
    numbers = farfield.summary(pattern, f0 * 1e9, data.power_available("feed"),
                               data.power_accepted("feed")[k])
    angle, across = pattern.cut("xz")
    side = across[(np.abs(angle) > 35) & (np.abs(angle) < 90)].max()
    db = cases._db(data.s_param("feed", "feed"))
    low, at = cases._minimum(data.freqs, db, 1.55e9, 1.85e9)[:2]
    return _result(out, "microstrip_patch_antenna_array", fine, built, seconds, {
        "S11": float(db[k]), "realized gain": numbers["realized_gain_dbi"], "gain": numbers["gain_dbi"],
        "front to back": numbers["front_to_back_db"],
        "side lobe, H-plane": float(10 * np.log10(side / across.max())),
        "lowest S11 at, GHz": float(low) / 1e9,
        "lowest S11": float(at)}, {}, data, angle=angle, h_plane=across, e_plane=pattern.cut("yz")[1])


def antenna_ebg(out, fine: float = 1.0, **mesh) -> dict:
    """"Antenna Decoupling Using an Electromagnetic Band Gap Structure": two strips bent over a board of 12
    mm, 40 mm apart, each on a cable through the board, with a row of five metal mushrooms between them and
    without. The port of the page, a ring at the bottom of the cable, is a gap of 0.5 mm in its inner
    conductor here. ``mesh`` changes settings of the mesh."""
    from validation import run as cases

    h, gap = 12.0, 0.5
    values, curves, seconds = {}, {}, 0.0
    for name in ("", ", without"):
        objects = [box("substrate", (-30, 30), (-40, 40), (0, h), "board"),
                   box("ground", (-30, 30), (-40, 40), (0, 0))]
        if not name:
            for i in range(5):
                x = 12 * i - 24
                objects += [box(f"cap{i}", (x - 4, x + 4), (-4, 4), (h, h)),
                            box(f"stem{i}", (x - 0.5, x + 0.5), (-0.5, 0.5), (0, h))]
        for s in (-1, 1):
            objects += [rod(f"jacket{s}", (-10, -10), (20 * s,) * 2, (0, h), 2.6, "z"),
                        {**rod(f"filling{s}", (-10, -10), (20 * s,) * 2, (0, h), 2.35, "z"),
                         "material": "ptfe"},
                        rod(f"pin{s}", (-10, -10), (20 * s,) * 2, (gap, 14), 0.5, "z"),
                        box(f"strip{s}", (-10, 15), (20 * s - 1, 20 * s + 1), (13, 14))]
        step = {**{f"filling{s}": [0.25, 0.25, 0.5] for s in (-1, 1)},
                **{f"strip{s}": [0.5, 0.25, 0.25] for s in (-1, 1)}}
        if not name:
            # the resonance of a mushroom hangs on its thin stem and on the edges of its cap
            step |= {f"cap{i}": [0.25, 0.25, 0.25] for i in range(5)} | {"ground": [1.2, 1.2, 100]}
        description = antenna("antenna_ebg", objects, port("1", (-10, -20, gap / 2), (0, 0, gap)), 1.8, 2.6,
                              161, [2.2], 58, fine=fine, max_step=step)
        description["ports"].append(port("2", (-10, 20, gap / 2), (0, 0, gap)))
        description |= {"drive": "1", "monitors": []}
        description["mesh"] |= mesh
        built, data, took = cases.solve(description, pathlib.Path(out) / ("without" if name else "with"))
        db = cases._db(data.s_param("2", "1"))
        values[f"S21 at 2.2 GHz{name}"] = float(np.interp(2.2e9, data.freqs, db))
        if not name:
            values["lowest S21 at, GHz"] = cases._minimum(data.freqs, db, 2.1e9, 2.35e9)[0] / 1e9
        curves["s_without" if name else "s_with"] = data.s
        seconds += took
    return _result(out, "antenna_ebg", fine, built, seconds, values, {}, None, freq=data.freqs, **curves)


SWEEP = {"microstrip_patch_antenna_periodic": [
    {"whole": w, "aside": a} for w in (True, False) for a in (0.0, 30.0)]}
MODELS = (microstrip_patch_antenna_mesh_adaptation, microstrip_patch_antenna_fem_bem,
          microstrip_patch_antenna_surrogate)
MEASURES = (microstrip_patch_antenna_uq, microstrip_patch_antenna_periodic, bowtie_antenna_optimization,
            antenna_ebg, patch_antenna, microstrip_patch_antenna_array)
