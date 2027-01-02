# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Structures that repeat: a plane wave at an angle, a phase between the cells and the
diffraction orders. Every structure is described in the format of the chat interface, in
millimetres, and run the way that interface runs a description (``openem.ui.studio``).

- ``periodic_wave``: a plane wave at an angle in a cell that is empty, or holds a slab, a lossy
  slab, or a lossy slab on a conducting wall. The reference is the formula of a slab
  (:func:`slab`) at the angle the wave has at each frequency, with the permittivity that a
  loss tangent held over the band has there; in the empty cell all of the power goes on and
  none comes back.
- ``periodic_strips``: a grating of conducting strips as wide as the gaps between them, with two
  travelling orders on each side. Such a screen is its own complement, and Babinet's principle
  ties what it does to the two polarizations: the share it reflects straight back of one is the
  share it passes straight on of the other, and every other order carries the same share on
  both sides and for both polarizations.
- ``periodic_array``: one cell of a phased array, a patch over a ground plane fed by a probe,
  with a phase between the cells. The orders carry what the port does not get back, and each
  leaves at the angle that the phase gives it.
- ``periodic_row``: six cells side by side with plain periodic sides, a block of metal on a
  port in each, one port driven. The couplings to the six ports, added up with a phase step
  from one to the next, are the reflection of the single cell with that phase between the
  cells (:func:`from_row`): the same grid and the same steps, without the phase in the boundary.
- ``periodic_walls``: a monopole whose neighbours along x and along y are driven in antiphase.
  Half way between two of them the field along the border of the cell vanishes, so the cell is
  the one between four conducting walls. The cell with those walls in place of the phase is a
  second run of OpenEM, and a model that openEMS can be given (``validation.crosscheck``).
  A third run has a port as wide as the strip: what such a port keeps to itself when its
  columns do not see the same voltage is missing from the orders.

    python -m validation.periodic list
    python -m validation.periodic run FOLDER [LABEL-PREFIX ...]
    python -m validation.periodic show FOLDER [--json FILE]

``run`` writes ``FOLDER/<label>/result.json`` and ``curves.npz`` as ``validation.report`` does,
and leaves the files of the run itself in ``FOLDER/<label>/run``. ``show`` also lists the run of
openEMS when ``FOLDER/crosscheck/<label>.json`` and ``FOLDER/openems/<label>/`` are there, and
sets the two solvers side by side when ``FOLDER/cpu`` holds the same cases run with
``OPENEM_ENGINE=cpu``.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np

C0 = 299_792_458.0
AXES = "xyz"


# ----------------------------------------------------------------------------------------------
# The descriptions
# ----------------------------------------------------------------------------------------------

def wave_cell(angle: float = 40.0, pol: str = "s", axis: str = "z", direction: str = "+",
              towards: str | None = None, band=(9.2, 10.8), permittivity: float = 1.0,
              loss_tangent: float = 0.0, wall: bool = False, cells: int = 20,
              points: int = 9) -> dict:
    """A cell of 12 by 8 mm across a plane wave and 60 mm along it. The wave starts 20 mm
    before the middle, ``angle`` degrees from ``axis`` at the middle of ``band`` (GHz) and tilted
    ``towards`` an axis across it (by default the first one); ``pol`` "p" has the electric field
    in the plane of the two, "s" across it. The 10 mm up to 20 mm beyond the middle are a slab
    of ``permittivity`` and ``loss_tangent`` (a loss tangent that holds over the band), or air
    like everything else; with ``wall`` the cell ends in a conducting wall at the far face of
    the slab. A flux monitor and a diffraction monitor lie 25 mm before the middle, and without
    the wall 25 mm beyond it too."""
    first, second = (a for a in AXES if a != axis)
    towards = towards or first
    w = AXES.index(axis)
    sign = 1.0 if direction == "+" else -1.0
    end = 20.0 if wall else 30.0                    # from the middle to the far end of the cell
    size = [0.0, 0.0, 0.0]
    size[AXES.index(first)], size[AXES.index(second)], size[w] = 12.0, 8.0, 30.0 + end

    def at(v: float) -> list:
        c = [0.0, 0.0, 0.0]
        c[w] = sign * v
        return c

    def across(thick: float) -> list:
        s = list(size)
        s[w] = thick
        return s

    filled = wall or permittivity != 1.0 or loss_tangent > 0.0
    back = "-" if direction == "+" else "+"
    monitors = [
        {"name": "behind", "type": "flux", "center": at(-25.0), "size": across(0.0)},
        {"name": "back", "type": "diffraction", "axis": axis, "position": -sign * 25.0,
         "direction": back}]
    if not wall:
        monitors += [
            {"name": "beyond", "type": "flux", "center": at(25.0), "size": across(0.0)},
            {"name": "on", "type": "diffraction", "axis": axis, "position": sign * 25.0,
             "direction": direction}]
    ends = ["pml", "pec" if wall else "pml"]
    description = {
        "title": f"Plane wave at {angle:g} degrees, {pol} polarized",
        "unit": "mm",
        "frequency": {"min": band[0], "max": band[1], "unit": "GHz", "points": points},
        "materials": {"board": {"permittivity": permittivity,
                                **({"loss_tangent": loss_tangent} if loss_tangent else {})}},
        # in the empty cell too: an object across the whole cell keeps its grid uniform
        "objects": [{"name": "slab", "shape": "box", "center": at(15.0), "size": across(10.0),
                     "material": "board" if filled else "air"}],
        "sources": [{"type": "plane_wave", "axis": axis, "direction": direction,
                     "position": -sign * 20.0, "angle": angle, "towards": towards,
                     "polarization": towards if pol == "p" else
                     (second if towards == first else first)}],
        "monitors": monitors,
        "domain": {"center": at(0.5 * (end - 30.0)), "size": size},
        "boundaries": {a: (ends if sign > 0 else ends[::-1]) if a == axis else "periodic"
                       for a in AXES},
        "mesh": {"cells_per_wavelength": cells}}
    if loss_tangent:
        description["loss"] = "wideband"
    return description


def strips_cell(angle: float = 30.0, pol: str = "s", period: float = 30.0, width: float = 15.0,
                band=(9.0, 11.0), cells: int = 20, points: int = 9) -> dict:
    """Conducting strips ``width`` mm wide, endless along y, one every ``period`` mm along x in
    the plane z = 10, under a plane wave from below that is tilted towards x. With the default
    numbers the strips are as wide as the gaps, the period is one wavelength at the middle of
    the band and the angle 30 degrees: two orders travel on each side from 5 to 15 GHz, and the
    order -1 of the reflection goes back the way the wave came."""
    return {
        "title": f"Strips under a plane wave at {angle:g} degrees, {pol} polarized",
        "unit": "mm",
        "frequency": {"min": band[0], "max": band[1], "unit": "GHz", "points": points},
        "objects": [{"name": "strip", "shape": "box", "center": [0, 0, 10.0],
                     "size": [width, 8.0, 0.0], "material": "pec"}],
        "sources": [{"type": "plane_wave", "axis": "z", "direction": "+", "position": -20.0,
                     "angle": angle, "towards": "x", "polarization": "x" if pol == "p" else "y"}],
        "monitors": [
            {"name": "behind", "type": "flux", "center": [0, 0, -25.0],
             "size": [period, 8.0, 0.0]},
            {"name": "back", "type": "diffraction", "axis": "z", "position": -25.0,
             "direction": "-"},
            {"name": "beyond", "type": "flux", "center": [0, 0, 25.0], "size": [period, 8.0, 0.0]},
            {"name": "on", "type": "diffraction", "axis": "z", "position": 25.0}],
        "domain": {"center": [0, 0, 0], "size": [period, 8.0, 60.0]},
        "boundaries": {"x": "periodic", "y": "periodic", "z": "pml"},
        "mesh": {"cells_per_wavelength": cells}}


def array_cell(phase_x: float = 60.0, phase_y: float = 0.0, period: float = 16.0,
               cells: int = 20, points: int = 41) -> dict:
    """One cell of an array of patches, ``period`` mm apart both ways: a patch of 10 by 8 mm,
    2 mm above a conducting floor, fed by a probe to the floor 3 mm from its middle. Every cell
    along x is driven ``phase_x`` degrees later than the one before it, and likewise along y.
    The cell is 22 mm high, which leaves the patch 20 mm of air, half a wavelength at the low
    end of the band; a diffraction monitor lies 12 mm above the floor. Near the frequency at which an
    order starts to travel the field leaves slowly, so the run gets 320 ns and a tighter shutoff."""
    phase = {a: v for a, v in (("x", phase_x), ("y", phase_y)) if v}
    return {
        "title": f"Cell of a phased array, {phase_x:g} and {phase_y:g} degrees between cells",
        "unit": "mm",
        "frequency": {"min": 8, "max": 12, "unit": "GHz", "points": points},
        "objects": [{"name": "patch", "shape": "box", "center": [0, 0, 2.0],
                     "size": [10.0, 8.0, 0.0], "material": "pec"}],
        "ports": [{"name": "feed", "center": [-3.0, 0, 1.0], "size": [0, 0, 2.0],
                   "voltage_axis": "z", "impedance": 50}],
        "monitors": [{"name": "up", "type": "diffraction", "axis": "z", "position": 12.0}],
        "domain": {"center": [0, 0, 11.0], "size": [period, period, 22.0]},
        "boundaries": {"x": "periodic", "y": "periodic", "z": ["pec", "pml"],
                       **({"phase": phase} if phase else {})},
        "mesh": {"cells_per_wavelength": cells},
        "run": {"time": 320e-9, "shutoff": 1e-7}}


def post_cell(phase_x: float = 0.0, count: int = 1, period: float = 16.0, time: float = 80.0,
              band=(10.0, 12.0), cells: int = 20, points: int = 41) -> dict:
    """``count`` cells side by side along x, ``period`` mm wide both ways: in each a block of
    metal 4 mm each way, 1 mm above a conducting floor, fed across that 1 mm under its middle by
    a port without width. A single cell has ``phase_x`` degrees between it and the next along
    x; several cells in one domain have plain periodic sides, and only the port of the first is
    driven. The run lasts ``time`` nanoseconds and does not stop earlier, and the grid of every
    cell of a row is the grid of the single cell, so both take the same steps."""
    if count > 1 and phase_x:
        raise ValueError("several cells in one domain have no phase between them")
    names = [""] if count == 1 else [str(n) for n in range(count)]
    middles = [(n - 0.5 * (count - 1)) * period for n in range(count)]
    return {
        "title": f"Block on a port, {phase_x:g} degrees between cells" if count == 1
                 else f"Row of {count} blocks on ports",
        "unit": "mm",
        "frequency": {"min": band[0], "max": band[1], "unit": "GHz", "points": points},
        # a box of air over every cell puts grid lines on the borders between the cells
        "objects": [{"name": f"cell{n}", "shape": "box", "center": [x, 0, 6.0],
                     "size": [period, period, 12.0], "material": "air"}
                    for n, x in zip(names, middles)]
                   + [{"name": f"block{n}", "shape": "box", "center": [x, 0, 3.0],
                       "size": [4.0, 4.0, 4.0], "material": "pec"}
                      for n, x in zip(names, middles)],
        "ports": [{"name": f"feed{n}", "center": [x, 0, 0.5], "size": [0, 0, 1.0],
                   "voltage_axis": "z", "impedance": 50} for n, x in zip(names, middles)],
        **({"drive": "feed0"} if count > 1 else {}),
        "domain": {"center": [0, 0, 8.0], "size": [count * period, period, 16.0]},
        "boundaries": {"x": "periodic", "y": "periodic", "z": ["pec", "pml"],
                       **({"phase": {"x": phase_x}} if phase_x else {})},
        "mesh": {"cells_per_wavelength": cells},
        "run": {"time": time * 1e-9, "shutoff": 0}}


def monopole_cell(walls: bool = False, port: float = 0.0, period: float = 24.0,
                  height: float = 5.0, band=(13.0, 15.0), cells: int = 30,
                  points: int = 81) -> dict:
    """A strip monopole 2 mm wide and ``height`` mm high on a conducting floor, fed across the
    1 mm between the floor and its foot by a port ``port`` mm wide (by default without width,
    under the middle of the foot), in the middle of a cell of ``period`` mm both ways and 30 mm
    high. Its neighbours along x and along y are driven in antiphase; with ``walls`` the cell
    has the four conducting walls that this leaves half way between two monopoles in place of
    the phase. A diffraction monitor lies 20 mm above the floor of the cell without walls.
    With the default numbers the band lies between the two lowest cutoffs of the cell, 8.83
    and 19.75 GHz, well clear of both."""
    return {
        "title": "Monopole between " + ("four walls" if walls else "neighbours in antiphase"),
        "unit": "mm",
        "frequency": {"min": band[0], "max": band[1], "unit": "GHz", "points": points},
        "objects": [{"name": "rod", "shape": "box", "center": [0, 0, 1.0 + 0.5 * (height - 1.0)],
                     "size": [2.0, 0, height - 1.0], "material": "pec"}],
        "ports": [{"name": "feed", "center": [0, 0, 0.5], "size": [port, 0, 1.0],
                   "voltage_axis": "z", "impedance": 50}],
        "monitors": [] if walls else [{"name": "up", "type": "diffraction", "axis": "z",
                                       "position": 20.0}],
        "domain": {"center": [0, 0, 15.0], "size": [period, period, 30.0]},
        "boundaries": {"x": "pec" if walls else "periodic", "y": "pec" if walls else "periodic",
                       "z": ["pec", "pml"],
                       **({} if walls else {"phase": {"x": 180.0, "y": 180.0}})},
        "mesh": {"cells_per_wavelength": cells, "min_cells": {"rod": [2, 0, 0]}}}


DESCRIPTIONS = {"periodic_wave": wave_cell, "periodic_strips": strips_cell,
                "periodic_array": array_cell, "periodic_row": post_cell,
                "periodic_walls": monopole_cell}


# ----------------------------------------------------------------------------------------------
# The references
# ----------------------------------------------------------------------------------------------

def angles(f, f0: float, angle: float) -> np.ndarray:
    """The angle in degrees, from the axis, of a wave that keeps the phase between the cells
    which it has at ``angle`` and ``f0``: ``sin`` of it falls as ``f0 / f``."""
    return np.degrees(np.arcsin(f0 / np.asarray(f, dtype=float) * np.sin(np.radians(angle))))


def slab(f, f0: float, angle: float, pol: str, permittivity: complex, thickness: float,
         wall: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Shares of the power that a slab in air reflects and passes at the frequencies ``f``, for
    a plane wave that has ``angle`` degrees at ``f0`` and keeps its phase between the cells
    (:func:`angles`).

    Args:
        pol: "s", the electric field across the plane of incidence, or "p", in it.
        permittivity: Relative, one value or one per frequency; a lossy slab has a positive
            imaginary part.
        thickness: In metres.
        wall: The far face of the slab lies on a conducting wall: nothing passes.
    """
    k0 = 2 * np.pi * np.asarray(f, dtype=float) / C0
    kt = 2 * np.pi * f0 / C0 * np.sin(np.radians(angle))
    k1, k2 = np.sqrt(k0 ** 2 - kt ** 2 + 0j), np.sqrt(permittivity * k0 ** 2 - kt ** 2 + 0j)
    # of the field along the faces: the electric one for s, the magnetic one for p
    r12 = (k1 - k2) / (k1 + k2) if pol == "s" else (permittivity * k1 - k2) / (permittivity * k1
                                                                               + k2)
    turn = np.exp(2j * k2 * thickness)
    if wall:
        r23 = -1.0 if pol == "s" else 1.0
        r = (r12 + r23 * turn) / (1 + r12 * r23 * turn)
        return np.abs(r) ** 2, np.zeros_like(k0)
    r = r12 * (1 - turn) / (1 - r12 ** 2 * turn)
    t = (1 - r12 ** 2) * np.exp(1j * k2 * thickness) / (1 - r12 ** 2 * turn)
    return np.abs(r) ** 2, np.abs(t) ** 2


def order_angles(f, orders, phase, period) -> np.ndarray:
    """Angles in degrees, from the axis across the cell, of the diffraction ``orders`` (pairs of
    numbers) of a cell of ``period`` metres both ways whose neighbours differ in phase by
    ``phase`` degrees along each of the two axes; NaN where an order does not travel. One row
    per order."""
    wavelength = C0 / np.asarray(f, dtype=float)
    out = []
    for order in orders:
        sine = np.sqrt(sum(((p / 360.0 + n) * wavelength / period) ** 2
                           for p, n in zip(phase, order)))
        out.append(np.where(sine < 1.0, np.degrees(np.arcsin(np.minimum(sine, 1.0))), np.nan))
    return np.array(out)


def from_row(coupling, phase: float) -> np.ndarray:
    """The reflection of one cell each of whose neighbours lags the one before it by ``phase``
    degrees, from the ``coupling`` of one driven port to the ports of a row of N such cells
    with plain periodic sides (one column per port, the driven one first, then along the row):
    the couplings added up, the one to the m-th cell turned by m times the phase (the
    S-parameters of ``openem.rf`` go with ``exp(+j w t)``). ``phase`` has to be a multiple of
    360 / N. A reciprocal row couples as much to the m-th cell on one hand as on the other, so
    there the sign of the phase does not matter."""
    coupling = np.asarray(coupling)
    steps = np.exp(1j * np.radians(phase) * np.arange(coupling.shape[-1]))
    return coupling @ steps


# ----------------------------------------------------------------------------------------------
# The cases
# ----------------------------------------------------------------------------------------------

def _run(description: dict, out) -> tuple[dict, dict, pathlib.Path]:
    """Run a description as the chat interface does; returns what the run says of itself, what
    the page gets of it, and the folder with its files."""
    from openem.ui import studio

    folder = pathlib.Path(out) / "run"
    folder.mkdir(parents=True, exist_ok=True)
    info = studio.run(description, folder)
    return ({**info, "engine": os.environ.get("OPENEM_ENGINE", "gpu")},
            studio.results(folder), folder)


def _save(out, result: dict, **curves) -> dict:
    out = pathlib.Path(out)
    np.savez_compressed(out / "curves.npz", **curves)
    (out / "result.json").write_text(json.dumps(result, indent=1))
    return result


def _orders(res: dict) -> dict:
    """``{monitor: {order: (power, angle)}}`` of what the page gets, each over the band, with
    NaN for an angle where the order does not travel."""
    return {dd["monitor"]: {tuple(o): (np.array(p), np.array(a, dtype=float))
                            for o, p, a in zip(dd["orders"], dd["power"], dd["angle"])}
            for dd in res["diffraction"]}


def _top(values) -> float:
    return float(np.max(np.abs(values)))


def wave(out, **options) -> dict:
    """A plane wave at an angle on nothing, a slab, a lossy slab or a lossy slab on a wall."""
    description = wave_cell(**options)
    info, res, _ = _run(description, out)
    o = {**{"angle": 40.0, "pol": "s", "direction": "+", "permittivity": 1.0,
            "loss_tangent": 0.0, "wall": False}, **options}
    sign = 1.0 if o["direction"] == "+" else -1.0
    flux = {fl["monitor"]: sign * np.array(fl["value"]) for fl in res["flux"]}
    orders = _orders(res)
    f = np.array(res["flux"][0]["freq"])
    f0 = 0.5 * (f.min() + f.max())
    eps = o["permittivity"]
    if o["loss_tangent"]:
        # the relaxation terms that hold the loss tangent over the band let the real part fall
        # with the frequency, as causality asks: the formula gets the permittivity they give
        from openem import wideband

        eps = np.conj(wideband.permittivity(f, eps, o["loss_tangent"], f.min(), f.max()))
    want_r, want_t = slab(f, f0, o["angle"], o["pol"], eps, 10e-3, o["wall"])
    back = -flux["behind"]
    on = flux.get("beyond", np.zeros_like(back))
    zero = (0, 0)
    told = [orders["back"][zero][0] - back] + ([] if o["wall"] else [orders["on"][zero][0] - on])
    seen = list(orders["back"]) + list(orders.get("on", {}))
    result = {
        "case": "periodic_wave", "options": options, **info,
        "freq_hz": f.tolist(), "angle_deg": res["incidence"]["angle"],
        "reflected": back.tolist(), "reflected_formula": want_r.tolist(),
        "reflected_off": _top(back - want_r),
        "passed": None if o["wall"] else on.tolist(),
        "passed_formula": None if o["wall"] else want_t.tolist(),
        "passed_off": None if o["wall"] else _top(on - want_t),
        # with no loss the two add up to the whole
        "balance_off": None if o["wall"] or o["loss_tangent"] else _top(back + on - 1.0),
        "orders": sorted({f"{m},{n}" for m, n in seen}),
        "orders_off_flux": max(_top(v) for v in told),
        "order_angle_off_deg": _top(orders["back" if o["wall"] else "on"][zero][1]
                                    - np.abs(res["incidence"]["angle"])),
    }
    return _save(out, result, freq=f, reflected=back, passed=on, reflected_formula=want_r,
                 passed_formula=want_t, angle=np.array(res["incidence"]["angle"]))


def strips(out, **options) -> dict:
    """A grating of conducting strips under a plane wave at an angle: where the power goes."""
    description = strips_cell(**options)
    info, res, _ = _run(description, out)
    o = {**{"angle": 30.0, "period": 30.0}, **options}
    flux = {fl["monitor"]: np.array(fl["value"]) for fl in res["flux"]}
    orders = _orders(res)
    f = np.array(res["flux"][0]["freq"])
    f0 = 0.5 * (f.min() + f.max())
    total = {name: sum(p for p, _ in rows.values()) for name, rows in orders.items()}
    listed = sorted(set(orders["back"]) | set(orders["on"]))
    # the phase between the cells is that of the wave at the middle of the band
    phase = 360.0 * o["period"] * 1e-3 * f0 / C0 * np.sin(np.radians(o["angle"]))
    want = order_angles(f, listed, (phase, 0.0), o["period"] * 1e-3)
    off = [_top(np.nan_to_num(rows[order][1] - want[k])) for rows in orders.values()
           for k, order in enumerate(listed) if order in rows]
    result = {
        "case": "periodic_strips", "options": options, **info,
        "freq_hz": f.tolist(), "angle_deg": res["incidence"]["angle"],
        "orders": {name: {f"{m},{n}": p.tolist() for (m, n), (p, _) in sorted(rows.items())}
                   for name, rows in orders.items()},
        "balance_off": _top(total["back"] + total["on"] - 1.0),
        "balance_off_flux": _top(flux["beyond"] - flux["behind"] - 1.0),
        # a thin screen sends every order but the one of the wave itself equally to both sides
        "sides_off": max(_top(orders["back"][order][0] - orders["on"][order][0])
                         for order in listed if order != (0, 0)),
        "orders_off_flux": max(_top(total["back"] + flux["behind"]),
                               _top(total["on"] - flux["beyond"])),
        "order_angle_off_deg": max(off),
    }
    return _save(out, result, freq=f, reflected=total["back"], passed=total["on"],
                 **{f"{name}_{m}_{n}": p for name, rows in orders.items()
                    for (m, n), (p, _) in rows.items()})


def _port_run(description: dict, out) -> tuple:
    """Run a description with one driven port; returns what the run says of itself, what the
    page gets, the frequencies and the S-matrix over them."""
    from openem import rf

    info, res, folder = _run(description, out)
    data = rf.PortData.load(folder / "ports.npz")
    info["truncation"] = {k: float(v) for k, v in data.truncation.items()}
    return info, res, np.asarray(data.freqs, dtype=float), np.asarray(data.s)


def array(out, **options) -> dict:
    """One cell of a phased array: what its port does not get back leaves in the orders."""
    description = array_cell(**options)
    info, res, f, s = _port_run(description, out)
    o = {**{"phase_x": 60.0, "phase_y": 0.0, "period": 16.0}, **options}
    kept = 1.0 - np.abs(s[:, 0, 0]) ** 2
    rows = _orders(res)["up"]
    listed = sorted(rows)
    radiated = sum(p for p, _ in rows.values())
    want = order_angles(f, listed, (o["phase_x"], o["phase_y"]), o["period"] * 1e-3)
    got = np.array([rows[order][1] for order in listed])
    result = {
        "case": "periodic_array", "options": options, **info,
        "freq_hz": [float(f[0]), float(f[-1])],
        "orders": [list(order) for order in listed],
        "kept": [float(kept.min()), float(kept.max())],
        "balance_off": _top(radiated - kept),
        # where the formula says an order travels and the monitor has it, and the other way
        "orders_travel_alike": bool(np.array_equal(np.isnan(got), np.isnan(want))),
        "order_angle_off_deg": _top(np.nan_to_num(got - want)),
        "angle_deg": {f"{m},{n}": [None if np.isnan(a) else float(a) for a in (row[0], row[-1])]
                      for (m, n), row in zip(listed, got)},
    }
    return _save(out, result, freq=f, s=s, radiated=radiated,
                 **{f"up_{m}_{n}": p for (m, n), (p, _) in rows.items()})


def row(out, **options) -> dict:
    """Blocks on ports for a fixed time: the coupling of the driven port to every port."""
    description = post_cell(**options)
    info, _, f, s = _port_run(description, out)
    coupling = s[:, :, 0]
    result = {"case": "periodic_row", "options": options, **info,
              "freq_hz": [float(f[0]), float(f[-1])], "ports": int(coupling.shape[1]),
              "coupling_db": [float(v) for v in
                              20 * np.log10(np.abs(coupling[len(f) // 2]))]}
    return _save(out, result, freq=f, coupling=coupling)


def walls(out, **options) -> dict:
    """A monopole between neighbours in antiphase, or between the four walls they leave."""
    description = monopole_cell(**options)
    info, res, f, s = _port_run(description, out)
    result = {"case": "periodic_walls", "options": options, **info,
              "freq_hz": [float(f[0]), float(f[-1])],
              "s11_db": [float(v) for v in 20 * np.log10(np.abs(s[[0, len(f) // 2, -1], 0, 0]))]}
    curves = {}
    if res["diffraction"]:
        rows = _orders(res)["up"]
        radiated = sum(p for p, _ in rows.values())
        result.update(orders=[list(order) for order in sorted(rows)],
                      balance_off=_top(radiated - (1.0 - np.abs(s[:, 0, 0]) ** 2)),
                      # the four orders are mirror images of each other
                      orders_spread=_top([p - radiated / len(rows) for p, _ in rows.values()]))
        curves["radiated"] = radiated
    return _save(out, result, freq=f, s=s, **curves)


CASES = {"periodic_wave": wave, "periodic_strips": strips, "periodic_array": array,
         "periodic_row": row, "periodic_walls": walls}


#: The row of cells, and the phases between single cells that it gives the reflection for.
ROW, ROW_PHASES = 6, (0.0, 60.0, 120.0, 180.0)


# ----------------------------------------------------------------------------------------------
# The plan and its tables
# ----------------------------------------------------------------------------------------------

def _plan() -> list:
    plan = []

    def add(label, case, **options):
        plan.append((label, f"periodic_{case}", options))

    # the empty cell: every axis, both ways, both polarizations, up to 80 degrees
    for label, options in (
            ("z_30p", {"angle": 30, "pol": "p", "band": (9.0, 11.0)}),
            ("z_back_30s", {"angle": -30, "pol": "s", "direction": "-", "band": (9.0, 11.0)}),
            ("z_45p_y", {"angle": 45, "pol": "p", "towards": "y", "band": (9.5, 10.5)}),
            ("y_40s", {"angle": 40, "pol": "s", "axis": "y", "band": (9.6, 10.4)}),
            ("x_back_30p", {"angle": 30, "pol": "p", "axis": "x", "direction": "-",
                            "towards": "z", "band": (9.0, 11.0)}),
            ("z_60s", {"angle": 60, "pol": "s", "band": (9.6, 10.4)}),
            ("z_60p", {"angle": 60, "pol": "p", "band": (9.6, 10.4)}),
            ("z_75s", {"angle": 75, "pol": "s", "band": (9.9, 10.1)}),
            ("z_80p", {"angle": 80, "pol": "p", "band": (9.95, 10.05)})):
        add(f"wave_empty_{label}", "wave", **options)
    # the slab of permittivity 4, without loss, with it, and on a wall, on two grids
    for cells in (20, 40):
        for pol in "sp":
            add(f"wave_slab_40{pol}_{cells}", "wave", pol=pol, permittivity=4.0, cells=cells)
            add(f"wave_slab_60{pol}_{cells}", "wave", angle=60, pol=pol, permittivity=4.0,
                band=(9.6, 10.4), cells=cells)
            add(f"wave_lossy_40{pol}_{cells}", "wave", pol=pol, permittivity=4.0,
                loss_tangent=0.05, cells=cells)
            add(f"wave_wall_40{pol}_{cells}", "wave", pol=pol, permittivity=4.0,
                loss_tangent=0.1, wall=True, cells=cells)
    for cells in (20, 40):
        for pol in "sp":
            add(f"strips_30{pol}_{cells}", "strips", pol=pol, cells=cells)
    add("array_0", "array", phase_x=0.0)
    add("array_60x", "array")
    add("array_120x", "array", phase_x=120.0)
    add("array_60x_90y", "array", phase_y=90.0)
    add("array_150x_wide", "array", phase_x=150.0, period=24.0)
    # the row and the single cells it is compared with
    add(f"row_{ROW}", "row", count=ROW)
    for phase in ROW_PHASES:
        add(f"row_cell_{phase:g}", "row", phase_x=phase)
    add("walls_phase", "walls")
    add("walls_walls", "walls", walls=True)
    # the same with a port as wide as the strip, which keeps part of the power to itself
    add("walls_wide", "walls", port=2.0)
    return plan


PLAN = _plan()


def run(folder, prefixes=()) -> None:
    """Run the cases of :data:`PLAN` whose label begins with one of ``prefixes`` (all of them by
    default), one after the other."""
    for label, case, options in PLAN:
        if prefixes and not label.startswith(tuple(prefixes)):
            continue
        result = CASES[case](str(pathlib.Path(folder) / label), **options)
        print(f"{label}: {result['cells']} cells, {result['seconds']} s", flush=True)


def results(folder) -> dict:
    """``{label: result}`` of the cases of :data:`PLAN` that have been run."""
    out = {}
    for label, _, _ in PLAN:
        path = pathlib.Path(folder) / label / "result.json"
        if path.exists():
            out[label] = json.loads(path.read_text())
    return out


def _sci(x) -> str:
    return "n/a" if x is None else f"{x:.1e}"


def table_wave(done: dict) -> list:
    """Every run of a plane wave: the largest distance over the band of the reflected and the
    passed share from the formula, of their sum from the whole, and of what the diffraction
    monitors say from what the flux monitors say."""
    rows = [["case", "cells", "degrees over the band", "reflected off", "passed off",
             "sum off", "orders off the flux"]]
    for label, r in done.items():
        if r["case"] != "periodic_wave":
            continue
        a = np.abs(r["angle_deg"])
        rows.append([label, f"{r['cells']:,}", f"{a.max():.2f} to {a.min():.2f}",
                     _sci(r["reflected_off"]), _sci(r["passed_off"]), _sci(r["balance_off"]),
                     _sci(r["orders_off_flux"])])
    return rows


def table_strips(done: dict) -> list:
    """The strips, one row per grid: Babinet's principle between the two polarizations, each
    order but the first on the two sides, and how far the orders together are from the whole.
    Every entry is the largest distance over the band."""
    rows = [["cells per wavelength", "cells", "reflected 0,0 of s against passed 0,0 of p",
             "passed 0,0 of s against reflected 0,0 of p", "order -1,0: s against p",
             "order -1,0: one side against the other", "sum off", "orders off the flux"]]
    for label, r in done.items():
        other = label.replace("30s_", "30p_")
        if r["case"] != "periodic_strips" or other == label or other not in done:
            continue
        s, p = r["orders"], done[other]["orders"]

        def off(mine, theirs):
            return _sci(_top(np.array(mine) - np.array(theirs)))

        rows.append([label.rsplit("_", 1)[1], f"{r['cells']:,}",
                     off(s["back"]["0,0"], p["on"]["0,0"]), off(s["on"]["0,0"], p["back"]["0,0"]),
                     _sci(max(_top(np.array(s[side]["-1,0"]) - np.array(p[side]["-1,0"]))
                              for side in ("back", "on"))),
                     _sci(max(r["sides_off"], done[other]["sides_off"])),
                     _sci(max(r["balance_off"], done[other]["balance_off"])),
                     _sci(max(r["orders_off_flux"], done[other]["orders_off_flux"]))])
    return rows


def table_array(done: dict) -> list:
    """The cell of the array: the orders that travel, the share of the available power that
    the port keeps, how far the orders are from it, how far their angles are from the formula,
    and what the end of the record leaves open."""
    rows = [["case", "cells", "orders", "kept by the port", "orders off it", "angles off, deg",
             "left by the end of the record"]]
    for label, r in done.items():
        if r["case"] != "periodic_array":
            continue
        rows.append([label, f"{r['cells']:,}",
                     " ".join(f"({m},{n})" for m, n in r["orders"]),
                     f"{r['kept'][0]:.3f} to {r['kept'][1]:.3f}", _sci(r["balance_off"]),
                     _sci(r["order_angle_off_deg"]), _sci(max(r["truncation"].values()))])
    return rows


def _curve(folder, label, key="s") -> tuple[np.ndarray, np.ndarray]:
    with np.load(pathlib.Path(folder) / label / "curves.npz") as z:
        return z["freq"], z[key]


def table_row(done: dict, folder) -> list:
    """The single cell with a phase between the cells against the row of cells without one: the
    largest distance over the band between the reflection of the cell and the sum over the
    couplings of the row, next to the range of that reflection."""
    rows = [["phase between the cells, degrees", "cells", "steps", "|S11| over the band",
             "cell against the row"]]
    name = f"row_{ROW}"
    if name not in done:
        return rows
    _, coupling = _curve(folder, name, "coupling")
    for phase in ROW_PHASES:
        label = f"row_cell_{phase:g}"
        if label not in done:
            continue
        _, mine = _curve(folder, label, "coupling")
        size = np.abs(mine[:, 0])
        rows.append([f"{phase:g}", f"{done[label]['cells']:,}", f"{done[label]['time_steps']:,}",
                     f"{size.min():.3f} to {size.max():.3f}",
                     _sci(_top(mine[:, 0] - from_row(coupling, phase)))])
    rows.append([f"row of {ROW}", f"{done[name]['cells']:,}", f"{done[name]['time_steps']:,}",
                 "", ""])
    return rows


def table_walls(done: dict, folder) -> list:
    """The monopole: the reflection with the phase between the cells against the one between
    the walls that the phase leaves, the orders against what the port keeps and against each
    other, and openEMS between those walls where it was run; then the orders of the monopole
    on a port with width."""
    rows = [["port", "cells", "S11 dB at the ends of the band", "phase against walls",
             "orders over what the port keeps", "one order against another",
             "openEMS between the walls"]]
    folder = pathlib.Path(folder)
    if "walls_phase" not in done or "walls_walls" not in done:
        return rows
    (_, theirs) = _curve(folder, "walls_walls")
    second = "not run"
    if (folder / "crosscheck" / "walls_walls.json").exists():
        _, third = _curve(folder / "openems", "walls_walls")
        second = f"{_top(theirs[:, 0, 0] - third[:, 0, 0]):.4f}"
    for label, port in (("walls_phase", "one column of cells"), ("walls_wide", "2 mm wide")):
        if label not in done:
            continue
        r = done[label]
        _, mine = _curve(folder, label)
        _, radiated = _curve(folder, label, "radiated")
        share = radiated / (1.0 - np.abs(mine[:, 0, 0]) ** 2)
        first = label == "walls_phase"
        rows.append([port, f"{r['cells']:,}", f"{r['s11_db'][0]:.2f} and {r['s11_db'][-1]:.2f}",
                     _sci(_top(mine[:, 0, 0] - theirs[:, 0, 0])) if first else "",
                     f"{share.min():.4f} to {share.max():.4f}", _sci(r["orders_spread"]),
                     second if first else ""])
    return rows


def table_solvers(done: dict, folder) -> list:
    """The runs of the numpy solver, where ``FOLDER/cpu`` holds them, against those of
    ``FOLDER``: the largest difference of a curve, by kind of case."""
    rows = [["case", "runs on both solvers", "largest difference of a curve"]]
    worst = {}
    for label, r in done.items():
        other = pathlib.Path(folder) / "cpu" / label / "curves.npz"
        if other.exists():
            with np.load(pathlib.Path(folder) / label / "curves.npz") as a, np.load(other) as b:
                worst.setdefault(r["case"], []).append(max(_top(a[k] - b[k]) for k in a.files))
    return rows + [[case, str(len(v)), _sci(max(v))] for case, v in worst.items()]


def tables(folder) -> dict:
    """The tables of the page, by title, from the result files in ``folder``."""
    done = results(folder)
    return {"A plane wave at an angle": table_wave(done), "Strips": table_strips(done),
            "A cell of a phased array": table_array(done),
            "The cell against a row of cells": table_row(done, folder),
            "Antiphase and the walls it leaves": table_walls(done, folder),
            "The two solvers": table_solvers(done, folder)}


def show(folder, json_file=None) -> None:
    from validation import report

    done = results(folder)
    print(f"{len(done)} of {len(PLAN)} cases have results in {folder}")
    made = tables(folder)
    for title, rows in made.items():
        report.print_table(title, rows)
    if json_file:
        pathlib.Path(json_file).write_text(json.dumps({"tables": made, "results": done},
                                                      indent=1))


def main(argv) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "list":
        for label, case, options in PLAN:
            print(f"{label:24s} {case:16s} {json.dumps(options)}")
        return 0
    if argv[0] == "run":
        run(argv[1], argv[2:])
        return 0
    if argv[0] == "show":
        show(argv[1], argv[argv.index("--json") + 1] if "--json" in argv else None)
        return 0
    raise SystemExit(f"cannot read the argument {argv[0]!r}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
