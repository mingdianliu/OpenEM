# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""What the chat interface does with a simulation description: draw it with its mesh, run it on
this machine, and read the results back.

- :func:`preview` gives the page what it needs to draw the objects, the ports and the grid lines,
  with the numbers a person checks before a run;
- :func:`run` solves the description and writes the results into a folder;
- :func:`results`, :func:`overview` and :func:`curve` read that folder: the first for the page,
  the other two for the questions of the results chat.

Lengths go to the page in the unit of the description, frequencies in hertz.
"""

from __future__ import annotations

import json
import os
import pathlib
import threading
import time

import numpy as np

__all__ = ["RunStopped", "curve", "feature", "flux", "overview", "pattern", "preview",
           "results", "run"]

FIELD_MAX = 240            # longest side of a field image kept for the page
TIME_MAX = 800             # samples of a port voltage kept for the page
CURVE_MAX = 41             # values of a curve handed to the language model at once
PLOT_MAX = 400             # points of a curve drawn in the conversation
ESTIMATE_SECONDS = 20.0    # longest that the estimate of a run with finite elements may take


#: A solve keeps the folder it works in and the function it reports its progress to in the
#: modules of the solver, so two solves of one process take turns.
_ONE_SOLVE = threading.Lock()
#: The estimates of several pages take turns as well, in processes of their own.
_ONE_ESTIMATE = threading.Lock()


class RunStopped(Exception):
    """Raised by the ``progress`` function of :func:`run` to end the run there. It is not a
    RuntimeError on purpose: the solver's own retries after a divergence catch those."""


def preview(description: dict) -> dict:
    """The drawing data of a description and its mesh.

    Raises:
        openem.spec.SpecError: the description cannot be built; the message says why.
    """
    from openem import spec as sp
    from openem.scene import meshing

    built = sp.build(description)
    d, k = built.spec, built.scale
    if built.fem:                    # the lines are those of the samples, and of the slices of the page
        from openem.fem.mesh import depth_of_layers
        lines, rep = _with_faces([np.asarray(x) / k for x in meshing.domain_lines(built.sim)], d), None
        deep = depth_of_layers(built.sim, built.freqs) / k
        full = [np.array([x[0] - deep * (low == "pml"), x[-1] + deep * (high == "pml")])
                for x, (low, high) in zip(lines, (d["boundaries"][a] for a in "xyz"))]
    else:
        lines = [np.asarray(x) / k for x in meshing.domain_lines(built.sim)]
        full = [np.asarray(built.sim.grid.boundaries.to_dict[a]) / k for a in "xyz"]
        rep = meshing.describe(built.sim)
    boxes = {r["name"]: r for r in built.far_fields}
    sources = [dict(s) for s in d["sources"]]
    for s in sources:
        if s["type"] == "gaussian_beam":       # the plane that it starts from, as a plane wave has it
            s["position"] = s["center"]["xyz".index(s["axis"])]
    if sources and "box" in sources[0]:            # where the builder put the box, within the domain
        ends = (np.asarray(b) / k for b in built.sim.bounds)
        lo, hi = np.clip(np.asarray(built.sim.sources[0].bounds) / k, *ends)
        sources[0]["box"] = {"center": (0.5 * (lo + hi)).tolist(), "size": (hi - lo).tolist()}
    if "resonances" in d:                          # the dipoles that strike the structure
        sources = [{"type": "dipole", "center": (np.asarray(s.center) / k).tolist(),
                    "polarization": s.polarization[-1]} for s in built.sim.sources]
    monitors = []
    for mon in d["monitors"]:
        box = boxes.get(mon["name"])
        if box is not None:                    # the surface that records the fields for the pattern
            lo, hi = np.asarray(box["low"]) / k, np.asarray(box["high"]) / k
            mon = {**mon, "center": (0.5 * (lo + hi)).tolist(), "size": (hi - lo).tolist()}
        monitors.append(mon)
    return {
        "description": d,
        "unit": d["unit"],
        "lines": {a: np.round(x, 9).tolist() for a, x in zip("xyz", lines)},
        "absorber": {a: [float(x[0] - f[0]), float(f[-1] - x[-1])]
                     for a, x, f in zip("xyz", lines, full)},
        "objects": _objects(d),
        "ports": d["ports"], "elements": d.get("elements", []), "sources": sources, "monitors": monitors,
        "report": _about_solutions(built) if built.fem else {
            "cells": rep["cells"], "total_cells": rep["total_cells"],
            "total_cells_with_absorber": rep["total_cells_with_absorber"],
            "min_step": [v / k for v in rep["min_step"]],
            "max_step": [v / k for v in rep["max_step"]],
            "max_ratio": [float(v) for v in rep["max_ratio"]],
            "smallest_cell": rep["smallest_cell"] / k,
            "time_step": rep["time_step"], "time_steps": 0 if "modes" in d else rep["time_steps"],
            "frequency": [float(built.freqs.min()), float(built.freqs.max())],
            "runs": 1 if built.feeds else max(1, len(built.drive))},
        "notes": built.notes, "warnings": built.warnings}


def _with_faces(lines: list, d: dict) -> list:
    """The lines of a uniform grid along each axis, and the planes on which an object, a port or a monitor of the
    description begins or ends: the cuts that the page offers."""
    from openem import spec as sp

    ends = [e for o in d["objects"] for e in sp.bounds(o)]
    for p in (*d["ports"], *d["monitors"]):
        if "center" in p and "size" in p:
            c, half = np.array(p["center"], dtype=float), np.array(p["size"], dtype=float) / 2
            ends += [c - half, c + half]
    out = []
    for a, x in enumerate(lines):
        near = 1e-6 * (x[-1] - x[0])
        faces = [e[a] for e in ends if x[0] + near < e[a] < x[-1] - near]
        kept = [x[0], x[-1]]
        for v in (*faces, *x[1:-1]):                       # a line that is there already is not drawn twice
            if np.abs(np.array(kept) - v).min() > near:
                kept.append(v)
        out.append(np.sort(kept))
    return out


def _about_solutions(built) -> dict:
    """What a preview reports with finite elements. ``expected`` is what the run will take on a GPU and
    without one, or None where Gmsh is missing or takes too long with the model."""
    from importlib.util import find_spec

    from openem import spec as sp
    from openem.ui import apart

    sweep = bool(built.ports) and built.fem["sweep"] > 0 and "resonances" not in built.spec
    out = {"solver": "fem", "order": built.fem["order"],
           "solutions": {"frequencies": len(built.freqs), "all": not sweep},
           "frequency": [float(built.freqs.min()), float(built.freqs.max())],
           "runs": 1 if built.feeds else max(1, len(built.drive)), "expected": None}
    if find_spec("gmsh") is None:
        return out
    try:
        with _ONE_ESTIMATE:
            answer = apart.call("openem.ui.studio:_expected", ESTIMATE_SECONDS, description=built.spec)
    except apart.Stopped:
        return out
    if answer["refused"]:                                  # what would end the run as well
        raise sp.SpecError(answer["refused"])
    return {**out, "expected": answer["expected"]}


def _expected(description: dict) -> dict:
    """The estimate of a run with finite elements: ``{"expected", "refused"}``."""
    from openem import spec as sp
    from openem.fem.cost import cost, estimate

    try:
        on = estimate(sp.build(description))
    except ImportError:                                    # a library that Gmsh needs is not there
        return {"expected": None, "refused": None}
    except (ValueError, NotImplementedError) as exc:
        return {"expected": None, "refused": str(exc)}
    out = {"tetrahedra": on.cells, "unknowns": on.unknowns, "solutions": on.solutions}
    for machine, c in (("gpu", on), ("cpu", cost(on.cells, on.unknowns, on.solutions, False, on.mesh))):
        out[machine] = {"memory_bytes": float(f"{c.memory:.2g}"), "seconds": float(f"{c.seconds:.2g}")}
    return {"expected": out, "refused": None}


def _objects(d: dict) -> list[dict]:
    """The objects of a normalized description as the page draws them: each with a name, the
    label of its material, whether it is a conductor, and its bounding box."""
    from openem import spec as sp

    out = []
    for i, o in enumerate(d["objects"]):
        lo, hi = sp.bounds(o)
        item = {key: value for key, value in o.items() if key != "material"}
        item.update(name=o.get("name", f"object {i + 1}"), material=sp.material_label(o["material"]),
                    metal=sp.is_metal(o["material"], d), lo=lo.tolist(), hi=hi.tolist())
        out.append(item)
    return out


# ---------------------------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------------------------

def _thin(a: np.ndarray, axes, limit: int) -> tuple[np.ndarray, int]:
    step = max(1, int(np.ceil(max(a.shape[ax] for ax in axes) / limit)))
    index = [slice(None)] * a.ndim
    for ax in axes:
        index[ax] = slice(None, None, step)
    return a[tuple(index)], step


#: The name of the run in which several ports are driven.
TOGETHER = "together"


def _available(ports, name: str, freqs) -> np.ndarray:
    """The power available from the source, or the sources, of the run ``name`` at ``freqs``, in watts."""
    table = ports.power_available() if _together(ports) else ports.power_available(name)
    return np.interp(freqs, ports.freqs, np.broadcast_to(table, ports.freqs.shape))


def _accepted(ports, name: str, freqs) -> np.ndarray:
    """The power that enters the structure through what the run ``name`` drives at ``freqs``, in watts."""
    if _together(ports):
        return np.interp(freqs, ports.freqs, ports.power_accepted())
    s = ports.s_param(name, name)
    back = np.interp(freqs, ports.freqs, s.real) + 1j * np.interp(freqs, ports.freqs, s.imag)
    return _available(ports, name, freqs) * (1.0 - np.abs(back) ** 2)


def _by_ports(ports, run_name: str) -> bool:
    """Whether the run ``run_name`` was driven through ports."""
    return ports is not None and (_together(ports) or run_name in ports.driven)


def _far_fields(built, run_name: str, data, ports, saved: list, arrays: dict) -> None:
    """The radiation patterns of one run, for the page and for the results chat."""
    from openem import farfield

    for record in built.far_fields:
        patterns = farfield.from_data(data, record)
        key = f"{len(saved):03d}"
        rows = []
        for freq, pat in zip(record["freqs"], patterns):
            available = accepted = None
            if _by_ports(ports, run_name):
                available = float(_available(ports, run_name, freq))
                accepted = float(_accepted(ports, run_name, freq))
            rows.append(farfield.summary(pat, freq, available, accepted))
            if "wave" in record:
                flow = data[record["wave"]["taken"]].flux
                rows[-1]["cross_sections"] = farfield.cross_sections(
                    pat, record["wave"], float(flow.sel(f=freq, method="nearest").values), freq)
        arrays[f"{key}_theta"] = np.degrees(patterns[0].theta)
        arrays[f"{key}_phi"] = np.degrees(patterns[0].phi)
        arrays[f"{key}_d"] = np.stack([p.directivity for p in patterns]).astype(np.float32)
        saved.append({"key": key, "run": run_name, "monitor": record["name"],
                      "type": "far_field", "summary": rows,
                      "ground": ([] if record.get("whole") else [
                          ["xyz"[w[0]], w[2]] for w in record["walls"]]) + _layers(record)})


def _layers(record: dict) -> list:
    """What a pattern over layers without end has to say of them in place of a wall: the axis across them,
    with "pec" on a conductor, and "layers" where both sides or a dielectric one take a part."""
    layers = record.get("layers")
    if not layers:
        return []
    ends = [layers["permittivity"][0][i] for i in (0, -1)]
    return [["xyz"[layers["axis"]], "pec" if None in ends else "layers"]]


def _orders(md, key: str, arrays: dict, ports, run_name: str, turning: bool = False) -> dict:
    """Store the diffraction orders of one monitor that carry power at some frequency: their
    numbers along the two axes across the monitor, the power of each at every frequency and its
    angle from the axis of the monitor in degrees (NaN where the order does not travel).

    The power is a share of that of the plane wave (``share_of`` "wave"). A run driven through
    ports has no such wave: there it is divided by the power available from the port, or from all the
    ports that are driven together ("port"). For a circularly polarized wave, ``turning``, the part of the
    power of each order that turns to the right is stored as well.
    """
    f = np.asarray(md.Etheta.f.values, dtype=np.float64)
    power = np.asarray(md.power.values, dtype=np.float64)                 # (orders, orders, f)
    theta = np.degrees(np.asarray(md.angles[0].values, dtype=np.float64))
    of = "wave"
    if _by_ports(ports, run_name):
        power = power / _available(ports, run_name, f)
        of = "port"
    if turning:                                  # the sum of two waves; the results are for the power of one
        power = power / 2.0
    first = np.asarray(md.Etheta.orders_x.values).astype(int)
    second = np.asarray(md.Etheta.orders_y.values).astype(int)
    travels = np.isfinite(theta) & (power > 0)
    kept = [(i, j) for i in range(first.size) for j in range(second.size)
            if travels[i, j].any()]
    arrays[f"{key}_f"] = f
    arrays[f"{key}_orders"] = np.array([[first[i], second[j]] for i, j in kept],
                                       dtype=np.int64).reshape(-1, 2)
    arrays[f"{key}_power"] = np.array([power[i, j] for i, j in kept]).reshape(-1, f.size)
    arrays[f"{key}_angle"] = np.array(
        [np.where(travels[i, j], theta[i, j], np.nan) for i, j in kept]).reshape(-1, f.size)
    if turning:
        # theta and phi are those around the direction of the monitor, phi from the first axis across it
        # to the second: with the direction of travel their unit vectors are a right-handed set where these
        # three are
        normal = np.argmin(md.monitor.size)
        hand = (1 if md.monitor.normal_dir == "+" else -1) * (-1 if normal == 1 else 1)
        a, b = (np.asarray(e.values, dtype=np.complex128) for e in (md.Etheta, md.Ephi))
        share = np.abs(a - 1j * hand * b) ** 2 / np.maximum(2.0 * (np.abs(a) ** 2 + np.abs(b) ** 2), 1e-300)
        arrays[f"{key}_right"] = np.array([power[i, j] * share[i, j] for i, j in kept]).reshape(-1, f.size)
    return {"share_of": of}


def _rings(built, data, saved: list, arrays: dict) -> None:
    """What rang: frequency, quality factor, strength against the strongest, and how sure the fit is. Finite
    elements give them as an :class:`openem.fem.Modes`, without a record and its fit."""
    from openem import resonance

    key = f"{len(saved):03d}"
    entry = {"key": key, "run": "", "monitor": "resonances", "type": "resonances"}
    if getattr(built, "fem", None):
        values = (("f", data.freqs), ("q", data.q), ("error", 0 * data.freqs), ("strength", data.strength))
    else:
        band = float(built.freqs.min()), float(built.freqs.max())
        found = resonance.heard(data, band, built.spec["resonances"]["weakest"])
        strength = np.abs(found.amplitude).max(axis=0) if len(found) else np.zeros(0)
        values = (("f", found.freq), ("q", found.q), ("error", found.error),
                  ("strength", strength / strength.max(initial=1e-300)))
        record = next(m for m in data.simulation.monitors if str(m.name).startswith(resonance.RING))
        entry["seconds"] = float(data.simulation.run_time - record.start)
    for name, v in values:
        arrays[f"{key}_{name}"] = np.asarray(v, dtype=np.float64)
    saved.append(entry)


def _monitor_data(built, sims: dict, folder: pathlib.Path, ports=None) -> list[dict]:
    """Save what the monitors of the description recorded; returns one entry per saved array."""
    from openem.spec import TURNS

    saved, arrays = [], {}
    if built.spec.get("resonances"):
        _rings(built, sims[""], saved, arrays)
        if built.fem:                          # the field of every resonance
            found = sims[""]
            sims = {f"{f / 1e9:.6g} GHz": data for f, data in zip(found.freqs, found.data)}
    for run_name, data in sims.items():
        _far_fields(built, run_name, data, ports, saved, arrays)
        for mon in built.spec["monitors"]:
            if mon["type"] == "far_field":
                continue
            md = data[mon["name"]]
            key = f"{len(saved):03d}"
            entry = {"key": key, "run": run_name, "monitor": mon["name"], "type": mon["type"]}
            if mon["type"] == "flux":
                arrays[f"{key}_f"] = np.asarray(md.flux.f.values, dtype=np.float64)
                arrays[f"{key}_v"] = np.asarray(md.flux.values, dtype=np.float64).ravel()
                saved.append(entry)
                continue
            if mon["type"] == "diffraction":
                turning = any(s["polarization"] in TURNS for s in built.spec["sources"])
                entry.update(_orders(md, key, arrays, ports, run_name, turning),
                             axes="".join(a for a in "xyz" if a != mon["axis"]))
                saved.append(entry)
                continue
            flat = [i for i, s in enumerate(mon["size"]) if s == 0]
            comps = [c for c in ("Ex", "Ey", "Ez") if getattr(md, c, None) is not None]
            parts = [np.asarray(getattr(md, c).values) for c in comps]
            if len(flat) != 1 or not parts or len({p.shape for p in parts}) != 1:
                continue                       # a box, or components on different points
            normal = flat[0]
            first = getattr(md, comps[0])
            axes = [a for a in range(3) if a != normal]
            mag = np.sqrt(sum(np.abs(p) ** 2 for p in parts)).take(0, axis=normal)
            mag, step = _thin(mag, (0, 1), FIELD_MAX)
            arrays[f"{key}_abs"] = mag.astype(np.float32)                    # (n1, n2, nf)
            arrays[f"{key}_f"] = np.asarray(first.f.values, dtype=np.float64)
            for n, a in enumerate(axes):
                arrays[f"{key}_c{n}"] = (np.asarray(getattr(first, "xyz"[a]).values)[::step]
                                         / built.scale)
            entry.update(axes="".join("xyz"[a] for a in axes))
            saved.append(entry)
    if saved:
        with open(folder / "monitors.npz", "wb") as fh:
            np.savez_compressed(fh, **arrays)
    (folder / "monitors.json").write_text(json.dumps(saved, indent=1))
    return saved


def run(description: dict, folder, progress=lambda phase, step=None, steps=None: None) -> dict:
    """Solve a description on this machine and write the results into ``folder``.

    Files written: ``description.json`` (the description with every default filled in),
    ``setup.json`` (what the builder noted and warned of), ``ports.npz`` and a Touchstone file
    when the simulation has ports, ``monitors.npz`` and ``monitors.json`` for its monitors, and
    the solver's own working files under ``work/``.

    Args:
        progress: Called as ``progress(phase)`` with a few words whenever the run moves on to
            its next part, and as ``progress(phase, step, steps)`` while the numpy solver runs
            (every few hundred time steps; ``steps`` is the most it can take, the run usually
            ends earlier). It may raise :class:`RunStopped` to end the run.

    Returns:
        ``{"cells", "time_steps", "seconds"}``.
    """
    from openem import spec as sp

    folder = pathlib.Path(folder)
    progress("meshing")
    built = sp.build(description)
    (folder / "description.json").write_text(json.dumps(built.spec, indent=1))
    (folder / "setup.json").write_text(json.dumps(
        {"notes": built.notes, "warnings": built.warnings}, indent=1))
    return run_built(built, folder, progress)


def run_built(built, folder, progress=lambda phase, step=None, steps=None: None) -> dict:
    """Solve what a description stands for and write the results into ``folder``: the second
    half of :func:`run`, for a caller that has an :class:`openem.spec.Built` of its own.

    Of ``built.spec`` only the list ``monitors`` is read (name, type and size of the flux and
    field monitors of ``built.sim`` that are to be saved).
    """
    from openem import rf
    from openem.nb import backend, solve_worker

    folder = pathlib.Path(folder)
    if built.spec.get("modes"):
        return _run_modes(built, folder, progress)
    if getattr(built, "fem", None):
        return _run_elements(built, folder, progress)
    out = {"cells": int(np.prod(built.sim.grid.num_cells)),
           "time_steps": int(built.sim.num_time_steps)}
    phase = ["solving"]
    ports = None
    with _ONE_SOLVE:
        backend.WORK_DIR = folder / "work"
        t0 = time.time()
        solve_worker.on_progress = lambda step, steps: progress(phase[0], int(step), int(steps))
        # a run that diverged is an error here, not a set of results with nothing in them
        raise_before = os.environ.get("OPENEM_NB_DIVERGED_RAISE")
        os.environ["OPENEM_NB_DIVERGED_RAISE"] = "1"
        try:
            if built.ports:
                def one(sim, task_name, verbose):
                    phase[0] = (f"solving, ports {', '.join(built.drive)} driven together" if built.feeds
                                else f"solving, port {task_name.split('-', 1)[1]} driven")
                    progress(phase[0])
                    return backend.run(sim, task_name=task_name, verbose=verbose)

                solve = rf.solve_together if built.feeds else rf.solve
                data = solve(built.sim, built.ports, built.freqs, drive=built.drive,
                             task_name="port", verbose=False, run=one, **built.feeds)
                pulse = 10.0 / (2.0 * np.pi * rf.default_source_time(built.freqs, ports=built.ports).fwidth)
                pulse += max(built.feeds.get("delays", {}).values(), default=0.0)
                # empty where no lumped port is there, or none was driven
                records = [data.voltage_time] if built.feeds else data.voltage_time.values()
                if any(_grew(*record, pulse) for record in records if record):
                    raise backend.DivergenceError(
                        "a port voltage ends larger than it was while the source was on")
                _save_ports(data, folder)
                if not built.feeds:
                    _warn(folder, [f"port {name!r}: {note}" for name in data.driven
                                   if (note := rf.balance_note(data, name))])
                sims, ports = {TOGETHER: data.sim_data} if built.feeds else data.sim_data, data
            else:
                progress(phase[0])
                sims = {"": backend.run(built.sim, task_name="run", verbose=False)}
                _say_what_is_left(folder, sims[""].left)
        except backend.DivergenceError as exc:
            raise RuntimeError(_diverged(built.sim)) from exc
        finally:
            solve_worker.on_progress = None
            if raise_before is None:
                os.environ.pop("OPENEM_NB_DIVERGED_RAISE", None)
            else:
                os.environ["OPENEM_NB_DIVERGED_RAISE"] = raise_before
        out["seconds"] = round(time.time() - t0, 2)
    progress("saving")
    _monitor_data(built, sims, folder, ports)
    return out


def _warn(folder, warnings: list) -> None:
    """Add to ``setup.json`` what only the results show."""
    path = pathlib.Path(folder) / "setup.json"
    if warnings:
        setup = json.loads(path.read_text()) if path.exists() else {"notes": [], "warnings": []}
        setup["warnings"] += warnings
        path.write_text(json.dumps(setup, indent=1))


def _say_what_is_left(folder, left: float | None) -> None:
    """Add to ``setup.json`` the part of its energy that the field still had when the time of the run was up,
    with a warning; None adds nothing. A run with ports says it in terms of their S-parameters."""
    from openem.shutoff import unfinished_note

    if left is not None:
        path = folder / "setup.json"
        setup = json.loads(path.read_text()) if path.exists() else {"notes": [], "warnings": []}
        setup["left"] = left
        setup["warnings"].append(unfinished_note(left, "run.time"))
        path.write_text(json.dumps(setup, indent=1))


def _run_modes(built, folder, progress) -> dict:
    """:func:`run_built` for a description that asks for the modes of a cross-section: nothing is stepped in
    time. Saved are the numbers of every mode, and its field as that of a monitor."""
    from openem import guide

    t0 = time.time()
    progress("looking for the modes of the cross-section")
    with _ONE_SOLVE:
        found = guide.solve(built)
    progress("saving")
    axis = built.spec["modes"]["axis"]
    axes, at = "xyz".replace(axis, ""), float(built.sim.center["xyz".index(axis)]) / built.scale
    saved = [{"key": "000", "run": "", "monitor": "modes", "type": "modes", "axes": axes}]
    arrays = {"000_f": found.freqs, **{f"000_{name}": getattr(found, name) for name in (
        "index", "group_index", "loss", "te", "area")}}
    if found.impedance is not None:
        arrays["000_impedance"] = found.impedance
    for m in range(found.field.shape[2] if min(found.field.shape[:2]) > 2 else 0):
        key, (picture, step) = f"{len(saved):03d}", _thin(found.field[..., m:m + 1], (0, 1), FIELD_MAX)
        arrays[f"{key}_abs"] = picture.astype(np.float32)
        arrays[f"{key}_f"] = found.freqs[found.freqs.size // 2:][:1]
        for n, lines in enumerate(found.lines):
            arrays[f"{key}_c{n}"] = lines[::step] / built.scale
        saved.append({"key": key, "run": f"mode {m}", "monitor": "modes", "type": "field", "axes": axes,
                      "position": at})
    with open(folder / "monitors.npz", "wb") as fh:
        np.savez_compressed(fh, **arrays)
    (folder / "monitors.json").write_text(json.dumps(saved, indent=1))
    across = [n for a, n in zip("xyz", built.sim.grid.num_cells) if a != axis]
    return {"cells": int(np.prod(across)), "time_steps": 0, "seconds": round(time.time() - t0, 2)}


def _run_elements(built, folder, progress) -> dict:
    """:func:`run_built` for a description with ``"solver": "fem"``. Its results are saved as the others are,
    and the answer has no time steps: ``cells`` is the number of tetrahedra."""
    from openem import fem, rf

    t0, ports, info = time.time(), None, {}
    progress("meshing with tetrahedra")
    with _ONE_SOLVE:
        if "resonances" in built.spec:
            progress("looking for resonances")
            found = fem.modes(built, info=info)
            sims, log = {"": found}, found.log
        else:
            data = fem.run(built, info=info, progress=lambda number, freq: progress(
                f"solving at {freq / 1e9:.5g} GHz, solution {number}"))
            if built.ports:
                _save_ports(data, folder)
                if not built.feeds:
                    _warn(folder, [f"port {name!r}: {note}" for name in data.driven
                                   if (note := rf.balance_note(data, name))])
                sims, ports = {TOGETHER: data.sim_data} if built.feeds else data.sim_data, data
            else:
                sims = {"": data}
            log = next(iter(sims.values())).log
        out = {**info, "time_steps": 0, "seconds": round(time.time() - t0, 2)}
    (folder / "solver.log").write_text(log)
    progress("saving")
    _monitor_data(built, sims, folder, ports)
    return out


def _save_ports(data, folder) -> None:
    """Write the port quantities, and a Touchstone file where the whole S-matrix is known."""
    data.save(folder / "ports.npz")
    if (not _together(data) and not np.any(np.isnan(data.s))
            and np.allclose(data.impedances, data.impedances[0])):
        data.to_touchstone(folder / f"result.s{len(data.ports)}p")


def _grew(t, v, pulse: float) -> bool:
    """Whether the port voltages ``v`` over the times ``t`` are larger in the last tenth of a
    record than they were while the source was on, the first ``pulse`` seconds: the sign of a
    field that grows by itself. A record shorter than two pulses is not judged."""
    t, v = np.asarray(t, dtype=float), np.abs(np.atleast_2d(v))
    on, last = t <= pulse, t >= t[-1] - 0.1 * (t[-1] - t[0])
    return bool(t[-1] > 2.0 * pulse and on.any() and v[:, last].max() > v[:, on].max())


def _diverged(sim) -> str:
    """What to tell the user of a run whose field grew instead of dying away."""
    text = ("the run diverged: the field grew by itself, which a structure without gain cannot "
            "do, so there are no results")
    from openem.nb import backend

    sides = [getattr(sim.boundary_spec, axis).minus for axis in "xyz"]
    if told := backend.advice_on_layers(sim):
        text += ". T" + told[1:]
    elif any(type(side).__name__ in ("Periodic", "BlochBoundary") for side in sides):
        text += (". With periodic sides this happens at a frequency where a diffraction order "
                 "starts to travel: its wave runs along the absorber, which does not take it up. "
                 "Keep that frequency well outside the band, and leave half a wavelength of air "
                 "or more between the structure and the absorber")
    return text


# ---------------------------------------------------------------------------------------------
# Reading results
# ---------------------------------------------------------------------------------------------

def _ports(folder):
    from openem import rf

    path = pathlib.Path(folder) / "ports.npz"
    return rf.load(path) if path.exists() else None


def _end(data, name: str) -> tuple[float, float | None, bool, float]:
    """How the run that drove the port ``name`` ended: the part of the signal that was left, the
    estimated error of the S-parameters, whether it stopped because the field had decayed, and the
    frequency from which on the S-parameters are good."""
    if _together(data):
        return data.tail, _finite(data.truncation), bool(data.decayed), data.sure
    return (data.tail[name], _finite(data.truncation.get(name)), bool(data.decayed.get(name, False)),
            data.sure.get(name, float("nan")))


def _together(data) -> bool:
    """Whether the ports of ``data`` were driven in one run."""
    from openem import rf

    return isinstance(data, rf.ActiveData)


def _has_voltage(data, name: str) -> bool:
    """Whether the driven port ``name`` has a voltage and an impedance: a wave port has neither."""
    return name not in data.waves if _together(data) else name in data.v


def _finite(x) -> float | None:
    """``x`` as a float, or None when it is missing or not a number (JSON has no NaN)."""
    return float(x) if x is not None and np.isfinite(x) else None


def _db(s) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(s), 1e-15))


def results(folder) -> dict:
    """Everything of a finished run that the page plots, as plain lists."""
    from openem import rf

    folder = pathlib.Path(folder)
    out = {"description": json.loads((folder / "description.json").read_text()),
           "files": sorted(p.name for p in folder.iterdir()
                           if p.suffix in (".npz",) or p.name.startswith("result.s")),
           "fields": [], "flux": [], "far_fields": [], "diffraction": []}
    setup = folder / "setup.json"
    if setup.exists():
        out["left"] = json.loads(setup.read_text()).get("left")
    tilted = next((src for src in out["description"]["sources"] if "angle" in src), None)
    if tilted is not None:
        from openem import oblique
        from openem import spec as sp

        f = sp.frequencies(out["description"])
        angles = np.degrees(oblique.angle(f, 0.5 * (f.min() + f.max()),
                                          np.radians(tilted["angle"])))
        out["incidence"] = {"freq": f.tolist(), "angle": np.round(angles, 6).tolist(),
                            "axis": tilted["axis"], "towards": tilted["towards"]}
    data = _ports(folder)
    if data is not None:
        out["freq"] = data.freqs.tolist()
        out["ports"] = [{"name": p.name, "impedance": float(p.impedance),
                         "wave": isinstance(p, rf.WavePort)} for p in data.ports]
        out["driven"] = data.driven
        out["together"] = _together(data)      # what comes back at a port is then its active reflection
        out["s"], out["z_in"], out["resonances"], out["voltage"] = [], {}, {}, {}
        for inp in data.driven:
            for outp in ([inp] if out["together"] else data.names):
                s = data.s_param(outp, inp)
                out["s"].append({"out": outp, "in": inp, "db": np.round(_db(s), 4).tolist(),
                                 "phase": np.round(np.degrees(np.angle(s)), 3).tolist()})
            out["resonances"][inp] = rf.resonances(data.freqs, data.s_param(inp, inp))
            run = ", ".join(data.driven) if out["together"] else inp
            tail, error, decayed, sure = _end(data, inp)
            lower = rf.lower_band(data.ports, data.freqs, sure)        # where the band below starts, seconds
            out["voltage"][run] = {"tail": tail, "truncation": error, "decayed": decayed,
                                   "sure": _finite(sure), "lower": lower and list(lower)}
            if not _has_voltage(data, inp):    # a wave port has neither a voltage nor an impedance
                continue
            z = data.z_in(inp)
            out["z_in"][inp] = {"re": np.round(z.real, 4).tolist(),
                                "im": np.round(z.imag, 4).tolist()}
            t, v = data.voltage_time if out["together"] else data.voltage_time[inp]
            if not t.size:                     # solved at each frequency, without a pulse
                continue
            step = max(1, int(np.ceil(t.size / TIME_MAX)))
            out["voltage"][run].update(t=t[::step].tolist(),
                                       # with a phase between cells the record is complex:
                                       # its real part is the voltage of the pulse as drawn
                                       v=[np.real(row[::step]).astype(float).tolist()
                                          for row in v])
    listing = folder / "monitors.json"
    if listing.exists() and (folder / "monitors.npz").exists():
        with np.load(folder / "monitors.npz", allow_pickle=False) as z:
            for e in json.loads(listing.read_text()):
                k = e["key"]
                if e["type"] == "flux":
                    out["flux"].append({**e, "freq": z[f"{k}_f"].tolist(),
                                        "value": z[f"{k}_v"].tolist()})
                elif e["type"] == "diffraction":
                    out["diffraction"].append({
                        **e, "freq": z[f"{k}_f"].tolist(), "orders": z[f"{k}_orders"].tolist(),
                        "power": np.round(z[f"{k}_power"], 6).tolist(),
                        **({"right": np.round(z[f"{k}_right"], 6).tolist()} if f"{k}_right" in z else {}),
                        "angle": [[_finite(a) if _finite(a) is None else round(float(a), 6)
                                   for a in row] for row in z[f"{k}_angle"]]})
                elif e["type"] == "resonances":
                    out["rings"] = _listed(z, e)
                elif e["type"] == "modes":
                    out["modes"] = _guided(z, e, out["description"]["unit"])
                elif e["type"] == "far_field":
                    grid = z[f"{k}_theta"], z[f"{k}_phi"], z[f"{k}_d"]
                    out["far_fields"].append({**e, "cuts": _cuts(*grid), "sphere": _sphere(*grid)})
                else:
                    out["fields"].append({
                        **e, "freq": z[f"{k}_f"].tolist(),
                        "coords": [z[f"{k}_c0"].tolist(), z[f"{k}_c1"].tolist()],
                        "abs": np.moveaxis(z[f"{k}_abs"], -1, 0).round(6).tolist()})
    if out["fields"]:
        _outlines(out)
    return out


#: A frequency that moves by more than this share of itself when a shorter piece of the record is fitted is
#: marked as not sure.
SURE = 1e-4


def _listed(z, entry: dict) -> list[dict]:
    """The resonances of a run, one entry each. ``q`` is ``None`` where the record shows no loss."""
    k = entry["key"]
    return [{"frequency_hz": float(f), "quality_factor": _finite(q), "strength": float(s),
             "sure": bool(e < SURE)}
            for f, q, s, e in zip(*(z[f"{k}_{name}"] for name in ("f", "q", "strength", "error")))]


def _guided(z, entry: dict, unit: str) -> dict:
    """The modes of a cross-section, one entry each with its numbers over the frequencies ``freq``. A loss is
    ``None`` where it is not known, and an area is in the unit of length of the description, squared."""
    from openem import spec as sp

    k, area = entry["key"], sp.LENGTH[unit] ** 2
    columns = {"index": z[f"{k}_index"].real, "group_index": z[f"{k}_group_index"],
               "loss_db_per_m": z[f"{k}_loss"], "area": z[f"{k}_area"] / area,
               f"share_of_e_along_{entry['axes'][0]}": np.round(z[f"{k}_te"], 9)}
    if f"{k}_impedance" in z:
        columns["impedance_ohm"] = z[f"{k}_impedance"].real
    number = columns["index"].shape[1]
    return {"freq": z[f"{k}_f"].tolist(), "axes": entry["axes"], "unit": unit, "modes": [
        {name: [_finite(v) for v in values[:, m]] for name, values in columns.items()}
        for m in range(number)]}


def _outlines(out: dict) -> None:
    """Add what the page needs to draw the structure over the field maps of ``out``: the unit of
    length, the objects, and for every map the axis across its plane and the plane's position."""
    from openem import spec as sp

    try:
        d = sp.normalize(out["description"])
    except sp.SpecError:                       # a description stored by an older version
        return
    out["unit"], out["objects"] = d["unit"], _objects(d)
    planes = {m["name"]: m for m in d["monitors"] if m["type"] == "field"}
    for field in out["fields"]:
        (n,) = [a for a in range(3) if "xyz"[a] not in field["axes"]]
        field["normal"] = "xyz"[n]
        if "position" not in field:                          # the field of a mode says it itself
            field["position"] = float(planes[field["monitor"]]["center"][n])


def _cuts(theta, phi, directivity) -> dict:
    """The three principal cuts of the patterns of a far-field monitor, in dBi: one list per
    frequency for each plane, against the angles of :meth:`openem.farfield.Pattern.cut`."""
    from openem import farfield

    out = {}
    for plane in ("xz", "yz", "xy"):
        rows = []
        for d in directivity:
            pat = farfield.Pattern.__new__(farfield.Pattern)
            pat.theta, pat.phi = np.radians(theta), np.radians(phi)
            pat.intensity, pat.radiated_power = d.astype(np.float64), 4.0 * np.pi
            angle, values = pat.cut(plane)
            rows.append(np.round(10.0 * np.log10(np.maximum(values, 1e-6)), 2).tolist())
        out[plane] = {"angle_deg": np.round(angle, 3).tolist(), "dbi": rows}
    return out


def _sphere(theta, phi, directivity, step_deg: float = 6.0) -> dict:
    """The patterns of a far-field monitor over all directions, in dBi, for the picture of the
    page in three dimensions: one table per frequency with a row per ``theta``, of every direction
    about ``step_deg`` apart (all of them when that would leave out an end of an angle)."""
    step = max(1, round(step_deg / max(float(theta[1] - theta[0]), 1e-9)))
    if (theta.size - 1) % step or (phi.size - 1) % step:
        step = 1
    d = 10.0 * np.log10(np.maximum(directivity[:, ::step, ::step], 1e-6))
    return {"theta_deg": np.round(theta[::step], 3).tolist(),
            "phi_deg": np.round(phi[::step], 3).tolist(), "dbi": np.round(d, 2).tolist()}


def pattern(folder, monitor: str | None = None, plane: str = "xz", frequency_hz=None,
            run: str | None = None, step_deg: float = 15.0) -> dict:
    """One cut of a radiation pattern, for the results chat.

    Args:
        monitor: Name of the far-field monitor; by default the first one.
        plane: ``"xz"`` or ``"yz"`` (through the +z axis; the angle is measured from +z towards
            +x or +y, from -180 to 180 degrees) or ``"xy"`` (the angle is measured from +x
            towards +y, from 0 to 360 degrees).
        frequency_hz: The frequency; the nearest recorded one is used.
        run: The driven port of the run; by default the first one.
        step_deg: Spacing of the returned angles; a multiple of 3 degrees.
    """
    folder = pathlib.Path(folder)
    listing = folder / "monitors.json"
    entries = [e for e in (json.loads(listing.read_text()) if listing.exists() else [])
               if e["type"] == "far_field"]
    if not entries:
        raise ValueError("this run recorded no far field: add a far_field monitor and run again")
    names = sorted({e["monitor"] for e in entries})
    picked = [e for e in entries if (monitor is None or e["monitor"] == monitor)
              and (run is None or e["run"] == run)]
    if not picked:
        raise ValueError(f"no far-field monitor {monitor!r} of run {run!r}; the monitors are "
                         f"{names} and the runs {sorted({e['run'] for e in entries})}")
    if plane not in ("xz", "yz", "xy"):
        raise ValueError("plane must be xz, yz or xy")
    e = picked[0]
    freqs = [row["frequency_hz"] for row in e["summary"]]
    n = 0 if frequency_hz is None else int(np.argmin(np.abs(np.array(freqs) - float(frequency_hz))))
    with np.load(folder / "monitors.npz", allow_pickle=False) as z:
        cut = _cuts(z[f"{e['key']}_theta"], z[f"{e['key']}_phi"], z[f"{e['key']}_d"][n:n + 1])[plane]
    stride = max(1, int(round(step_deg / 3.0)))
    return {"monitor": e["monitor"], "run": e["run"], "plane": plane, "frequency_hz": freqs[n],
            "angle_deg": cut["angle_deg"][::stride], "directivity_dbi": cut["dbi"][0][::stride],
            "summary": e["summary"][n]}


def _refine(f, y, k: int, in_db: bool = False) -> tuple[float, float]:
    """The extremum at sample ``k``, refined by the parabola through it and its two neighbours.

    With ``in_db`` the values are in dB and the parabola is laid through the powers: at a zero
    of a transmission the power is a parabola in frequency, so the position comes out exact.
    Returns the frequency and the value (the sample itself when it is no extremum between its
    neighbours, or lies at an end).
    """
    freq, value = float(f[k]), float(y[k])
    if not 0 < k < len(f) - 1:
        return freq, value
    a, b, c = (10.0 ** (np.array([y[k - 1], y[k], y[k + 1]]) / 10.0) if in_db
               else (y[k - 1], y[k], y[k + 1]))
    den = a - 2.0 * b + c
    if den == 0 or (b - a) * (b - c) < 0:
        return freq, value
    t = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    freq = float(f[k] + t * (f[k + 1] - f[k] if t >= 0 else f[k] - f[k - 1]))
    top = float(b - 0.25 * (a - c) * t)
    if not in_db:
        value = top
    elif top > 0:
        value = float(10.0 * np.log10(top))
    return freq, value


def feature(folder, quantity: str, port: str, other_port: str | None = None, f_min=None,
            f_max=None, kind: str = "minimum", level: float | None = None) -> dict:
    """Where a port quantity is lowest, highest, or passes a level within a frequency range.

    Unlike :func:`curve` it looks at every frequency of the sweep, and it interpolates: an
    extremum by a parabola through the three points around it (:func:`_refine`), a crossing
    linearly.

    Args:
        quantity: ``"s_db"``, ``"resistance"``, ``"reactance"`` or ``"vswr"``; the ports as in
            :func:`curve`.
        kind: ``"minimum"``, ``"maximum"`` or ``"crossing"`` (needs ``level``).
    """
    data = _ports(folder)
    if data is None:
        raise ValueError("this run has no ports")
    if port not in data.driven:
        raise ValueError(f"port {port!r} was not driven; driven ports: {data.driven}")
    out_port = port if other_port is None else other_port
    if out_port not in data.names:
        raise ValueError(f"no port {out_port!r}; the ports are {data.names}")
    f = data.freqs
    if quantity == "s_db":
        y = _db(data.s_param(out_port, port))
    elif quantity in ("resistance", "reactance"):
        z = _impedance(data, port)
        y = z.real if quantity == "resistance" else z.imag
    elif quantity == "vswr":
        g = np.abs(data.s_param(port, port))
        y = (1 + g) / np.maximum(1 - g, 1e-12)
    else:
        raise ValueError("quantity must be s_db, resistance, reactance or vswr")
    lo = float(f.min()) if f_min is None else float(f_min)
    hi = float(f.max()) if f_max is None else float(f_max)
    pick = np.where((f >= lo) & (f <= hi))[0]
    if pick.size < 2:
        raise ValueError(f"fewer than two frequencies of the sweep ({f.min():g} to {f.max():g} "
                         "Hz) lie in this range")
    out = {"quantity": quantity, "kind": kind, "range_hz": [float(f[pick[0]]), float(f[pick[-1]])]}
    if kind in ("minimum", "maximum"):
        sign = 1.0 if kind == "minimum" else -1.0
        k = int(pick[np.argmin(sign * y[pick])])
        inside = pick[0] < k < pick[-1]
        at, value = _refine(f, y, k, quantity == "s_db") if inside else (float(f[k]), float(y[k]))
        out.update(frequency_hz=at, value=value, at_an_end_of_the_range=not inside)
    elif kind == "crossing":
        if level is None:
            raise ValueError("a crossing needs a level")
        d = y[pick] - float(level)
        side = np.sign(d)
        for i in range(1, side.size):          # a sample exactly on the level counts with the
            if side[i] == 0:                   # side before it, so the crossing is still found
                side[i] = side[i - 1]
        found = []
        for i in np.where(side[:-1] * side[1:] < 0)[0][:20]:
            t = d[i] / (d[i] - d[i + 1])
            found.append({"frequency_hz": float(f[pick[i]] + t * (f[pick[i + 1]] - f[pick[i]])),
                          "direction": "rising" if d[i + 1] > d[i] else "falling"})
        out.update(level=float(level), crossings=found)
    else:
        raise ValueError("kind must be minimum, maximum or crossing")
    return out


def flux(folder, monitor: str | None = None, f_min=None, f_max=None, points: int = 21) -> dict:
    """The flux through a monitor at evenly spaced frequencies of a range, for the results chat.

    Args:
        monitor: Name of the flux monitor; by default the first one.
        f_min, f_max: The range in Hz; by default everything recorded.
        points: Number of frequencies, at most 41.
    """
    folder = pathlib.Path(folder)
    listing = folder / "monitors.json"
    entries = [e for e in (json.loads(listing.read_text()) if listing.exists() else [])
               if e["type"] == "flux"]
    names = [e["monitor"] for e in entries]
    if not entries:
        raise ValueError("this run recorded no flux: add a flux monitor and run again")
    picked = [e for e in entries if monitor is None or e["monitor"] == monitor]
    if not picked:
        raise ValueError(f"no flux monitor {monitor!r}; the flux monitors are {names}")
    e = picked[0]
    with np.load(folder / "monitors.npz", allow_pickle=False) as z:
        f, v = z[f"{e['key']}_f"], z[f"{e['key']}_v"]
    order = np.argsort(f)
    f, v = f[order], v[order]
    lo = float(f[0]) if f_min is None else max(float(f_min), float(f[0]))
    hi = float(f[-1]) if f_max is None else min(float(f_max), float(f[-1]))
    if not hi >= lo:
        raise ValueError(f"the monitor holds {f[0]:.6g} to {f[-1]:.6g} Hz")
    at = np.linspace(lo, hi, max(1, min(int(points), 41)) if hi > lo else 1)
    return {"monitor": e["monitor"], "frequency_hz": at.tolist(),
            "flux_w": np.interp(at, f, v).tolist(),
            "note": "power through the monitor along its positive axis, in watts; a wave that "
                    "travels the other way counts negative"}


def orders(folder, monitor: str | None = None, f_min=None, f_max=None, points: int = 11) -> dict:
    """The diffraction orders of a monitor at recorded frequencies of a range, for the results
    chat.

    Args:
        monitor: Name of the diffraction monitor; by default the first one.
        f_min, f_max: The range in Hz; by default everything recorded.
        points: The most frequencies to return, at most 21, spread evenly over the recorded
            ones of the range.
    """
    folder = pathlib.Path(folder)
    listing = folder / "monitors.json"
    entries = [e for e in (json.loads(listing.read_text()) if listing.exists() else [])
               if e["type"] == "diffraction"]
    names = [e["monitor"] for e in entries]
    if not entries:
        raise ValueError("this run recorded no diffraction orders: add a diffraction monitor "
                         "and run again")
    picked = [e for e in entries if monitor is None or e["monitor"] == monitor]
    if not picked:
        raise ValueError(f"no diffraction monitor {monitor!r}; the diffraction monitors are "
                         f"{names}")
    e = picked[0]
    with np.load(folder / "monitors.npz", allow_pickle=False) as z:
        k = e["key"]
        f, numbers, power, angle = (z[f"{k}_f"], z[f"{k}_orders"], z[f"{k}_power"],
                                    z[f"{k}_angle"])
        right = z[f"{k}_right"] if f"{k}_right" in z else None
    inside = np.flatnonzero((f >= (f.min() if f_min is None else float(f_min)))
                            & (f <= (f.max() if f_max is None else float(f_max))))
    if not inside.size:
        raise ValueError(f"the monitor holds {f.min():.6g} to {f.max():.6g} Hz")
    take = inside[np.unique(np.linspace(0, inside.size - 1,
                                        max(1, min(int(points), 21))).round().astype(int))]
    rows = [{"order": [int(m), int(n)], "power": np.round(power[i, take], 6).tolist(),
             **({} if right is None else {"power_right": np.round(right[i, take], 6).tolist()}),
             "angle_deg": [None if not np.isfinite(a) else round(float(a), 3)
                           for a in angle[i, take]]}
            for i, (m, n) in enumerate(numbers) if np.isfinite(angle[i, take]).any()]
    of = ("the power available from the driven port" if e.get("share_of") == "port"
          else "the power of the plane wave")
    return {"monitor": e["monitor"], "run": e["run"], "frequency_hz": f[take].tolist(),
            "orders": rows, "total": np.round(power[:, take].sum(axis=0), 6).tolist(),
            "note": f"order: its numbers along {e['axes'][0]} and {e['axes'][1]}; power: the "
                    f"share of {of} that the order carries through the monitor; "
                    + ("" if right is None else "power_right: the part of it that turns to the right, the "
                       "rest turns to the left; ") + "angle_deg: the "
                    "angle between its direction of travel and the axis of the monitor, null "
                    "at a frequency where the order does not travel"}


#: A minimum of a transmission curve counts as a notch when it lies this far below the highest
#: value of the curve, in dB; and the overview lists at most this many of them.
NOTCH_DEPTH_DB = 10.0
NOTCHES_MAX = 5


def _transmission(freqs, s) -> dict:
    """What passes from a driven port to another one, in a few numbers: the highest and the
    lowest value over the sweep, and the notches (the minima that lie well below the highest
    value), each refined between the samples by a parabola."""
    f = np.asarray(freqs, dtype=np.float64)
    db = _db(s)

    def at(k):
        freq, level = _refine(f, db, k, in_db=True)
        return {"frequency_hz": freq, "s_db": level}

    top = int(np.argmax(db))
    out = {"highest": at(top), "lowest": at(int(np.argmin(db)))}
    dips = [k for k in range(1, f.size - 1)
            if db[k] <= db[k - 1] and db[k] < db[k + 1] and db[k] <= db[top] - NOTCH_DEPTH_DB]
    deepest = sorted(sorted(dips, key=lambda k: db[k])[:NOTCHES_MAX])
    if deepest:
        out["notches"] = [at(k) for k in deepest]
    return out


def overview(folder) -> dict:
    """The few numbers that sum up a run: what the results chat reads first."""
    from openem import rf

    folder = pathlib.Path(folder)
    out = {}
    setup = folder / "setup.json"
    if setup.exists():                         # what the model simplifies, in the builder's words
        out["setup"] = {k: v for k, v in json.loads(setup.read_text()).items() if v}
    data = _ports(folder)
    if data is not None:
        out["frequency_range_hz"] = [float(data.freqs.min()), float(data.freqs.max())]
        out["frequency_points"] = int(data.freqs.size)
        out["ports"] = [{"name": p.name, "impedance_ohm": float(p.impedance),
                         "type": "wave" if isinstance(p, rf.WavePort) else "lumped",
                         "driven": p.name in data.driven} for p in data.ports]
        out["driven"] = {}
        if _together(data):
            out["driven_together"] = (
                "the driven ports were fed in one run: a reflection is the active one of a port and an "
                "impedance the one it sees while the others are fed as well")
        for name in data.driven:
            tail, error, decayed, sure = _end(data, name)
            s = data.s_param(name, name)
            # the minimum between the samples, like the dips and the transmission below: two
            # runs whose minima lie within one step of the sweep still differ here
            f_low, db_low = _refine(data.freqs, _db(s), int(np.argmin(np.abs(s))), in_db=True)
            entry = {
                "lowest_reflection": {"frequency_hz": f_low, "s_db": db_low},
                "dips_of_the_reflection": rf.resonances(data.freqs, s),
                "signal_left_at_the_end": tail,
                "s_error_from_ending_early": error,
                "run_ended_by": "field decay to the shutoff level" if decayed else "run time"}
            if _has_voltage(data, name):
                z = data.z_in(name)
                entry["lowest_reflection"]["input_impedance_ohm"] = [
                    float(np.interp(f_low, data.freqs, part)) for part in (z.real, z.imag)]
            notes = [rf.truncation_note(float("nan") if error is None else error, decayed, sure,
                                        rf.lower_band(data.ports, data.freqs, sure),
                                        where=data.where if _together(data) else data.where.get(name, ())),
                     rf.uneven_gap_note(data, name)]
            if any(notes):
                entry["warning"] = ". ".join(filter(None, notes))
            others = [p.name for p in data.ports
                      if p.name != name and not (_together(data) and p.name in data.driven)]
            if others:
                entry["transmission_to"] = {other: _transmission(data.freqs,
                                                                 data.s_param(other, name))
                                            for other in others}
            out["driven"][name] = entry
    listing = folder / "monitors.json"
    if listing.exists():
        entries = json.loads(listing.read_text())
        rang = next((e for e in entries if e["type"] == "resonances"), None)
        if rang is not None:
            with np.load(folder / "monitors.npz", allow_pickle=False) as z:
                out["resonances"] = _listed(z, rang)
            out["seconds_listened"] = rang["seconds"]
        modes = next((e for e in entries if e["type"] == "modes"), None)
        if modes is not None:
            with np.load(folder / "monitors.npz", allow_pickle=False) as z:
                unit = json.loads((folder / "description.json").read_text())["unit"]
                out["modes"] = _guided(z, modes, unit)
        out["monitors"] = [{k: e[k] for k in ("monitor", "type", "run", "summary", "ground")
                            if k in e} for e in entries if e is not rang and e is not modes]
    return out


def _sweep(folder, port: str, other_port: str | None, f_min, f_max):
    """The port data of a run, the port a wave leaves through, and the part of the sweep that
    a request means; it raises ``ValueError`` in words for a request the run cannot answer."""
    data = _ports(folder)
    if data is None:
        raise ValueError("this run has no ports")
    if port not in data.driven:
        raise ValueError(f"port {port!r} was not driven; driven ports: {data.driven}")
    out_port = port if other_port is None else other_port
    if out_port not in data.names:
        raise ValueError(f"no port {out_port!r}; the ports are {data.names}")
    f = data.freqs
    lo = float(f.min()) if f_min is None else max(float(f_min), float(f.min()))
    hi = float(f.max()) if f_max is None else min(float(f_max), float(f.max()))
    if not hi >= lo:
        raise ValueError(f"the range lies outside the sweep, {f.min():g} to {f.max():g} Hz")
    return data, out_port, lo, hi


def _impedance(data, port: str) -> np.ndarray:
    """The input impedance of a driven port; ``ValueError`` in words for a wave port."""
    if not _has_voltage(data, port):
        raise ValueError(f"port {port!r} is a wave port: it feeds a mode of its guide and has no "
                         "voltage, so no impedance; ask for s_db, s_phase_deg or vswr")
    return data.z_in(port)


def _quantity(data, quantity: str, port: str, out_port: str, at: np.ndarray) -> dict:
    """A port quantity at the frequencies ``at``, interpolated in the sweep."""
    f = data.freqs

    def sample(values):
        return np.interp(at, f, values.real) + 1j * np.interp(at, f, values.imag)

    if quantity == "s_db":
        return {"s_db": _db(sample(data.s_param(out_port, port)))}
    if quantity == "s_phase_deg":
        return {"s_phase_deg": np.degrees(np.angle(sample(data.s_param(out_port, port))))}
    if quantity in ("impedance", "resistance", "reactance"):
        z = sample(_impedance(data, port))
        both = {"resistance_ohm": z.real, "reactance_ohm": z.imag}
        return both if quantity == "impedance" else {f"{quantity}_ohm": both[f"{quantity}_ohm"]}
    if quantity == "vswr":
        g = np.abs(sample(data.s_param(port, port)))
        return {"vswr": (1 + g) / np.maximum(1 - g, 1e-12)}
    raise ValueError("quantity must be s_db, s_phase_deg, impedance or vswr")


def curve(folder, quantity: str, port: str, other_port: str | None = None, f_min=None,
          f_max=None, points: int = 21) -> dict:
    """Values of one port quantity over a frequency range, at evenly spaced frequencies.

    Args:
        quantity: ``"s_db"`` and ``"s_phase_deg"`` (the wave leaving ``other_port``, by default
            ``port`` itself, for a wave entering the driven ``port``), ``"impedance"`` (input
            impedance of the driven ``port``, real and imaginary part in ohms) or ``"vswr"``.
        f_min, f_max: The range in hertz; by default the whole sweep.
        points: How many frequencies, at most 41.
    """
    if quantity not in ("s_db", "s_phase_deg", "impedance", "vswr"):
        raise ValueError("quantity must be s_db, s_phase_deg, impedance or vswr")
    data, out_port, lo, hi = _sweep(folder, port, other_port, f_min, f_max)
    at = np.linspace(lo, hi, int(np.clip(points, 1, CURVE_MAX)) if hi > lo else 1)
    digits = 2 if quantity == "s_phase_deg" else 3
    return {"frequency_hz": at.tolist(),
            **{name: np.round(values, digits).tolist()
               for name, values in _quantity(data, quantity, port, out_port, at).items()}}


#: The curves a chart of the conversation can show.
PLOT_QUANTITIES = ("s_db", "s_phase_deg", "resistance", "reactance", "vswr")


def series(folder, quantity: str, port: str, other_port: str | None = None, f_min=None,
           f_max=None) -> dict:
    """One port quantity at the frequencies of the sweep within a range, for a chart.

    Args:
        quantity: One of :data:`PLOT_QUANTITIES`; see :func:`curve` for the ports.

    Returns:
        ``{"frequency_hz", "values"}``, at most :data:`PLOT_MAX` points.
    """
    if quantity not in PLOT_QUANTITIES:
        raise ValueError(f"quantity must be one of {', '.join(PLOT_QUANTITIES)}")
    data, out_port, lo, hi = _sweep(folder, port, other_port, f_min, f_max)
    inside = data.freqs[(data.freqs >= lo) & (data.freqs <= hi)]
    at = np.unique(np.concatenate([[lo], inside, [hi]]))
    if at.size > PLOT_MAX:
        at = np.linspace(lo, hi, PLOT_MAX)
    (values,) = _quantity(data, quantity, port, out_port, at).values()
    return {"frequency_hz": at.tolist(), "values": np.round(values, 4).tolist()}
