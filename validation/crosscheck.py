# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The validation models in a second solver: openEMS, on the grid that OpenEM uses.

    python -m validation.crosscheck export MODEL.json CASE [name=value ...]
    python -m validation.crosscheck export MODEL.json --label LABEL
    python -m validation.crosscheck openems MODEL.json FOLDER [--engine multithreaded] [--threads 8]
                                            [--end 1e-6]
    python -m validation.crosscheck compare OPENEM_FOLDER OPENEMS_FOLDER [--json FILE]
    python -m validation.crosscheck table FILE.json [FILE.json ...]

``export`` builds a validation case the way OpenEM does and writes what a solver needs of it to
one file: the grid lines, the objects, the ports, the walls, the frequencies. ``LABEL`` is a
case of :data:`validation.report.PLAN`. It needs OpenEM and Tidy3D and no GPU.

``openems`` builds that model from the objects of openEMS (https://www.openems.de): its metal
and materials, its lumped ports, its PML, its near-field to far-field transform. It runs the
model once per driven port and writes the S-matrix and the far field in the layout of the
validation cases (``curves.npz``, ``result.json``). It needs openEMS with its Python interface
and nothing of OpenEM.

``compare`` sets the two results side by side, and ``table`` prints the files it wrote as one
table.

With ``together=true`` among the options of ``export`` all the ports are driven in one run, as
the elements of the patch array are; ``openems`` and ``compare`` then deal in the active
reflection coefficient of every port and in the principal cuts of the far field.

Both solvers then discretise the same objects on the same grid lines, with ports of the same
kind: a resistor and a source across the gap between two conductors. Everything else is
independent: the update equations and their coefficients, the materials on the grid, the
absorber, the port voltages and currents, the transforms to frequency and to the far field.

A model with a magnetic wall is the exception to "the same grid": openEMS puts such a wall half
a cell inside its grid, so it is given the model whole, see :func:`unfold`.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

PORT_PRIORITY = 500                 # above every dielectric, so that the resistor is not buried
METAL_PRIORITY = 1000               # a conducting sheet on the face of a dielectric stays; so
#                                     does an object that cuts into a conductor, see _cuts


# ----------------------------------------------------------------------------------------------
# export: needs OpenEM and Tidy3D
# ----------------------------------------------------------------------------------------------

def _shape(geometry) -> dict:
    kind = type(geometry).__name__
    if kind == "Box":
        lo, hi = geometry.bounds
        return {"shape": "box", "lo": [float(v) for v in lo], "hi": [float(v) for v in hi]}
    if kind == "Sphere":
        return {"shape": "sphere", "center": [float(v) for v in geometry.center],
                "radius": float(geometry.radius)}
    if kind == "Cylinder":
        return {"shape": "cylinder", "center": [float(v) for v in geometry.center],
                "radius": float(geometry.radius), "length": float(geometry.length),
                "axis": int(geometry.axis)}
    if kind == "PolySlab":
        return {"shape": "polygon", "vertices": [[float(u), float(v)] for u, v in
                                                 np.asarray(geometry.vertices)],
                "axis": int(geometry.axis), "range": [float(v) for v in geometry.slab_bounds]}
    raise ValueError(f"cannot export a {kind}")


def _material(medium) -> dict:
    if type(medium).__name__ == "PECMedium":
        return {"pec": True}
    return {"permittivity": float(medium.permittivity),
            "conductivity": float(medium.conductivity) * 1e6}          # S/um -> S/m


def _cuts(boxes: list, pec: list, n: int) -> bool:
    """Whether object ``n``, which is not a conductor, takes away part of a conductor placed
    before it: a hole through a plane, air beside a slanted wall. Their boxes overlap, and a
    sheet lies inside the object, not on its face."""
    lo, hi = boxes[n]
    for (a, b), metal in zip(boxes[:n], pec[:n]):
        tol = 1e-9 * max(float(np.abs([lo, hi, a, b]).max()), 1e-30)
        if metal and all((lo[d] + tol < a[d] < hi[d] - tol) if b[d] - a[d] <= tol
                         else (min(hi[d], b[d]) - max(lo[d], a[d]) > tol) for d in range(3)):
            return True
    return False


def export(case: str, together: bool = False, **options) -> dict:
    """The model of a validation case as OpenEM simulates it. Lengths are in micrometres.

    With ``together`` every port is driven, and all of them in the same run.
    """
    from openem import rf
    from openem import spec as sp
    from validation import run as cases

    built = sp.build(cases.describe(case, **options))
    sim = built.sim
    pulse = rf.default_source_time(built.freqs)
    lines = [np.asarray(sim.grid.boundaries.to_dict[a], dtype=float) for a in "xyz"]
    ports = []
    for p in built.ports:
        c, s = np.array(p.center), np.array(p.size)
        lo, hi = c - s / 2, c + s / 2
        for a in range(3):
            # OpenEM puts a port without extent along an axis on the nearest grid line. The grid
            # may have moved that line a little (two lines closer together than it keeps apart
            # become one), and openEMS excites nothing with a sheet between two lines.
            near = lines[a][np.argmin(np.abs(lines[a] - c[a]))]
            if s[a] == 0 and abs(near - c[a]) > 1e-9 * (lines[a][-1] - lines[a][0]):
                lo[a] = hi[a] = near
        ports.append({"name": p.name, "lo": lo.tolist(), "hi": hi.tolist(),
                      "axis": int(p.voltage_axis), "impedance": float(p.impedance)})
    objects = [{"name": st.name or "", **_shape(st.geometry), **_material(st.medium)}
               for st in sim.structures]
    boxes = [np.asarray(st.geometry.bounds, dtype=float) for st in sim.structures]
    pec = [bool(o.get("pec")) for o in objects]
    for n, o in enumerate(objects):
        if not pec[n] and _cuts(boxes, pec, n):
            o["cuts"] = True
    return {
        "case": case, "options": options, "title": built.spec.get("title", ""),
        "grid": {a: np.asarray(sim.grid.boundaries.to_dict[a], dtype=float).tolist()
                 for a in "xyz"},
        "pml_cells": [[int(n) for n in pair] for pair in sim.num_pml_layers],
        "boundaries": {a: list(built.spec["boundaries"][a]) for a in "xyz"},
        "background": _material(sim.medium),
        "objects": objects,
        "ports": ports, "together": bool(together),
        "drive": [p["name"] for p in ports] if together else list(built.drive),
        "freqs": [float(f) for f in built.freqs],
        "pulse": {"freq0": float(pulse.freq0), "fwidth": float(pulse.fwidth)},
        "run_time": float(sim.run_time), "time_steps": int(sim.num_time_steps),
        "time_step": float(sim.dt), "shutoff": float(sim.shutoff),
        "far_field": [{"freqs": r["freqs"], "low": r["low"], "high": r["high"],
                       "origin": r["origin"], "walls": r["walls"]} for r in built.far_fields],
    }


def unfold(model: dict) -> dict:
    """``model`` without its magnetic walls: with its mirror image in each of them, and with
    the image of every port, which is driven as the port is.

    openEMS puts a magnetic wall half a cell inside its grid: between an electric and a magnetic
    wall 20 cells apart it resonates as a cavity of 19.5 cells does. OpenEM puts one on the
    grid line. The field of a model with such a wall is that of the whole model with both
    halves driven alike, and this is what openEMS is given: the same grid lines, and their
    images.
    """
    model = json.loads(json.dumps(model))
    for d, a in enumerate("xyz"):
        for side in range(2):
            if model["boundaries"][a][side] != "pmc":
                continue
            if model["far_field"]:
                raise ValueError("the far field of a model with a magnetic wall is not compared")
            lines = model["grid"][a]
            wall = lines[-side]

            def image(v, wall=wall):
                return 2 * wall - v

            def twin(thing: dict) -> dict:
                """The mirror image of a box or a port, which have ``lo`` and ``hi``."""
                out = json.loads(json.dumps(thing))
                out["lo"][d], out["hi"][d] = image(thing["hi"][d]), image(thing["lo"][d])
                return out

            mirrored = [image(v) for v in lines[::-1]]
            model["grid"][a] = lines + mirrored[1:] if side else mirrored[:-1] + lines
            model["boundaries"][a][side] = model["boundaries"][a][1 - side]
            model["pml_cells"][d][side] = model["pml_cells"][d][1 - side]
            objects = []
            for o in model["objects"]:          # each one followed by its image: the order stays
                if o["shape"] == "box":
                    other = twin(o)
                else:
                    other = json.loads(json.dumps(o))
                    if o["shape"] in ("sphere", "cylinder"):
                        other["center"][d] = image(o["center"][d])
                    elif o["axis"] == d:
                        other["range"] = [image(o["range"][1]), image(o["range"][0])]
                    else:
                        u = [t for t in range(3) if t != o["axis"]].index(d)
                        for vertex in other["vertices"]:
                            vertex[u] = image(vertex[u])
                objects += [o, other]
            model["objects"] = objects
            # at a magnetic wall the field along the wall is the same on both hands, and the
            # field across it is opposite
            model["ports"] += [
                {**twin(p), "name": p["name"] + " image", "image_of": p.get("image_of", p["name"]),
                 "sign": p.get("sign", 1.0) * (-1.0 if p["axis"] == d else 1.0)}
                for p in model["ports"]]
    return model


# ----------------------------------------------------------------------------------------------
# openems: needs openEMS
# ----------------------------------------------------------------------------------------------

def _openems_model(model: dict, driven: list, end: float):
    """The openEMS simulation of ``model`` with the ports ``driven`` excited; it stops when the
    energy in the grid has fallen to ``end`` of its largest value.

    Returns:
        ``(fdtd, ports, far)``: the simulation, its port objects in the order of the model, and
        the far-field box (or None).
    """
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    fdtd = openEMS(NrTS=4 * model["time_steps"], EndCriteria=end)
    # the same pulse: openEMS takes the half width at -20 dB, 2.146 standard deviations
    f0, width = model["pulse"]["freq0"], model["pulse"]["fwidth"]
    fdtd.SetGaussExcite(f0, min(2.146 * width, f0))
    walls = []
    for d, a in enumerate("xyz"):
        for side in range(2):
            kind = model["boundaries"][a][side]
            if kind == "pml":
                walls.append(f"PML_{model['pml_cells'][d][side]}")
            elif kind == "pec":
                walls.append("PEC")
            elif kind == "pmc":
                raise ValueError("a model with a magnetic wall is given whole, see unfold()")
            else:
                raise ValueError(f"openEMS has no {kind} boundary")
    fdtd.SetBoundaryCond(walls)
    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(1e-6)
    for a in "xyz":
        grid.AddLine(a, np.asarray(model["grid"][a]))

    back = model["background"]
    if back.get("permittivity", 1.0) != 1.0 or back.get("conductivity", 0.0):
        csx.SetBackgroundMaterial(epsilon=back["permittivity"], kappa=back["conductivity"])
    for n, o in enumerate(model["objects"]):       # where two overlap, the later one wins
        if o.get("pec"):
            prop, priority = csx.AddMetal(f"metal_{n}"), METAL_PRIORITY + n
        else:
            prop = csx.AddMaterial(f"material_{n}", epsilon=o["permittivity"],
                                   kappa=o["conductivity"])
            # one that cuts into a conductor placed before it wins there, as it does in OpenEM
            priority = METAL_PRIORITY + n if o.get("cuts") else n
        if o["shape"] == "box":
            prop.AddBox(o["lo"], o["hi"], priority=priority)
        elif o["shape"] == "sphere":
            prop.AddSphere(o["center"], o["radius"], priority=priority)
        elif o["shape"] == "cylinder":
            start, stop = list(o["center"]), list(o["center"])
            start[o["axis"]] -= o["length"] / 2
            stop[o["axis"]] += o["length"] / 2
            prop.AddCylinder(start, stop, o["radius"], priority=priority)
        else:
            points = np.asarray(o["vertices"]).T
            if o["axis"] == 1:        # CSXCAD takes the two axes of the plane in cyclic order:
                points = points[::-1]                       # (z, x) across y, where we have (x, z)
            prop.AddLinPoly(points, "xyz"[o["axis"]], o["range"][0],
                            o["range"][1] - o["range"][0], priority=priority)

    ports = [fdtd.AddLumpedPort(
        k + 1, p["impedance"], p["lo"], p["hi"], "xyz"[p["axis"]],
        excite=p.get("sign", 1.0) if p.get("image_of", p["name"]) in driven else 0,
        priority=PORT_PRIORITY) for k, p in enumerate(model["ports"])]
    far = None
    if model["far_field"]:
        # the box where openEMS puts it itself: one cell inside the absorber, and no face on a
        # conducting wall, which it mirrors instead
        far = fdtd.CreateNF2FFBox(frequency=model["far_field"][0]["freqs"])
    return fdtd, ports, far


EPS0 = 8.8541878128e-12


def _permittivity(model: dict, point) -> float:
    """Relative permittivity at a point: of the last object that holds it, else the background."""
    eps = model["background"].get("permittivity", 1.0)
    x = np.asarray(point)
    for o in model["objects"]:
        if o.get("pec"):
            continue
        if o["shape"] == "box":
            inside = np.all(x >= o["lo"]) and np.all(x <= o["hi"])
        elif o["shape"] == "sphere":
            inside = np.linalg.norm(x - o["center"]) <= o["radius"]
        else:
            w = o["axis"]
            u, v = [d for d in range(3) if d != w]
            if o["shape"] == "cylinder":
                inside = (abs(x[w] - o["center"][w]) <= o["length"] / 2 and np.hypot(
                    x[u] - o["center"][u], x[v] - o["center"][v]) <= o["radius"])
            else:
                poly = np.asarray(o["vertices"])
                a, b = poly, np.roll(poly, -1, axis=0)
                cross = ((a[:, 1] > x[v]) != (b[:, 1] > x[v])) & (
                    x[u] < (b[:, 0] - a[:, 0]) * (x[v] - a[:, 1]) / (b[:, 1] - a[:, 1] + 1e-300)
                    + a[:, 0])
                inside = o["range"][0] <= x[w] <= o["range"][1] and bool(cross.sum() % 2)
        if inside:
            eps = o["permittivity"]
    return eps


def port_capacitance(model: dict, port: dict) -> float:
    """Capacitance, in farads, of the grid cells that a port occupies: its field lines of the
    voltage axis, each with the cross section the grid gives it and the permittivity around it.

    The current through this capacitance is part of the port current that openEMS measures (the
    magnetic field around the port) and not of the one OpenEM uses (the current in the resistor
    and the source), so the two put the reference plane of a port on different sides of it.
    """
    d = port["axis"]
    u, v = [a for a in range(3) if a != d]
    lines = [np.asarray(model["grid"][a]) for a in "xyz"]

    def across(a):
        """Indices of the grid lines of axis ``a`` that the port holds, and their dual widths."""
        g, lo, hi = lines[a], port["lo"][a], port["hi"][a]
        tol = 1e-6 * (g[-1] - g[0])
        found = np.where((g >= lo - tol) & (g <= hi + tol))[0]
        if not found.size:
            found = np.array([int(np.argmin(np.abs(g - 0.5 * (lo + hi))))])
        return found, 0.5 * (g[found + 1] - g[found - 1])

    (iu, wu), (iv, wv) = across(u), across(v)
    g = lines[d]
    mid, step = 0.5 * (g[1:] + g[:-1]), np.diff(g)
    along = np.where((mid >= port["lo"][d]) & (mid <= port["hi"][d]))[0]
    total = 0.0
    for i, du in zip(iu, wu):
        for j, dv in zip(iv, wv):
            inverse = 0.0
            for k in along:
                eps = 0.0
                for su in (-0.25, 0.25):               # the four cells around the field line
                    for sv in (-0.25, 0.25):
                        point = np.zeros(3)
                        point[d] = mid[k]
                        point[u] = lines[u][i] + su * du
                        point[v] = lines[v][j] + sv * dv
                        eps += 0.25 * _permittivity(model, point)
                inverse += step[k] * 1e-6 / (EPS0 * eps * du * dv * 1e-12)
            total += 1.0 / inverse
    return total


def run_openems(model: dict, folder, engine: str = "multithreaded", threads: int = 8,
                end: float | None = None) -> dict:
    """Run ``model`` in openEMS, once per driven port, and write ``curves.npz`` and
    ``result.json`` into ``folder``.

    ``s`` in the file is the S-matrix with the port current taken as OpenEM takes it, without
    the current through the capacitance of the port's own cells (:func:`port_capacitance`);
    ``s_own`` is the one from the port current as openEMS measures it. A model with a magnetic
    wall is run whole (:func:`unfold`), and the files hold the ports of the model itself.
    """
    import openEMS

    folder = pathlib.Path(folder).resolve()       # openEMS changes the working directory
    folder.mkdir(parents=True, exist_ok=True)
    end = model["shutoff"] if end is None else end
    if model.get("together"):
        return _run_together(model, folder, engine, threads, end)
    own = len(model["ports"])                     # the images of the ports come after them
    model = unfold(model)
    freqs = np.asarray(model["freqs"])
    names = [p["name"] for p in model["ports"]]
    ohms = np.array([p["impedance"] for p in model["ports"]])
    farads = np.array([port_capacitance(model, p) for p in model["ports"]])
    s = np.full((freqs.size, len(names), len(names)), np.nan + 0j)
    s_own = s.copy()
    z_in, curves, far_rows = {}, {}, {}
    start = time.time()
    for driven in model["drive"]:
        fdtd, ports, far = _openems_model(model, [driven], end)
        path = str(folder / f"drive_{driven}")
        fdtd.Run(path, cleanup=True, numThreads=threads, engine=engine)
        j = names.index(driven)
        for port, r in zip(ports, ohms):
            port.CalcPort(path, freqs, ref_impedance=float(r))
        volts = np.array([port.uf_tot for port in ports])
        amps = np.array([port.if_tot for port in ports])
        # the resistor and the source feed the structure and the capacitance of their cells
        branch = amps + 2j * np.pi * freqs * farads[:, None] * volts
        for matrix, current in ((s_own, amps), (s, branch)):
            enter = (volts + ohms[:, None] * current) / (2 * np.sqrt(ohms[:, None]))
            leave = (volts - ohms[:, None] * current) / (2 * np.sqrt(ohms[:, None]))
            matrix[:, :, j] = (leave / enter[j]).T
        z_in[driven] = volts[j] / branch[j]
        curves.update({f"v_{driven}": volts, f"i_{driven}": amps})
        if far is not None and not far_rows:
            record = model["far_field"][0]
            ground = [w for w in record["walls"] if w[0] == 2 and w[1] < 0]
            if len(ground) != len(record["walls"]):
                raise ValueError("the far field is compared in open space or above a ground "
                                 "plane at the low z side only")
            theta = np.arange(0.0, 90.5 if ground else 180.5, 1.0)
            phi = np.arange(0.0, 360.0, 5.0)
            got = far.CalcNF2FF(path, record["freqs"], theta, phi,
                                center=[v * 1e-6 for v in record["origin"]], read_cached=False)
            ports[j].CalcPort(path, np.asarray(record["freqs"]), ref_impedance=float(ohms[j]))
            # as OpenEM does: the radiated power is the far field integrated over the directions
            # (openEMS itself takes the power that crosses the box, kept here as "own")
            density = [np.asarray(got.P_rad[k]) for k in range(len(record["freqs"]))]   # W/m2 at 1 m
            rad, sine = np.radians(theta), np.sin(np.radians(theta))[:, None]
            ring = [(d * sine).mean(axis=1) for d in density]
            watts = [float(2 * np.pi * np.sum(0.5 * (r[1:] + r[:-1]) * np.diff(rad))) for r in ring]
            curves.update(theta=rad, phi=np.radians(phi), directivity=np.array(
                [4 * np.pi * d / w for d, w in zip(density, watts)]))
            accepted = [float(a) for a in ports[j].P_acc]
            far_rows = {
                "far_field_hz": list(record["freqs"]),
                "directivity_dbi": [float(10 * np.log10(4 * np.pi * d.max() / w))
                                    for d, w in zip(density, watts)],
                "radiation_efficiency": [w / a for w, a in zip(watts, accepted)],
                "directivity_own_dbi": [float(10 * np.log10(d)) for d in got.Dmax],
                "radiation_efficiency_own": [float(p) / a for p, a in zip(got.Prad, accepted)],
            }
    result = {"solver": "openems", "version": getattr(openEMS, "__version__", ""),
              "engine": engine, "end": end, "case": model["case"], "options": model["options"],
              "grid": [len(model["grid"][a]) - 1 for a in "xyz"],
              "impedances": ohms[:own].tolist(), "port_capacitance_f": farads[:own].tolist(),
              "seconds": round(time.time() - start, 2), **far_rows}
    result["cells"] = int(np.prod(result["grid"]))
    np.savez_compressed(folder / "curves.npz", freq=freqs, s=s[:, :own, :own],
                        s_own=s_own[:, :own, :own],
                        **{f"z_{name}": z for name, z in z_in.items()}, **curves)
    (folder / "result.json").write_text(json.dumps(result, indent=1))
    return result


CUT_STEP = 0.25                     # degrees between two directions of a cut


def _run_together(model: dict, folder: pathlib.Path, engine: str, threads: int, end: float
                  ) -> dict:
    """Run ``model`` in openEMS once with all its ports excited, and write the active reflection
    coefficient of every port and the two principal cuts of the far field.

    ``reflection`` in the file has the port current taken as OpenEM takes it, ``reflection_own``
    as openEMS measures it (see :func:`run_openems`). The cuts are the radiation intensity in
    watts per steradian against the angle from +z, in the xz and in the yz plane.
    """
    import openEMS

    freqs = np.asarray(model["freqs"])
    names = [p["name"] for p in model["ports"]]
    ohms = np.array([p["impedance"] for p in model["ports"]])
    farads = np.array([port_capacitance(model, p) for p in model["ports"]])
    start = time.time()
    fdtd, ports, far = _openems_model(model, names, end)
    path = str(folder / "together")
    fdtd.Run(path, cleanup=True, numThreads=threads, engine=engine)
    solve = time.time() - start
    for port, r in zip(ports, ohms):
        port.CalcPort(path, freqs, ref_impedance=float(r))
    volts = np.array([port.uf_tot for port in ports])
    amps = np.array([port.if_tot for port in ports])
    branch = amps + 2j * np.pi * freqs * farads[:, None] * volts

    def reflection(current):
        return (volts - ohms[:, None] * current) / (volts + ohms[:, None] * current)

    curves = {"freq": freqs, "names": np.array(names), "reflection": reflection(branch),
              "reflection_own": reflection(amps)}
    if far is not None:
        record = model["far_field"][0]
        ground = [w for w in record["walls"] if w[0] == 2 and w[1] < 0]
        if len(ground) != len(record["walls"]):
            raise ValueError("the far field is compared in open space or above a ground plane "
                             "at the low z side only")
        theta = np.arange(0.0, (90.0 if ground else 180.0) + 0.5 * CUT_STEP, CUT_STEP)
        got = far.CalcNF2FF(path, record["freqs"], theta, np.array([0.0, 90.0, 180.0, 270.0]),
                            center=[v * 1e-6 for v in record["origin"]], read_cached=False)
        for port, r in zip(ports, ohms):
            port.CalcPort(path, np.asarray(record["freqs"]), ref_impedance=float(r))
        density = [np.asarray(got.P_rad[k]) for k in range(len(record["freqs"]))]   # W/m2 at 1 m
        curves.update(
            far_freqs=np.asarray(record["freqs"]), angle=np.concatenate([-theta[:0:-1], theta]),
            accepted=np.sum([np.asarray(port.P_acc, dtype=float) for port in ports], axis=0),
            xz=np.array([np.concatenate([d[:0:-1, 2], d[:, 0]]) for d in density]),
            yz=np.array([np.concatenate([d[:0:-1, 3], d[:, 1]]) for d in density]))
    result = {"solver": "openems", "version": getattr(openEMS, "__version__", ""),
              "engine": engine, "threads": threads, "end": end, "case": model["case"],
              "options": model["options"], "together": True,
              "grid": [len(model["grid"][a]) - 1 for a in "xyz"], "impedances": ohms.tolist(),
              "port_capacitance_f": farads.tolist(), "solve_seconds": round(solve, 2),
              "seconds": round(time.time() - start, 2)}
    result["cells"] = int(np.prod(result["grid"]))
    np.savez_compressed(folder / "curves.npz", **curves)
    (folder / "result.json").write_text(json.dumps(result, indent=1))
    return result


# ----------------------------------------------------------------------------------------------
# compare: numpy only
# ----------------------------------------------------------------------------------------------

def compare_together(openem_folder, openems_folder) -> dict:
    """Differences between the two results of a model whose ports are driven in one run.

    Returns:
        ``active_reflection``: the largest and the rms difference of the complex active
        reflection coefficient over the band and over the ports, and its level in dB at the
        far-field frequencies in both results (middle, best and worst port); ``cuts``: per
        plane and frequency, the gain, the half-power width and the highest side lobe of both,
        the largest difference between the two cuts, each relative to its peak, as a fraction
        of the peak, and in dB over the directions where both are within 20 dB of the peak.
    """
    from validation import arrays

    a, b = pathlib.Path(openem_folder), pathlib.Path(openems_folder)
    ra, rb = (json.loads((d / "result.json").read_text()) for d in (a, b))
    with np.load(a / "curves.npz") as z:
        za = {key: z[key] for key in z.files}
    with np.load(b / "curves.npz") as z:
        zb = {key: z[key] for key in z.files}
    if za["f"].shape != zb["freq"].shape or not np.allclose(za["f"], zb["freq"], rtol=1e-9):
        raise ValueError("the two results are on different frequencies")
    if list(za["names"]) != list(zb["names"]):
        raise ValueError("the two results have different ports")
    diff = np.abs(za["reflection"] - zb["reflection"])
    out = {"case": rb.get("case"), "together": True, "ports": int(diff.shape[0]),
           "active_reflection": {"max_difference": float(diff.max()),
                                 "rms_difference": float(np.sqrt(np.mean(diff ** 2))),
                                 "at": []}, "cuts": {"xz": [], "yz": []}}

    def levels(gamma):
        m = np.abs(gamma)
        return {key: float(20.0 * np.log10(value)) for key, value in
                (("median", np.median(m)), ("best", m.min()), ("worst", m.max()))}

    # the cuts of openEMS may be coarser: OpenEM's are taken at the same angles
    angle = zb["angle"]
    pick = np.minimum(np.searchsorted(za["angle"], angle - 1e-9), za["angle"].size - 1)
    if not np.allclose(za["angle"][pick], angle, atol=1e-6):
        raise ValueError("the cuts of the two results are on different angles")
    for n, freq in enumerate(zb["far_freqs"]):
        k = int(np.argmin(np.abs(za["f"] - freq)))
        m = int(np.argmin(np.abs(za["far_freqs"] - freq)))
        if abs(za["far_freqs"][m] - freq) > 1e-6 * freq:
            raise ValueError(f"OpenEM has no far field at {freq:g} Hz")
        accepted = float(za["available"][m]) * ra["far"][m]["accepted_over_available"]
        out["active_reflection"]["at"].append({
            "frequency_hz": float(freq), "openem_db": levels(za["reflection"][:, k]),
            "openems_db": levels(zb["reflection"][:, k]),
            "max_difference": float(diff[:, k].max())})
        for plane in ("xz", "yz"):
            ua = arrays.intensity(za[f"{plane}_e_theta"][m], za[f"{plane}_e_phi"][m])[pick]
            ub = zb[plane][n]
            mine = arrays.cut_numbers(angle, ua, accepted)
            theirs = arrays.cut_numbers(angle, ub, float(zb["accepted"][n]))
            da, db = (10.0 * np.log10(np.maximum(u / u.max(), 1e-12)) for u in (ua, ub))
            loud = (da > -20.0) & (db > -20.0)
            out["cuts"][plane].append({
                "frequency_hz": float(freq),
                "gain_dbi": [mine["gain_dbi"], theirs["gain_dbi"]],
                "gain_difference_db": theirs["gain_dbi"] - mine["gain_dbi"],
                "beamwidth_deg": [mine["beamwidth_deg"], theirs["beamwidth_deg"]],
                "sidelobe_db": [mine["sidelobe_db"], theirs["sidelobe_db"]],
                "shape_difference": float(np.max(np.abs(ua / ua.max() - ub / ub.max()))),
                "shape_difference_db": float(np.max(np.abs(da - db)[loud]))})
    out["cells"] = {"openem": ra.get("cells"), "openems": rb.get("cells")}
    out["seconds"] = {"openem": ra.get("seconds"), "openems": rb.get("seconds")}
    return out


def show_together(out: dict) -> None:
    r = out["active_reflection"]
    print(f"{out['case']}, {out['ports']} ports driven in one run: {out['cells']['openem']:,} "
          f"cells")
    print(f"  active reflection  largest difference {r['max_difference']:.4f}  "
          f"rms {r['rms_difference']:.4f}")
    for row in r["at"]:
        print(f"    at {row['frequency_hz'] / 1e9:g} GHz: median {row['openem_db']['median']:.2f}"
              f" / {row['openems_db']['median']:.2f} dB, worst {row['openem_db']['worst']:.2f} / "
              f"{row['openems_db']['worst']:.2f} dB, largest difference "
              f"{row['max_difference']:.4f}")
    for plane, rows in out["cuts"].items():
        for row in rows:
            g, w, sl = row["gain_dbi"], row["beamwidth_deg"], row["sidelobe_db"]
            side = "" if sl[0] is None or sl[1] is None else \
                f", side lobe {sl[0]:.2f} / {sl[1]:.2f} dB"
            print(f"  {plane} at {row['frequency_hz'] / 1e9:g} GHz: gain {g[0]:.3f} / {g[1]:.3f} "
                  f"dBi, width {w[0]:.2f} / {w[1]:.2f} deg{side}, shape within "
                  f"{100 * row['shape_difference']:.2f} % of the peak and "
                  f"{row['shape_difference_db']:.2f} dB down to -20 dB")


def _curves(folder) -> tuple[np.ndarray, np.ndarray]:
    with np.load(pathlib.Path(folder) / "curves.npz") as z:
        return (z["s_freq"] if "s_freq" in z else z["freq"]), z["s"]


def _directivity(result: dict) -> list:
    if "far_field" in result:                            # the patch cases
        return [row["directivity_dbi"] for row in result["far_field"]]
    return result.get("directivity_dbi", [])


def compare(openem_folder, openems_folder) -> dict:
    """Differences between the two results of one model.

    Returns:
        ``s``: per driven column and port, the largest and the rms difference of the complex
        S-parameter over the band; for a path that passes most of the power, the largest
        difference of its level in dB, the difference of its delay in seconds (from the slope
        of the phase) and the largest difference of the S-parameter that is left when that
        delay is taken out; for a curve with a notch (10 dB or more below a top above -10 dB), the
        frequency of the notch in both results; ``resonance``: for a one-port, the first
        frequency of zero reactance and the resistance there; ``directivity_dbi`` of both.
    """
    from validation.run import _db, _minimum, _zero_reactance

    f, a = _curves(openem_folder)
    fb, b = _curves(openems_folder)
    if f.shape != fb.shape or not np.allclose(f, fb, rtol=1e-9):
        raise ValueError("the two results are on different frequencies")
    ra = json.loads((pathlib.Path(openem_folder) / "result.json").read_text())
    rb = json.loads((pathlib.Path(openems_folder) / "result.json").read_text())
    out = {"case": rb.get("case"), "s": {}, "resonance": {}}
    n = a.shape[1]
    for j in range(n):
        if np.all(np.isnan(a[:, 0, j])) or np.all(np.isnan(b[:, 0, j])):
            continue
        for i in range(n):
            row = {"max_difference": float(np.max(np.abs(a[:, i, j] - b[:, i, j]))),
                   "rms_difference": float(np.sqrt(np.mean(np.abs(a[:, i, j] - b[:, i, j]) ** 2)))}
            da, db = _db(a[:, i, j]), _db(b[:, i, j])
            loud = (da > -20.0) & (db > -20.0)
            if i != j and np.mean(np.abs(a[:, i, j]) ** 2) > 0.5 and loud.sum() > 10:
                row["through_db_difference"] = float(np.max(np.abs(db[loud] - da[loud])))
                more = np.polyfit(f[loud], np.unwrap(np.angle(b[loud, i, j] / a[loud, i, j])), 1)[0]
                row["delay_difference_s"] = float(-more / (2 * np.pi))
                row["max_difference_without_delay"] = float(
                    np.max(np.abs(a[:, i, j] - b[:, i, j] * np.exp(-1j * more * f))))
            if (da.max() > -10.0 and da.max() - da.min() >= 10.0
                    and 0 < int(np.argmin(da)) < f.size - 1):
                fa, va = _minimum(f, da, f[0], f[-1])
                fo, vo = _minimum(f, db, 0.95 * fa, 1.05 * fa)          # the same notch
                row.update(dip_hz=[fa, fo], dip_db=[va, vo], dip_relative_difference=fo / fa - 1.0)
            out["s"][f"S{i + 1}{j + 1}"] = row
        if n == 1:
            ohm = rb["impedances"][0]
            za, zb = (ohm * (1 + m[:, 0, 0]) / (1 - m[:, 0, 0]) for m in (a, b))
            xa, xb = _zero_reactance(f, za), _zero_reactance(f, zb)
            if xa and xb:
                out["resonance"] = {"hz": [xa[0], xb[0]], "ohm": [xa[1], xb[1]],
                                    "relative_difference": xb[0] / xa[0] - 1.0}
    da, db = _directivity(ra), _directivity(rb)
    if da and db:
        out["directivity_dbi"] = {"openem": da, "openems": db,
                                  "difference_db": [y - x for x, y in zip(da, db)]}
        ea = ra.get("radiation_efficiency") or [row.get("radiation_efficiency")
                                                for row in ra.get("far_field", [])]
        out["radiation_efficiency"] = {"openem": ea, "openems": rb.get("radiation_efficiency")}
    out["cells"] = {"openem": ra.get("cells"), "openems": rb.get("cells")}
    out["seconds"] = {"openem": ra.get("seconds"), "openems": rb.get("seconds")}
    return out


def show(out: dict) -> None:
    print(f"{out['case']}: {out['cells']['openem']:,} cells")
    for name, row in out["s"].items():
        line = (f"  {name}  largest difference {row['max_difference']:.4f}  "
                f"rms {row['rms_difference']:.4f}")
        if "delay_difference_s" in row:
            line += (f"  level {row['through_db_difference']:.3f} dB"
                     f"  delay {1e12 * row['delay_difference_s']:+.2f} ps"
                     f"  without it {row['max_difference_without_delay']:.4f}")
        if "dip_hz" in row:
            line += (f"   dip {row['dip_hz'][0] / 1e9:.4f} / {row['dip_hz'][1] / 1e9:.4f} GHz "
                     f"({100 * row['dip_relative_difference']:+.2f} %)")
        print(line)
    if out["resonance"]:
        r = out["resonance"]
        print(f"  resonance {r['hz'][0] / 1e9:.4f} / {r['hz'][1] / 1e9:.4f} GHz "
              f"({100 * r['relative_difference']:+.2f} %), "
              f"{r['ohm'][0]:.2f} / {r['ohm'][1]:.2f} ohm")
    if "directivity_dbi" in out:
        d = out["directivity_dbi"]
        print("  directivity " + ", ".join(f"{x:.3f} / {y:.3f} dBi" for x, y in
                                           zip(d["openem"], d["openems"])))
        e = out["radiation_efficiency"]
        print(f"  radiation efficiency {e['openem']} / {e['openems']}")


def table(files) -> str:
    """The comparisons that ``compare`` wrote, one line per case, as a Markdown table."""
    lines = ["| Case | Cells | S-parameters, largest difference | Through level | Through delay "
             "| Notch or resonance | Directivity |", "|---|---|---|---|---|---|---|"]
    for file in files:
        out = json.loads(pathlib.Path(file).read_text())
        rows = out["s"].values()
        level = [r["through_db_difference"] for r in rows if "through_db_difference" in r]
        delay = [r["delay_difference_s"] for r in rows if "delay_difference_s" in r]
        shift = [r["dip_relative_difference"] for r in rows if "dip_relative_difference" in r]
        if not shift and out["resonance"]:
            shift = [out["resonance"]["relative_difference"]]
        far = out.get("directivity_dbi", {}).get("difference_db", [])
        lines.append("| " + " | ".join([
            pathlib.Path(file).stem, f"{out['cells']['openem']:,}",
            f"{max(r['max_difference'] for r in rows):.4f}",
            f"{max(level):.2f} dB" if level else "",
            f"{1e12 * max(delay, key=abs):+.2f} ps" if delay else "",
            f"{100 * max(shift, key=abs):+.2f} %" if shift else "",
            f"{max(far, key=abs):+.3f} dB" if far else ""]) + " |")
    return "\n".join(lines)


def _options(words) -> dict:
    options = {}
    for word in words:
        name, value = word.split("=", 1)
        try:
            options[name] = json.loads(value)
        except ValueError:
            options[name] = value
    return options


def main(argv) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    command, rest = argv[0], argv[1:]
    if command == "export":
        if len(rest) > 2 and rest[1] == "--label":
            from validation import published, report

            case, options = next((c, o) for label, c, o in report.PLAN + published.PLAN
                                 if label == rest[2])
        else:
            case, options = rest[1], _options(rest[2:])
        model = export(case, **options)
        pathlib.Path(rest[0]).write_text(json.dumps(model))
        print(f"{case}: {'x'.join(str(len(model['grid'][a]) - 1) for a in 'xyz')} cells, "
              f"{len(model['objects'])} objects, {len(model['ports'])} ports")
        return 0
    if command == "openems":
        engine, threads, end = "multithreaded", 8, None
        if "--engine" in rest:
            engine = rest[rest.index("--engine") + 1]
        if "--threads" in rest:
            threads = int(rest[rest.index("--threads") + 1])
        if "--end" in rest:
            end = float(rest[rest.index("--end") + 1])
        result = run_openems(json.loads(pathlib.Path(rest[0]).read_text()), rest[1], engine,
                             threads, end)
        print(json.dumps(result, indent=1))
        return 0
    if command == "compare":
        theirs = json.loads((pathlib.Path(rest[1]) / "result.json").read_text())
        if theirs.get("together"):
            out = compare_together(rest[0], rest[1])
            show_together(out)
        else:
            out = compare(rest[0], rest[1])
            show(out)
        if "--json" in rest:
            pathlib.Path(rest[rest.index("--json") + 1]).write_text(json.dumps(out, indent=1))
        return 0
    if command == "table":
        print(table(rest))
        return 0
    raise SystemExit(f"no such command: {command}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
