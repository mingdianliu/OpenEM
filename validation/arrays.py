# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Simulation description of a planar array of patch antennas, in millimetres.

The element is the line-fed patch of Sheen, Ali, Abouzahra and Kong (1990), the one of
:func:`openem.antennas.line_fed_patch`: a 12.45 x 16 mm patch on 0.794 mm of permittivity 2.2
that resonates near 7.5 GHz and radiates with the electric field along x. :func:`patch_array`
sets ``nx`` by ``ny`` of them on one board, each with a short line of its own that ends in a
50 ohm port, so that the elements can be driven one at a time or all at once.

The board ends half a pitch beyond the centres of the outermost elements and has air around
it, as the far field asks; the ground plane is the conducting wall under it.

:func:`measure` drives all the elements in one run (:func:`openem.rf.solve_together`), steered
by delays if wanted, and writes the active reflection coefficient of every element and the
principal cuts of the beam with its gain. Three things stand next to those numbers:

- the elements driven one at a time (``alone``): by linearity the sum of those runs has to give
  the same port quantities and the same far field, which checks the run with all of them driven;
- the pattern of one element alone times the array factor (``element``): what the array would
  do if its elements did not see each other;
- the directivity of a uniformly lit aperture of the size of the array, ``4 pi A / lambda^2``.

    python -m validation.arrays run FOLDER [label ...]   # the series of the README (needs a GPU)
    python -m validation.arrays show FOLDER              # its tables, from the result files
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

from validation.circuits import SHEEN_BOARD

C0 = 299_792_458.0
ETA0 = 376.730313668

PATCH = (12.45, 16.0)        # mm, along x and y
LINE_WIDTH = 2.46            # mm
LINE_INSET = 2.09            # mm from the corner of the patch to the near edge of the line
RESONANCE_GHZ = 7.6          # where the single element is matched (measured: 7.5)

#: The series of the README: label and options of :func:`measure`. Every case after the first
#: takes the cuts of the single element from the first.
SERIES = (
    ("n1", {"nx": 1, "pattern_step": 0.5}),
    ("n2", {"nx": 2, "pattern_step": 0.5, "alone": True}),
    ("n2_scan20", {"nx": 2, "pattern_step": 0.5, "alone": True, "scan_theta": 20.0}),
    ("n4", {"nx": 4, "pattern_step": 0.5}),
    ("n8", {"nx": 8, "pattern_step": 0.5}),
    ("n16", {"nx": 16}),
    ("n16_scan30", {"nx": 16, "scan_theta": 30.0}),
)
#: Three more runs of the largest array, which show what its numbers depend on: label, what is
#: changed, options.
CHECKS = (
    ("n16_e9", "run until the field energy is 1e-9 of its peak, not 1e-6", {"shutoff": 1e-9}),
    ("n16_m20", "absorbers at the sides 20 mm from the board, not 6 mm", {"margin": 20.0}),
    ("n16_h30", "absorber above the board 30 mm away, not 10 mm", {"height": 30.0}),
)
#: Options every case of the series has: the cuts every 0.05 degrees, at the frequency where
#: the single element is matched and at the one where the middle of a large array is.
COMMON = {"cut_step": 0.05, "far_ghz": (7.6, 7.65)}


def element_centres(nx: int, ny: int, pitch: float) -> list[tuple[str, float, float]]:
    """``(name, x, y)`` of the centre of every element cell, row by row from the corner at
    negative x and y; the names are ``"1_1"``, ``"2_1"``, ... (column, then row)."""
    return [(f"{i + 1}_{j + 1}", (i - (nx - 1) / 2) * pitch, (j - (ny - 1) / 2) * pitch)
            for j in range(ny) for i in range(nx)]


def patch_array(nx: int = 4, ny: int | None = None, pitch: float = 28.0, lead: float = 8.0,
                margin: float = 6.0, height: float = 10.0, cells_w: int = 6, cells_h: int = 3,
                cells_per_wavelength: int = 20, far_ghz=(RESONANCE_GHZ,), f_min: float = 1.0,
                f_max: float = 20.0, points: int = 381, shutoff: float | None = None) -> dict:
    """``nx`` by ``ny`` line-fed patches, ``pitch`` apart centre to centre in x and in y.

    Each element cell holds the patch with its feed line below it (towards negative y);
    ``lead`` is the length of the line from the patch to its port. ``margin`` is the air between
    the board and the absorber on the four sides and ``height`` the air above the board. The far
    field is recorded at ``far_ghz`` (up to 8 frequencies) on a box that encloses the board.
    ``shutoff`` is the level of the field energy at which the run stops, when it is not to be
    the default of the description format.
    """
    ny = nx if ny is None else ny
    h = SHEEN_BOARD["thickness"]
    wx, wy = PATCH
    if lead + wy >= pitch or wx >= pitch:
        raise ValueError(f"a pitch of {pitch} mm does not hold a {wx} x {wy} mm patch with a "
                         f"{lead} mm line")
    x_line = -wx / 2 + LINE_INSET + LINE_WIDTH / 2
    y_patch = lead / 2                       # the patch and its line are centred in the cell
    y_port = y_patch - wy / 2 - lead
    objects = [{"name": "board", "shape": "box", "center": [0, 0, h / 2],
                "size": [nx * pitch, ny * pitch, h], "material": "duroid"}]
    ports, least = [], {"board": [0, 0, cells_h]}
    for name, x, y in element_centres(nx, ny, pitch):
        objects.append({"name": f"patch_{name}", "shape": "box", "center": [x, y + y_patch, h],
                        "size": [wx, wy, 0], "material": "pec"})
        objects.append({"name": f"line_{name}", "shape": "box",
                        "center": [x + x_line, y + y_port + lead / 2, h],
                        "size": [LINE_WIDTH, lead, 0], "material": "pec"})
        ports.append({"name": name, "center": [x + x_line, y + y_port, h / 2],
                      "size": [LINE_WIDTH, 0, h], "voltage_axis": "z", "impedance": 50})
        least[f"line_{name}"] = [cells_w, 0, 0]
    return {
        "title": f"{nx} x {ny} array of line-fed patch antennas, {pitch:g} mm apart",
        "unit": "mm",
        "frequency": {"min": f_min, "max": f_max, "unit": "GHz", "points": points},
        "materials": {"duroid": {"permittivity": SHEEN_BOARD["permittivity"]}},
        "objects": objects,
        "ports": ports,
        "drive": ports[0]["name"],
        "monitors": [{"name": "far", "type": "far_field",
                      "frequencies": [float(f) for f in far_ghz]}],
        "domain": {"padding": [[margin, margin], [margin, margin], [0, height]]},
        "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]},
        "mesh": {"cells_per_wavelength": cells_per_wavelength, "min_cells": least},
        **({} if shutoff is None else {"run": {"shutoff": shutoff}}),
    }


def scan_delays(nx: int, ny: int, pitch: float, theta_deg: float, phi_deg: float) -> dict:
    """``{port name: seconds}`` that steer the beam of the array towards ``(theta, phi)``: an
    element that lies further along that direction starts later by the time light takes to
    cover the difference."""
    st = np.sin(np.radians(theta_deg))
    ux, uy = st * np.cos(np.radians(phi_deg)), st * np.sin(np.radians(phi_deg))
    late = {name: (x * ux + y * uy) * 1e-3 / C0 for name, x, y in element_centres(nx, ny, pitch)}
    first = min(late.values())
    return {name: t - first for name, t in late.items() if t - first > 0}


def array_factor(nx: int, ny: int, pitch: float, delays: dict, freq: float, angle_deg,
                 phi_deg: float) -> np.ndarray:
    """Sum of the phase factors of the elements towards the directions of a cut: ``angle_deg``
    from +z in the half plane of ``phi_deg`` (negative angles lie in the opposite half plane).
    The signs are those of the far fields of this package (``exp(-i w t)``)."""
    a = np.radians(np.asarray(angle_deg, dtype=float))
    ux, uy = np.sin(a) * np.cos(np.radians(phi_deg)), np.sin(a) * np.sin(np.radians(phi_deg))
    k = 2.0 * np.pi * freq / C0
    out = np.zeros(a.shape, dtype=np.complex128)
    for name, x, y in element_centres(nx, ny, pitch):
        out += np.exp(-1j * k * (ux * x + uy * y) * 1e-3
                      + 2j * np.pi * freq * delays.get(name, 0.0))
    return out


def plane_cut(faces: list, freq: float, origin, walls, phi_deg: float, step_deg: float) -> tuple:
    """``(angle, e_theta, e_phi)`` along the great circle through +z in the plane of
    ``phi_deg``: the angle in degrees from +z, from -180 to 180, and the far field there, with
    its two components continuous through the +z axis."""
    from openem import farfield

    phi = np.radians(phi_deg)
    theta, et, ep = farfield.cut_field(faces, freq, phi, origin, walls, step_deg)
    _, et_back, ep_back = farfield.cut_field(faces, freq, phi + np.pi, origin, walls, step_deg)
    angle = np.degrees(theta)
    # on the other side of the axis the two unit vectors point the opposite way
    return (np.concatenate([-angle[:0:-1], angle]), np.concatenate([-et_back[:0:-1], et]),
            np.concatenate([-ep_back[:0:-1], ep]))


def intensity(e_theta, e_phi) -> np.ndarray:
    """Radiation intensity in watts per steradian of a far field in volts."""
    return (np.abs(e_theta) ** 2 + np.abs(e_phi) ** 2) / (2.0 * ETA0)


def sidelobe_db(values: np.ndarray) -> float | None:
    """The highest lobe beside the main one, in dB below the main one; None without a lobe."""
    v = np.asarray(values, dtype=float)
    k = int(np.argmax(v))
    lo, hi = k, k
    while lo > 0 and v[lo - 1] < v[lo]:
        lo -= 1
    while hi < v.size - 1 and v[hi + 1] < v[hi]:
        hi += 1
    rest = np.concatenate([v[:lo], v[hi + 1:]])
    inner = np.concatenate([v[1:lo - 1], v[hi + 2:-1]]) if rest.size > 4 else rest[:0]
    if not rest.size or not inner.size or not rest.max() > 0:
        return None
    return float(10.0 * np.log10(rest.max() / v[k]))


def cut_numbers(angle, u, power: float) -> dict:
    """Peak, gain for ``power`` watts, half-power width and highest side lobe of one cut."""
    from openem import farfield

    k = int(np.argmax(u))
    return {"peak_deg": float(angle[k]),
            "gain_dbi": float(10.0 * np.log10(4.0 * np.pi * u[k] / power)),
            "beamwidth_deg": farfield.beamwidth(angle, u), "sidelobe_db": sidelobe_db(u)}


def _run_meta(work: pathlib.Path) -> dict:
    """What the solver noted about the latest run under ``work``: steps, seconds in the time
    loop, why it stopped; and, from the times of the files the run wrote and of its beginning, the
    seconds it took to put the grid and the materials together (``scene``) and to solve and store
    (``solve``)."""
    files = sorted(work.glob("*/ours.npz"), key=lambda f: f.stat().st_mtime)
    with np.load(files[-1]) as z:
        meta = json.loads(z["__meta"].item())
    start, end = (files[-1].with_name(name).stat().st_mtime
                  for name in ("simulation.hdf5", "ours.npz"))
    return {**meta, "scene": meta["began"] - start, "solve": end - meta["began"]}


def measure(out, nx: int = 4, ny: int | None = None, scan_theta: float = 0.0,
            scan_phi: float = 0.0, cut_step: float = 0.25, pattern_step: float = 0.0,
            alone: bool = False, element: str | None = None, **options) -> dict:
    """Drive all the elements of :func:`patch_array` in one run and write what the ports and the
    far field show (``result.json``, ``curves.npz``).

    Args:
        scan_theta, scan_phi: Direction the beam is steered to, in degrees; (0, 0) is broadside.
        cut_step: Angular step of the cuts in degrees; it has to divide 90.
        pattern_step: When positive, the whole pattern is also computed at this step and
            integrated, which gives the directivity and the radiation efficiency. Its cost grows
            with the square of the number of directions: for small arrays.
        alone: Also run the elements one at a time and compare their sum with the run that
            drives all of them. One run per element: for a few elements.
        element: ``curves.npz`` of the 1 x 1 array at the same ``cut_step`` and frequencies; adds
            what its pattern times the array factor predicts.
        options: Passed on to :func:`patch_array`.
    """
    from openem import farfield, rf
    from openem import spec as sp
    from openem.nb import backend

    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ny = nx if ny is None else ny
    pitch = float(options.get("pitch", 28.0))
    t0 = time.time()
    built = sp.build(patch_array(nx, ny, **options))
    seconds = {"description": round(time.time() - t0, 2)}
    backend.WORK_DIR = out / "work"
    delays = scan_delays(nx, ny, pitch, scan_theta, scan_phi)
    t0 = time.time()
    data = rf.solve_together(built.sim, built.ports, built.freqs, delays=delays,
                             task_name="array", verbose=False)
    seconds["run"] = round(time.time() - t0, 2)
    meta = _run_meta(out / "work")
    seconds.update(scene=round(meta["scene"], 2), solve=round(meta["solve"], 2),
                   time_loop=round(float(meta["wall"]), 2))
    every = {int(m.interval) for m in data.sim_data.simulation.monitors
             if m.name.startswith("__openem_port_")}
    f = data.freqs
    names = data.names
    centre = f"{(nx + 1) // 2}_{(ny + 1) // 2}"
    available, accepted = data.power_available(), data.power_accepted()
    record = built.far_fields[0]
    origin = np.asarray(record["origin"], dtype=float) * 1e-6
    walls = [tuple(w) for w in record["walls"]]
    planes = {"xz": 0.0, "yz": 90.0}
    if scan_theta and scan_phi % 90:
        planes["scan"] = float(scan_phi)
    lone = np.load(element) if element else None
    summed = None
    if alone:
        one = rf.solve(built.sim, built.ports, f, task_name="alone", verbose=False)
        # the waves that leave are S times the waves that enter; all ports have one impedance
        expect = np.einsum("fij,jf->if", one.s, data.source) / data.source
        summed = {"reflection": float(np.nanmax(np.abs(data.reflection - expect)))}
    t0 = time.time()
    rows, cuts = [], {}
    for n, (faces, freq) in enumerate(zip(farfield.faces_of(data.sim_data, record),
                                          record["freqs"])):
        k = int(np.argmin(np.abs(f - freq)))
        if abs(f[k] - freq) > 1e-6 * freq:
            raise ValueError(f"the far-field frequency {freq:g} Hz is not one of the port "
                             "frequencies")
        refl = np.abs(data.reflection[:, k])
        row = {"frequency_hz": float(freq),
               "aperture_dbi": float(10.0 * np.log10(
                   4.0 * np.pi * nx * ny * (pitch * 1e-3) ** 2 * (freq / C0) ** 2)),
               "accepted_over_available": float(accepted[k] / available[k]),
               "active_reflection_db": {
                   "centre": float(20.0 * np.log10(refl[names.index(centre)])),
                   "best": float(20.0 * np.log10(refl.min())),
                   "median": float(20.0 * np.log10(np.median(refl))),
                   "worst": float(20.0 * np.log10(refl.max()))},
               "cuts": {}, "realized": {}}
        if alone:
            sums = {name: farfield.faces_of(one.sim_data[name], record)[n] for name in names}
        for plane, phi in planes.items():
            angle, et, ep = plane_cut(faces, freq, origin, walls, phi, cut_step)
            u = intensity(et, ep)
            cuts.setdefault("angle", angle)
            cuts.setdefault(f"{plane}_e_theta", []).append(et)
            cuts.setdefault(f"{plane}_e_phi", []).append(ep)
            row["cuts"][plane] = cut_numbers(angle, u, accepted[k])
            row["realized"][plane] = cut_numbers(angle, u, available[k])["gain_dbi"]
            if alone:
                # field data follow exp(-i w t), the port quantities exp(+j w t): conjugate
                et_s, ep_s = np.zeros_like(et), np.zeros_like(ep)
                for name, weight in zip(names, np.conj(data.source[:, k])):
                    _, a, b = plane_cut(sums[name], freq, origin, walls, phi, cut_step)
                    et_s, ep_s = et_s + weight * a, ep_s + weight * b
                scale = np.sqrt(np.max(u) * 2.0 * ETA0)
                worst = max(np.max(np.abs(et_s - et)), np.max(np.abs(ep_s - ep))) / scale
                summed[f"far_field_{plane}"] = max(summed.get(f"far_field_{plane}", 0.0),
                                                   float(worst))
            if lone is not None:
                m = int(np.argmin(np.abs(lone["far_freqs"] - freq)))
                af = array_factor(nx, ny, pitch, delays, freq, angle, phi)
                u_lone = intensity(lone[f"{plane}_e_theta"][m] * af,
                                   lone[f"{plane}_e_phi"][m] * af)
                row.setdefault("element_times_array_factor", {})[plane] = cut_numbers(
                    angle, u_lone, nx * ny * float(lone["available"][m]))
        best = max(row["cuts"], key=lambda name: row["cuts"][name]["gain_dbi"])
        row.update(gain_dbi=row["cuts"][best]["gain_dbi"], realized_gain_dbi=row["realized"][best],
                   peak_plane=best, peak_deg=row["cuts"][best]["peak_deg"])
        if pattern_step > 0:
            pat = farfield.pattern(faces, freq, origin, walls, pattern_step)
            row.update(directivity_dbi=pat.peak()["directivity_dbi"],
                       radiation_efficiency=float(pat.radiated_power / accepted[k]))
        rows.append(row)
    seconds["far_field"] = round(time.time() - t0, 2)
    dip = rf.resonances(f, data.active_reflection(centre))
    near = min(dip, key=lambda d: abs(d["frequency"] - RESONANCE_GHZ * 1e9)) if dip else None
    result = {"case": "patch_array", "elements": [nx, ny], "pitch_mm": pitch,
              "scan_deg": [float(scan_theta), float(scan_phi)], "options": options,
              "cells": int(np.prod(built.sim.grid.num_cells)),
              "grid": [int(v) for v in built.sim.grid.num_cells], "ports": len(names),
              "record_every": max(every),
              "time_steps": int(built.sim.num_time_steps), "steps_run": int(meta["steps_run"]),
              "stopped": meta.get("stop") or "", "tail": data.tail, "seconds": seconds,
              "centre_element": centre,
              "centre_resonance_hz": near["frequency"] if near else None,
              "centre_level_db": near["level_db"] if near else None,
              "far": rows, "summed": summed}
    xy = np.array([[x, y] for _name, x, y in element_centres(nx, ny, pitch)])
    curves = {key: np.asarray(val) for key, val in cuts.items()}
    np.savez_compressed(out / "curves.npz", f=f, reflection=data.reflection.astype(np.complex64),
                        names=np.array(names), xy_mm=xy, far_freqs=np.asarray(record["freqs"]),
                        available=np.array([available[int(np.argmin(np.abs(f - q)))]
                                            for q in record["freqs"]]), **curves)
    (out / "result.json").write_text(json.dumps(result, indent=1))
    return result


def run_series(folder, labels=()) -> None:
    """Run the cases of :data:`SERIES` and :data:`CHECKS` into ``folder``, all of them or the
    ones named."""
    folder = pathlib.Path(folder)
    checks = [(label, {"nx": 16, **options}) for label, _what, options in CHECKS]
    for label, options in list(SERIES) + checks:
        if labels and label not in labels:
            continue
        element = {} if label == SERIES[0][0] else {
            "element": str(folder / SERIES[0][0] / "curves.npz")}
        result = measure(folder / label, **COMMON, **options, **element)
        row = result["far"][0]
        print(f"{label}: {result['cells']:,} cells, {result['steps_run']:,} steps, time loop "
              f"{result['seconds']['time_loop']} s, run {result['seconds']['run']} s, gain "
              f"{row['gain_dbi']:.3f} dBi", flush=True)


def table(folder) -> str:
    """The results of the series under ``folder`` as Markdown tables: what the beam and the ports
    show at the first far-field frequency, what the runs took, and how far the three changes of
    :data:`CHECKS` move the 16 x 16 array."""
    folder = pathlib.Path(folder)
    found = [(label, json.loads((folder / label / "result.json").read_text()))
             for label, _options in SERIES if (folder / label / "result.json").exists()]

    def pair(a, b, digits=2):
        return " / ".join("" if v is None else f"{v:.{digits}f}" for v in (a, b))

    def name(r):
        scan = f", steered to {r['scan_deg'][0]:g} deg" if r["scan_deg"][0] else ""
        return f"{r['elements'][0]} x {r['elements'][1]}{scan}"

    beam = ["| Array | Gain | Uniform aperture | Element x array factor | Width, xz / yz "
            "| Side lobe, xz / yz | Active reflection, median / worst |",
            "|---|---|---|---|---|---|---|"]
    cost = ["| Array | Ports | Cells | Time steps | Port voltages recorded | Time loop "
            "| Grid and materials | Whole run |", "|---|---|---|---|---|---|---|---|"]
    for _label, r in found:
        row = r["far"][0]
        xz, yz = row["cuts"]["xz"], row["cuts"]["yz"]
        lone = row.get("element_times_array_factor")
        refl = row["active_reflection_db"]
        beam.append("| " + " | ".join([
            name(r), f"{row['gain_dbi']:.2f} dBi", f"{row['aperture_dbi']:.2f} dBi",
            f"{max(c['gain_dbi'] for c in lone.values()):.2f} dBi" if lone else "",
            pair(xz["beamwidth_deg"], yz["beamwidth_deg"]) + " deg",
            pair(xz["sidelobe_db"], yz["sidelobe_db"]) + " dB" if lone else "",
            pair(refl["median"], refl["worst"]) + " dB"]) + " |")
        sec, every = r["seconds"], r.get("record_every", 1)
        cost.append("| " + " | ".join([
            name(r), str(r.get("ports", r["elements"][0] * r["elements"][1])), f"{r['cells']:,}",
            f"{r['steps_run']:,}", "every step" if every == 1 else f"every {every} steps",
            f"{sec['time_loop']} s",
            f"{sec.get('scene', '')} s", f"{sec['run']} s"]) + " |")
    moved = ["| Change of the 16 x 16 model | Active reflection, 7 to 8.2 GHz | 1 to 20 GHz "
             "| Gain |", "|---|---|---|---|"]
    base = folder / "n16"
    for label, what, _options in CHECKS:
        if not ((folder / label / "result.json").exists() and (base / "result.json").exists()):
            continue
        with np.load(base / "curves.npz") as a, np.load(folder / label / "curves.npz") as b:
            freq, change = a["f"], np.abs(b["reflection"] - a["reflection"])
        near = np.abs(freq - RESONANCE_GHZ * 1e9) <= 0.6e9
        gain = [json.loads((d / "result.json").read_text())["far"][0]["gain_dbi"]
                for d in (base, folder / label)]
        moved.append(f"| {what} | {change[:, near].max():.4f} | {change.max():.4f} "
                     f"| {gain[1] - gain[0]:+.4f} dB |")
    return "\n".join(beam + [""] + cost + ([""] + moved if len(moved) > 2 else []))


def main(argv) -> int:
    if len(argv) < 2 or argv[0] not in ("run", "show"):
        print(__doc__)
        return 0
    if argv[0] == "run":
        run_series(argv[1], argv[2:])
    print(table(argv[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
