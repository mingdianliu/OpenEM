# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Structures from the public documentation of COMSOL Multiphysics (``validation.comsol``) and Ansys HFSS
(``validation.hfss``), each on meshes from coarse to fine, and what comes out beside what the pages report.

    python -m validation.commercial list                            the cases
    python -m validation.commercial run FOLDER [LABEL-PREFIX ...]   run the cases (needs a GPU)
    python -m validation.commercial show FOLDER [CURVES]            the tables, from the results

``run`` writes ``FOLDER/<label>/result.json`` and ``curves.npz`` as ``validation.report`` does.
``CURVES`` is a folder with the curves of the pages, one file ``<model>.json`` each with
``{"s11": [[frequency in GHz, dB], ...], ...}``. They are read off the plots and not kept here.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

from validation import comsol, hfss, report

MODELS = {**comsol.MODELS, **hfss.MODELS}
MEASURES = {**comsol.MEASURES, **hfss.MEASURES}
PUBLISHED = {**comsol.PUBLISHED, **hfss.PUBLISHED}
SWEEP = {**comsol.SWEEP, **hfss.SWEEP}

#: How fine the meshes of a model are against its usual one.
FINE = (0.7, 1.0, 1.4, 2.0)
#: Long runs, such as three cavities that ring for a microsecond.
COARSER = {name: (0.5, 0.7, 1.0, 1.4) for name in (
    "cascaded_cavity_filter", "spiral_slot_antenna", "sierpinski_fractal_monopole_antenna",
    "rcs_sphere_asymptotic")}
COARSER.update(hfss.FINE)
COARSER["frequency_selective_surface_csrr"] = (1.0, 2.0, 3.0, 4.0)
COARSER["helical_antenna"] = (0.5, 0.7, 1.0)
COARSER["biconical_antenna"] = (0.7, 1.0, 1.4)
COARSER["double_ridged_horn_antenna"] = (1.0, 1.4)            # on coarser ones its wall is thinner than a cell
# on .7 their slanted wires break up on the grid
COARSER |= {"biconical_frame_antenna": (1.0, 1.4), "anechoic_chamber": (1.0, 1.3, 1.7)}
# what half an hour on one GPU allows
COARSER |= {"cpw_resonator": (0.5, 0.75, 1.0), "patch_antenna": (0.7, 1.0, 1.5), "esd_test_pcb": (0.7, 1.0),
            "circuit_emiemc": (0.7, 1.0, 1.25), "mri_implant_heating": (0.7, 1.0, 1.25)}
PLAN = [("_".join([name, f"{fine:g}", *(f"{k}{v}" for k, v in more.items())]), "commercial",
         {"which": name, "fine": fine, **more})
        for name in (*MODELS, *MEASURES) for fine in COARSER.get(name, FINE)
        for more in SWEEP.get(name, [{}])]
#: Below this a difference in decibels is one of a very small number, and no longer compared.
FLOOR_DB = -25.0


def describe(which: str, **options) -> dict:
    return MODELS[which](**options)


def commercial(out, which: str, **options) -> dict:
    """A model of a page: the S-parameters with its first port driven, and for an antenna its far
    field at the frequency of the lowest reflection; or where the power of a plane wave goes."""
    from validation import run as cases

    if which in MEASURES:
        return MEASURES[which](out, **options)
    description = describe(which, **options)
    options = {"which": which, **options}
    if any(m["type"] == "far_field" for m in description.get("monitors", ())):
        result, curves = cases._antenna("commercial", which, out, description, options)
        if which in comsol.BETWEEN:
            s = curves["s"][:, 0, 0] = without_capacitor(curves["freq"], curves["s"][:, 0, 0],
                                                         *comsol.BETWEEN[which])
            result["resonance_hz"], result["s11_db"] = cases._minimum(
                curves["freq"], cases._db(s), curves["freq"][0], curves["freq"][-1])
        return cases._save(out, result, **curves)
    if "ports" not in description:
        return _shares(out, which, description, options)
    built, data, seconds = cases.solve(description, out)
    first = description["ports"][0]["name"]
    db = {f"s{p['name']}{first}": cases._db(data.s_param(p["name"], first)) for p in description["ports"]}
    lowest = cases._minimum(data.freqs, db[f"s{first}{first}"], data.freqs[0], data.freqs[-1])
    result = {"case": "commercial", "which": which, "options": options, **cases._grid(built),
              "warnings": built.warnings, "seconds": round(seconds, 2),
              "lowest_reflection_hz": lowest[0], "lowest_reflection_db": lowest[1],
              "zeros_hz": zeros(data.freqs, db[f"s{first}{first}"])}
    return cases._save(out, result, freq=data.freqs, s=data.s)


def _shares(out, which: str, description: dict, options: dict) -> dict:
    """A cell under a plane wave: the shares of its power that come back and go on, in all and in each
    diffraction order, in the middle of the band and over it."""
    from validation import periodic

    info, _, folder = periodic._run(description, out)
    keys = {e["monitor"]: e["key"] for e in json.loads((folder / "monitors.json").read_text())}
    curves, middle = {}, {}
    with np.load(folder / "monitors.npz") as kept:
        for name, key in keys.items():
            curves["freq"] = kept[f"{key}_f"]
            for (m, n), power in zip(kept[f"{key}_orders"], kept[f"{key}_power"]):
                curves[f"{name}_{m}_{n}"] = power
    half = curves["freq"].size // 2
    for name, power in curves.items():
        if name != "freq":
            middle[name] = float(power[half])
    return periodic._save(out, {
        "case": "commercial", "which": which, "options": options, **info, "orders": middle,
        "share_back": sum(v for k, v in middle.items() if k.startswith("back")),
        "share_on": sum(v for k, v in middle.items() if k.startswith("on"))}, **curves)


def without_capacitor(f, s, radius: float, distance: float, impedance: float = 50.0):
    """A reflection without the plates of a capacitor that lie across the port."""
    plates = 8.8541878128e-12 * np.pi * radius ** 2 / distance
    admittance = (1 - s) / (1 + s) / impedance - 2j * np.pi * f * plates
    return (1 - impedance * admittance) / (1 + impedance * admittance)


def zeros(f, db, below: float = -15.0) -> list:
    """The frequencies of the minima of a reflection that lie below a level."""
    from validation import run as cases

    k = np.where((db[1:-1] < db[:-2]) & (db[1:-1] <= db[2:]) & (db[1:-1] < below))[0] + 1
    return [cases._minimum(f, db, f[i - 1], f[i + 1])[0] for i in k]


def apart(f, mine, points) -> dict:
    """How far a curve in decibels lies from the points of another one: the largest and the mean
    difference in the magnitude, and the largest one in decibels above :data:`FLOOR_DB`."""
    at, theirs = np.array(points, dtype=float).T
    mine = np.interp(at * 1e9, f, mine)
    linear = np.abs(10 ** (mine / 20) - 10 ** (theirs / 20))
    strong = np.maximum(mine, theirs) > FLOOR_DB
    return {"magnitude": float(linear.max()), "mean": float(linear.mean()),
            "db": float(np.abs(mine - theirs)[strong].max()) if strong.any() else 0.0}


def _shares_table(name: str, rows: list, folder, curves: dict) -> None:
    """Where the power of the wave goes; for a screen also beside the curves of the page over frequency."""
    orders = sorted({o for _, r in rows for o, v in r["orders"].items() if v > 1e-7})
    head = ["run", "Mcells", "s", "back", "on", *orders, *curves]
    table = []
    for label, r in rows:
        row = [label, f"{r['cells'] / 1e6:.2f}", f"{r['seconds']:.0f}", f"{r['share_back']:.4f}",
               f"{r['share_on']:.4f}", *(f"{r['orders'].get(o, 0.0):.3g}" for o in orders)]
        with np.load(pathlib.Path(folder) / label / "curves.npz") as kept:
            for key, points in curves.items():
                power = kept[{"s11": "back_0_0", "s21": "on_0_0"}[key]]
                d = apart(kept["freq"], 10 * np.log10(np.maximum(power, 1e-12)), points)
                row.append(f"{d['magnitude']:.3f} ({d['mean']:.3f}) {d['db']:.1f} dB")
        table.append(row)
    report.print_table(f"{name}: shares of the power in the middle of the band", [head, *table])


def _row(label: str, result: dict, folder, curves: dict) -> list:
    with np.load(pathlib.Path(folder) / label / "curves.npz") as kept:
        f, s = kept["freq"], kept["s"]
    at = result.get("resonance_hz", result.get("lowest_reflection_hz"))
    low = result.get("s11_db", result.get("lowest_reflection_db"))
    row = [label, f"{result['cells'] / 1e6:.2f}", f"{result['seconds']:.0f}", f"{at / 1e9:.4f}", f"{low:.1f}",
           f"{result['directivity_dbi']:.2f}" if "directivity_dbi" in result else "-"]
    gains = PUBLISHED.get(result["which"], {}).get("gain_dbi")
    if gains:
        rows = [(r["frequency_hz"] / 1e9, r.get("realized_gain_dbi")) for r in result["far_field"]]
        row.append(", ".join(f"{g:.2f} at {at:g}" for at, g in rows if g is not None))
    for name, points in curves.items():
        d = apart(f, 20 * np.log10(np.maximum(np.abs(s[:, int(name[1]) - 1, 0]), 1e-12)), points)
        row.append(f"{d['magnitude']:.3f} ({d['mean']:.3f}) {d['db']:.1f} dB")
    return row


def _values_table(name: str, rows: list) -> None:
    """The numbers of an example, with those of a closed form and of the page under them."""
    kinds = list(dict.fromkeys(k for _, r in rows for k in r["values"]))
    exact = {k: v for _, r in rows for k, v in r["exact"].items()}
    told = PUBLISHED.get(name, {}).get("values", {})

    def line(label, values, *first):
        return [label, *(first or ("", "")), *(f"{values[k]:.5g}" if k in values else "-" for k in kinds)]

    table = [line(label, r["values"], f"{r['cells'] / 1e6:.2f}", f"{r['seconds']:.0f}") for label, r in rows]
    table += [line("exact", exact)] if exact else []
    report.print_table(name, [["run", "Mcells", "s", *kinds], *table, line("the page", told)])
    other = {k: v for k, v in told.items() if k not in kinds}
    if other:
        print("  the page also:", json.dumps(other))


def show(folder, curves=None) -> None:
    done = report.results(folder, PLAN)
    for name in MEASURES:
        rows = [(label, r) for label, r in done.items() if r["which"] == name]
        if rows:
            _values_table(name, rows)
    for name in MODELS:
        path = pathlib.Path(curves) / f"{name}.json" if curves else None
        read = json.loads(path.read_text()) if path and path.exists() else {}
        mine = [(label, r) for label, r in done.items() if r["which"] == name]
        if mine and "orders" in mine[0][1]:
            _shares_table(name, mine, folder, read)
            print("  the page:", json.dumps(PUBLISHED.get(name, {})))
            continue
        rows = [_row(label, r, folder, read) for label, r in mine]
        if rows:
            head = ["run", "Mcells", "s", "lowest S11 GHz", "dB", "directivity"]
            if PUBLISHED.get(name, {}).get("gain_dbi"):
                head.append("realized gain dBi at GHz")
            report.print_table(f"{name}: for a curve of the page the largest (mean) difference in magnitude "
                               "and the largest in dB", [head + list(read), *rows])
            print("  the page:", json.dumps(PUBLISHED.get(name, {})))


def main(argv) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
    elif argv[0] == "list":
        for label, _, options in PLAN:
            print(label, options)
    elif argv[0] == "run":
        report.run(argv[1], argv[2:], PLAN)
    elif argv[0] == "show":
        show(*argv[1:3])
    else:
        raise SystemExit(f"cannot read the argument {argv[0]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
