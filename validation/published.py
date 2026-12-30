# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Examples that other programs publish, run in OpenEM, and the tables made from them: the
tutorials that come with openEMS (``tutorials.py``) and microwave examples from the pages of
Tidy3D (``examples.py``).

    python -m validation.published list                             the cases
    python -m validation.published run FOLDER [LABEL-PREFIX ...]    run the cases (needs a GPU)
    python -m validation.published scripts FOLDER TUTORIALS [NAME ...]
                                                                    the tutorials' own scripts
                                                                    (needs openEMS)
    python -m validation.published show FOLDER [--json FILE]        the tables, from the results
    python -m validation.published paper FOLDER MEASURED SIMULATED  the measured coplanar line
                                                                    against the curves of its paper

``run`` writes ``FOLDER/<label>/result.json`` and ``curves.npz`` as ``validation.report`` does.
``scripts`` runs the tutorial scripts unchanged, as openEMS installs them in ``TUTORIALS``
(its ``share/openEMS/python/Tutorials``), and keeps their numbers and curves in
``FOLDER/scripts/<tutorial>/``. ``show`` also lists the runs that openEMS repeated on OpenEM's
own grid (``validation.crosscheck``): those with a comparison in ``FOLDER/crosscheck/`` and the
result of openEMS in ``FOLDER/openems/<label>/``. ``paper`` takes the two files with the curves
of the paper of the coplanar line (``examples.PAPER_CURVES``), which are not kept here.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

from validation import report, tutorials
from validation import run as cases


def _plan() -> list:
    plan = []

    def add(label, case, which, **options):
        plan.append((label, case, {"which": which, **options}))

    # the tutorials of openEMS, each from a coarse mesh to a fine one
    for cells, h in ((20, 4), (40, 6), (60, 8), (80, 10)):
        add(f"tut_patch_{cells}", "tutorial", "patch", cells_per_wavelength=cells, cells_h=h)
    for cells, pin in ((15, 2), (20, 2), (30, 3), (40, 4)):
        add(f"tut_horn_{cells}", "tutorial", "horn", cells_per_wavelength=cells, cells_pin=pin)
    for cells, h, w, along in ((20, 3, 6, 50), (40, 4, 8, 50), (60, 5, 10, 75), (80, 6, 12, 100)):
        add(f"tut_monopole_{cells}", "tutorial", "monopole", cells_per_wavelength=cells,
            cells_h=h, cells_w=w, cells_l=along)
    for cells, w, h in ((50, 6, 4), (100, 10, 6), (150, 16, 8)):
        add(f"tut_notch_{cells}", "tutorial", "notch_filter", cells_per_wavelength=cells,
            cells_w=w, cells_h=h)
    for cells, w, h, via in ((60, 8, 4, 24), (120, 12, 6, 36)):
        add(f"tut_transition_{cells}", "tutorial", "transition", cells_per_wavelength=cells,
            cells_w=w, cells_h=h, cells_via=via)
    for cells in (20, 40, 80):
        add(f"tut_sphere_{cells}", "tutorial", "sphere", cells_per_wavelength=cells)
    # the examples of Tidy3D; the conductors once more as perfect conductors, which is the
    # model that openEMS is given on the same grid
    for which, name in (("edge_fed_patch", "patch"), ("hybrid_filter", "hybrid")):
        for cells, refine in ((20, 1.0), (30, 1.5), (40, 2.0)):
            add(f"ex_{name}_{cells}", "example", which, cells_per_wavelength=cells, refine=refine)
        add(f"ex_{name}_20_pec", "example", which, cells_per_wavelength=20, refine=1.0,
            conductor="pec")
    for design in ("published", "optimized"):
        for cells, h, w, gap in ((40, 26, 8, 4), (60, 42, 12, 6), (80, 58, 16, 8)):
            add(f"ex_filter_{design}_{cells}", "example", "coupled_line_filter", design=design,
                cells_per_wavelength=cells, cells_h=h, cells_w=w, gap_cells=gap)
    for cells, refine in ((20, 1.0), (30, 1.5), (40, 2.0)):
        add(f"ex_circular_{cells}", "example", "circular_patch", cells_per_wavelength=cells,
            refine=refine)
    # the coplanar line: its three boards with sheets of copper; the two that have notches
    # with the strip and the side grounds as blocks of the thickness of the page, which
    # settle slowly; every board with perfect sheets for openEMS; the measured board with its
    # vias round, in the steps of the grid
    meshes = ((20, 1.0), (30, 1.5), (40, 2.0), (60, 3.0))
    for model in ("open", "fence", "measured"):
        for cells, refine in meshes[:3]:
            add(f"ex_line_{model}_{cells}", "example", "via_fence_line", model=model,
                cells_per_wavelength=cells, refine=refine)
        for cells, refine in meshes if model != "fence" else ():
            add(f"ex_line_{model}_{cells}_thick", "example", "via_fence_line", model=model,
                cells_per_wavelength=cells, refine=refine, thick=True)
        add(f"ex_line_{model}_20_pec", "example", "via_fence_line", model=model,
            cells_per_wavelength=20, refine=1.0, conductor="pec")
    for cells, refine in meshes:
        add(f"ex_line_measured_{cells}_round", "example", "via_fence_line", model="measured",
            cells_per_wavelength=cells, refine=refine, posts="round")
    # the measured board once more for openEMS, on the next mesh; and the two boards with
    # notches with 1.5 mm more room towards every absorbing layer
    add("ex_line_measured_30_pec", "example", "via_fence_line", model="measured",
        cells_per_wavelength=30, refine=1.5, conductor="pec")
    for model in ("open", "measured"):
        add(f"ex_line_{model}_20_wide", "example", "via_fence_line", model=model,
            cells_per_wavelength=20, refine=1.0, margin=1500.0)
    return plan


PLAN = _plan()


def run(folder, prefixes=()) -> None:
    report.run(folder, prefixes, PLAN)


def scripts(folder, tutorials_folder, only=(), threads: int = 8) -> None:
    """Run the tutorial scripts themselves (those named in ``only``, or all) and keep what
    they compute: ``result.json`` with the numbers, ``curves.npz`` with the curves."""
    import shutil
    import time

    for which, script in tutorials.SCRIPTS.items():
        if only and which not in only:
            continue
        out = pathlib.Path(folder) / "scripts" / which
        start = time.time()
        got = tutorials.reference(which, tutorials_folder, out / "work", threads)
        shutil.rmtree(out / "work", ignore_errors=True)        # the files openEMS wrote
        seconds = round(time.time() - start, 1)
        np.savez_compressed(out / "curves.npz",
                            **{k: v for k, v in got.items() if isinstance(v, np.ndarray)})
        numbers = {k: v for k, v in got.items() if not isinstance(v, np.ndarray)}
        (out / "result.json").write_text(json.dumps(
            {"which": which, "script": script, "seconds": seconds, **numbers}, indent=1))
        print(f"{which}: {script}, {seconds} s", flush=True)


def references(folder) -> dict:
    """``{tutorial: (numbers, curves)}`` of the scripts that have been run."""
    out = {}
    for which in tutorials.SCRIPTS:
        base = pathlib.Path(folder) / "scripts" / which
        if (base / "result.json").exists():
            with np.load(base / "curves.npz") as z:
                out[which] = (json.loads((base / "result.json").read_text()), dict(z))
    return out


def _curves(folder, label) -> dict:
    with np.load(pathlib.Path(folder) / label / "curves.npz") as z:
        return dict(z)


def _apart(f, mine, fr, theirs, magnitude: bool = False, decibel: bool = False) -> float:
    """Largest difference between two curves over the band that both have: of the complex
    values, of their magnitudes, or of their levels in dB."""
    inside = (f >= fr[0]) & (f <= fr[-1])
    other = np.interp(f[inside], fr, theirs.real) + 1j * np.interp(f[inside], fr, theirs.imag)
    if decibel:
        return float(np.abs(cases._db(mine[inside]) - cases._db(other)).max())
    if magnitude:
        return float(np.abs(np.abs(mine[inside]) - np.abs(other)).max())
    return float(np.abs(mine[inside] - other).max())


def _ghz(hz, digits: int = 4) -> str:
    return "n/a" if hz is None else f"{hz / 1e9:.{digits}f}"


def _band(pair, digits: int = 3) -> str:
    return "n/a" if not pair else " to ".join(_ghz(x, digits) for x in pair)


def _head(done: dict, label: str) -> list:
    r = done[label]
    return [label, f"{r['cells']:,}", f"{r['seconds']:.1f}"]


def _of(done: dict, *which):
    """The cases of the plan that have a result and are of one of the kinds ``which``."""
    return [(label, options["which"]) for label, _, options in PLAN
            if label in done and options["which"] in which]


def table_resonant(done: dict, refs: dict, folder) -> list:
    """The patch and the horn: the dip of the reflection and the directivity, with the
    script's beside them, and the largest difference between the two reflections."""
    rows = [["case", "cells", "seconds", "S11 dip GHz", "script", "difference %",
             "S11 apart", "directivity dBi", "script"]]
    for label, which in _of(done, "patch", "horn"):
        r, row = done[label], _head(done, label)
        if which not in refs:
            rows.append(row + [_ghz(r["resonance_hz"]), "n/a", "n/a", "n/a",
                               f"{r['directivity_dbi']:.2f}", "n/a"])
            continue
        numbers, ref = refs[which]
        z, fr = _curves(folder, label), ref["freq"]
        # the dip of the script that belongs to OpenEM's: the lowest point within 5 % of it
        lo, hi = max(fr[0], 0.95 * r["resonance_hz"]), min(fr[-1], 1.05 * r["resonance_hz"])
        dip = cases._minimum(fr, cases._db(ref["s11"]), lo, hi)[0]
        rows.append(row + [_ghz(r["resonance_hz"]), _ghz(dip),
                           f"{100 * (r['resonance_hz'] / dip - 1):+.2f}",
                           f"{_apart(z['freq'], z['s'][:, 0, 0], fr, ref['s11']):.3f}",
                           f"{r['directivity_dbi']:.2f}", f"{numbers['directivity_dbi']:.2f}"])
    return rows


def table_monopole(done: dict, refs: dict, folder) -> list:
    """The monopole for a wide band: where its band begins, and the directivity and the
    realized gain at the centre of the pulse of the script."""
    rows = [["case", "cells", "seconds", "-10 dB from GHz", "script", "S11 apart",
             "directivity dBi", "script", "realized gain dBi", "script"]]
    for label, which in _of(done, "monopole"):
        r, row = done[label], _head(done, label)
        low = (r["band_below_10db_hz"] or [None])[0]
        mine = [f"{r['directivity_dbi']:.2f}", f"{r['realized_gain_dbi']:.2f}"]
        if which not in refs:
            rows.append(row + [_ghz(low, 3), "n/a", "n/a", mine[0], "n/a", mine[1], "n/a"])
            continue
        numbers, ref = refs[which]
        z, fr = _curves(folder, label), ref["freq"]
        inside = (fr >= z["freq"][0]) & (fr <= z["freq"][-1])
        theirs = cases._crossing(fr[inside], cases._db(ref["s11"])[inside], -10.0)
        rows.append(row + [_ghz(low, 3), _ghz(theirs, 3),
                           f"{_apart(z['freq'], z['s'][:, 0, 0], fr, ref['s11']):.3f}",
                           mine[0], f"{numbers['directivity_dbi']:.2f}",
                           mine[1], f"{numbers['realized_gain_dbi']:.2f}"])
    return rows


def table_lines(done: dict, refs: dict, folder) -> list:
    """The notch filter and the transition: the notch, and how far the two transmissions and
    the two reflections are apart (in dB for the transition, which has no notch)."""
    rows = [["case", "cells", "seconds", "notch GHz", "script", "difference %", "|S21| apart",
             "|S11| apart", "|S21| apart dB"]]
    for label, which in _of(done, "notch_filter", "transition"):
        r, row = done[label], _head(done, label)
        notch = r.get("notch_hz")
        if which not in refs:
            rows.append(row + [_ghz(notch), "n/a", "n/a", "n/a", "n/a", "n/a"])
            continue
        ref = refs[which][1]
        z, fr = _curves(folder, label), ref["freq"]
        row += ["n/a"] * 3
        if notch:
            theirs = cases._minimum(fr, cases._db(ref["s21"]), fr[0], fr[-1])[0]
            row[3:] = [_ghz(notch), _ghz(theirs), f"{100 * (notch / theirs - 1):+.2f}"]
        apart = [_apart(z["freq"], z[name], fr, ref[name], magnitude=True)
                 for name in ("s21", "s11")]
        level = _apart(z["freq"], z["s21"], fr, ref["s21"], decibel=True)
        rows.append(row + [f"{apart[0]:.3f}", f"{apart[1]:.3f}",
                           "n/a" if notch else f"{level:.3f}"])
    return rows


def table_sphere(done: dict, refs: dict, folder) -> list:
    """The sphere against the Mie series: the script itself, then OpenEM."""
    rows = [["case", "cells", "seconds", "backward: largest error dB", "rms dB",
             "around at 500 MHz: largest error dB", "rms dB"]]
    if "sphere" in refs:
        numbers, ref = refs["sphere"]
        size = 2 * np.pi * tutorials.SPHERE_RADIUS * 1e-3 / 299_792_458.0     # circumference / f
        back = np.array([float(tutorials.sphere_rcs(size * f, np.pi / 2, np.pi))
                         for f in ref["freq"]])
        phi = np.radians(ref["cut_phi_deg"])
        cut = tutorials.sphere_rcs(size * numbers["cut_hz"], np.full(phi.shape, np.pi / 2), phi)
        errors = [10 * np.log10(ref["backward"] / back), 10 * np.log10(ref["cut"] / cut)]
        rows.append([numbers.get("script", "the script"), "n/a", f"{numbers['seconds']:.1f}"]
                    + [f"{x:.2f}" for e in errors
                       for x in (np.abs(e).max(), np.sqrt(np.mean(e ** 2)))])
    for label, _ in _of(done, "sphere"):
        r = done[label]
        rows.append(_head(done, label) + [f"{r[key]:.2f}" for key in (
            "backward_max_error_db", "backward_rms_error_db", "cut_max_error_db",
            "cut_rms_error_db")])
    return rows


def table_example_patch(done: dict, refs: dict, folder) -> list:
    """The edge-fed patch: what its page reports, of its own solver and of a finite-element
    solver, then OpenEM."""
    rows = [["case", "cells", "seconds", "S11 dip GHz", "-10 dB band GHz", "efficiency",
             "gain towards z", "beamwidth deg"]]
    found = _of(done, "edge_fed_patch")
    if found:
        page = done[found[0][0]]["published"]
        for name, title in (("rf_solver", "page: its solver"),
                            ("finite_elements", "page: finite elements")):
            rows.append([title, "n/a", "n/a", f"{page['far_field_hz'] / 1e9:.1f} (design)", "n/a",
                         "n/a", f"{page[name]['gain']:.2f}", f"{page[name]['beamwidth_deg']:.1f}"])
    for label, _ in found:
        r = done[label]
        rows.append(_head(done, label) + [
            _ghz(r["resonance_hz"], 3), _band(r["band_below_10db_hz"]),
            f"{r['radiation_efficiency']:.3f}", f"{r['gain_up']:.2f}",
            f"{r['beamwidth_xz_deg']:.1f}"])
    return rows


def table_example_hybrid(done: dict, refs: dict, folder) -> list:
    """The filter of microstrip and coplanar lines: the passband, the frequencies without
    reflection, the highest reflection between them and the group delay over the band the page
    names; what the page reports comes first."""
    rows = [["case", "cells", "seconds", "-3 dB band GHz", "no reflection at GHz",
             "highest S11 between dB", "group delay ns"]]
    for label, _ in _of(done, "hybrid_filter"):
        r = done[label]
        if len(rows) == 1:
            page = r["published"]
            rows.append(["page", "n/a", "n/a", "n/a",
                         ", ".join(_ghz(x, 2) for x in page["reflection_zeros_hz"]),
                         f"{page['s11_max_db']:.1f}",
                         " to ".join(f"{x:.2f}" for x in page["group_delay_ns"])])
        between = r["s11_max_between_zeros_db"]
        rows.append(_head(done, label) + [
            _band(r["band_3db_hz"]),
            ", ".join(_ghz(x, 2) for x in r["reflection_zeros_hz"]) or "n/a",
            "n/a" if between is None else f"{between:.1f}",
            " to ".join(f"{x:.2f}" for x in r["group_delay_ns"])])
    return rows


def table_example_coupled(done: dict, refs: dict, folder) -> list:
    """The filter of coupled lines, as published and as its page optimized it: the passband and
    its centre, the reflection at 6 GHz, where the page gives the return loss, the return loss
    over the middle half of the band and the highest transmission."""
    rows = [["case", "cells", "seconds", "-3 dB band GHz", "centre GHz", "S11 at 6 GHz dB",
             "return loss, middle half dB", "highest S21 dB"]]
    seen = set()
    for label, _ in _of(done, "coupled_line_filter"):
        r = done[label]
        design = r["options"].get("design", "published")
        if design not in seen:
            seen.add(design)
            page = r["published"]
            centre = _ghz(page["centre_hz"], 1) if "centre_hz" in page else "n/a"
            rows.append([f"page: {design}", "n/a", "n/a", "n/a", centre,
                         f"{-page['return_loss_db']:.0f}", "n/a", "n/a"])
        rows.append(_head(done, label) + [
            _band(r["band_3db_hz"]), _ghz(r["centre_hz"], 3), f"{r['s11_at_6ghz_db']:.1f}",
            f"{r['return_loss_db']:.1f}", f"{r['s21_max_db']:.2f}"])
    return rows


def table_example_circular(done: dict, refs: dict, folder) -> list:
    """The circularly polarized patch: the dip of the reflection and its highest value over
    the band; towards z, the two frequencies where the axial ratio is lowest, its highest
    value between them, the band where it is below 3 dB and the gain of the right-handed
    part over the band; the direction of the main lobe at the centre. What the page reports
    comes first."""
    def minima(pairs) -> str:
        return ", ".join(f"{_ghz(x, 3)} ({db:.2f})" for x, db in pairs) or "n/a"

    rows = [["case", "cells", "seconds", "S11 dip GHz (dB)", "highest S11 dB",
             "axial ratio lowest at GHz (dB)", "highest between dB", "below 3 dB GHz",
             "right-handed gain dBi", "lobe in xz, yz deg"]]
    for label, _ in _of(done, "circular_patch"):
        r = done[label]
        if len(rows) == 1:
            page = r["published"]
            gains = list(page["gain_db"].values())
            rows.append(["page", "n/a", "n/a",
                         f"{_ghz(page['s11_dip'][0], 2)} ({page['s11_dip'][1]:.1f})",
                         f"{max(page['s11_ends_db']):.1f}", minima(page["axial_ratio_minima"]),
                         f"{page['axial_ratio_hump'][1]:.2f}",
                         _band(page["axial_ratio_below_3db_hz"], 2),
                         f"{min(gains):.2f} to {max(gains):.2f}",
                         f"{page['lobe_xz_deg']:.1f}, {page['lobe_yz_deg']:.1f}"])
        hump = r["axial_ratio_hump"]
        rows.append(_head(done, label) + [
            f"{_ghz(r['resonance_hz'], 3)} ({r['s11_db']:.1f})", f"{r['s11_max_db']:.1f}",
            minima(r["axial_ratio_minima"]), "n/a" if hump is None else f"{hump[1]:.2f}",
            _band(r["axial_ratio_below_3db_hz"]),
            " to ".join(f"{x:.2f}" for x in r["gain_right_range_dbi"]),
            f"{r['lobe_xz_deg']:.1f}, {r['lobe_yz_deg']:.1f}"])
    return rows


def table_example_line(done: dict, refs: dict, folder) -> list:
    """The coplanar line without vias, with its via fence, and as the board that was measured:
    how its conductors and its vias are drawn, the notches of the transmission and its level
    at the frequencies where the plots of the page were read. What the page shows comes first
    for each board; for the measured one also the two curves of the paper, as the page draws
    them."""
    def notches(pairs) -> str:
        return ", ".join(f"{_ghz(x, 2)} ({db:.1f})" for x, db in pairs) or "none"

    def levels(values: dict) -> str:
        return ", ".join(f"{db:.2f} at {key}" for key, db in values.items()) or "n/a"

    rows = [["case", "conductors", "vias", "cells", "seconds", "notches of S21 GHz (dB)",
             "S21 dB at GHz"]]
    seen = set()
    for label, _ in _of(done, "via_fence_line"):
        r = done[label]
        o = r["options"]
        model = o.get("model", "fence")
        if model not in seen:
            seen.add(model)
            page = r["published"]
            shown = {f"page: {model}": page,
                     **{f"paper: {name}": curve for name, curve in page.get("paper", {}).items()}}
            rows += [[name, "copper, 17.78 thick", "none" if model == "open" else "round",
                      "n/a", "n/a", notches(curve.get("notches", [])),
                      levels(curve.get("s21_db", {}))] for name, curve in shown.items()]
        head = _head(done, label)
        rows.append(head[:1] + _line_build(o) + head[1:]
                    + [notches(r["notches"]), levels(r["s21_db"])])
    return rows


def _line_build(options: dict) -> list:
    """How a board of the coplanar line is drawn: its conductors and its vias."""
    metal = "copper" if options.get("conductor", "copper") == "copper" else "perfect"
    vias = ("none" if options.get("model", "fence") == "open" else
            "round, in steps" if options.get("posts") == "round" else "square posts")
    return [f"{metal}, {'17.78 thick' if options.get('thick') else 'sheets'}", vias]


def table_paper(done: dict, folder, measured, simulated, below: float = 30.0) -> list:
    """The board of the coplanar line that was measured, against the two curves of its paper:
    the largest and the root-mean-square difference of S21 in dB up to ``below`` GHz, where the
    side grounds do not resonate yet, taken at the points of the curve of the paper.

    Args:
        measured, simulated: The files of ``examples.PAPER_CURVES``: a line of names, then
            frequency in GHz and S21 in dB.
    """
    paper = {name: np.loadtxt(file, delimiter=",", skiprows=1)
             for name, file in (("measured", measured), ("finite elements", simulated))}

    def apart(ghz, db, name) -> str:
        theirs = paper[name][paper[name][:, 0] <= below]
        d = np.interp(theirs[:, 0], ghz, db) - theirs[:, 1]
        return f"{np.abs(d).max():.2f} / {np.sqrt((d ** 2).mean()):.2f}"

    rows = [["case", "conductors", "vias", "cells",
             f"S21 from the measurement up to {below:g} GHz, largest / rms dB",
             "from the finite elements"],
            ["paper: finite elements", "copper, 17.78 thick", "round", "n/a",
             apart(*paper["finite elements"].T, "measured"), "n/a"]]
    for label, _ in _of(done, "via_fence_line"):
        options = done[label]["options"]
        if options.get("model") != "measured":
            continue
        z = _curves(folder, label)
        mine = z["freq"] / 1e9, cases._db(z["s21"])
        rows.append([label] + _line_build(options) + [f"{done[label]['cells']:,}"]
                    + [apart(*mine, name) for name in paper])
    return rows


def table_same_grid(folder) -> list:
    """The runs that openEMS repeats on OpenEM's grid (``crosscheck.py``): the largest
    difference of the complex S-parameters and of their magnitudes, over the band and over the
    entries of the matrix; the notches and dips of both; the largest difference in directivity."""
    from validation import crosscheck

    folder = pathlib.Path(folder)
    rows = [["case", "cells", "S apart", "magnitudes apart",
             "notch or dip GHz, OpenEM / openEMS", "directivity apart dB"]]
    for label, _, _ in PLAN:
        file = folder / "crosscheck" / f"{label}.json"
        if not file.exists():
            continue
        out = json.loads(file.read_text())
        f, mine = crosscheck._curves(folder / label)
        _, theirs = crosscheck._curves(folder / "openems" / label)
        dips = [f"{name} {_ghz(row['dip_hz'][0])} / {_ghz(row['dip_hz'][1])}"
                for name, row in out["s"].items() if "dip_hz" in row]
        if not dips and mine.shape[1] == 1:      # a reflection that is nowhere above -10 dB
            both = [cases._minimum(f, cases._db(s[:, 0, 0]), f[0], f[-1])[0]
                    for s in (mine, theirs)]
            dips = [f"S11 {_ghz(both[0])} / {_ghz(both[1])}"]
        far = out.get("directivity_dbi", {}).get("difference_db", [])
        rows.append([label, f"{out['cells']['openem']:,}",
                     f"{max(row['max_difference'] for row in out['s'].values()):.4f}",
                     f"{float(np.nanmax(np.abs(np.abs(mine) - np.abs(theirs)))):.4f}",
                     "; ".join(dips) or "n/a",
                     f"{max(abs(d) for d in far):.3f}" if far else "n/a"])
    return rows


TABLES = {"Patch and horn of openEMS": table_resonant,
          "Monopole of openEMS": table_monopole,
          "Notch filter and transition of openEMS": table_lines,
          "Sphere of openEMS": table_sphere,
          "Edge-fed patch of Tidy3D": table_example_patch,
          "Coupled-line filter of Tidy3D": table_example_coupled,
          "Hybrid filter of Tidy3D": table_example_hybrid,
          "Circularly polarized patch of Tidy3D": table_example_circular,
          "Coplanar line with a via fence of Tidy3D": table_example_line}


def show(folder, json_file=None) -> None:
    done, refs = report.results(folder, PLAN), references(folder)
    print(f"{len(done)} of {len(PLAN)} cases and {len(refs)} of {len(tutorials.SCRIPTS)} scripts "
          f"have results in {folder}")
    tables = {title: make(done, refs, folder) for title, make in TABLES.items()}
    tables["The same grids in openEMS"] = table_same_grid(folder)
    for title, rows in tables.items():
        report.print_table(title, rows)
    if json_file:
        pathlib.Path(json_file).write_text(json.dumps(
            {"tables": tables, "results": done,
             "scripts": {which: numbers for which, (numbers, _) in refs.items()}}, indent=1))


def main(argv) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "list":
        for label, case, options in PLAN:
            print(f"{label:28s} {case:10s} {json.dumps(options)}")
        return 0
    if argv[0] == "run":
        run(argv[1], argv[2:])
        return 0
    if argv[0] == "scripts":
        scripts(argv[1], argv[2], argv[3:])
        return 0
    if argv[0] == "show":
        show(argv[1], argv[argv.index("--json") + 1] if "--json" in argv else None)
        return 0
    if argv[0] == "paper":
        report.print_table("The measured coplanar line against the curves of its paper",
                           table_paper(report.results(argv[1], PLAN), *argv[1:4]))
        return 0
    raise SystemExit(f"cannot read the argument {argv[0]!r}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
