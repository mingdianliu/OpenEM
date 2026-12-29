# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The validation cases for lines, circuits and antennas, and the tables made from them.

    python -m validation.report run FOLDER [LABEL-PREFIX ...]    run the cases (needs a GPU)
    python -m validation.report show FOLDER [--json FILE]        the tables, from the results
    python -m validation.report list                             the cases

Every case of :data:`PLAN` is ``(label, case, options)``: one call of :func:`validation.run.run`
that writes ``FOLDER/<label>/result.json``. ``show`` reads those files and leaves out the cases
that have not been run.
"""

from __future__ import annotations

import json
import pathlib
import sys

DUROID = {"thickness": 0.794, "permittivity": 2.2}
FR4 = {"thickness": 1.6, "permittivity": 4.4}
ALUMINA = {"thickness": 0.635, "permittivity": 9.8}
PAIR = {"width": 2.0, "gap": 0.4, **DUROID}                     # two coupled lines on duroid
PAIR_ALUMINA = {"width": 0.4763, "gap": 0.1588, "length": 20.0, **ALUMINA}
COPLANAR = {"width": 1.6, "gap": 0.2, **DUROID}                 # a coplanar line on duroid
OTHER_GAPS = ({**COPLANAR, "width": 2.0, "gap": 0.4}, {**COPLANAR, "width": 1.0, "gap": 0.1})
STRIPLINE = {"width": 1.3, **DUROID}             # 50 ohms between two layers of duroid


def _plan() -> list:
    plan = []

    def add(label, case, **options):
        plan.append((label, case, options))

    # a 50 ohm line from coarse to fine, with and without the edge correction
    for w, h in ((4, 2), (6, 3), (8, 4), (12, 6), (16, 8), (24, 12)):
        for on in (True, False):
            add(f"line_50_w{w}h{h}_{'on' if on else 'off'}", "microstrip", width=2.413, **DUROID,
                cells_w=w, cells_h=h, edge_correction=on)
    # other widths and boards
    for name, width, board, meshes in (
            ("duroid_u0.5", 0.397, DUROID, ((6, 6), (6, 12), (8, 16), (12, 24))),
            ("duroid_u1", 0.794, DUROID, ((6, 6), (8, 8), (12, 12))),
            ("alumina_w0.2", 0.2, ALUMINA, ((6, 9), (6, 18), (8, 24))),
            ("alumina_w0.635", 0.635, ALUMINA, ((6, 6), (8, 8), (12, 12))),
            ("fr4_w1", 1.0, FR4, ((6, 5), (6, 10), (8, 13)))):
        for w, h in meshes:
            add(f"line_{name}_w{w}h{h}", "microstrip", width=width, **board, cells_w=w, cells_h=h)
    for name, width, board in (("duroid_u2", 1.588, DUROID), ("duroid_u5", 3.97, DUROID),
                               ("duroid_u8", 6.352, DUROID), ("fr4_w3.06", 3.06, FR4),
                               ("fr4_w6", 6.0, FR4), ("alumina_w1.5", 1.5, ALUMINA)):
        add(f"line_{name}", "microstrip", width=width, **board)
    add("line_lossy_duroid", "microstrip", width=2.413, **DUROID, loss_tangent=0.01)
    add("line_lossy_fr4", "microstrip", width=3.06, **FR4, loss_tangent=0.02)

    # two coupled lines: the mesh left to the grid, then a number of cells asked for the gap
    for w, h in ((6, 3), (8, 4), (12, 6), (16, 8), (24, 12), (16, 4), (6, 6), (6, 12)):
        add(f"pair_w{w}h{h}", "coupled", **PAIR, cells_w=w, cells_h=h)
    for w, h, g in ((6, 3, 0), (12, 6, 0), (12, 6, 2), (12, 6, 4), (16, 8, 2), (16, 8, 6),
                    (24, 12, 2), (24, 12, 3), (24, 12, 6), (6, 12, 4)):
        add(f"pair_w{w}h{h}_g{g}", "coupled", **PAIR, cells_w=w, cells_h=h, gap_cells=g)
    for w, h in ((6, 4), (6, 6), (6, 8), (8, 12), (12, 16)):
        add(f"pair_alumina_w{w}h{h}", "coupled", **PAIR_ALUMINA, cells_w=w, cells_h=h)
    for gap in (0.2, 0.8, 1.6):
        for w, h in ((6, 3), (12, 6)):
            add(f"pair_gap{gap}_w{w}h{h}", "coupled", **{**PAIR, "gap": gap}, cells_w=w, cells_h=h)
    for w, h in ((6, 3), (8, 4), (12, 6), (16, 8)):
        add(f"pair_short_w{w}h{h}", "coupled", **PAIR, length=12.0, f_min=2.0, f_max=8.0,
            cells_w=w, cells_h=h)

    # a coplanar line over a ground plane, about 50 ohms with each gap
    for w, h in ((6, 3), (8, 4), (12, 6), (24, 12)):
        add(f"coplanar_w{w}h{h}", "coplanar", **COPLANAR, cells_w=w, cells_h=h)
    for line, (w, h) in zip(OTHER_GAPS, ((12, 6), (16, 8))):
        add(f"coplanar_gap{line['gap']}_w{w}h{h}", "coplanar", **line, cells_w=w, cells_h=h)

    # a stripline: with as many cells across each of its two layers as across the strip, and
    # with half as many
    for w, h in ((6, 6), (12, 12), (24, 24), (6, 3), (12, 6), (24, 12)):
        add(f"stripline_w{w}h{h}", "stripline", **STRIPLINE, cells_w=w, cells_h=h)

    # the circuits of Sheen et al. (1990)
    for w, h in ((6, 3), (10, 4), (14, 6)):
        add(f"filter_w{w}h{h}", "sheen_filter", cells_w=w, cells_h=h)
        add(f"coupler_w{w}h{h}", "sheen_coupler", cells_w=w, cells_h=h)
    add("patch_sheen", "sheen_patch")

    # a line through a via to the other side of its ground plane: a square via from coarse to
    # fine, a round one, and a square one that acts as the round one in the static limit (a
    # square post has the radius of 0.59 times its side); then a straight line between the same
    # two ports, for the power balance
    for cell in (0.3, 0.2, 0.1, 0.05, 0.025):
        add(f"via_c{round(1000 * cell):03d}", "via", cell=cell)
    for cell in (0.1, 0.05, 0.025):
        add(f"via_round_c{round(1000 * cell):03d}", "via", cell=cell, round_via=True)
    for cell in (0.1, 0.05, 0.025):
        add(f"via_equal_c{round(1000 * cell):03d}", "via", cell=cell, via=0.508)
    for w, h in ((6, 3), (12, 6)):
        add(f"line_balance_w{w}h{h}", "line_balance", cells_w=w, cells_h=h)

    # radiators
    for name, case in (("dipole", "dipole"), ("monopole", "monopole")):
        add(name, case)
        for cells in (20, 40):
            add(f"{name}_c{cells}", case, cells_per_wavelength=cells)
    add("dipole_w4", "dipole", cells_w=4)
    add("patch_line_fed", "patch_pattern", which="line_fed")
    add("patch_probe", "patch_pattern", which="probe")

    # walls of a real metal, whose loss has a closed form: a rectangular waveguide and a cavity,
    # of copper and of a metal with 24 times its surface resistance, each on two meshes
    for name, sigma in (("copper", 5.8e7), ("poor", 1e5)):
        add(f"guide_{name}", "waveguide_loss", conductivity=sigma)
        add(f"guide_{name}_fine", "waveguide_loss", conductivity=sigma, cells=[48, 24],
            cells_per_wavelength=40)
        add(f"cavity_{name}", "cavity_q", conductivity=sigma)
        add(f"cavity_{name}_fine", "cavity_q", conductivity=sigma, cells=[48, 24, 48])
    # a wall that the grid draws in steps: a cylindrical cavity, from 30 to 120 cells across
    add("round_copper", "round_cavity_q", conductivity=5.8e7)
    for name, across in (("", 30), ("_fine", 60), ("_finer", 120)):
        add(f"round_poor{name}", "round_cavity_q", conductivity=1e5,
            cells=[across, across, 2 * across // 5])
    # both conductors of a coaxial line are round: a rod and a hole, with the current along them
    add("coax_copper", "coax_loss", conductivity=5.8e7)
    add("coax_copper_fine", "coax_loss", conductivity=5.8e7, cells=[72, 32])
    # a section of that line shorted at both ends: its resonance tells the speed of the wave
    add("coax_short", "coax_resonance", conductivity=1e5)
    add("coax_short_fine", "coax_resonance", conductivity=1e5, cells=[72, 32])
    # the TE111 mode of a cavity three times as high: 71 % of its loss is that of the H along
    # the axis on the side wall, where the H of the TM010 mode runs around the axis
    for name, across in (("", 30), ("_fine", 60)):
        add(f"round_te111{name}", "round_cavity_q", conductivity=1e5, mode="te111",
            height=30.0, cells=[across, across, 6 * across // 5])
    # a copper strip over a copper ground plane: the 50 ohm line from coarse to fine and at a
    # low frequency, then a narrow strip and a wide one
    for w, h in ((6, 3), (12, 6), (24, 6), (24, 12)):
        add(f"strip_copper_w{w}h{h}", "microstrip_loss", width=2.413, **DUROID,
            cells_w=w, cells_h=h)
    add("strip_copper_low", "microstrip_loss", width=2.413, **DUROID, cells_w=12, cells_h=6,
        f_min=0.5, f_max=2.5)
    add("strip_copper_u1", "microstrip_loss", width=0.794, **DUROID, cells_w=12, cells_h=12)
    add("strip_copper_u8", "microstrip_loss", width=6.352, **DUROID, cells_w=24, cells_h=6)
    # the same lines with the copper as a foil 35 um thick, whose rims lose as those of the
    # foil; then the 50 ohm line in half and in twice that foil
    for w, h in ((6, 3), (12, 6), (24, 6), (24, 12)):
        add(f"strip_foil_w{w}h{h}", "microstrip_loss", rim=True, width=2.413, **DUROID,
            cells_w=w, cells_h=h)
    add("strip_foil_low", "microstrip_loss", rim=True, width=2.413, **DUROID, cells_w=12,
        cells_h=6, f_min=0.5, f_max=2.5)
    add("strip_foil_u1", "microstrip_loss", rim=True, width=0.794, **DUROID, cells_w=12,
        cells_h=12)
    add("strip_foil_u8", "microstrip_loss", rim=True, width=6.352, **DUROID, cells_w=24,
        cells_h=6)
    for name, foil in (("half", 0.0175), ("twice", 0.07)):
        add(f"strip_foil_{name}", "microstrip_loss", rim=True, foil=foil, width=2.413, **DUROID,
            cells_w=12, cells_h=6)
    # the 50 ohm line with that foil drawn with its thickness: the strip a box 35 um thick with
    # one cell across it, from coarse to fine, and with two cells
    for w, h, cells in ((6, 3, 1), (12, 6, 1), (24, 6, 1), (12, 6, 2)):
        add(f"strip_block_w{w}h{h}" + ("_two" if cells == 2 else ""), "microstrip_loss",
            rim=True, block=cells, width=2.413, **DUROID, cells_w=w, cells_h=h)
    # two coupled lines of that foil, whose rims on the gap face each other: across two to six
    # cells, across one cell (where they keep the loss of their faces alone), and other gaps
    for w, h, g in ((6, 3, None), (12, 6, 2), (12, 6, None), (12, 6, 4), (24, 12, 2),
                    (24, 12, 6)):
        add(f"pair_foil_w{w}h{h}" + ("" if g is None else f"_g{g}"), "coupled_loss", **PAIR,
            cells_w=w, cells_h=h, **({} if g is None else {"gap_cells": g}))
    add("pair_foil_one_cell", "coupled_loss", **PAIR, cells_w=6, cells_h=3, gap_cells=0)
    for gap, w, h, more in ((0.2, 12, 6, {}), (0.2, 24, 12, {"gap_cells": 4}), (0.8, 12, 6, {}),
                            (1.6, 12, 6, {})):
        add(f"pair_foil_gap{gap}_w{w}h{h}", "coupled_loss", **{**PAIR, "gap": gap}, cells_w=w,
            cells_h=h, **more)
    # the coplanar line of that foil: the rims of the strip face those of the two sheets
    for w, h in ((8, 4), (12, 6), (24, 12)):
        add(f"coplanar_foil_w{w}h{h}", "coplanar_loss", **COPLANAR, cells_w=w, cells_h=h)
    for line, (w, h) in zip(OTHER_GAPS, ((12, 6), (16, 8))):
        add(f"coplanar_foil_gap{line['gap']}_w{w}h{h}", "coplanar_loss", **line, cells_w=w,
            cells_h=h)
    # the stripline of that foil, whose strip has the same field on its two faces; of a foil
    # half as thick; and with cells half as long along the line, which halve its dispersion twice
    for w, h in ((6, 6), (12, 12), (24, 24), (12, 6)):
        add(f"stripline_foil_w{w}h{h}", "stripline_loss", **STRIPLINE, cells_w=w, cells_h=h)
    add("stripline_foil_half_w12h12", "stripline_loss", **STRIPLINE, cells_w=12, cells_h=12,
        foil=0.0175)
    add("stripline_foil_w12h12_c40", "stripline_loss", **STRIPLINE, cells_w=12, cells_h=12,
        cells_per_wavelength=40)
    # the loss of a board from 1 to 10 GHz, as the conductivity that is right at the middle of
    # the band and held over the band: what it adds to the attenuation of a line on two boards,
    # and the quality factors of the modes of a resonator that is all board
    add("board_fr4", "board_loss", width=3.06, **FR4, loss_tangent=0.02)
    add("board_duroid", "board_loss", width=2.413, **DUROID, loss_tangent=0.01)
    # a 50 ohm stripline in that FR4, whose wave is a plane wave in the board: 80 mm of it, so
    # that the stretch the attenuation is read from is a quarter of a wavelength at 1 GHz
    add("board_fr4_stripline", "board_loss", line="stripline", width=0.45, thickness=0.5,
        permittivity=4.4, loss_tangent=0.02, cells_w=6, cells_h=6, length=80.0)
    add("board_modes", "board_q", loss_tangent=0.02)
    # the loss of a conductor over a band, with the surface resistance of the middle of the band
    # and with the surface impedance of every frequency: the quality factors of the modes of a
    # strip of air between two plates of metal; then the waveguides, the coaxial line and the
    # line of copper foil of above with the losses held over the band
    add("plates_modes", "plate_q", conductivity=1e5)
    for name, sigma in (("copper", 5.8e7), ("poor", 1e5)):
        add(f"guide_{name}_band", "waveguide_loss", conductivity=sigma, loss="wideband")
    add("coax_copper_band", "coax_loss", conductivity=5.8e7, loss="wideband")
    add("strip_foil_band", "microstrip_loss", rim=True, width=2.413, **DUROID, cells_w=12,
        cells_h=6, loss="wideband")
    return plan


PLAN = _plan()


def run(folder, prefixes=(), plan=None) -> None:
    """Run the cases of ``plan`` (:data:`PLAN` by default) whose label begins with one of
    ``prefixes`` (all of them by default), one after the other."""
    from validation import run as cases

    for label, case, options in plan or PLAN:
        if prefixes and not label.startswith(tuple(prefixes)):
            continue
        result = cases.run(case, str(pathlib.Path(folder) / label), **options)
        print(f"{label}: {result.get('cells')} cells, {result.get('seconds')} s", flush=True)


def results(folder, plan=None) -> dict:
    """``{label: result}`` of the cases of ``plan`` (:data:`PLAN` by default) that have been
    run."""
    out = {}
    for label, _, _ in plan or PLAN:
        path = pathlib.Path(folder) / label / "result.json"
        if path.exists():
            out[label] = json.loads(path.read_text())
    return out


def _pct(x) -> str:
    return "   n/a" if x is None else f"{100 * x:+6.2f}"


def _db3(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def _mesh(r) -> str:
    o = r.get("options", {})
    return f"{o.get('cells_w', 6)} x {o.get('cells_h', 3)}"


def _wide(r) -> bool:
    """Whether a case ran with its losses held over the band (:func:`table_metals` has those)."""
    return r.get("options", {}).get("loss") == "wideband"


def table_lines(done: dict) -> list:
    """Microstrip lines against the closed forms of Hammerstad and Jensen."""
    rows = [("case", "strip x board cells", "Z0 ohm", "closed form", "error %",
             "eps_eff error %", "loss error %", "loss at f_min dB", "closed form dB", "cells")]
    for label, r in done.items():
        if r["case"] != "microstrip":
            continue
        rows.append((label, _mesh(r), f"{r['z0_ohm']:.2f}", f"{r['z0_closed_form_ohm']:.2f}",
                     _pct(r["z0_relative_error"]), _pct(r["eeff_relative_error"]),
                     _pct(r.get("alpha_relative_error_mid_band")),
                     _db3(r.get("loss_low_edge_db")), _db3(r.get("loss_low_edge_closed_form_db")),
                     str(r["cells"])))
    return rows


def table_pairs(done: dict) -> list:
    """Two coupled microstrip lines against a static solution of the cross section, and the
    near-end coupling against the four-port formulas with the static mode values."""
    rows = [("case", "strip x board cells", "Z even %", "Z odd %", "eps even %", "eps odd %",
             "coupling dB", "model dB", "cells")]
    for label, r in done.items():
        if r["case"] != "coupled":
            continue
        e = r["relative_error_to_static"]
        rows.append((label, _mesh(r), _pct(e["z_even"]), _pct(e["z_odd"]), _pct(e["e_even"]),
                     _pct(e["e_odd"]), f"{r['coupling_peak_db']:.2f}",
                     f"{r['coupling_peak_model_db']:.2f}", str(r["cells"])))
    return rows


def table_coplanar(done: dict) -> list:
    """A coplanar line over a ground plane against a static solution of the cross section; the
    closed form of Ghione and Naldi, whose sheets have no end, stands beside it."""
    rows = [("case", "strip x board cells", "strip mm", "gap mm", "cells across it", "Z0 ohm",
             "static", "error %", "eps_eff error %", "closed form ohm",
             "eps_eff from 1 to 10 GHz %", "cells")]
    for label, r in done.items():
        if r["case"] != "coplanar":
            continue
        e = r["relative_error_to_static"]
        rows.append((label, _mesh(r), f"{r['width']:g}", f"{r['gap']:g}", str(r["gap_cells"]),
                     f"{r['z0_ohm']:.2f}", f"{r['static']['z0']:.2f}", _pct(e["z0"]),
                     _pct(e["eeff"]), f"{r['closed_form']['z0']:.2f}",
                     _pct(r["eeff_change_over_the_band"]), str(r["cells"])))
    return rows


def table_striplines(done: dict) -> list:
    """A stripline against a static solution of its cross section, whose two walls join the
    planes, and against the static field on the grid lines of the run, which has the strip as
    the grid holds it; the closed form of Cohn, whose planes have no walls between them, stands
    beside them. The board fills the line: its effective permittivity is that of the board."""
    rows = [("case", "strip x layer cells", "Z0 ohm", "static", "error %",
             "static on the grid of the run", "error to it %", "eps_eff error %",
             "closed form ohm", "eps_eff from 1 to 10 GHz %", "cells")]
    for label, r in done.items():
        if r["case"] != "stripline":
            continue
        e = r["relative_error_to_static"]
        rows.append((label, _mesh(r), f"{r['z0_ohm']:.2f}", f"{r['static']['z0']:.2f}",
                     _pct(e["z0"]), f"{r['z0_static_on_grid_ohm']:.2f}",
                     f"{100.0 * r['relative_error_to_static_on_grid']:+.3f}", _pct(e["eeff"]),
                     f"{r['closed_form_ohm']:.2f}", _pct(r["eeff_change_over_the_band"]),
                     str(r["cells"])))
    return rows


def table_circuits(done: dict) -> list:
    """The filter, the coupler and the patch of Sheen et al. (1990), from coarse to fine."""
    rows = [("case", "strip x board cells", "quantity", "value")]

    def ghz(x):
        return "n/a" if x is None else f"{x / 1e9:.4f} GHz"

    for label, r in done.items():
        if r["case"] == "sheen_filter":
            rows.append((label, _mesh(r), "S21 = -3 dB", ghz(r["s21_minus_3_db_hz"])))
            rows.append((label, _mesh(r), "S21 notch", ghz(r["s21_notch_hz"])))
        elif r["case"] == "sheen_coupler":
            at = r["at_6_5_ghz_db"]
            rows.append((label, _mesh(r), "S11 minimum", ghz(r["s11_minimum_hz"])))
            rows.append((label, _mesh(r), "S31, S41 at 6.5 GHz",
                         f"{at['3']:.2f}, {at['4']:.2f} dB"))
            rows.append((label, _mesh(r), "phase of S31/S41 at 6.5 GHz",
                         f"{r['phase_s31_over_s41_at_6_5_ghz_deg']:.1f} deg"))
        elif r["case"] == "sheen_patch":
            rows.append((label, _mesh(r), "resonance (measured 7.5 GHz)",
                         f"{ghz(r['resonance_hz'])} ({_pct(r['relative_error']).strip()} %)"))
    return rows


def table_antennas(done: dict) -> list:
    """Radiators: the wire antennas against the thin-wire theory, and the two patches."""
    rows = [("case", "resonance GHz", "resistance ohm", "directivity dBi", "theory dBi",
             "efficiency", "cells")]
    for label, r in done.items():
        if r["case"] in ("dipole", "monopole"):
            mid = len(r["far_field_hz"]) // 2
            rows.append((label, f"{r['resonance_hz'] / 1e9:.4f}",
                         f"{r['resistance_at_resonance_ohm']:.2f}",
                         f"{r['directivity_dbi'][mid]:.3f}", f"{r['directivity_theory_dbi'][mid]:.3f}",
                         f"{r['radiation_efficiency'][mid]:.4f}", str(r["cells"])))
        elif r["case"] == "patch_pattern":
            far = r["far_field"][0]
            rows.append((label, f"{r['resonance_hz'] / 1e9:.4f}", "",
                         f"{far['directivity_dbi']:.3f}", "",
                         f"{far.get('radiation_efficiency', float('nan')):.4f}", str(r["cells"])))
    return rows


def table_balance(done: dict) -> list:
    """Where the power goes that the ports of a lossless model do not get back, as shares of
    the power available from the source: lost by the ports, out through a box around the
    model, taken by the port sheets beyond their voltage."""
    rows = [("case", "at 5 GHz: lost, box, sheets %", "at 10 GHz", "at 20 GHz",
             "left of the balance %", "without the sheets %")]

    def three(r, g):
        return ", ".join(f"{100 * r[key][g]:.2f}"
                         for key in ("power_lost", "power_through_box", "power_in_port_sheets"))

    for label, r in done.items():
        if r["case"] in ("via", "line_balance"):
            rows.append((label, three(r, "5"), three(r, "10"), three(r, "20"),
                         f"{100 * r['balance']:.2f}", f"{100 * r['balance_without_sheets']:.2f}"))
    return rows


def table_via(done: dict, folder) -> list:
    """The line through a via: the S-parameters on every mesh, and their largest difference
    over the band to the finest mesh of the same via and to the square via of equal radius
    (from the curve files)."""
    import numpy as np

    rows = [("case", "cells", "S11 dB at 5, 10, 20 GHz", "S21 dB at 5, 10, 20 GHz",
             "to the finest: S11", "S21", "to the equal square: S11", "S21")]
    vias = {label: r for label, r in done.items() if r["case"] == "via"}

    def kind(r):
        o = r["options"]
        return (bool(o.get("round_via")), o.get("via", 0.6))

    def difference(a, b):
        if b is None or a == b:
            return "", ""
        s = [np.load(pathlib.Path(folder) / label / "curves.npz")["s"] for label in (a, b)]
        return tuple(f"{np.max(np.abs(s[0][:, n, 0] - s[1][:, n, 0])):.4f}" for n in (0, 1))

    def finest_of(which):
        same = [label for label, r in vias.items() if kind(r) == which]
        return min(same, key=lambda label: vias[label]["options"]["cell"]) if same else None

    equal = finest_of((False, 0.508))
    for label, r in vias.items():
        finest = finest_of(kind(r))
        rows.append((label, str(r["cells"]),
                     ", ".join(f"{r['s11_db'][g]:.2f}" for g in ("5", "10", "20")),
                     ", ".join(f"{r['s21_db'][g]:.3f}" for g in ("5", "10", "20")),
                     *difference(label, finest),
                     *difference(label, equal if kind(r)[0] else None)))
    return rows


def table_walls(done: dict) -> list:
    """Walls of a real metal: the attenuation of a rectangular waveguide at the ends and the
    middle of its band and the quality factor of a cavity, against their closed forms."""
    rows = [("case", "S/m", "cells",
             "attenuation at the low end, the middle and the high end of the band in Np/m, or Q",
             "closed form", "error %", "largest in the band, without its sign, %",
             "resonance to the closed form %")]

    def three(numbers, form) -> str:
        return ", ".join(form(numbers[at]) for at in ("low", "mid", "high"))

    for label, r in done.items():
        if _wide(r):
            continue
        if r["case"] in ("waveguide_loss", "coax_loss"):
            rows.append((label, f"{r['conductivity']:.3g}", str(r["cells"]),
                         three(r["alpha_np_per_m"], "{:.5f}".format),
                         three(r["alpha_closed_form_np_per_m"], "{:.5f}".format),
                         three(r["alpha_relative_error"], lambda x: _pct(x).strip()),
                         f"{100.0 * r['alpha_relative_error_max']:.2f}", ""))
        elif r["case"] in ("cavity_q", "round_cavity_q", "coax_resonance"):
            shift = r["resonance_hz"] / r["resonance_closed_form_hz"] - 1.0
            rows.append((label, f"{r['conductivity']:.3g}", str(r["cells"]), f"{r['q']:.1f}",
                         f"{r['q_closed_form']:.1f}", _pct(r["q_relative_error"]).strip(), "",
                         _pct(shift).strip()))
    return rows


def table_strip(done: dict) -> list:
    """A strip and a ground plane of a real metal: the conductor attenuation with both of the
    metal, with the strip alone and with the ground plane alone, and how far each is from the
    loss integral of the static field: of the same strip without thickness on the same lines,
    and of a strip with the thickness of the foil."""
    rows = [("case", "strip x board cells", "foil of the model um",
             "both, strip, ground in Np/m",
             "to the same rule on the static field %", "to a strip with thickness %",
             "Hammerstad and Jensen Np/m")]
    for label, r in done.items():
        if r["case"] == "microstrip_loss" and not _wide(r):
            def three(numbers, form) -> str:
                return ", ".join(form(numbers[part]) for part in ("both", "strip", "ground"))

            foil = f"{1e3 * r['foil_mm']:g}" if r.get("rim") else "none"
            if r["options"].get("block"):
                foil += ", as a box"
            rows.append((label, _mesh(r), foil,
                         three(r["alpha_np_per_m"], "{:.4f}".format),
                         three(r["over_same_rule"], lambda x: _pct(x - 1).strip()),
                         three(r["over_thick_strip"], lambda x: _pct(x - 1).strip()),
                         f"{r['alpha_closed_form_np_per_m']:.4f}"))
    return rows


def table_pair_loss(done: dict) -> list:
    """Two coupled lines of a foil: the conductor attenuation of the even and of the odd mode
    with the strips and the ground plane of the metal, and how far the whole, the strips and
    the ground plane are from the loss integral of the static field of that mode: of the same
    strips without thickness on the same lines, with the rims of the solver, and of two strips
    with the thickness of the foil. The last columns are the first reference over the second:
    the loss of the strips, and the impedance of the mode without the board."""
    rows = [("case", "strip x board cells", "gap mm", "cells across it", "mode",
             "all conductors Np/m", "to the same rule on the static field %: all, strips, ground",
             "to strips with thickness %: all, strips, ground",
             "the rule to strips with thickness %: strips", "impedance in air %")]
    for label, r in done.items():
        if r["case"] != "coupled_loss":
            continue
        air = r["impedance_in_air_ohm"]
        for mode in ("even", "odd"):
            def three(numbers) -> str:
                return ", ".join(_pct(numbers[mode][part] - 1).strip()
                                 for part in ("both", "strip", "ground"))

            rows.append((label, _mesh(r), f"{r['gap']:g}", str(r["gap_cells"]), mode,
                         f"{r['alpha_np_per_m'][mode]['both']:.4f}", three(r["over_same_rule"]),
                         three(r["over_thick_strips"]),
                         _pct(r["same_rule_over_thick_strips"][mode]["strip"] - 1).strip(),
                         _pct(air["same_rule"][mode] / air["thick_strips"][mode] - 1).strip()))
    return rows


def table_coplanar_loss(done: dict) -> list:
    """A coplanar line of a foil over a ground plane: its conductor attenuation with the strip,
    the two sheets and the ground plane of the metal, and how far the whole and each of the
    three are from the loss integral of the static field: of strip and sheets without thickness
    on the same lines, with the rims of the solver, and of a strip and sheets with the
    thickness of the foil. The last column is the impedance without the board of the first
    reference over that of the second."""
    parts = ("all", "strip", "sheets", "ground")
    rows = [("case", "strip x board cells", "gap mm", "cells across it", "Z0 ohm",
             "all conductors Np/m", "strip, sheets, ground Np/m",
             "to the same rule on the static field %: all, strip, sheets, ground",
             "to a strip and sheets with thickness %: all, strip, sheets, ground",
             "the rule to those with thickness %: strip, sheets", "impedance in air %")]
    for label, r in done.items():
        if r["case"] != "coplanar_loss":
            continue

        def over(numbers, which=parts) -> str:
            return ", ".join(_pct(numbers[part] - 1).strip() for part in which)

        alpha, air = r["alpha_np_per_m"], r["impedance_in_air_ohm"]
        rows.append((label, _mesh(r), f"{r['gap']:g}", str(r["gap_cells"]),
                     f"{r['z0_ohm']:.2f}", f"{alpha['all']:.4f}",
                     ", ".join(f"{alpha[part]:.4f}" for part in parts[1:]),
                     over(r["over_same_rule"]), over(r["over_thick_strip"]),
                     over(r["same_rule_over_thick_strip"], ("strip", "sheets")),
                     _pct(air["same_rule"] / air["thick_strip"] - 1).strip()))
    return rows


def table_stripline_loss(done: dict) -> list:
    """A stripline of a foil: its conductor attenuation with the strip and the two planes of
    the metal, and how far the whole and each of the two are from the loss integral of the
    static field: of a strip without thickness on the same lines, with the rims of the solver,
    and of a strip with the thickness of the foil. The thickness of the strip lowers the
    impedance of the line; the last column is the attenuation of the run over that of the line
    with the thick strip, each with its own impedance."""
    parts = ("all", "strip", "planes")
    rows = [("case", "strip x layer cells", "foil um", "Z0 ohm", "all conductors Np/m",
             "strip, planes Np/m", "to the same rule on the static field %: all, strip, planes",
             "to a strip with thickness %: all, strip, planes",
             "the rule to the strip with thickness %: strip", "Z0 with the thick strip ohm",
             "attenuation to that of the line with the thick strip %")]
    for label, r in done.items():
        if r["case"] != "stripline_loss":
            continue

        def over(numbers, which=parts) -> str:
            return ", ".join(_pct(numbers[part] - 1).strip() for part in which)

        alpha = r["alpha_np_per_m"]
        rows.append((label, _mesh(r), f"{1000 * r['foil_mm']:g}", f"{r['z0_ohm']:.2f}",
                     f"{alpha['all']:.4f}", ", ".join(f"{alpha[part]:.4f}" for part in parts[1:]),
                     over(r["over_same_rule"]), over(r["over_thick_strip"]),
                     over(r["same_rule_over_thick_strip"], ("strip",)),
                     f"{r['z0_thick_strip_ohm']:.2f}",
                     _pct(r["over_thick_strip_line"] - 1).strip()))
    return rows


def table_boards(done: dict) -> list:
    """The loss of a board over a band, as the conductivity that is right at the middle of the
    band and held over the band: the attenuation it adds to a line, or the quality factors of
    the modes of a resonator of board, against the closed form of each of the two models, and
    over what a board gives whose loss tangent does not change."""
    rows = [("case", "loss", "cells",
             "attenuation at the low end, the middle and the high end of the band in Np/m, or "
             "the quality factor of the lowest, the middle and the highest mode",
             "closed form of the model", "error %", "largest in the band, without its sign, %",
             "over a loss tangent that does not change")]

    def three(numbers, form) -> str:
        return ", ".join(form(v) for v in numbers)

    for label, r in done.items():
        for model in ("narrowband", "wideband"):
            if r["case"] == "board_loss":
                m = r[model]
                rows.append((label, model, str(r["cells"]),
                             three(m["alpha_np_per_m"], "{:.4f}".format),
                             three(m["alpha_closed_form_np_per_m"], "{:.4f}".format),
                             three(m["alpha_relative_error"], lambda x: _pct(x).strip()),
                             f"{100.0 * m['alpha_relative_error_max']:.2f}",
                             three(m["over_constant_tangent"], "{:.3f}".format)))
            elif r["case"] == "board_q":
                m = r[model]
                pick = (0, len(m["q"]) // 2, -1)
                q, form = ([m[key][n] for n in pick] for key in ("q", "q_closed_form"))
                rows.append((label, model, str(m["cells"]), three(q, "{:.2f}".format),
                             three(form, "{:.2f}".format),
                             three([a / b - 1.0 for a, b in zip(q, form)],
                                   lambda x: _pct(x).strip()),
                             f"{100.0 * m['q_relative_error_max']:.2f}",
                             three([v * r["loss_tangent"] for v in q], "{:.3f}".format)))
    return rows


def table_metals(done: dict) -> list:
    """The loss of a conductor over a band, with the surface resistance of the middle of the
    band and with the surface impedance over the band: the quality factors of the modes of a
    strip of air between two plates, the attenuation of a waveguide and of a coaxial line, and
    the conductor attenuation of a line of copper foil. Each stands against the closed form of
    its model (for the line: the rule of the static field), and over what the metal itself
    gives, whose surface resistance grows as the square root of the frequency. A case that ran
    with the resistance of the middle of the band is listed before the same case over the
    band. For the line both models are also off where the static field is no longer the field
    of the line, at the high end of the band; frequency by frequency the two differ by the
    square root alone, within ``over_narrowband_error_max`` of the result."""
    rows = [("case", "loss", "cells",
             "attenuation at the low end, the middle and the high end of the band in Np/m, or "
             "the quality factor of the lowest, the middle and the highest mode",
             "closed form of the model", "error %", "largest in the band, without its sign, %",
             "over a resistance that follows the frequency")]
    ends = ("low", "mid", "high")

    def three(numbers, form) -> str:
        return ", ".join(form(v) for v in numbers)

    def guide(label, r, model) -> tuple:
        error = [r["alpha_relative_error"][at] for at in ends]
        stay = [r["constant_resistance_error"][at] for at in ends]
        return (label, model, str(r["cells"]),
                three([r["alpha_np_per_m"][at] for at in ends], "{:.5f}".format),
                three([r["alpha_closed_form_np_per_m"][at] for at in ends], "{:.5f}".format),
                three(error, lambda x: _pct(x).strip()),
                f"{100.0 * r['alpha_relative_error_max']:.2f}",
                three([(1.0 + e) * (1.0 + c) for e, c in zip(error, stay)], "{:.3f}".format))

    for label, r in done.items():
        if r["case"] == "plate_q":
            for model in ("narrowband", "wideband"):
                m = r[model]
                pick = (0, len(m["q"]) // 2, -1)
                q, form, metal = ([table[key][n] for n in pick] for table, key in (
                    (m, "q"), (m, "q_closed_form"), (r["wideband"], "q_closed_form")))
                rows.append((label, model, str(m["cells"]), three(q, "{:.2f}".format),
                             three(form, "{:.2f}".format),
                             three([a / b - 1.0 for a, b in zip(q, form)],
                                   lambda x: _pct(x).strip()),
                             f"{100.0 * m['q_relative_error_max']:.2f}",
                             three([a / b for a, b in zip(q, metal)], "{:.3f}".format)))
        elif r["case"] in ("waveguide_loss", "coax_loss") and _wide(r):
            twin = done.get(label.removesuffix("_band"))
            if twin is not None and not _wide(twin):
                rows.append(guide(label.removesuffix("_band"), twin, "narrowband"))
            rows.append(guide(label, r, "wideband"))
        elif r["case"] == "microstrip_loss" and _wide(r):
            for part in ("both", "strip", "ground"):
                grow = [1.0 + r["band"]["constant_resistance_error"][at] for at in ends]
                for model, band, stay in (("narrowband", r["band"]["narrowband"], grow),
                                          ("wideband", r["band"], (1.0, 1.0, 1.0))):
                    alpha, over = ([band[key][part][at] for at in ends]
                                   for key in ("alpha_np_per_m", "over_same_rule"))
                    rows.append((f"{label}, {part}", model, str(r["cells"]),
                                 three(alpha, "{:.4f}".format),
                                 three([a / b for a, b in zip(alpha, over)], "{:.4f}".format),
                                 three([v - 1.0 for v in over], lambda x: _pct(x).strip()),
                                 f"{100.0 * band['over_same_rule_error_max'][part]:.2f}",
                                 three([v * g for v, g in zip(over, stay)], "{:.3f}".format)))
    return rows


TABLES = {"Microstrip lines": table_lines, "Coupled lines": table_pairs,
          "Coplanar lines": table_coplanar, "Striplines": table_striplines,
          "Circuits": table_circuits, "Power balance": table_balance,
          "Antennas": table_antennas, "Walls of a real metal": table_walls,
          "A strip of a real metal": table_strip,
          "Two coupled lines of a foil": table_pair_loss,
          "A coplanar line of a foil": table_coplanar_loss,
          "A stripline of a foil": table_stripline_loss,
          "The loss of a board over a band": table_boards,
          "The loss of a conductor over a band": table_metals}


def print_table(title: str, rows: list) -> None:
    widths = [max(len(row[k]) for row in rows) for k in range(len(rows[0]))]
    print(f"\n{title}")
    for row in rows:
        print("  " + "  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip())


def show(folder, json_file=None) -> None:
    done = results(folder)
    print(f"{len(done)} of {len(PLAN)} cases have results in {folder}")
    made = {title: make(done) for title, make in TABLES.items()}
    made["Line through a via"] = table_via(done, folder)
    tables = {}
    for title, rows in made.items():
        tables[title] = rows
        print_table(title, rows)
    if json_file:
        pathlib.Path(json_file).write_text(json.dumps({"tables": tables, "results": done}, indent=1))


def main(argv) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "list":
        for label, case, options in PLAN:
            print(f"{label:28s} {case:14s} {json.dumps(options)}")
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
