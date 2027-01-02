# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Run the validation cases.

    python -m validation.run <case> [--out FOLDER] [name=value ...]
    python -m validation.run --list

Every case writes ``result.json`` (the numbers that are compared with a reference) and
``curves.npz`` (the curves behind them) into its folder and returns the content of the former.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time

import numpy as np

from validation import arrays, boards, circuits, commercial, conductors, lines, periodic

C0 = 299_792_458.0


def describe(case: str, **options) -> dict:
    """The description a case simulates: the model itself, without the monitors that a case adds
    for its own measurement. The option ``loss`` is the entry of that name of the description
    ("wideband": the losses hold over the whole band). The option ``end`` is the field energy, over
    its peak, at which the run may end, where the usual one leaves too much; a model that asks for less
    keeps what it asks for."""
    o = dict(options)
    loss, end = o.pop("loss", None), o.pop("end", None)
    description = _describe(case, o)
    if end is not None:
        run = description.get("run", {})
        description = {**description, "run": {**run, "shutoff": min(end, run.get("shutoff", end))}}
    return description if loss is None else {**description, "loss": loss}


#: Where the runs of a line end whose small attenuation is the difference of two runs: they take their
#: whole time. What still rings at the end of a run moves its attenuation by as much as the metal causes,
#: and that drops out only when both runs end at the same step. Ended at 1e-10 of the energy, which the
#: two reach at different checks, a ground plane had 1 % of noise over frequency in its part of the loss;
#: over the whole time it has .02 %.
SETTLED = 0.0


def _describe(case: str, o: dict) -> dict:
    from openem import antennas
    from validation import radiators

    if case in periodic.DESCRIPTIONS:
        return periodic.DESCRIPTIONS[case](**o)
    if case == "sheen_filter":
        return circuits.lowpass_filter(**o)
    if case == "sheen_coupler":
        return circuits.branch_coupler(**o)
    if case == "sheen_patch":
        description = antennas.line_fed_patch()
        description["mesh"].update(o.get("mesh", {}))
        return description
    if case == "microstrip":
        return circuits.microstrip_line(o.pop("width", 2.413), o.pop("thickness", 0.794),
                                        o.pop("permittivity", 2.2), **o)
    if case == "coupled":
        return circuits.coupled_microstrip(o.pop("width", 2.0), o.pop("gap", 0.4),
                                           o.pop("thickness", 0.794), o.pop("permittivity", 2.2),
                                           **o)
    if case == "coplanar":
        return circuits.coplanar_line(o.pop("width", 1.6), o.pop("gap", 0.2),
                                      o.pop("thickness", 0.794), o.pop("permittivity", 2.2), **o)
    if case == "stripline":
        return circuits.stripline(o.pop("width", 1.3), o.pop("thickness", 0.794),
                                  o.pop("permittivity", 2.2), **o)
    if case == "via":
        return circuits.via_transition(**o)
    if case == "dipole":
        return radiators.strip_dipole(**o)
    if case == "monopole":
        return radiators.strip_monopole(**o)
    if case == "patch_pattern":
        if o.pop("which", "line_fed") == "line_fed":
            description, guess = antennas.line_fed_patch(), 7.5
        else:
            description = antennas.patch_antenna(2.45e9, 4.4, 1.6e-3, o.pop("loss_tangent", 0.0),
                                                 50.0)["description"]
            guess = 2.45
        description = json.loads(json.dumps(description))
        description.setdefault("monitors", []).append(
            {"name": "pattern", "type": "far_field", "frequencies": o.pop("frequencies", [guess])})
        return description
    if case == "patch_array":
        return arrays.patch_array(**o)
    if case == "tutorial":
        from validation import tutorials
        return getattr(tutorials, o.pop("which", "patch"))(**o)
    if case == "example":
        from validation import examples
        return getattr(examples, o.pop("which", "edge_fed_patch"))(**o)
    if case == "commercial":
        return commercial.describe(**o)
    if case == "waveguide_loss":
        return conductors.waveguide(o.pop("conductivity", 5.8e7), **o)
    if case == "coax_loss":
        return conductors.coax(o.pop("conductivity", 5.8e7), **o)
    if case == "coax_resonance":
        return conductors.coax_section(o.pop("conductivity", 1e5), **o)
    if case == "cavity_q":
        return conductors.cavity(o.pop("conductivity", 5.8e7), **o)
    if case == "round_cavity_q":
        return conductors.round_cavity(o.pop("conductivity", 1e5), **o)
    raise KeyError(f"no such case: {case}")


def solve(description: dict, folder, monitors=(), verbose: bool = False):
    """Build a description, add monitors of the caller's own, and run it once per driven port. With
    ``verbose`` the run says how far off it may be because it ended.

    Returns:
        ``(built, data, seconds)`` with ``data`` an :class:`openem.rf.PortData`.
    """
    from openem import rf
    from openem import spec as sp
    from openem.nb import backend

    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    built = sp.build(description)
    sim = built.sim
    if monitors:
        sim = sim.updated_copy(monitors=list(sim.monitors) + list(monitors))
    backend.WORK_DIR = folder / "work"
    t0 = time.time()
    data = rf.solve(sim, built.ports, built.freqs, drive=built.drive, task_name="port",
                    verbose=verbose)
    return built, data, time.time() - t0


def fields(description: dict, folder, monitors=()):
    """Build a description that has no ports, add monitors of the caller's own, and run it.

    Returns:
        ``(built, data, seconds)`` with ``data`` what the monitors recorded.
    """
    from openem import spec as sp
    from openem.nb import backend

    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    built = sp.build(description)
    sim = built.sim
    if monitors:
        sim = sim.updated_copy(monitors=list(sim.monitors) + list(monitors))
    backend.WORK_DIR = folder / "work"
    t0 = time.time()
    data = backend.run(sim, task_name="run", verbose=False)
    return built, data, time.time() - t0


def _sheet_monitors(description: dict) -> list:
    """One monitor per port of a description that records the field on the cells of the port,
    at the frequencies of its flux box (for :func:`_balance`)."""
    from openem import em
    from openem import spec as sp

    k = sp.LENGTH[description["unit"]]
    scale = sp.FREQUENCY[description["frequency"]["unit"]]
    freqs = [g * scale for g in description["monitors"][0]["frequencies"]]
    return [em.FieldMonitor(center=tuple(c * k for c in p["center"]),
                            size=tuple(1.25 * s * k for s in p["size"]), freqs=freqs,
                            fields=["E" + p["voltage_axis"]], colocate=False,
                            name="sheet_" + p["name"])
            for p in description["ports"]]


def _balance(description: dict, built, data, driven: str = "1") -> dict:
    """Where the power goes that the ports of a lossless model do not get back.

    The flux monitors ``box_*`` of the description close a box around the model, and the run
    has the monitors of :func:`_sheet_monitors`.

    A port is a sheet of resistance, and its S-parameters take the voltage averaged over that
    sheet. Where the field on the sheet is not uniform, the sheet takes more power than this
    voltage accounts for: ``r |V|^2 / 2R``, with ``r`` the variance of the field over the sheet
    divided by the square of its mean.

    Returns:
        ``freq``, the frequencies of the box, and as shares of the power available from the
        source: ``lost``, what the ports do not get back (1 minus the sum of ``|S|^2``);
        ``leaves``, what goes out through the box; ``sheets``, per port, what its sheet takes
        beyond its voltage. ``voltage`` is the largest relative difference between the sheet
        voltages taken from the field and those the S-parameters give.
    """
    from openem import ports as ports_core
    from openem.scene import boundaries

    fields = data.sim_data[driven]
    faces = [m["name"] for m in description["monitors"] if m["name"].startswith("box_")]
    freq = np.asarray(fields[faces[0]].flux.f.values, dtype=float)
    leaves = sum((1.0 if name.endswith("1") else -1.0)
                 * np.asarray(fields[name].flux.values, dtype=float).ravel() for name in faces)
    leaves = leaves / data.power_available(driven)
    at = [int(np.argmin(np.abs(data.freqs - g))) for g in freq]
    grid = boundaries.build_grid(built.sim)
    ohms = {p.name: float(p.impedance) for p in built.ports}
    lost, sheets, mismatch = np.ones(freq.size), {}, 0.0
    for port in built.ports:
        s = data.s_param(port.name, driven)[at]
        lost -= np.abs(s) ** 2
        # twice the sheet voltage for 1 V of source, in the unit of the square root of power
        wave = 1.0 + s if port.name == driven else s
        cells = ports_core.locate(grid, port)
        e = getattr(fields["sheet_" + port.name], "E" + "xyz"[cells.axis])
        for d, letter in enumerate("xyz"):
            axis = grid.axes[d]
            where = np.asarray(axis.centers if d == cells.axis else axis.edges)
            where = where[cells.lo[d]:cells.lo[d] + cells.n[d]] * 1e6      # m -> um
            e = e.sel({letter: where}, method="nearest")
            if np.max(np.abs(e.coords[letter].values - where)) > 1e-3 * np.min(axis.dl) * 1e6:
                raise ValueError(f"the monitor of port {port.name!r} does not hold its cells")
        e = np.asarray(e.transpose("x", "y", "z", "f").values)
        shape = [-1 if d == cells.axis else 1 for d in range(3)]
        weight = (cells.frac * cells.dl.reshape(shape))[..., None]
        volt = np.sum(weight * e, axis=(0, 1, 2)) * 1e6                    # V/um * m -> V
        square = cells.height * np.sum(weight * np.abs(e) ** 2, axis=(0, 1, 2)) * 1e12
        sheets[port.name] = (square / np.abs(volt) ** 2 - 1.0) * np.abs(wave) ** 2
        expected = 0.5 * np.abs(wave) * np.sqrt(ohms[port.name] / ohms[driven])
        mismatch = max(mismatch, float(np.max(np.abs(np.abs(volt) / expected - 1.0))))
    return {"freq": freq, "lost": lost, "leaves": leaves, "sheets": sheets, "voltage": mismatch}


def _balance_result(balance: dict) -> tuple[dict, dict]:
    """The numbers of :func:`_balance` for a result file, and its curves."""
    sheets = sum(balance["sheets"].values())
    names = {f"{g / 1e9:g}": n for n, g in enumerate(balance["freq"])}
    at = {g: names[g] for g in ("2", "5", "10", "15", "20") if g in names}
    numbers = {
        "power_lost": {g: float(balance["lost"][n]) for g, n in at.items()},
        "power_through_box": {g: float(balance["leaves"][n]) for g, n in at.items()},
        "power_in_port_sheets": {g: float(sheets[n]) for g, n in at.items()},
        # what is left of the balance, the largest over the frequencies of the box
        "balance": float(np.max(np.abs(balance["leaves"] - (balance["lost"] - sheets)))),
        "balance_without_sheets": float(np.max(np.abs(balance["leaves"] - balance["lost"]))),
        "sheet_voltage_check": balance["voltage"],
    }
    curves = {"box_freq": balance["freq"], "box_lost": balance["lost"],
              "box_leaves": balance["leaves"],
              **{f"box_sheet_{name}": v for name, v in balance["sheets"].items()}}
    return numbers, curves


def _db(s) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(s), 1e-15))


def _grid(built) -> dict:
    n = [int(v) for v in built.sim.grid.num_cells]
    return {"cells": int(np.prod(n)), "grid": n, "time_steps": int(built.sim.num_time_steps)}


def _crossing(f, y, level: float, rising: bool = False) -> float | None:
    """The first frequency at which ``y`` passes ``level`` (falling through it by default)."""
    d = (y - level) if rising else (level - y)
    k = np.where((d[:-1] < 0) & (d[1:] >= 0))[0]
    if not k.size:
        return None
    k = int(k[0])
    return float(f[k] + (f[k + 1] - f[k]) * (-d[k]) / (d[k + 1] - d[k]))


def _minimum(f, y, lo: float, hi: float) -> tuple[float, float]:
    """Frequency and value of the minimum of ``y`` between ``lo`` and ``hi``, refined by a
    parabola through the three points around it."""
    pick = np.where((f >= lo) & (f <= hi))[0]
    k = int(pick[np.argmin(y[pick])])
    if 0 < k < f.size - 1:
        a, b, c = y[k - 1], y[k], y[k + 1]
        den = a - 2 * b + c
        if den > 0:
            shift = 0.5 * (a - c) / den
            return float(f[k] + shift * (f[k + 1] - f[k])), float(b - 0.25 * (a - c) * shift)
    return float(f[k]), float(y[k])


def _save(out, result: dict, **curves) -> dict:
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "curves.npz", **curves)
    (out / "result.json").write_text(json.dumps(result, indent=1))
    return result


def sheen_filter(out, **options) -> dict:
    """The low-pass filter of Sheen et al. (1990)."""
    built, data, seconds = solve(describe("sheen_filter", **options), out)
    f = data.freqs
    s11, s21 = _db(data.s_param("1", "1")), _db(data.s_param("2", "1"))
    s12 = _db(data.s_param("1", "2"))
    notch = _minimum(f, s21, 4e9, 9e9)
    result = {
        "case": "sheen_filter", "options": options, **_grid(built), "seconds": round(seconds, 2),
        "s21_minus_3_db_hz": _crossing(f, s21, -3.0),
        "s21_minus_10_db_hz": _crossing(f, s21, -10.0),
        "s21_notch_hz": notch[0], "s21_notch_db": notch[1],
        "s11_first_dip_hz": _minimum(f, s11, 1e9, 5e9)[0],
        "reciprocity_db": float(np.max(np.abs(s21 - s12)[(s21 > -30)])),
        "truncation": {k: float(v) for k, v in data.truncation.items()},
    }
    return _save(out, result, freq=f, s=data.s)


def sheen_coupler(out, **options) -> dict:
    """The branch-line coupler of Sheen et al. (1990)."""
    built, data, seconds = solve(describe("sheen_coupler", **options), out)
    f = data.freqs
    s = {n: data.s_param(n, "1") for n in "1234"}
    db = {n: _db(v) for n, v in s.items()}
    k65 = int(np.argmin(np.abs(f - 6.5e9)))
    match = _minimum(f, db["1"], 5e9, 8e9)
    isolation = _minimum(f, db["2"], 5e9, 8e9)
    balance = np.abs(db["3"] - db["4"])
    band = np.where((f > 5e9) & (f < 8e9))[0]
    k_bal = int(band[np.argmin(balance[band])])
    phase = np.degrees(np.angle(s["3"] / s["4"]))
    result = {
        "case": "sheen_coupler", "options": options, **_grid(built), "seconds": round(seconds, 2),
        "at_6_5_ghz_db": {n: float(db[n][k65]) for n in "1234"},
        "s11_minimum_hz": match[0], "s11_minimum_db": match[1],
        "s21_minimum_hz": isolation[0], "s21_minimum_db": isolation[1],
        "equal_split_hz": float(f[k_bal]),
        "equal_split_db": float(0.5 * (db["3"][k_bal] + db["4"][k_bal])),
        "phase_s31_over_s41_at_6_5_ghz_deg": float(phase[k65]),
        "power_sum_at_6_5_ghz": float(sum(abs(s[n][k65]) ** 2 for n in "1234")),
        "truncation": {k: float(v) for k, v in data.truncation.items()},
    }
    return _save(out, result, freq=f, s=data.s)


def via(out, **options) -> dict:
    """A microstrip line through a via to the other side of its ground plane: the S-parameters
    and the power balance."""
    description = describe("via", **options)
    built, data, seconds = solve(description, out, monitors=_sheet_monitors(description))
    f = data.freqs
    s11, s21 = data.s_param("1", "1"), data.s_param("2", "1")
    at = {str(g): int(np.argmin(np.abs(f - g * 1e9))) for g in (2, 5, 10, 15, 20)}
    numbers, curves = _balance_result(_balance(description, built, data))
    result = {
        "case": "via", "options": options, **_grid(built), "seconds": round(seconds, 2),
        "s11_db": {g: float(_db(s11)[k]) for g, k in at.items()},
        "s21_db": {g: float(_db(s21)[k]) for g, k in at.items()},
        **numbers,
        "truncation": {k: float(v) for k, v in data.truncation.items()},
    }
    return _save(out, result, freq=f, s=data.s, **curves)


def line_balance(out, **options) -> dict:
    """The power balance of a straight 50 ohm line between the two ports of the via case."""
    options = {"length": 30.0, "f_max": 20.0, "points": 191, **options}
    description = describe("microstrip", box=True, **options)
    built, data, seconds = solve(description, out, monitors=_sheet_monitors(description))
    numbers, curves = _balance_result(_balance(description, built, data))
    result = {"case": "line_balance", "options": options, **_grid(built),
              "seconds": round(seconds, 2), **numbers,
              "truncation": {k: float(v) for k, v in data.truncation.items()}}
    return _save(out, result, freq=data.freqs, s=data.s, **curves)


def sheen_patch(out, **options) -> dict:
    """The line-fed patch antenna of Sheen et al. (1990); the measured resonance is 7.5 GHz."""
    built, data, seconds = solve(describe("sheen_patch", **options), out)
    f = data.freqs
    s11 = _db(data.s_param("feed", "feed"))
    dip = _minimum(f, s11, 6e9, 9e9)
    result = {"case": "sheen_patch", "options": options, **_grid(built),
              "seconds": round(seconds, 2), "resonance_hz": dip[0], "s11_db": dip[1],
              "measured_hz": 7.5e9, "relative_error": dip[0] / 7.5e9 - 1.0}
    return _save(out, result, freq=f, s=data.s)


def microstrip(out, width: float = 2.413, thickness: float = 0.794, permittivity: float = 2.2,
               **options) -> dict:
    """Characteristic impedance and effective permittivity of a microstrip line, from the field
    along the line, against the closed forms of Hammerstad and Jensen (static) and of Kirschning
    and Jansen (dispersion)."""
    from openem import em

    description = describe("microstrip", width=width, thickness=thickness,
                           permittivity=permittivity, **options)
    from openem import spec as sp

    k = sp.LENGTH[description["unit"]]
    length = description["objects"][1]["size"][1]
    band = description["frequency"]
    freqs = np.linspace(band["min"], band["max"], 19) * 1e9
    margin = max(1.5 * thickness, 0.5 * width)
    box = em.FieldMonitor(
        center=(0, 0, 1.25 * thickness * k),
        size=((width + 2 * margin) * k, 0.5 * length * k, 2.5 * thickness * k),
        freqs=list(freqs), fields=["Ez", "Hx", "Hz"], colocate=False, name="line")
    built, data, seconds = solve(description, out, monitors=[box])
    field = data.sim_data["1"]["line"]
    y_v, v, y_i, cur = lines.voltage_current(field, (-0.5 * width * k, 0.5 * width * k),
                                             0.0, thickness * k)
    z_hj, e_hj = lines.hammerstad_jensen(width, thickness, permittivity)
    loss_tangent = options.get("loss_tangent", 0.0)
    # With the loss held over the band the permittivity of the board falls slowly with the
    # frequency; the closed forms then take the one of each frequency.
    wide = bool(loss_tangent) and description.get("loss") == "wideband"
    if wide:
        from openem import wideband

        board = wideband.permittivity(freqs, permittivity, loss_tangent,
                                      band["min"] * 1e9, band["max"] * 1e9)
        e_kj = np.array([lines.kirschning_jansen(f, width * 1e-3, thickness * 1e-3, e)
                         for f, e in zip(freqs, board.real)])
    else:
        e_kj = lines.kirschning_jansen(freqs, width * 1e-3, thickness * 1e-3, permittivity)
    gamma, z0, misfit, swr = [], [], [], []
    for n, f in enumerate(freqs):
        k0 = 2 * np.pi * f / C0
        fit = lines.fit_line(y_v * 1e-6, v[:, n], y_i * 1e-6, cur[:, n],
                             1j * k0 * np.sqrt(e_kj[n]))
        gamma.append(fit["gamma"])
        z0.append(fit["z0"])
        misfit.append(fit["residual"])
        swr.append(abs(fit["backward"]) / abs(fit["forward"]))
    gamma, z0 = np.array(gamma), np.array(z0)
    k0 = 2 * np.pi * freqs / C0
    eeff = (gamma.imag / k0) ** 2
    result = {
        "case": "microstrip", "width": width, "thickness": thickness,
        "permittivity": permittivity, "options": options, **_grid(built),
        "seconds": round(seconds, 2),
        "z0_ohm": float(np.mean(z0.real[:5])), "z0_closed_form_ohm": z_hj,
        "z0_relative_error": float(np.mean(z0.real[:5]) / z_hj - 1.0),
        "eeff_low": float(np.mean(eeff[:3])), "eeff_closed_form": e_hj,
        "eeff_relative_error": float(np.mean(eeff[:3]) / e_hj - 1.0),
        "eeff_dispersion_max_error": float(np.max(np.abs(eeff / e_kj - 1.0))),
        "z0_imag_max_ohm": float(np.max(np.abs(z0.imag))),
        "fit_misfit_max": float(np.max(misfit)),
        "reflected_over_forward_max": float(np.max(swr)),
        "s11_max_db": float(np.max(_db(data.s_param("1", "1")))),
    }
    if wide:
        alpha = lines.dielectric_attenuation(freqs, board.real, eeff, -board.imag / board.real)
        result["alpha_np_per_m"] = gamma.real.tolist()
        result["alpha_closed_form_np_per_m"] = alpha.tolist()
        mid = len(freqs) // 2
        result["alpha_relative_error_mid_band"] = float(gamma.real[mid] / alpha[mid] - 1.0)
        result["alpha_relative_error_max"] = float(np.max(np.abs(gamma.real / alpha - 1.0)))
        result["permittivity_low_edge"] = float(board.real[0])
        result["permittivity_high_edge"] = float(board.real[-1])
        # the loss of the whole line at the lowest frequency, as below, here at the same loss
        # tangent as everywhere else in the band
        s11, s21 = data.s_param("1", "1")[0], data.s_param("2", "1")[0]
        result["loss_low_edge_db"] = float(-10 * np.log10(abs(s21) ** 2 / (1 - abs(s11) ** 2)))
        result["loss_low_edge_closed_form_db"] = float(
            20 / np.log(10) * alpha[0] * length * 1e-3)
    elif loss_tangent:
        alpha = lines.dielectric_attenuation(freqs, permittivity, eeff, loss_tangent)
        result["alpha_np_per_m"] = gamma.real.tolist()
        result["alpha_closed_form_np_per_m"] = alpha.tolist()
        mid = len(freqs) // 2
        result["alpha_relative_error_mid_band"] = float(gamma.real[mid] / alpha[mid] - 1.0)
        # The loss tangent is simulated as the conductivity that gives it at the middle of the
        # band. At the lowest frequency the same conductivity acts as a loss tangent that is
        # f_mid / f_min times larger. The loss of the whole line there, from S21 with the
        # reflected power taken out (the line does not radiate that low), is compared with the
        # closed form at that larger value.
        s11, s21 = data.s_param("1", "1")[0], data.s_param("2", "1")[0]
        f_low, f_mid = data.freqs[0], 0.5 * (data.freqs[0] + data.freqs[-1])
        low = lines.dielectric_attenuation(freqs[:1], permittivity, eeff[:1],
                                           loss_tangent * f_mid / f_low)[0]
        result["loss_low_edge_db"] = float(-10 * np.log10(abs(s21) ** 2 / (1 - abs(s11) ** 2)))
        result["loss_low_edge_closed_form_db"] = float(20 / np.log(10) * low * length * 1e-3)
    return _save(out, result, freq=freqs, gamma=gamma, z0=z0, eeff=eeff, eeff_kj=e_kj,
                 s_freq=data.freqs, s=data.s)


def coupled(out, width: float = 2.0, gap: float = 0.4, thickness: float = 0.794,
            permittivity: float = 2.2, **options) -> dict:
    """Even- and odd-mode impedance and effective permittivity of two coupled microstrip lines,
    from the field along the lines, against the closed forms of Kirschning and Jansen and a
    static solution of the cross section; and the near-end coupling against the four-port
    formulas with those mode values."""
    from openem import em

    from openem import spec as sp

    description = describe("coupled", width=width, gap=gap, thickness=thickness,
                           permittivity=permittivity, **options)
    k = sp.LENGTH[description["unit"]]
    length = description["objects"][1]["size"][1]
    band = description["frequency"]
    freqs = np.linspace(band["min"], band["max"], 19) * 1e9
    margin = max(1.5 * thickness, 0.5 * width)
    box = em.FieldMonitor(
        center=(0, 0, 1.25 * thickness * k),
        size=((2 * width + gap + 2 * margin) * k, 0.5 * length * k, 2.5 * thickness * k),
        freqs=list(freqs), fields=["Ez", "Hx", "Hz"], colocate=False, name="lines")
    built, data, seconds = solve(description, out, monitors=[box])
    field = data.sim_data["1"]["lines"]
    outer = max(0.5 * thickness, 0.25 * width)
    edge = 0.5 * gap + width
    # the loop around each line has one upright side in the middle of the gap
    y_v, v_a, y_i, i_a = lines.voltage_current(field, (-edge * k, -0.5 * gap * k), 0.0,
                                               thickness * k, x_loop=(-(edge + outer) * k, 0.0))
    _, v_b, _, i_b = lines.voltage_current(field, (0.5 * gap * k, edge * k), 0.0,
                                           thickness * k, x_loop=(0.0, (edge + outer) * k))
    closed = lines.coupled_kirschning_jansen(width, gap, thickness, permittivity)
    static = lines.coupled_static(width, gap, thickness, permittivity)
    k0 = 2 * np.pi * freqs / C0
    found, curves = {}, {}
    for name, v, cur in (("even", 0.5 * (v_a + v_b), 0.5 * (i_a + i_b)),
                         ("odd", 0.5 * (v_a - v_b), 0.5 * (i_a - i_b))):
        gamma, z0, misfit = [], [], []
        for n in range(freqs.size):
            fit = lines.fit_line(y_v * 1e-6, v[:, n], y_i * 1e-6, cur[:, n],
                                 1j * k0[n] * np.sqrt(closed[f"e_{name}"]))
            gamma.append(fit["gamma"])
            z0.append(fit["z0"])
            misfit.append(fit["residual"])
        gamma, z0 = np.array(gamma), np.array(z0)
        eeff = (gamma.imag / k0) ** 2
        found[f"z_{name}"] = float(np.mean(z0.real[:5]))
        found[f"e_{name}"] = float(np.mean(eeff[:3]))
        found[f"misfit_{name}"] = float(np.max(misfit))
        curves.update({f"gamma_{name}": gamma, f"z_{name}": z0, f"eeff_{name}": eeff})
    f = data.freqs
    s31 = _db(data.s_param("3", "1"))
    low, high = band["min"] * 1e9, band["max"] * 1e9
    quarter = C0 / (4.0 * length * 1e-3 * np.sqrt(0.5 * (static["e_even"] + static["e_odd"])))
    window = (f > max(low, 0.5 * quarter)) & (f < min(high, 1.5 * quarter))
    model = lines.coupled_s_params(f, length * 1e-3, static)
    result = {
        "case": "coupled", "width": width, "gap": gap, "thickness": thickness,
        "permittivity": permittivity, "options": options, **_grid(built),
        "seconds": round(seconds, 2), **found,
        "closed_form": closed, "static": static,
        "relative_error_to_static": {
            q: float(found[q] / static[q] - 1.0) for q in ("z_even", "z_odd", "e_even", "e_odd")},
        "relative_error_to_closed_form": {
            q: float(found[q] / closed[q] - 1.0) for q in ("z_even", "z_odd", "e_even", "e_odd")},
        "coupling_peak_db": float(np.max(s31[window])),
        "coupling_peak_ghz": float(f[window][np.argmax(s31[window])] / 1e9),
        "coupling_peak_model_db": float(np.max(_db(model["s31"])[window])),
        "coupling_peak_model_ghz": float(f[window][np.argmax(_db(model["s31"])[window])] / 1e9),
        "far_end_max_db": float(np.max(_db(data.s_param("4", "1")))),
        "far_end_max_model_db": float(np.max(_db(model["s41"]))),
    }
    return _save(out, result, freq=freqs, s_freq=f, s=data.s, **curves)


def coplanar(out, width: float = 1.6, gap: float = 0.2, thickness: float = 0.794,
             permittivity: float = 2.2, **options) -> dict:
    """Characteristic impedance and effective permittivity of a coplanar line over a ground
    plane, from the field along the line, against a static solution of the cross section; the
    closed form of Ghione and Naldi stands beside it."""
    from openem import em

    from openem import spec as sp

    description = describe("coplanar", width=width, gap=gap, thickness=thickness,
                           permittivity=permittivity, **options)
    k = sp.LENGTH[description["unit"]]
    length = description["objects"][1]["size"][1]
    side = 0.5 * description["domain"]["size"][0] - 0.5 * width - gap
    band = description["frequency"]
    freqs = np.linspace(band["min"], band["max"], 19) * 1e9
    box = em.FieldMonitor(
        center=(0, 0, 1.25 * thickness * k),
        size=((width + 2 * gap + side) * k, 0.5 * length * k, 2.5 * thickness * k),
        freqs=list(freqs), fields=["Ez", "Hx", "Hz"], colocate=False, name="line")
    built, data, seconds = solve(description, out, monitors=[box])
    # the loop around the strip has its two upright sides in the middle of the gaps
    y_v, v, y_i, cur = lines.voltage_current(
        data.sim_data["1"]["line"], (-0.5 * width * k, 0.5 * width * k), 0.0, thickness * k,
        x_loop=(-0.5 * (width + gap) * k, 0.5 * (width + gap) * k))
    static = lines.coplanar_static(width, gap, thickness, permittivity, side)
    closed = dict(zip(("z0", "eeff"),
                      lines.coplanar_closed_form(width, gap, thickness, permittivity)))
    k0 = 2 * np.pi * freqs / C0
    gamma, z0, misfit = [], [], []
    for n in range(freqs.size):
        fit = lines.fit_line(y_v * 1e-6, v[:, n], y_i * 1e-6, cur[:, n],
                             1j * k0[n] * np.sqrt(static["eeff"]))
        gamma.append(fit["gamma"])
        z0.append(fit["z0"])
        misfit.append(fit["residual"])
    gamma, z0 = np.array(gamma), np.array(z0)
    eeff = (gamma.imag / k0) ** 2
    found = {"z0": float(np.mean(z0.real[:5])), "eeff": float(np.mean(eeff[:3]))}
    x = np.asarray(built.sim.grid.boundaries.to_list[0]) / k
    between = (x > 0.5 * width * (1 + 1e-9)) & (x < (0.5 * width + gap) * (1 - 1e-9))
    result = {
        "case": "coplanar", "width": width, "gap": gap, "thickness": thickness, "side": side,
        "permittivity": permittivity, "options": options, **_grid(built),
        "gap_cells": int(np.count_nonzero(between)) + 1, "seconds": round(seconds, 2),
        "z0_ohm": found["z0"], "eeff_low": found["eeff"], "static": static,
        "closed_form": closed,
        "relative_error_to_static": {q: float(found[q] / static[q] - 1.0) for q in found},
        "relative_error_to_closed_form": {q: float(found[q] / closed[q] - 1.0) for q in found},
        "eeff_change_over_the_band": float(eeff[-1] / found["eeff"] - 1.0),
        "z0_imag_max_ohm": float(np.max(np.abs(z0.imag))),
        "fit_misfit_max": float(np.max(misfit)),
        "s11_max_db": float(np.max(_db(data.s_param("1", "1")))),
    }
    return _save(out, result, freq=freqs, gamma=gamma, z0=z0, eeff=eeff, s_freq=data.freqs,
                 s=data.s)


def _radiation(description: dict, out) -> tuple[dict, dict]:
    """Run a description the way the chat interface does and return what it reports: the run
    information and the overview with the far-field summaries."""
    from openem.ui import studio

    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    info = studio.run(description, out)
    return info, studio.overview(out)


def _zero_reactance(f, z) -> tuple[float, float] | None:
    """Frequency of the first passage of the reactance from negative to positive, and the
    resistance there."""
    x = z.imag
    k = np.where((x[:-1] < 0) & (x[1:] >= 0))[0]
    if not k.size:
        return None
    k = int(k[0])
    t = -x[k] / (x[k + 1] - x[k])
    return float(f[k] + t * (f[k + 1] - f[k])), float(z.real[k] + t * (z.real[k + 1] - z.real[k]))


def _wire_case(case: str, description: dict, out, options: dict, dipole_length: float,
               f0_ghz: float) -> dict:
    """A dipole or a monopole against the thin-wire theory with a sinusoidal current.

    Args:
        dipole_length: Length in wavelengths, at ``f0_ghz``, of the dipole (for a monopole: of
            the dipole that it and its image make).
    """
    from openem import rf
    from validation import radiators

    info, overview = _radiation(description, out)
    data = rf.PortData.load(pathlib.Path(out) / "ports.npz")
    f = data.freqs
    z = data.z_in("feed")
    resonance = _zero_reactance(f, z)
    far = next(m for m in overview["monitors"] if m["type"] == "far_field")
    rows = far["summary"]
    ground = bool(far["ground"])
    theory = [float(10 * np.log10(radiators.thin_dipole_directivity(
        dipole_length * r["frequency_hz"] / (f0_ghz * 1e9)) * (2.0 if ground else 1.0)))
        for r in rows]
    mid = rows[len(rows) // 2]
    pattern = np.load(pathlib.Path(out) / "monitors.npz")
    theta = np.radians(pattern["000_theta"])
    d = pattern["000_d"][len(rows) // 2]
    half = np.pi * dipole_length                         # the theory's pattern, for the shape
    with np.errstate(divide="ignore", invalid="ignore"):
        shape = np.where(np.sin(theta) > 1e-9,
                         ((np.cos(half * np.cos(theta)) - np.cos(half)) / np.sin(theta)) ** 2, 0.0)
    shape = shape / shape.max()
    cut = d[:, 0] / max(float(d[:, 0].max()), 1e-30)
    valid = theta <= (np.pi / 2 + 1e-9) if ground else np.ones_like(theta, dtype=bool)
    horizon = d[(theta.size - 1) // 2]
    result = {
        "case": case, "options": options, **info,
        "resonance_hz": resonance[0] if resonance else None,
        "resistance_at_resonance_ohm": resonance[1] if resonance else None,
        "far_field_hz": [r["frequency_hz"] for r in rows],
        "directivity_dbi": [r["directivity_dbi"] for r in rows],
        "directivity_theory_dbi": theory,
        "directivity_error_db": [r["directivity_dbi"] - t for r, t in zip(rows, theory)],
        "radiation_efficiency": [r.get("radiation_efficiency") for r in rows],
        "peak_theta_deg": mid["peak_theta_deg"],
        "beamwidth_xz_deg": mid["beamwidth_deg"]["xz"],
        "pattern_shape_max_deviation": float(np.max(np.abs(cut - shape)[valid])),
        "azimuth_ripple_db": float(10 * np.log10(horizon.max() / horizon.min())),
    }
    return _save(out, result, freq=f, z=z, s=data.s, theta=theta, directivity=d)


def dipole(out, **options) -> dict:
    """A strip dipole in open space near half a wavelength: 2.15 dBi, about 73 ohms at its
    resonance, no power lost."""
    return _wire_case("dipole", describe("dipole", **options), out, options,
                      options.get("length_in_wavelengths", 0.47),
                      options.get("frequency_ghz", 1.0))


def monopole(out, **options) -> dict:
    """A strip monopole on a ground plane near a quarter wavelength: the dipole's pattern above
    the ground, 3 dB more directivity (5.16 dBi) and half the resistance (about 36 ohms)."""
    return _wire_case("monopole", describe("monopole", **options), out, options,
                      2.0 * options.get("length_in_wavelengths", 0.235),
                      options.get("frequency_ghz", 1.0))


def patch_pattern(out, which: str = "line_fed", **options) -> dict:
    """Radiation of the two patch antennas that come with OpenEM, at their resonance."""
    from openem import rf

    description = describe("patch_pattern", which=which, **options)
    guess = 7.5 if which == "line_fed" else 2.45
    for used in ("loss_tangent", "frequencies"):         # they are in the description now
        options.pop(used, None)
    info, overview = _radiation(description, out)
    data = rf.PortData.load(pathlib.Path(out) / "ports.npz")
    name = data.names[0]
    s11 = _db(data.s_param(name, name))
    far = next(m for m in overview["monitors"] if m["type"] == "far_field")
    result = {"case": "patch_pattern", "which": which, "options": options, **info,
              "resonance_hz": _minimum(data.freqs, s11, 0.8 * guess * 1e9, 1.2 * guess * 1e9)[0],
              "far_field": far["summary"], "ground": far["ground"]}
    return _save(out, result, freq=data.freqs, s=data.s)


def _at(f, y, at: float):
    """``y`` at the frequency ``at``, between the two points around it."""
    y = np.asarray(y)
    if np.iscomplexobj(y):
        return complex(np.interp(at, f, y.real), np.interp(at, f, y.imag))
    return float(np.interp(at, f, y))


def _antenna(case: str, which: str, out, description: dict, options: dict,
             far_at: float | None = None) -> tuple[dict, dict]:
    """Run an antenna with one port, "feed", and a far-field monitor, and collect what its
    reflection and its far field say. ``far_at`` is the frequency at which the far field is
    read, by default the one of the lowest reflection. Returns the result and its curves."""
    from openem import rf

    info, overview = _radiation(description, out)
    out = pathlib.Path(out)
    data = rf.PortData.load(out / "ports.npz")
    f = data.freqs
    s11 = _db(data.s_param("feed", "feed"))
    z = data.z_in("feed")
    rows = next(m for m in overview["monitors"] if m["type"] == "far_field")["summary"]
    far = np.array([r["frequency_hz"] for r in rows])
    dip = _minimum(f, s11, f[0], f[-1])
    at = dip[0] if far_at is None else far_at
    directivity = _at(far, [r["directivity_dbi"] for r in rows], at)

    def pick(values):
        """At the frequency of the far field; None when a row has no such number (a pattern
        without a main lobe in a plane has no beamwidth there)."""
        return None if None in values else _at(far, values, at)

    below = np.where(s11 < -10.0)[0]
    result = {
        "case": case, "which": which, "options": options, **info,
        # what the builder had to say about the description: nothing, when all is well
        "warnings": json.loads((out / "setup.json").read_text())["warnings"],
        "resonance_hz": dip[0], "s11_db": dip[1],
        "band_below_10db_hz": [float(f[below[0]]), float(f[below[-1]])] if below.size else None,
        "far_field_hz": at, "s11_at_far_field_db": _at(f, s11, at),
        "impedance_ohm": [_at(f, z.real, at), _at(f, z.imag, at)],
        "directivity_dbi": directivity,
        "radiation_efficiency": pick([r.get("radiation_efficiency") for r in rows]),
        "gain_dbi": pick([r.get("gain_dbi") for r in rows]),
        "realized_gain_dbi": pick([r.get("realized_gain_dbi") for r in rows]),
        "beamwidth_xz_deg": pick([r["beamwidth_deg"]["xz"] for r in rows]),
        "beamwidth_yz_deg": pick([r["beamwidth_deg"]["yz"] for r in rows]),
        "far_field": rows,
    }
    with np.load(out / "monitors.npz") as pattern:
        return result, {"freq": f, "s": data.s, "z": z, "far_freq": far,
                        "theta": pattern["000_theta"], "phi": pattern["000_phi"],
                        "directivity": pattern["000_d"]}


def _tutorial_antenna(which: str, out, description: dict, options: dict) -> dict:
    from validation import tutorials

    # the script of the patch takes the far field where the reflection is lowest, that of the
    # horn at 15 GHz, that of the monopole at the centre of its pulse
    result, curves = _antenna("tutorial", which, out, description, options,
                              {"horn": 15e9, "monopole": 4e9}.get(which))
    if which == "horn":
        result["aperture_efficiency"] = (10 ** (result["directivity_dbi"] / 10)
                                         / tutorials.aperture_gain(result["far_field_hz"]))
    return _save(out, result, **curves)


def _example_filter(which: str, out, description: dict, options: dict, published: dict) -> dict:
    """A filter with two ports: its passband, where the transmission is within 3 dB of its
    highest value; the return loss over the middle half of that band; the frequencies in the
    band without reflection (below -20 dB) and the highest reflection between the first and
    the last of them; the group delay over the band the page names, or the middle half."""
    built, data, seconds = solve(description, out)
    f = data.freqs
    s11, s21 = data.s_param("1", "1"), data.s_param("2", "1")
    db11, db21 = _db(s11), _db(s21)
    top = float(db21.max())
    low = _crossing(f, db21, top - 3.0, rising=True)
    above = f > low
    high = _crossing(f[above], db21[above], top - 3.0)
    quarter = (high - low) / 4
    middle = (f >= low + quarter) & (f <= high - quarter)
    dips = np.where((db11[1:-1] < db11[:-2]) & (db11[1:-1] <= db11[2:]) & (db11[1:-1] < -20.0)
                    & (f[1:-1] > low) & (f[1:-1] < high))[0] + 1
    zeros = [_minimum(f, db11, f[k - 1], f[k + 1])[0] for k in dips]
    between = (f >= zeros[0]) & (f <= zeros[-1]) if len(zeros) > 1 else None
    delay = -np.gradient(np.unwrap(np.angle(s21)), f) / (2 * np.pi) * 1e9          # ns
    band = published.get("band_hz", [low + quarter, high - quarter])
    over = (f >= band[0]) & (f <= band[1])
    result = {"case": "example", "which": which, "options": options, **_grid(built),
              "warnings": built.warnings, "seconds": round(seconds, 2),
              "band_3db_hz": [low, high], "centre_hz": (low + high) / 2, "s21_max_db": top,
              "return_loss_db": -float(db11[middle].max()),
              "s11_at_6ghz_db": _at(f, db11, 6e9), "s21_at_6ghz_db": _at(f, db21, 6e9),
              "s21_at_4ghz_db": _at(f, db21, 4e9), "s21_at_8ghz_db": _at(f, db21, 8e9),
              "reflection_zeros_hz": zeros,
              "s11_max_between_zeros_db": None if between is None else float(db11[between].max()),
              "group_delay_ns": [float(delay[over].min()), float(delay[over].max())],
              "published": published}
    return _save(out, result, freq=f, s=data.s, s11=s11, s21=s21)


def _circular(e_theta, e_phi) -> tuple:
    """The right-handed and the left-handed part of a far field whose phasors go with
    ``exp(-i w t)``, as the field data of a run do: seen along the direction of travel, the
    field of the right-handed part turns clockwise (the definition of the IEEE)."""
    return (e_theta - 1j * e_phi) / np.sqrt(2.0), (e_theta + 1j * e_phi) / np.sqrt(2.0)


def _axial_ratio_db(right, left) -> np.ndarray:
    """Axial ratio of the polarization ellipse in dB: 0 for a circle."""
    big, small = np.abs(right) + np.abs(left), np.abs(np.abs(right) - np.abs(left))
    return 20.0 * np.log10(big / np.maximum(small, 1e-12 * big))


def _lobe(angle_deg, values) -> float:
    """Direction of the largest value of a cut, from the three samples around it."""
    k = int(np.clip(np.argmax(values), 1, len(values) - 2))
    a, b, c = values[k - 1:k + 2]
    return float(angle_deg[k] + 0.5 * (a - c) / (a - 2 * b + c) * (angle_deg[k + 1] - angle_deg[k]))


def _example_circular(which: str, out, description: dict, options: dict, published: dict) -> dict:
    """An antenna for circular polarization with one port, "feed": its reflection, and from
    the far fields of the description, towards +z at each of their frequencies, the axial
    ratio and the gain of the right-handed part; at the centre frequency of the page, the
    direction of the main lobe of that part in the planes xz and yz."""
    from openem import farfield

    built, data, seconds = solve(description, out)
    f = data.freqs
    s11 = data.s_param("feed", "feed")
    db11 = _db(s11)
    fields = data.sim_data["feed"]
    found = []                                  # (frequency, pattern, record, index in it)
    for record in built.far_fields:
        patterns = farfield.from_data(fields, record)
        found += [(float(fr), pat, record, k)
                  for k, (fr, pat) in enumerate(zip(record["freqs"], patterns))]
    found.sort(key=lambda row: row[0])
    far = np.array([row[0] for row in found])
    # towards +z the two angles of the grid are 0 and the unit vectors are those of x and y
    right, left = _circular(np.array([row[1].e_theta[0, 0] for row in found]),
                            np.array([row[1].e_phi[0, 0] for row in found]))
    available = data.power_available("feed")
    accepted = available * (1.0 - np.abs(np.interp(far, f, s11.real)
                                         + 1j * np.interp(far, f, s11.imag)) ** 2)
    radiated = np.array([row[1].radiated_power for row in found])
    rows = [farfield.summary(row[1], row[0], available, float(power))
            for row, power in zip(found, accepted)]

    def gain(part):
        return 10.0 * np.log10(4.0 * np.pi * np.abs(part) ** 2 / (2.0 * farfield.ETA0) / accepted)

    ratio = _axial_ratio_db(right, left)
    # the ellipse is a circle where the left-handed part vanishes: the square of its share is a
    # parabola around such a frequency, which three samples give
    share = np.abs(left / right) ** 2
    minima = []
    for k in np.where((share[1:-1] < share[:-2]) & (share[1:-1] <= share[2:]))[0] + 1:
        a, b, c = share[k - 1:k + 2]
        shift = 0.5 * (a - c) / (a - 2 * b + c)
        rho = np.sqrt(max(b - 0.25 * (a - c) * shift, 0.0))
        minima.append([float(far[k] + shift * (far[k + 1] - far[k])),
                       float(20.0 * np.log10((1 + rho) / (1 - rho)))])
    hump = None
    if len(minima) > 1:
        between = np.where((far > minima[0][0]) & (far < minima[-1][0]))[0]
        k = int(between[np.argmax(ratio[between])])
        hump = [float(far[k]), float(ratio[k])]
    below = _crossing(far, ratio, 3.0)
    after = far > (minima[-1][0] if minima else far[0])
    above = _crossing(far[after], ratio[after], 3.0, rising=True)
    # the main lobe of the right-handed part at the centre, in the two planes through z
    freq, pat, record, k = found[int(np.argmin(np.abs(far - published["centre_hz"])))]
    faces = farfield.faces_of(fields, record)[k]
    origin = np.asarray(record["origin"], dtype=float) * 1e-6
    cuts, lobes = {}, {}
    for plane, phi in (("xz", 0.0), ("yz", 0.5 * np.pi)):
        halves = []
        for side in (phi + np.pi, phi):
            theta, e_theta, e_phi = farfield.cut_field(faces, freq, side, origin)
            halves.append([4.0 * np.pi * np.abs(part) ** 2 / (2.0 * farfield.ETA0)
                           / pat.radiated_power for part in _circular(e_theta, e_phi)])
        # the half with negative angles is the same circle on the other side of the z axis
        angle = np.degrees(np.concatenate([-theta[:0:-1], theta]))
        cuts[plane] = [np.concatenate([halves[0][n][:0:-1], halves[1][n]]) for n in (0, 1)]
        lobes[plane] = _lobe(angle, cuts[plane][0])
    dip = _minimum(f, db11, f[0], f[-1])
    gain_right, gain_left = gain(right), gain(left)
    result = {"case": "example", "which": which, "options": options, **_grid(built),
              "warnings": built.warnings, "seconds": round(seconds, 2),
              "resonance_hz": dip[0], "s11_db": dip[1],
              "s11_ends_db": [float(db11[0]), float(db11[-1])], "s11_max_db": float(db11.max()),
              "axial_ratio_minima": minima, "axial_ratio_hump": hump,
              "axial_ratio_ends_db": [float(ratio[0]), float(ratio[-1])],
              "axial_ratio_below_3db_hz": [below, above],
              "gain_right_dbi": {key: _at(far, gain_right, float(key) * 1e9)
                                 for key in published["gain_db"]},
              "gain_right_range_dbi": [float(gain_right.min()), float(gain_right.max())],
              "gain_left_max_dbi": float(gain_left.max()),
              "radiation_efficiency_range": [float((radiated / accepted).min()),
                                             float((radiated / accepted).max())],
              "centre_hz": freq, "lobe_xz_deg": lobes["xz"], "lobe_yz_deg": lobes["yz"],
              "far_field": rows, "published": published}
    return _save(out, result, freq=f, s=data.s, far_freq=far, right=right, left=left,
                 axial_ratio_db=ratio, gain_right_db=gain_right, gain_left_db=gain_left,
                 cut_deg=angle[::4],
                 **{f"cut_{plane}_{name}": cuts[plane][n][::4].astype(np.float32)
                    for plane in cuts for n, name in enumerate(("right", "left"))})


def _notches(f, db, drop: float = 3.0) -> list:
    """The notches of a curve in dB, as ``[frequency, level]``: each lowest point that the
    curve leaves by ``drop`` or more on both hands before it comes as low again."""
    out = []
    for k in np.where((db[1:-1] < db[:-2]) & (db[1:-1] <= db[2:]))[0] + 1:
        rise = []
        for side in (db[:k][::-1], db[k + 1:]):
            lower = np.where(side < db[k])[0]
            rise.append(side[:lower[0] if lower.size else side.size].max() - db[k])
        if min(rise) >= drop:
            out.append(list(_minimum(f, db, f[k - 1], f[k + 1])))
    return out


def _example_line(which: str, out, description: dict, options: dict, published: dict) -> dict:
    """A line between two ports, "1" and "2": the notches of its transmission, its level at
    the frequencies the page is read at, its lowest level and the highest reflection."""
    built, data, seconds = solve(description, out)
    f = data.freqs
    s11, s21 = data.s_param("1", "1"), data.s_param("2", "1")
    db11, db21 = _db(s11), _db(s21)
    lowest = int(np.argmin(db21))
    result = {"case": "example", "which": which, "options": options, **_grid(built),
              "warnings": built.warnings, "seconds": round(seconds, 2),
              "notches": _notches(f, db21),
              "s21_db": {key: _at(f, db21, float(key) * 1e9)
                         for key in published.get("s21_db", {})},
              "s21_lowest": [float(f[lowest]), float(db21[lowest])],
              "s21_ends_db": [float(db21[0]), float(db21[-1])],
              "s11_max_db": float(db11.max()), "published": published}
    return _save(out, result, freq=f, s=data.s, s11=s11, s21=s21)


def example(out, which: str = "edge_fed_patch", **options) -> dict:
    """A microwave example that another solver publishes (``validation/examples.py``), with the
    numbers its page reports beside OpenEM's: ``which`` is edge_fed_patch,
    coupled_line_filter, hybrid_filter, circular_patch or via_fence_line."""
    from validation import examples

    published = examples.PUBLISHED[which]
    description = describe("example", which=which, **options)
    if which == "coupled_line_filter":
        published = published[options.get("design", "published")]
    if which in ("coupled_line_filter", "hybrid_filter"):
        return _example_filter(which, out, description, options, published)
    if which == "circular_patch":
        return _example_circular(which, out, description, options, published)
    if which == "via_fence_line":
        return _example_line(which, out, description, options,
                             published[options.get("model", "fence")])
    result, curves = _antenna("example", which, out, description, options,
                              published["far_field_hz"])
    # the gain towards the z axis, as a plain ratio: the page gives it there
    k = int(np.argmin(np.abs(curves["far_freq"] - published["far_field_hz"])))
    up = float(curves["directivity"][k][int(np.argmin(np.abs(curves["theta"])))].mean())
    result.update(gain_up=up * result["radiation_efficiency"], published=published)
    return _save(out, result, **curves)


def scattered(out, description: dict, half: float, name: str) -> tuple:
    """What an object sends out that stands in a plane wave. The plane wave of a description fills the
    cross-section of the domain; here a box of the half side ``half`` (um) around the origin takes its
    place, which holds the incident wave inside (a total-field / scattered-field source), and the far
    field is that of what leaves the box.

    Returns the built description, the far field (:class:`openem.farfield.Pattern`) at each of its
    frequencies, the same for the box alone, the incident field in V/m at each frequency, and the
    seconds."""
    from openem import em, farfield
    from openem import spec as sp
    from openem.nb import backend

    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    built = sp.build(description)
    sim, freqs = built.sim, np.asarray(built.freqs)
    wave, axis = sim.sources[0], "xyz".index(description["sources"][0]["axis"])
    box = em.TFSF(center=(0, 0, 0), size=(2 * half,) * 3, source_time=wave.source_time,
                  injection_axis=axis, direction=wave.direction, pol_angle=wave.pol_angle)
    # the far field of what leaves the box: its faces half way between the box and the absorber
    record, faces = sp.far_field_box("scattered", freqs, built.spec, -half * np.ones(3),
                                     half * np.ones(3), *(np.array(c) for c in sim.bounds), 1.0)
    # the same box without the object: the incident wave itself, on a sheet across the box, and
    # what little of it the box lets out, which is taken off the field around the object
    sheet = em.FieldMonitor(center=(0, 0, 0), size=tuple(0 if a == axis else half for a in range(3)),
                            freqs=list(freqs), name="incident")
    backend.WORK_DIR = out / "work"
    t0 = time.time()
    data = backend.run(sim.updated_copy(sources=[box], monitors=faces), task_name=name,
                       verbose=False)
    empty = backend.run(sim.updated_copy(sources=[box], structures=[],
                                         monitors=faces + [sheet]),
                        task_name="empty", verbose=False)
    seconds = time.time() - t0
    along = getattr(empty["incident"], "E" + description["sources"][0]["polarization"])
    incident = np.asarray(along.mean(dim=("x", "y", "z")).values) * 1e6                  # V/m
    origin = np.asarray(record["origin"], dtype=float) * 1e-6

    def less(a: dict, b: dict) -> dict:
        return {**a, **{q: {c: a[q][c] - b[q][c] for c in "uv"} for q in "eh"}}

    around, alone = farfield.faces_of(data, record), farfield.faces_of(empty, record)
    patterns = [farfield.pattern([less(a, b) for a, b in zip(with_it, without)], f, origin)
                for with_it, without, f in zip(around, alone, freqs)]
    let_out = [farfield.pattern(without, f, origin) for without, f in zip(alone, freqs)]
    return built, patterns, let_out, incident, seconds


def _tutorial_sphere(out, description: dict, options: dict) -> dict:
    """The radar cross-section of the sphere against the Mie series, in every direction and at
    every frequency of the description."""
    from openem import farfield
    from validation import tutorials

    built, patterns, let_out, incident, seconds = scattered(
        out, description, 0.5e3 * tutorials.SPHERE_BOX, "sphere")
    freqs = np.asarray(built.freqs)
    theta, phi = patterns[0].theta, patterns[0].phi
    grid_t, grid_p = np.meshgrid(theta, phi, indexing="ij")
    shadow = np.pi * (tutorials.SPHERE_RADIUS * 1e-3) ** 2
    ka = 2 * np.pi * freqs / C0 * tutorials.SPHERE_RADIUS * 1e-3
    got, stray = (np.stack([4 * np.pi * 2 * farfield.ETA0 * p.intensity / abs(e) ** 2 / shadow
                            for p, e in zip(which, incident)]) for which in (patterns, let_out))
    mie = np.stack([tutorials.sphere_rcs(x, grid_t, grid_p) for x in ka])
    i, back, ahead = theta.size // 2, phi.size // 2, 0               # theta = 90 degrees
    weight = patterns[0].solid_angles()
    total = [float(np.sum(g * weight)) / (4 * np.pi) for g in got]
    total_mie = [float(np.sum(m * weight)) / (4 * np.pi) for m in mie]
    ratio = got[:, i, back] / mie[:, i, back]
    mid = int(np.argmin(np.abs(freqs - 500e6)))                       # where the script cuts
    cut = 10 * np.log10(got[mid, i] / mie[mid, i])
    result = {
        "case": "tutorial", "which": "sphere", "options": options, **_grid(built),
        "seconds": round(seconds, 2),
        "backward_max_error_db": float(np.max(np.abs(10 * np.log10(ratio)))),
        "backward_rms_error_db": float(np.sqrt(np.mean((10 * np.log10(ratio)) ** 2))),
        "backward_peak": float(got[:, i, back].max()),
        "backward_peak_mie": float(mie[:, i, back].max()),
        "backward_peak_ka": float(ka[int(np.argmax(got[:, i, back]))]),
        "forward_max_error_db": float(np.max(np.abs(10 * np.log10(got[:, i, ahead]
                                                                    / mie[:, i, ahead])))),
        "total_max_error": float(np.max(np.abs(np.array(total) / np.array(total_mie) - 1))),
        "cut_hz": float(freqs[mid]), "cut_max_error_db": float(np.max(np.abs(cut))),
        "cut_rms_error_db": float(np.sqrt(np.mean(cut ** 2))),
        # the box alone, as if it scattered: its largest value over that of the sphere
        "empty_box_max": float(np.max(stray.max(axis=(1, 2)) / mie.max(axis=(1, 2)))),
    }
    return _save(out, result, freq=freqs, ka=ka, theta=np.degrees(theta), phi=np.degrees(phi),
                 backward=got[:, i, back], backward_mie=mie[:, i, back],
                 forward=got[:, i, ahead], forward_mie=mie[:, i, ahead],
                 total=np.array(total), total_mie=np.array(total_mie),
                 cut=got[mid, i], cut_mie=mie[mid, i], incident=incident,
                 empty_box=stray.max(axis=(1, 2)))


def tutorial(out, which: str = "patch", **options) -> dict:
    """An example that comes with openEMS (``validation/tutorials.py``), with the numbers its
    script reports: ``which`` is patch, notch_filter, transition, horn, monopole or sphere."""
    from validation import tutorials

    description = describe("tutorial", which=which, **options)
    if which in ("patch", "horn", "monopole"):
        return _tutorial_antenna(which, out, description, options)
    if which == "sphere":
        return _tutorial_sphere(out, description, options)
    built, data, seconds = solve(description, out)
    f = data.freqs
    if which == "transition":
        two = tutorials.stripline_port(data)
    else:
        two = {"11": data.s_param("1", "1"), "21": data.s_param("2", "1")}
    s11, s21 = _db(two["11"]), _db(two["21"])
    result = {"case": "tutorial", "which": which, "options": options, **_grid(built),
              "warnings": built.warnings, "seconds": round(seconds, 2)}
    if which == "notch_filter":
        notch = _minimum(f, s21, f[0], f[-1])
        result.update(notch_hz=notch[0], notch_s21_db=notch[1],
                      s11_at_notch_db=_at(f, s11, notch[0]),
                      s21_at_1ghz_db=_at(f, s21, 1e9), s21_at_7ghz_db=_at(f, s21, 7e9))
    else:
        worst = int(np.argmax(s11))
        result.update(s11_max_db=float(s11[worst]), s11_max_hz=float(f[worst]),
                      s21_min_db=float(s21.min()),
                      s11_at_5ghz_db=_at(f, s11, 5e9), s21_at_5ghz_db=_at(f, s21, 5e9),
                      s11_at_10ghz_db=_at(f, s11, f[-1]), s21_at_10ghz_db=_at(f, s21, f[-1]),
                      plane_wave_max_db=float(_db(two["plane"]).max()))
    return _save(out, result, freq=f, s=data.s, s11=two["11"], s21=two["21"])


def waveguide_loss(out, conductivity: float = 5.8e7, **options) -> dict:
    """Attenuation of the TE10 mode of a rectangular waveguide with walls of a real metal: from
    the power through two planes along the guide, less the same of a guide with perfect walls
    on the same mesh, against the closed form with the surface resistance of the middle of the
    band, or with that of every frequency where the description holds the losses over the band
    (the option ``loss``)."""
    description, freq, alpha, through, grids, seconds = _attenuation(
        "waveguide_loss", out, conductivity, options)
    a, b = (1e-3 * side for side in description["objects"][1]["size"][:2])
    rs = float(conductors.surface_resistance(conductivity, 0.5 * (freq[0] + freq[-1])))
    closed = conductors.guide_attenuation(freq, a, b, rs)
    # what the walls of the metal lose when their resistance grows with the frequency as it does
    skin = conductors.guide_attenuation(freq, a, b,
                                        conductors.surface_resistance(conductivity, freq))
    return _attenuation_result("waveguide_loss", out, conductivity, options, freq, alpha,
                               skin if _wide(options) else closed, skin, rs, through, grids,
                               seconds)


def _wide(options: dict) -> bool:
    """Whether the options of a case ask for the losses to be held over the band."""
    return options.get("loss") == "wideband"


def _attenuation(case: str, out, conductivity: float, options: dict):
    """Run a guide of the case ``case`` with its conductors of the metal and of a perfect
    conductor, and take the attenuation from the power through its two planes.

    Returns:
        ``(description, freq, alpha in Np/m, the power ratios of both runs, their grids, seconds)``.
    """
    out = pathlib.Path(out)
    through, grids, seconds = {}, [], 0.0
    for name, sigma in (("metal", conductivity), ("ideal", None)):
        description = describe(case, conductivity=sigma, **options)
        built, data, took = fields(description, out / name)
        flux = {m: np.asarray(data[m].flux.values, dtype=float).ravel() for m in ("near", "far")}
        through[name] = flux["far"] / flux["near"]
        grids.append(_grid(built))
        seconds += took
    freq = np.asarray(data["near"].flux.f.values, dtype=float)
    near, far = (m["center"][2] for m in description["monitors"])
    alpha = -np.log(through["metal"] / through["ideal"]) / (2e-3 * (far - near))
    return description, freq, alpha, through, grids, seconds


def _attenuation_result(case, out, conductivity, options, freq, alpha, closed, skin, rs,
                        through, grids, seconds, **more) -> dict:
    error = alpha / closed - 1.0
    at = {"low": 0, "mid": freq.size // 2, "high": freq.size - 1}
    result = {
        "case": case, "conductivity": conductivity, "options": options, **grids[0],
        "same_mesh": grids[0] == grids[1], "seconds": round(seconds, 2),
        "surface_resistance_ohm": rs,
        "freq_ghz": {name: float(freq[k] / 1e9) for name, k in at.items()},
        "alpha_np_per_m": {name: float(alpha[k]) for name, k in at.items()},
        "alpha_closed_form_np_per_m": {name: float(closed[k]) for name, k in at.items()},
        "alpha_relative_error": {name: float(error[k]) for name, k in at.items()},
        "alpha_relative_error_max": float(np.max(np.abs(error))),
        "through_perfect_walls_error_max": float(np.max(np.abs(through["ideal"] - 1.0))),
        "constant_resistance_error": {name: float(closed[k] / skin[k] - 1.0)
                                      for name, k in at.items()},
        **more,
    }
    return _save(pathlib.Path(out), result, freq=freq, alpha=alpha, alpha_closed_form=closed,
                 alpha_skin_effect=skin, through_metal=through["metal"],
                 through_ideal=through["ideal"])


def _coax_static(description: dict, rs: float) -> dict:
    """The coaxial line of a description as its grid draws it, from the static fields of the
    cross section (:func:`validation.conductors.line_static`) in the layer at the middle of the
    domain and the surface loss of the scene: each number over that of the smooth line."""
    from openem import spec as sp
    from openem.scene import from_simulation

    inner, outer = (1e-3 * description["objects"][at]["radius"] for at in (2, 1))
    sc = from_simulation(sp.build(description).sim)
    layer = sc.shape[2] // 2
    masks = []
    for key in ("ex", "ey", "ez"):
        mask = np.zeros(sc.shape, dtype=bool)
        mask.ravel()[getattr(sc, "pec_" + key)] = True
        masks.append(mask[:, :, layer])
    table = sc.surface_loss
    i, j, k = np.unravel_index(table.cell, sc.shape)
    pick = (k == layer) & (table.comp < 2)
    line = conductors.line_static(sc.grid.axes[0].edges, sc.grid.axes[1].edges, *masks,
                                  (table.comp[pick], i[pick], j[pick], table.sigma[pick]))
    log = math.log(outer / inner)
    return {
        "impedance_ohm": line["impedance"],
        "impedance_closed_form_ohm": conductors.ETA0 * log / (2 * math.pi),
        "speed_over_c": line["speed_over_c"],
        "inductance_ratio": line["inductance"] * 2 * math.pi / (conductors.MU0 * log),
        "capacitance_ratio": (line["capacitance"] * log * conductors.MU0 * conductors.C0 ** 2
                              / (2 * math.pi)),
        "resistance_inner_ratio": line["resistance_inner"] * 2 * math.pi * inner / rs,
        "resistance_outer_ratio": line["resistance_outer"] * 2 * math.pi * outer / rs,
        "alpha_np_per_m": line["attenuation"],
        "alpha_relative_error": (line["attenuation"]
                                 / conductors.coax_attenuation(inner, outer, rs) - 1.0),
    }


def coax_loss(out, conductivity: float = 5.8e7, **options) -> dict:
    """Attenuation of the TEM wave of a coaxial air line whose two conductors are of a real
    metal, measured as that of the waveguide, against the closed form (with the surface
    resistance of every frequency where the description holds the losses over the band). The
    grid draws both conductors in steps; the static fields of the cross section on the same
    grid tell how much of the difference is the impedance of the line so drawn and how much its
    loss."""
    description, freq, alpha, through, grids, seconds = _attenuation(
        "coax_loss", out, conductivity, options)
    inner, outer = (1e-3 * description["objects"][at]["radius"] for at in (2, 1))
    rs = float(conductors.surface_resistance(conductivity, 0.5 * (freq[0] + freq[-1])))
    closed = np.full(freq.shape, conductors.coax_attenuation(inner, outer, rs))
    skin = conductors.coax_attenuation(inner, outer,
                                       conductors.surface_resistance(conductivity, freq))
    static = _coax_static(describe("coax_loss", conductivity=conductivity, **options), rs)
    return _attenuation_result("coax_loss", out, conductivity, options, freq, alpha,
                               skin if _wide(options) else closed, skin, rs, through, grids,
                               seconds, static_field=static)


def coax_resonance(out, conductivity: float = 1e5, **options) -> dict:
    """First resonance and quality factor of a section of the coaxial line shorted at both ends,
    against half a wavelength at the speed of light and the quality factor of the smooth line.
    Both conductors are drawn in steps, on which the wave is slower; the static fields of the
    cross section on the same grid say by how much."""
    from openem import em

    from openem import spec as sp

    description = describe("coax_resonance", conductivity=conductivity, **options)
    inner, outer = (description["objects"][at]["radius"] for at in (2, 1))
    length = description["domain"]["size"][2]
    k = sp.LENGTH[description["unit"]]
    band = description["frequency"]
    rs = float(conductors.surface_resistance(conductivity, 0.5e9 * (band["min"] + band["max"])))
    alpha = conductors.coax_attenuation(1e-3 * inner, 1e-3 * outer, rs)
    f_closed = conductors.C0 / (2e-3 * length)
    q_closed = math.pi / (2e-3 * length * alpha)
    freqs = f_closed * (1.0 + np.linspace(-0.10, 0.04, 71))
    probe = em.FieldMonitor(center=(0.5 * (inner + outer) * k, 0, 0),
                            size=(0.5 * (outer - inner) * k, 0, 0.5 * length * k),
                            freqs=list(freqs), fields=["Ex"], colocate=False, name="probe")
    built, data, seconds = fields(description, out, monitors=[probe])
    e = data["probe"].Ex
    response = np.asarray(e.mean(dim=[c for c in e.dims if c != "f"]).values)
    f_fit, q, misfit = conductors.fit_pole(freqs, response)
    # The same from the static fields. The line on this grid has the inductance L, the
    # capacitance C and the resistance R per length: half a wavelength on the cells along the
    # line with the time step of the run gives the resonance, and the mode decays at R / 2L,
    # which is the attenuation times the speed, whatever the cells along the line are.
    static = _coax_static(description, rs)
    dz, dt = 1e-3 * length / int(built.sim.grid.num_cells[2]), float(built.sim.dt)
    speed = static["speed_over_c"] * conductors.C0
    half = 0.5 * math.pi * dz / (1e-3 * length)             # half the phase across one cell
    f_static = math.asin(speed * dt / dz * math.sin(half)) / (math.pi * dt)
    static.update(resonance_hz=f_static,
                  q=math.pi * f_static / (static["alpha_np_per_m"] * speed))
    result = {
        "case": "coax_resonance", "conductivity": conductivity, "options": options,
        **_grid(built), "seconds": round(seconds, 2), "surface_resistance_ohm": rs,
        "q": q, "q_closed_form": q_closed, "q_relative_error": q / q_closed - 1.0,
        "resonance_hz": f_fit, "resonance_closed_form_hz": f_closed,
        "speed_over_c": f_fit / f_closed, "fit_misfit": misfit, "static_field": static,
    }
    return _save(out, result, freq=freqs, response=response)


def cavity_q(out, conductivity: float = 5.8e7, **options) -> dict:
    """Quality factor of the TE101 mode of a rectangular cavity with walls of a real metal, from
    the width of its resonance, against the closed form."""
    from openem import em

    from openem import spec as sp

    description = describe("cavity_q", conductivity=conductivity, **options)
    a, b, d = description["objects"][1]["size"]
    k = sp.LENGTH[description["unit"]]
    band = description["frequency"]
    built = sp.build(description)
    rs = float(conductors.surface_resistance(conductivity, 0.5e9 * (band["min"] + band["max"])))
    q_closed = conductors.cavity_q(1e-3 * a, 1e-3 * b, 1e-3 * d, rs)
    # The resonance is a few parts in ten thousand of its frequency wide, less than what the
    # grid shifts it by, so the monitor is centred on the resonance of the grid.
    lines_x, lines_z = (np.asarray(built.sim.grid.boundaries.to_list[axis]) for axis in (0, 2))
    f_grid = conductors.grid_resonance(
        1e-6 * lines_x[np.abs(lines_x) <= 0.5 * a * k * (1 + 1e-9)],
        1e-6 * lines_z[np.abs(lines_z) <= 0.5 * d * k * (1 + 1e-9)], float(built.sim.dt))
    freqs = f_grid * (1.0 + np.linspace(-4.0, 4.0, 41) / q_closed)
    probe = em.FieldMonitor(center=(0, 0, 0), size=(0.25 * a * k, 0, 0.25 * d * k),
                            freqs=list(freqs), fields=["Ey"], colocate=False, name="probe")
    built, data, seconds = fields(description, out, monitors=[probe])
    e = data["probe"].Ey
    response = np.asarray(e.mean(dim=[c for c in e.dims if c != "f"]).values)
    f_fit, q, misfit = conductors.fit_pole(freqs, response)
    result = {
        "case": "cavity_q", "conductivity": conductivity, "options": options, **_grid(built),
        "seconds": round(seconds, 2), "surface_resistance_ohm": rs,
        "q": q, "q_closed_form": q_closed, "q_relative_error": q / q_closed - 1.0,
        "resonance_hz": f_fit, "resonance_of_the_grid_hz": f_grid,
        "resonance_closed_form_hz": conductors.cavity_frequency(1e-3 * a, 1e-3 * d),
        "fit_misfit": misfit,
    }
    return _save(out, result, freq=freqs, response=response)


def resonance(out, description: dict, field: str, size, f_closed: float, q_closed: float) -> dict:
    """The frequency and the quality factor of a mode of a closed cavity whose wall is drawn in steps,
    which moves the resonance by more than its width. A first run finds the resonance, with
    frequencies from 6 % below ``f_closed`` to 2 % above it, and a second run reads its width, with
    frequencies across the resonance. ``field`` is the component the mode is seen in and ``size`` (um)
    the box around the centre that is looked at."""
    from openem import em

    out = pathlib.Path(out)

    def look(folder, freqs):
        probe = em.FieldMonitor(center=(0, 0, 0), size=tuple(size), freqs=list(freqs), fields=[field],
                                colocate=False, name="probe")
        built, data, seconds = fields(description, folder, monitors=[probe])
        e = getattr(data["probe"], field)
        response = np.asarray(e.mean(dim=[c for c in e.dims if c != "f"]).values)
        return built, seconds, response, conductors.fit_pole(freqs, response)

    _, first_seconds, _, (f_first, _, _) = look(
        out / "first", f_closed * (1.0 + np.linspace(-0.06, 0.02, 41)))
    freqs = f_first * (1.0 + np.linspace(-4.0, 4.0, 41) / q_closed)
    built, seconds, response, (f_fit, q, misfit) = look(out / "second", freqs)
    if not freqs[0] < f_fit < freqs[-1]:
        raise RuntimeError(f"the resonance ({f_fit:.6g} Hz) is outside the frequencies of the "
                           f"second run ({freqs[0]:.6g} to {freqs[-1]:.6g} Hz)")
    return {"built": built, "seconds": first_seconds + seconds, "freq": freqs, "response": response,
            "f": f_fit, "q": q, "misfit": misfit, "f_first": f_first}


def round_cavity_q(out, conductivity: float = 1e5, **options) -> dict:
    """Quality factor of a mode of a cylindrical cavity with walls of a real metal, against the
    closed form: the TM010 mode, or with ``mode="te111"`` the TE111 mode (:func:`resonance`)."""
    from openem import spec as sp

    description = describe("round_cavity_q", conductivity=conductivity, **options)
    radius, height = (description["objects"][1][key] for key in ("radius", "length"))
    k = sp.LENGTH[description["unit"]]
    band = description["frequency"]
    rs = float(conductors.surface_resistance(conductivity, 0.5e9 * (band["min"] + band["max"])))
    mode = options.get("mode", "tm010")
    q_closed = conductors.round_cavity_q(1e-3 * radius, 1e-3 * height, rs, mode)
    f_closed = conductors.round_cavity_frequency(1e-3 * radius, 1e-3 * height, mode)
    field = "Ez" if mode == "tm010" else "Ex"          # the one the dipole drives
    got = resonance(out, description, field, (0.5 * radius * k, 0, 0.5 * height * k), f_closed, q_closed)
    result = {
        "case": "round_cavity_q", "conductivity": conductivity, "options": options,
        **_grid(got["built"]), "seconds": round(got["seconds"], 2),
        "surface_resistance_ohm": rs,
        "q": got["q"], "q_closed_form": q_closed, "q_relative_error": got["q"] / q_closed - 1.0,
        "resonance_hz": got["f"], "resonance_of_the_first_run_hz": got["f_first"],
        "resonance_closed_form_hz": f_closed, "fit_misfit": got["misfit"],
    }
    return _save(out, result, freq=got["freq"], response=got["response"])


def microstrip_loss(out, conductivity: float = 5.8e7, foil: float = 0.035, rim: bool = False,
                    **options) -> dict:
    """Conductor attenuation of a microstrip line at the middle of its band: the attenuation
    along the line less that of the same line of perfect conductors on the same mesh, with both
    conductors of a real metal, with the strip alone and with the ground plane alone.

    Against it stand the loss integrals of the static field of the cross section
    (:func:`validation.conductors.static_loss`): of the strip without thickness on the lines of
    this run, which is what the model of the solver is to give, and of a strip ``foil``
    millimetres thick, which is the line as it is built. The closed form of Hammerstad and
    Jensen (1980) for both conductors together is given beside them.

    With ``rim`` the metal of the model has the thickness ``foil``, so that the rims of the
    strip lose as those of the foil (:mod:`openem.scene.rim`); without it the strip of the
    model is a sheet whose rims lose what the grid resolves of them. With the option ``block``
    the strip of the model is a box as thick as the foil in all four runs, its metal has that
    thickness, and the rule it is held against is that of the faces of this box.

    Where the description holds the losses over the band (the option ``loss``), the result also
    has the attenuation at the two ends of the band over the same rule with the surface
    resistance of each frequency, and the same line run with the resistance of the middle of
    the band beside it.
    """
    from openem import spec as sp

    out = pathlib.Path(out)
    parts = ("both", "strip", "ground")
    block = options.get("block", 0)
    shape = {"foil": foil} if block else {}
    metal = {"conductivity": conductivity, **({"foil": foil} if rim or block else {})}
    runs = {"ideal": microstrip(out / "ideal", end=SETTLED, **shape, **options)}
    for part in parts:
        runs[part] = microstrip(out / part, end=SETTLED, lossy=part, **metal, **options)
    curves = {name: np.load(out / name / "curves.npz") for name in runs}
    freq = curves["ideal"]["freq"]
    mid = freq.size // 2                           # the middle of the band, as in the model
    alpha = {part: curves[part]["gamma"].real - curves["ideal"]["gamma"].real for part in parts}
    width, height, z0 = (runs["ideal"][key] for key in ("width", "thickness", "z0_ohm"))
    rs = float(conductors.surface_resistance(conductivity, freq[mid]))
    grid = sp.build(describe("microstrip", **shape, **options)).sim.grid.boundaries.to_list
    x, z = 1e-6 * np.asarray(grid[0]), 1e-6 * np.asarray(grid[2])
    per = rs / (2 * z0)              # nepers per metre for each 1/m of resistance over Rs

    def split(strip, ground, _=None) -> dict:
        return {"both": per * (strip + ground), "strip": per * strip, "ground": per * ground}

    measured = {part: float(alpha[part][mid]) for part in parts}
    same_rule = split(*conductors.strip_on_lines(
        x, z[z > -1e-12], 1e-3 * width, 1e-3 * height,
        foil=1e-3 * foil if rim and not block else 0.0, block=1e-3 * foil if block else 0.0))
    thick = split(*conductors.strip_with_thickness(1e-3 * width, 1e-3 * height, 1e-3 * foil))
    # the same from the transmission between the two ports, which are a line length apart
    s_freq = curves["both"]["s_freq"]
    extra_db = _db(curves["ideal"]["s"][:, 1, 0]) - _db(curves["both"]["s"][:, 1, 0])
    length = 1e-3 * describe("microstrip", **options)["objects"][1]["size"][1]
    port = int(np.argmin(np.abs(s_freq - freq[mid])))
    result = {
        "case": "microstrip_loss", "conductivity": conductivity, "foil_mm": foil,
        **({"rim": True} if rim else {}),
        "options": options, "width": width, "thickness": height,
        "cells": runs["ideal"]["cells"], "grid": runs["ideal"]["grid"],
        "same_mesh": all(run["grid"] == runs["ideal"]["grid"] for run in runs.values()),
        "seconds": round(sum(run["seconds"] for run in runs.values()), 2),
        "surface_resistance_ohm": rs, "freq_ghz": float(freq[mid] / 1e9), "z0_ohm": z0,
        "alpha_np_per_m": measured,
        "alpha_same_rule_np_per_m": same_rule,
        "alpha_thick_strip_np_per_m": thick,
        "over_same_rule": {part: measured[part] / same_rule[part] for part in parts},
        "over_thick_strip": {part: measured[part] / thick[part] for part in parts},
        "parts_over_both": (measured["strip"] + measured["ground"]) / measured["both"],
        "alpha_closed_form_np_per_m": conductors.strip_attenuation(rs, z0, 1e-3 * width),
        "alpha_from_s21_np_per_m": float(extra_db[port] * np.log(10) / (20 * length)),
        "alpha_perfect_conductors_np_per_m": float(curves["ideal"]["gamma"].real[mid]),
    }
    extra = {}
    if _wide(options):
        # The resistance of the model grows as the square root of the frequency, and so does
        # what the rule gives. Beside it the same line with the resistance of the middle of the
        # band (the three lossy runs again, without the option), against the rule as it is
        narrow = {k: v for k, v in options.items() if k != "loss"}
        for part in parts:
            runs[f"{part}_narrowband"] = microstrip(out / f"{part}_narrowband", lossy=part,
                                                    end=SETTLED, **metal, **narrow)
        one = {part: np.load(out / f"{part}_narrowband" / "curves.npz")["gamma"].real
               - curves["ideal"]["gamma"].real for part in parts}
        grow = np.sqrt(freq / freq[mid])
        at = {"low": 0, "mid": mid, "high": freq.size - 1}

        def ends(values) -> dict:
            return {part: {name: float(values[part][k]) for name, k in at.items()}
                    for part in parts}

        def worst(values) -> dict:
            return {part: float(np.max(np.abs(values[part] - 1.0))) for part in parts}

        over = {part: alpha[part] / (same_rule[part] * grow) for part in parts}
        over_one = {part: one[part] / same_rule[part] for part in parts}
        twin = {part: alpha[part] / (one[part] * grow) for part in parts}
        result["seconds"] = round(sum(run["seconds"] for run in runs.values()), 2)
        result["band"] = {
            "freq_ghz": {name: float(freq[k] / 1e9) for name, k in at.items()},
            "alpha_np_per_m": ends(alpha),
            "over_same_rule": ends(over), "over_same_rule_error_max": worst(over),
            # a resistance that stayed what it is at the middle, against one that grows
            "constant_resistance_error": {name: float(1.0 / grow[k] - 1.0)
                                          for name, k in at.items()},
            "narrowband": {"alpha_np_per_m": ends(one), "over_same_rule": ends(over_one),
                           "over_same_rule_error_max": worst(over_one)},
            # frequency by frequency: over the line of one frequency times the square root
            "over_narrowband": ends(twin), "over_narrowband_error_max": worst(twin),
        }
        extra = {f"alpha_{part}_narrowband": one[part] for part in parts}
    return _save(out, result, freq=freq, s_freq=s_freq, extra_db=extra_db,
                 **{f"alpha_{part}": alpha[part] for part in parts}, **extra)


def coupled_loss(out, conductivity: float = 5.8e7, foil: float = 0.035, **options) -> dict:
    """Conductor attenuation of the even and of the odd mode of two coupled microstrip lines of
    a foil, at the middle of the band: the attenuation of each mode along the lines less that of
    the same lines of perfect conductors on the same mesh, with all conductors of a real metal,
    with the two strips alone and with the ground plane alone.

    Against it stand the loss integrals of the static field of the cross section in each mode
    (:func:`validation.conductors.static_loss`): of two strips without thickness on the lines of
    this run whose rims lose as the solver makes them lose, and of two strips ``foil``
    millimetres thick, which is the pair as it is built. The rims on the gap face each other,
    and the model of the solver takes each of them as the rim of a sheet that stands alone
    (:mod:`openem.scene.rim`); in the odd mode most of the current of a strip flows there.
    """
    from openem import spec as sp

    out = pathlib.Path(out)
    parts, modes = ("both", "strip", "ground"), ("even", "odd")
    runs = {"ideal": coupled(out / "ideal", end=SETTLED, **options)}
    for part in parts:
        runs[part] = coupled(out / part, lossy=part, conductivity=conductivity, foil=foil,
                             end=SETTLED, **options)
    curves = {name: np.load(out / name / "curves.npz") for name in runs}
    freq = curves["ideal"]["freq"]
    mid = freq.size // 2
    alpha = {m: {part: curves[part][f"gamma_{m}"].real - curves["ideal"][f"gamma_{m}"].real
                 for part in parts} for m in modes}
    width, gap, height = (runs["ideal"][key] for key in ("width", "gap", "thickness"))
    rs = float(conductors.surface_resistance(conductivity, freq[mid]))
    grid = sp.build(describe("coupled", **options)).sim.grid.boundaries.to_list
    x, z = 1e-6 * np.asarray(grid[0]), 1e-6 * np.asarray(grid[2])
    size = 1e-3 * width, 1e-3 * gap, 1e-3 * height

    def split(mode: str, strip, ground, _) -> dict:
        per = rs / (2 * runs["ideal"][f"z_{mode}"])        # nepers per metre for each 1/m
        return {"both": per * (strip + ground), "strip": per * strip, "ground": per * ground}

    def over(a: dict, b: dict) -> dict:
        return {m: {part: a[m][part] / b[m][part] for part in parts} for m in modes}

    measured = {m: {part: float(alpha[m][part][mid]) for part in parts} for m in modes}
    sheets = {m: conductors.pair_on_lines(x, z[z > -1e-12], *size, m, foil=1e-3 * foil)
              for m in modes}
    foils = {m: conductors.pair_with_thickness(*size, 1e-3 * foil, m) for m in modes}
    same_rule, thick = ({m: split(m, *found[m]) for m in modes} for found in (sheets, foils))
    result = {
        "case": "coupled_loss", "conductivity": conductivity, "foil_mm": foil,
        "options": options, "width": width, "gap": gap, "thickness": height,
        "cells": runs["ideal"]["cells"], "grid": runs["ideal"]["grid"],
        "time_steps": max(run["time_steps"] for run in runs.values()),
        # between the last line of one strip and the first line of the other
        "gap_cells": int(np.count_nonzero(np.abs(x) < 0.5 * size[1] * (1 - 1e-9))) + 1,
        "same_mesh": all(run["grid"] == runs["ideal"]["grid"] for run in runs.values()),
        "seconds": round(sum(run["seconds"] for run in runs.values()), 2),
        "surface_resistance_ohm": rs, "freq_ghz": float(freq[mid] / 1e9),
        "z_ohm": {m: runs["ideal"][f"z_{m}"] for m in modes},
        "alpha_np_per_m": measured,
        "alpha_same_rule_np_per_m": same_rule,
        "alpha_thick_strips_np_per_m": thick,
        "over_same_rule": over(measured, same_rule),
        "over_thick_strips": over(measured, thick),
        "same_rule_over_thick_strips": over(same_rule, thick),
        "parts_over_both": {m: (measured[m]["strip"] + measured[m]["ground"])
                            / measured[m]["both"] for m in modes},
        "alpha_perfect_conductors_np_per_m": {
            m: float(curves["ideal"][f"gamma_{m}"].real[mid]) for m in modes},
        # The two references share the impedance of the run. Without the board the sheets on
        # these lines and the strips with thickness have these: the foil has walls on the gap.
        "impedance_in_air_ohm": {"same_rule": {m: sheets[m][2] for m in modes},
                                 "thick_strips": {m: foils[m][2] for m in modes}},
    }
    return _save(out, result, freq=freq,
                 **{f"alpha_{m}_{part}": alpha[m][part] for m in modes for part in parts})


def coplanar_loss(out, conductivity: float = 5.8e7, foil: float = 0.035, **options) -> dict:
    """Conductor attenuation of a coplanar line of a foil over a ground plane, at the middle of
    the band: the attenuation along the line less that of the same line of perfect conductors
    on the same mesh, with strip, sheets and ground plane of the metal, and with each of the
    three alone.

    The rims of the strip and of the two sheets face each other across the gaps, and the
    current of the line crowds onto them. Against the runs stand the loss integrals of the
    static field of the cross section, as in :func:`microstrip_loss`: of the strip and the
    sheets without thickness on the lines of this run, with the rims of the foil counted by the
    rule of the solver (:func:`validation.conductors.coplanar_on_lines`), and of a strip and
    sheets ``foil`` millimetres thick, which is the line as it is built. Each is the resistance
    per length over twice the impedance that the run has.
    """
    from openem import spec as sp

    out = pathlib.Path(out)
    parts = ("all", "strip", "sheets", "ground")
    runs = {"ideal": coplanar(out / "ideal", end=SETTLED, **options)}
    for part in parts:
        runs[part] = coplanar(out / part, lossy=part, conductivity=conductivity, foil=foil,
                              end=SETTLED, **options)
    curves = {name: np.load(out / name / "curves.npz") for name in runs}
    freq = curves["ideal"]["freq"]
    mid = freq.size // 2                           # the middle of the band, as in the model
    alpha = {part: curves[part]["gamma"].real - curves["ideal"]["gamma"].real for part in parts}
    width, gap, height, side, z0 = (runs["ideal"][key] for key in
                                    ("width", "gap", "thickness", "side", "z0_ohm"))
    rs = float(conductors.surface_resistance(conductivity, freq[mid]))
    grid = sp.build(describe("coplanar", **options)).sim.grid.boundaries.to_list
    x, z = 1e-6 * np.asarray(grid[0]), 1e-6 * np.asarray(grid[2])
    size = 1e-3 * width, 1e-3 * gap, 1e-3 * height
    per = rs / (2 * z0)              # nepers per metre for each 1/m of resistance over Rs

    def split(strip, sheets, ground, _) -> dict:
        return {"all": per * (strip + sheets + ground), "strip": per * strip,
                "sheets": per * sheets, "ground": per * ground}

    on_lines = conductors.coplanar_on_lines(x, z[z > -1e-12], *size, foil=1e-3 * foil)
    built = conductors.coplanar_with_thickness(*size, 1e-3 * foil, 1e-3 * side)
    measured = {part: float(alpha[part][mid]) for part in parts}
    same_rule, thick = split(*on_lines), split(*built)
    result = {
        "case": "coplanar_loss", "conductivity": conductivity, "foil_mm": foil,
        "options": options, "width": width, "gap": gap, "thickness": height, "side": side,
        "cells": runs["ideal"]["cells"], "grid": runs["ideal"]["grid"],
        "time_steps": max(run["time_steps"] for run in runs.values()),
        "gap_cells": runs["ideal"]["gap_cells"],
        "same_mesh": all(run["grid"] == runs["ideal"]["grid"] for run in runs.values()),
        "seconds": round(sum(run["seconds"] for run in runs.values()), 2),
        "surface_resistance_ohm": rs, "freq_ghz": float(freq[mid] / 1e9), "z0_ohm": z0,
        "z0_static_ohm": runs["ideal"]["static"]["z0"],
        "bottom_static": runs["ideal"]["static"]["bottom"],
        "alpha_np_per_m": measured,
        "alpha_same_rule_np_per_m": same_rule,
        "alpha_thick_strip_np_per_m": thick,
        "over_same_rule": {part: measured[part] / same_rule[part] for part in parts},
        "over_thick_strip": {part: measured[part] / thick[part] for part in parts},
        "same_rule_over_thick_strip": {part: same_rule[part] / thick[part] for part in parts},
        "parts_over_all": (measured["strip"] + measured["sheets"] + measured["ground"])
        / measured["all"],
        "alpha_perfect_conductors_np_per_m": float(curves["ideal"]["gamma"].real[mid]),
        "impedance_in_air_ohm": {"same_rule": on_lines[3], "thick_strip": built[3]},
    }
    return _save(out, result, freq=freq,
                 **{f"alpha_{part}": alpha[part] for part in parts})


def stripline(out, width: float = 1.3, thickness: float = 0.794, permittivity: float = 2.2,
              **options) -> dict:
    """Characteristic impedance and effective permittivity of a stripline, from the field along
    the line, against the static solution of its cross section. The board fills the line, so
    its effective permittivity is that of the board; Cohn's closed form, whose planes have no
    walls between them, stands beside the impedance.

    So does the impedance of the static field on the grid lines of the run, which has the strip
    as the grid holds it: what lies between the two static solutions is the cost of the mesh,
    and what lies between the run and the second is the solver's own."""
    from openem import em

    from openem import spec as sp

    description = describe("stripline", width=width, thickness=thickness,
                           permittivity=permittivity, **options)
    k = sp.LENGTH[description["unit"]]
    length = description["objects"][1]["size"][1]
    side = 0.5 * (description["domain"]["size"][0] - width)
    band = description["frequency"]
    freqs = np.linspace(band["min"], band["max"], 19) * 1e9
    box = em.FieldMonitor(
        center=(0, 0, thickness * k),
        size=((width + side) * k, 0.5 * length * k, 2.5 * thickness * k),
        freqs=list(freqs), fields=["Ez", "Hx", "Hz"], colocate=False, name="line")
    built, data, seconds = solve(description, out, monitors=[box])
    y_v, v, y_i, cur = lines.voltage_current(
        data.sim_data["1"]["line"], (-0.5 * width * k, 0.5 * width * k), 0.0, thickness * k)
    static = lines.stripline_static(width, thickness, permittivity, side)
    grid = built.sim.grid.boundaries.to_list
    x, z, m = 1e-6 * np.asarray(grid[0]), 1e-6 * np.asarray(grid[2]), 1e-6 * k
    planes = (z > -1e-12) & (z < 2 * m * thickness * (1 + 1e-9))        # from plane to plane
    on_grid = float(conductors.stripline_on_lines(x, z[planes], m * width, m * thickness)[3]
                    / np.sqrt(permittivity))
    k0 = 2 * np.pi * freqs / C0
    gamma, z0, misfit = [], [], []
    for n in range(freqs.size):
        fit = lines.fit_line(y_v * 1e-6, v[:, n], y_i * 1e-6, cur[:, n],
                             1j * k0[n] * np.sqrt(permittivity))
        gamma.append(fit["gamma"])
        z0.append(fit["z0"])
        misfit.append(fit["residual"])
    gamma, z0 = np.array(gamma), np.array(z0)
    eeff = (gamma.imag / k0) ** 2
    found = {"z0": float(np.mean(z0.real[:5])), "eeff": float(np.mean(eeff[:3]))}
    result = {
        "case": "stripline", "width": width, "thickness": thickness, "side": side,
        "permittivity": permittivity, "options": options, **_grid(built),
        "seconds": round(seconds, 2), "z0_ohm": found["z0"], "eeff_low": found["eeff"],
        "static": static,
        "closed_form_ohm": lines.stripline_closed_form(width, thickness, permittivity),
        "relative_error_to_static": {q: float(found[q] / static[q] - 1.0) for q in found},
        "z0_static_on_grid_ohm": on_grid,
        "relative_error_to_static_on_grid": float(found["z0"] / on_grid - 1.0),
        "eeff_change_over_the_band": float(eeff[-1] / found["eeff"] - 1.0),
        "z0_imag_max_ohm": float(np.max(np.abs(z0.imag))),
        "fit_misfit_max": float(np.max(misfit)),
        "s11_max_db": float(np.max(_db(data.s_param("1", "1")))),
    }
    return _save(out, result, freq=freqs, gamma=gamma, z0=z0, eeff=eeff, s_freq=data.freqs,
                 s=data.s)


def stripline_loss(out, conductivity: float = 5.8e7, foil: float = 0.035, **options) -> dict:
    """Conductor attenuation of a stripline of a foil, at the middle of the band: the
    attenuation along the line less that of the same line of perfect conductors on the same
    mesh, with strip and planes of the metal, and with each of the two alone.

    The strip lies in the board with the same field on its two faces, where that of a
    microstrip line has most of it underneath. Against the runs stand the loss integrals of
    the static field of the cross section, as in :func:`microstrip_loss`: of the strip without
    thickness on the lines of this run, with its rims counted by the rule of the solver
    (:func:`validation.conductors.stripline_on_lines`), and of a strip ``foil`` millimetres
    thick in the middle between the planes, which is the line as it is built. Each is the
    resistance per length over twice the impedance that the run has. The line as it is built has
    less impedance than the run, because the thickness of its strip adds capacitance:
    ``over_thick_strip_line`` is the attenuation of the run over that of the line as it is
    built, each with its own impedance.
    """
    from openem import spec as sp

    out = pathlib.Path(out)
    parts = ("all", "strip", "planes")
    runs = {"ideal": stripline(out / "ideal", end=SETTLED, **options)}
    for part in parts:
        runs[part] = stripline(out / part, lossy=part, conductivity=conductivity, foil=foil,
                               end=SETTLED, **options)
    curves = {name: np.load(out / name / "curves.npz") for name in runs}
    freq = curves["ideal"]["freq"]
    mid = freq.size // 2                           # the middle of the band, as in the model
    alpha = {part: curves[part]["gamma"].real - curves["ideal"]["gamma"].real for part in parts}
    width, height, side, z0 = (runs["ideal"][key] for key in
                               ("width", "thickness", "side", "z0_ohm"))
    rs = float(conductors.surface_resistance(conductivity, freq[mid]))
    grid = sp.build(describe("stripline", **options)).sim.grid.boundaries.to_list
    x, z = 1e-6 * np.asarray(grid[0]), 1e-6 * np.asarray(grid[2])
    between = (z > -1e-12) & (z < 2e-3 * height * (1 + 1e-9))        # from plane to plane
    per = rs / (2 * z0)              # nepers per metre for each 1/m of resistance over Rs

    def split(strip, lower, upper, _) -> dict:
        return {"all": per * (strip + lower + upper), "strip": per * strip,
                "planes": per * (lower + upper)}

    on_lines = conductors.stripline_on_lines(x, z[between], 1e-3 * width, 1e-3 * height,
                                             foil=1e-3 * foil)
    built = conductors.stripline_with_thickness(1e-3 * width, 1e-3 * height, 1e-3 * foil,
                                                1e-3 * side)
    measured = {part: float(alpha[part][mid]) for part in parts}
    same_rule, thick = split(*on_lines), split(*built)
    z0_built = float(built[3] / np.sqrt(runs["ideal"]["permittivity"]))
    result = {
        "case": "stripline_loss", "conductivity": conductivity, "foil_mm": foil,
        "options": options, "width": width, "thickness": height, "side": side,
        "cells": runs["ideal"]["cells"], "grid": runs["ideal"]["grid"],
        "time_steps": max(run["time_steps"] for run in runs.values()),
        "same_mesh": all(run["grid"] == runs["ideal"]["grid"] for run in runs.values()),
        "seconds": round(sum(run["seconds"] for run in runs.values()), 2),
        "surface_resistance_ohm": rs, "freq_ghz": float(freq[mid] / 1e9), "z0_ohm": z0,
        "z0_static_ohm": runs["ideal"]["static"]["z0"],
        "alpha_np_per_m": measured,
        "alpha_same_rule_np_per_m": same_rule,
        "alpha_thick_strip_np_per_m": thick,
        "over_same_rule": {part: measured[part] / same_rule[part] for part in parts},
        "over_thick_strip": {part: measured[part] / thick[part] for part in parts},
        "same_rule_over_thick_strip": {part: same_rule[part] / thick[part] for part in parts},
        "parts_over_all": (measured["strip"] + measured["planes"]) / measured["all"],
        "alpha_perfect_conductors_np_per_m": float(curves["ideal"]["gamma"].real[mid]),
        "impedance_in_air_ohm": {"same_rule": on_lines[3], "thick_strip": built[3]},
        "z0_thick_strip_ohm": z0_built,
        "over_thick_strip_line": measured["all"] * 2 * z0_built / (rs * sum(built[:3])),
    }
    return _save(out, result, freq=freq,
                 **{f"alpha_{part}": alpha[part] for part in parts})


def board_loss(out, loss_tangent: float = 0.02, line: str = "microstrip", **options) -> dict:
    """Attenuation of a line by the loss of its board, over the whole band: the attenuation
    along the line less that of the same line on a board without loss, on the same mesh, with
    the loss as the conductivity that is right at the middle of the band and with the loss held
    over the band (``"loss": "wideband"`` in the description). ``line`` is "microstrip" or
    "stripline": the board fills a stripline, whose wave is a plane wave in the board, so that
    the closed form has no share of the field in the board to approximate.

    Against each stands the closed form of the board loss with the permittivity that the model
    of the run has at each frequency: a conductivity acts as a loss tangent that goes as one
    over the frequency, the relaxation terms hold the tangent and let the permittivity fall
    slowly. The same loss is taken from the transmission between the two ports, which are a line
    length apart. What the model with the conductivity makes of a board whose loss tangent does
    not change, which is how boards are specified, is given for the two ends of the band.
    """
    from openem import wideband

    out = pathlib.Path(out)
    along = {"microstrip": microstrip, "stripline": stripline}[line]
    runs = {"ideal": along(out / "ideal", end=SETTLED, **options),
            "narrowband": along(out / "narrowband", loss_tangent=loss_tangent, end=SETTLED,
                                **options),
            "wideband": along(out / "wideband", loss_tangent=loss_tangent, loss="wideband",
                              end=SETTLED, **options)}
    curves = {name: np.load(out / name / "curves.npz") for name in runs}
    description = describe(line, **options)
    band = description["frequency"]
    f_lo, f_hi = band["min"] * 1e9, band["max"] * 1e9
    f_mid = 0.5 * (f_lo + f_hi)
    length = 1e-3 * description["objects"][1]["size"][1]
    freq, s_freq = curves["ideal"]["freq"], curves["ideal"]["s_freq"]
    eps = runs["ideal"]["permittivity"]

    def board(name, f):
        if name == "wideband":
            return wideband.permittivity(f, eps, loss_tangent, f_lo, f_hi)
        return eps * (1.0 - 1j * loss_tangent * f_mid / f)

    def closed(name, f, eeff):
        e = board(name, f)
        return lines.dielectric_attenuation(f, e.real, eeff, -e.imag / e.real)

    def through_db(s):
        return -10 * np.log10(np.abs(s[:, 1, 0]) ** 2 / (1 - np.abs(s[:, 0, 0]) ** 2))

    mid = freq.size // 2
    result = {
        "case": "board_loss", "line": line, "loss_tangent": loss_tangent, "options": options,
        "width": runs["ideal"]["width"], "thickness": runs["ideal"]["thickness"],
        "permittivity": eps, "cells": runs["ideal"]["cells"], "grid": runs["ideal"]["grid"],
        "same_mesh": all(run["grid"] == runs["ideal"]["grid"] for run in runs.values()),
        "seconds": round(sum(run["seconds"] for run in runs.values()), 2),
        "freq_ghz": [float(f_lo / 1e9), float(f_mid / 1e9), float(f_hi / 1e9)],
        "terms": len(wideband.constant_loss(f_lo, f_hi).rates),
        "permittivity_wideband": [float(v) for v in board("wideband", np.array(
            [f_lo, f_mid, f_hi])).real],
    }
    kept = {}
    for name in ("narrowband", "wideband"):
        alpha = curves[name]["gamma"].real - curves["ideal"]["gamma"].real
        want = closed(name, freq, curves[name]["eeff"])
        # the same from the transmission, at the frequencies of the ports, with the power that
        # the line reflects taken out (its impedance follows the permittivity of the board)
        extra_db = through_db(curves[name]["s"]) - through_db(curves["ideal"]["s"])
        from_s21 = extra_db * np.log(10) / (20 * length)
        want_s21 = closed(name, s_freq, np.interp(s_freq, freq, curves[name]["eeff"]))
        result[name] = {
            "alpha_np_per_m": [float(alpha[n]) for n in (0, mid, -1)],
            "alpha_closed_form_np_per_m": [float(want[n]) for n in (0, mid, -1)],
            "alpha_relative_error": [float(alpha[n] / want[n] - 1.0) for n in (0, mid, -1)],
            "alpha_relative_error_max": float(np.max(np.abs(alpha / want - 1.0))),
            "alpha_from_s21_np_per_m": [float(from_s21[n]) for n in (0, -1)],
            "alpha_from_s21_relative_error": [float(from_s21[n] / want_s21[n] - 1.0)
                                              for n in (0, -1)],
            "alpha_from_s21_relative_error_max": float(np.max(np.abs(from_s21 / want_s21 - 1.0))),
            "z0_ohm": runs[name]["z0_ohm"], "s11_max_db": runs[name]["s11_max_db"],
        }
        kept.update({f"alpha_{name}": alpha, f"closed_{name}": want,
                     f"alpha_s21_{name}": from_s21, f"closed_s21_{name}": want_s21})
    # a board is specified by a loss tangent that does not change over the band
    constant = lines.dielectric_attenuation(freq, eps, curves["ideal"]["eeff"], loss_tangent)
    for name in ("narrowband", "wideband"):
        result[name]["over_constant_tangent"] = [
            float(kept[f"alpha_{name}"][n] / constant[n]) for n in (0, mid, -1)]
    return _save(out, result, freq=freq, s_freq=s_freq, constant=constant, **kept)


def _modes(out, result: dict, describe_model, closed_form) -> dict:
    """The modes of a resonator along x in the two models of loss, each against the closed form
    of its model: frequencies and quality factors, from the field at a point near the far end.

    Args:
        result: What the result starts with.
        describe_model: ``describe_model(model)``, the description of the resonator in the
            model "narrowband" or "wideband".
        closed_form: ``closed_form(mode, description, model)``, frequency (Hz) and quality
            factor of a mode.
    """
    from openem import em

    from openem import spec as sp

    out = pathlib.Path(out)
    kept, seconds = {}, 0.0
    for model in ("narrowband", "wideband"):
        description = describe_model(model)
        k = sp.LENGTH[description["unit"]]
        length = description["domain"]["size"][0]
        band = description["frequency"]
        # every mode inside the band, and the one above it: its tail reaches the last of them
        closed, m = [], 1
        while not closed or closed[-1][0] <= band["max"] * 1e9:
            closed.append(closed_form(m, description, model))
            m += 1
        modes = len(closed) - 1
        windows = [f * (1.0 + np.linspace(-2.5, 2.5, 21) / q) for f, q in closed]
        freqs = np.unique(np.concatenate(windows))
        probe = em.FieldMonitor(center=((0.5 - boards.OFFSET) * length * k, 0, 0),
                                size=(0, 0, 0), freqs=list(freqs), fields=["Ez"],
                                colocate=False, name="probe")
        built, data, took = fields(description, out / model, monitors=[probe])
        seconds += took
        e = data["probe"].Ez
        response = np.asarray(e.mean(dim=[c for c in e.dims if c != "f"]).values)
        fitted = boards.fit_modes(windows, [response[np.searchsorted(freqs, w)]
                                            for w in windows])[:modes]
        closed = closed[:modes]
        f_fit, q_fit = (np.array([row[n] for row in fitted]) for n in (0, 1))
        f_closed, q_closed = (np.array([row[n] for row in closed]) for n in (0, 1))
        result[model] = {
            **_grid(built),
            "resonance_ghz": [float(v) for v in f_fit / 1e9],
            "resonance_closed_form_ghz": [float(v) for v in f_closed / 1e9],
            "q": [float(v) for v in q_fit], "q_closed_form": [float(v) for v in q_closed],
            "q_relative_error_max": float(np.max(np.abs(q_fit / q_closed - 1.0))),
            "resonance_relative_error_max": float(np.max(np.abs(f_fit / f_closed - 1.0))),
            "fit_misfit_max": float(max(row[2] for row in fitted)),
        }
        kept.update({f"freq_{model}": freqs, f"response_{model}": response})
    # The grid moves the resonances of the two runs alike, so their ratio shows what the two
    # models differ in alone.
    ratio = np.array(result["wideband"]["resonance_ghz"]) / result["narrowband"]["resonance_ghz"]
    want = (np.array(result["wideband"]["resonance_closed_form_ghz"])
            / result["narrowband"]["resonance_closed_form_ghz"])
    result.update(seconds=round(seconds, 2),
                  resonance_ratio=[float(v) for v in ratio],
                  resonance_ratio_closed_form=[float(v) for v in want],
                  resonance_ratio_error_max=float(np.max(np.abs(ratio / want - 1.0))))
    return _save(out, result, **kept)


def board_q(out, loss_tangent: float = 0.02, **options) -> dict:
    """Loss tangent of a board at the frequencies of a band: the quality factors of the modes
    of a resonator that is all board, with the loss as the conductivity that is right at the
    middle of the band and with the loss held over the band, each against the closed form of
    its model. The frequencies of the modes follow the permittivity in the same way: with the
    loss held over the band it falls with the frequency."""

    def describe_model(model: str) -> dict:
        return boards.resonator(loss_tangent=loss_tangent, **options,
                                **({"loss": model} if model == "wideband" else {}))

    def closed_form(mode: int, description: dict, model: str) -> tuple[float, float]:
        band = description["frequency"]
        return boards.resonance(mode, 1e-3 * description["domain"]["size"][0],
                                description["materials"]["board"]["permittivity"], loss_tangent,
                                band["min"] * 1e9, band["max"] * 1e9, model)

    return _modes(out, {"case": "board_q", "loss_tangent": loss_tangent, "options": options},
                  describe_model, closed_form)


def plate_q(out, conductivity: float = 1e5, **options) -> dict:
    """Surface impedance of a metal at the frequencies of a band: the quality factors of the
    modes of a strip of air between two plates of the metal, with the surface resistance of the
    middle of the band and with the surface impedance over the band, each against the closed
    form of its model. The frequencies of the modes show the reactance, which only the second
    has: the field inside the plates lowers every resonance."""

    def describe_model(model: str) -> dict:
        return conductors.plates(conductivity, **options,
                                 **({"loss": model} if model == "wideband" else {}))

    def closed_form(mode: int, description: dict, model: str) -> tuple[float, float]:
        band = description["frequency"]
        return conductors.plate_resonance(
            mode, 1e-3 * description["domain"]["size"][0],
            1e-3 * description["objects"][1]["size"][2], conductivity,
            band["min"] * 1e9, band["max"] * 1e9, model)

    return _modes(out, {"case": "plate_q", "conductivity": conductivity, "options": options},
                  describe_model, closed_form)


CASES = {"sheen_filter": sheen_filter, "sheen_coupler": sheen_coupler,
         "sheen_patch": sheen_patch, "microstrip": microstrip, "coupled": coupled,
         "coplanar": coplanar, "coplanar_loss": coplanar_loss,
         "stripline": stripline, "stripline_loss": stripline_loss,
         "via": via, "line_balance": line_balance, "dipole": dipole, "monopole": monopole,
         "patch_pattern": patch_pattern, "patch_array": arrays.measure, "tutorial": tutorial,
         "example": example,
         "waveguide_loss": waveguide_loss, "cavity_q": cavity_q,
         "round_cavity_q": round_cavity_q, "coax_loss": coax_loss,
         "coax_resonance": coax_resonance, "microstrip_loss": microstrip_loss,
         "coupled_loss": coupled_loss, "board_loss": board_loss, "board_q": board_q,
         "plate_q": plate_q, "commercial": commercial.commercial, **periodic.CASES}


def run(case: str, out: str, **options) -> dict:
    """Run one case by name (the entry used by job scripts)."""
    return CASES[case](out, **options)


def main(argv) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "--list":
        for name, fn in CASES.items():
            print(f"{name:16s} {fn.__doc__.strip().splitlines()[0]}")
        return 0
    case, out, options = argv[0], None, {}
    rest = argv[1:]
    while rest:
        word = rest.pop(0)
        if word == "--out":
            out = rest.pop(0)
        elif "=" in word:
            name, value = word.split("=", 1)
            try:
                options[name] = json.loads(value)
            except ValueError:
                options[name] = value
        else:
            raise SystemExit(f"cannot read the argument {word!r}")
    result = run(case, out or f"validation_out/{case}", **options)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
