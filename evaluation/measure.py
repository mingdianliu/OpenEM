# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Numbers read from the folder of a finished run.

Each measure is a function ``f(run, **arguments) -> float or None`` (None: the run does not hold
what the measure needs, for example no far-field monitor). Frequencies are in GHz, levels in dB.
"""

from __future__ import annotations

import json
import pathlib
import re

import numpy as np

C0 = 299_792_458.0


class Run:
    """The files of a finished run."""

    def __init__(self, folder) -> None:
        from openem import rf

        self.folder = pathlib.Path(folder)
        path = self.folder / "ports.npz"
        self.ports = rf.PortData.load(path) if path.exists() else None
        listing = self.folder / "monitors.json"
        self.monitors = json.loads(listing.read_text()) if listing.exists() else []
        self._arrays = None

    @property
    def arrays(self):
        if self._arrays is None:
            path = self.folder / "monitors.npz"
            self._arrays = dict(np.load(path, allow_pickle=False)) if path.exists() else {}
        return self._arrays

    @property
    def ghz(self) -> np.ndarray:
        return self.ports.freqs / 1e9

    def port(self, wanted: str | None = None) -> str | None:
        """The port a task calls ``wanted``: the same name, or the same name once "port", "p"
        and punctuation are dropped ("Port 1", "p1" and "1" are one port). Without a name: the
        first driven port."""
        if self.ports is None:
            return None
        names = self.ports.names
        if wanted is None:
            driven = [n for n in names if n in self.ports.v]
            return driven[0] if driven else None
        if wanted in names:
            return wanted

        def key(name):
            k = re.sub(r"[^a-z0-9]", "", str(name).lower())
            return re.sub(r"^(port|p)(?=\d)", "", k)

        same = [n for n in names if key(n) == key(wanted)]
        if same:
            return same[0]
        return names[0] if len(names) == 1 else None

    def s(self, out: str | None, inp: str | None) -> np.ndarray | None:
        out, inp = self.port(out), self.port(inp)
        if out is None or inp is None or inp not in self.ports.v:
            return None
        return self.ports.s_param(out, inp)

    def far_field(self, f_ghz: float | None, port: str | None = None) -> dict | None:
        """The summary of the far-field monitor at the recorded frequency nearest to ``f_ghz``,
        with its arrays; None when there is no far field within 2 % of that frequency."""
        entries = [m for m in self.monitors if m["type"] == "far_field"]
        name = self.port(port)
        if name is not None:
            entries = [m for m in entries if m["run"] == name] or entries
        if not entries:
            return None
        e = entries[0]
        freqs = np.array([row["frequency_hz"] for row in e["summary"]]) / 1e9
        n = int(np.argmin(np.abs(freqs - f_ghz))) if f_ghz is not None else len(freqs) // 2
        if f_ghz is not None and abs(freqs[n] - f_ghz) > 0.02 * f_ghz:
            return None
        return {"summary": e["summary"][n], "theta": self.arrays[e["key"] + "_theta"],
                "phi": self.arrays[e["key"] + "_phi"], "d": self.arrays[e["key"] + "_d"][n]}

    def flux(self, wanted: str) -> tuple[np.ndarray, np.ndarray] | None:
        """Frequencies (GHz) and values of the flux monitor whose name holds ``wanted``."""
        for m in self.monitors:
            if m["type"] == "flux" and wanted.lower() in m["monitor"].lower():
                return self.arrays[m["key"] + "_f"] / 1e9, self.arrays[m["key"] + "_v"]
        return None


def _db(s) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(s), 1e-15))


def _at(f, y, x):
    """``y`` (complex allowed) at ``x`` by linear interpolation; None outside the range."""
    if x < f[0] - 1e-9 or x > f[-1] + 1e-9:
        return None
    if np.iscomplexobj(y):
        return complex(np.interp(x, f, y.real) + 1j * np.interp(x, f, y.imag))
    return float(np.interp(x, f, y))


def _window(f, lo, hi):
    lo = f[0] if lo is None else lo
    hi = f[-1] if hi is None else hi
    return np.where((f >= lo - 1e-9) & (f <= hi + 1e-9))[0]


def _minimum(f, y, lo=None, hi=None):
    """Position and value of the minimum of ``y`` in a window, refined by a parabola."""
    pick = _window(f, lo, hi)
    if pick.size < 3:
        return None
    k = int(pick[np.argmin(y[pick])])
    if 0 < k < f.size - 1:
        a, b, c = y[k - 1], y[k], y[k + 1]
        den = a - 2 * b + c
        if den > 0:
            t = 0.5 * (a - c) / den
            return float(f[k] + t * (f[k + 1] - f[k])), float(b - 0.25 * (a - c) * t)
    return float(f[k]), float(y[k])


def dip_ghz(run, port=None, f_lo=None, f_hi=None):
    """Frequency of the lowest reflection of a port within a window."""
    s = run.s(port, port)
    got = None if s is None else _minimum(run.ghz, _db(s), f_lo, f_hi)
    return None if got is None else got[0]


def dip_db(run, port=None, f_lo=None, f_hi=None):
    """The reflection at that frequency."""
    s = run.s(port, port)
    got = None if s is None else _minimum(run.ghz, _db(s), f_lo, f_hi)
    return None if got is None else got[1]


def s_db(run, out=None, inp=None, f=None):
    """|S(out, inp)| at a frequency."""
    s = run.s(out, inp)
    v = None if s is None else _at(run.ghz, s, f)
    return None if v is None else float(_db(v))


def min_ghz(run, out=None, inp=None, f_lo=None, f_hi=None):
    """Frequency of the minimum of |S(out, inp)| within a window (a notch)."""
    s = run.s(out, inp)
    got = None if s is None else _minimum(run.ghz, _db(s), f_lo, f_hi)
    return None if got is None else got[0]


def max_db(run, out=None, inp=None, f_lo=None, f_hi=None):
    """The largest |S(out, inp)| within a window."""
    s = run.s(out, inp)
    if s is None:
        return None
    pick = _window(run.ghz, f_lo, f_hi)
    return float(_db(s)[pick].max()) if pick.size else None


def _peak(f, y, lo=None, hi=None):
    """Position and value of the maximum of a level ``y`` (dB) in a window, refined by a
    parabola through the powers of the three points around it, as the results chat does it."""
    pick = _window(f, lo, hi)
    if pick.size < 3:
        return None
    k = int(pick[np.argmax(y[pick])])
    if 0 < k < f.size - 1:
        a, b, c = 10.0 ** (y[k - 1:k + 2] / 10.0)
        den = a - 2 * b + c
        if den < 0:
            t = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
            top = b - 0.25 * (a - c) * t
            step = f[k + 1] - f[k] if t >= 0 else f[k] - f[k - 1]
            return float(f[k] + t * step), float(10 * np.log10(top)), k
    return float(f[k]), float(y[k]), k


def max_ghz(run, out=None, inp=None, f_lo=None, f_hi=None):
    """Frequency of the maximum of |S(out, inp)| within a window (a transmission peak)."""
    s = run.s(out, inp)
    got = None if s is None else _peak(run.ghz, _db(s), f_lo, f_hi)
    return None if got is None else got[0]


def peak_db(run, out=None, inp=None, f_lo=None, f_hi=None):
    """|S(out, inp)| at that peak."""
    s = run.s(out, inp)
    got = None if s is None else _peak(run.ghz, _db(s), f_lo, f_hi)
    return None if got is None else got[1]


def peak_width_mhz(run, out=None, inp=None, f_lo=None, f_hi=None, drop_db=3.0):
    """Width of the band around that peak in which |S(out, inp)| stays within ``drop_db`` of
    it."""
    s = run.s(out, inp)
    got = None if s is None else _peak(run.ghz, _db(s), f_lo, f_hi)
    if got is None:
        return None
    f, y, k, level = run.ghz, _db(s), got[2], got[1] - drop_db
    lo = hi = None
    for i in range(k, 0, -1):
        if y[i - 1] < level:
            lo = f[i - 1] + (f[i] - f[i - 1]) * (level - y[i - 1]) / (y[i] - y[i - 1])
            break
    for i in range(k, f.size - 1):
        if y[i + 1] < level:
            hi = f[i] + (f[i + 1] - f[i]) * (level - y[i]) / (y[i + 1] - y[i])
            break
    return None if lo is None or hi is None else float(1e3 * (hi - lo))


def cross_ghz(run, out=None, inp=None, level_db=-3.0, f_lo=None, f_hi=None, rising=False):
    """The first frequency of a window at which |S(out, inp)| passes a level, falling through
    it by default."""
    s = run.s(out, inp)
    if s is None:
        return None
    pick = _window(run.ghz, f_lo, f_hi)
    f, y = run.ghz[pick], _db(s)[pick]
    d = (y - level_db) if rising else (level_db - y)
    k = np.where((d[:-1] < 0) & (d[1:] >= 0))[0]
    if not k.size:
        return None
    k = int(k[0])
    return float(f[k] + (f[k + 1] - f[k]) * (-d[k]) / (d[k + 1] - d[k]))


def bandwidth_mhz(run, port=None, f_lo=None, f_hi=None, level_db=-10.0):
    """Width of the band around the lowest reflection in which it stays below a level."""
    s = run.s(port, port)
    if s is None:
        return None
    f, y = run.ghz, _db(s)
    pick = _window(f, f_lo, f_hi)
    if pick.size < 3:
        return None
    k = int(pick[np.argmin(y[pick])])
    if y[k] > level_db:
        return None
    lo = hi = None
    for i in range(k, 0, -1):
        if y[i - 1] > level_db:
            lo = f[i - 1] + (f[i] - f[i - 1]) * (level_db - y[i - 1]) / (y[i] - y[i - 1])
            break
    for i in range(k, f.size - 1):
        if y[i + 1] > level_db:
            hi = f[i] + (f[i + 1] - f[i]) * (level_db - y[i]) / (y[i + 1] - y[i])
            break
    return None if lo is None or hi is None else float(1e3 * (hi - lo))


def resistance(run, port=None, f=None):
    """Real part of the input impedance at a frequency, in ohms."""
    name = run.port(port)
    v = None if name is None else _at(run.ghz, run.ports.z_in(name), f)
    return None if v is None else float(v.real)


def reactance(run, port=None, f=None):
    """Imaginary part of the input impedance at a frequency, in ohms."""
    name = run.port(port)
    v = None if name is None else _at(run.ghz, run.ports.z_in(name), f)
    return None if v is None else float(v.imag)


def effective_permittivity(run, out=None, inp=None, length_mm=None, f_lo=None, f_hi=None):
    """Effective permittivity of a line from the slope of the phase of its transmission:
    ``(c * delay / length)^2``, the delay fitted over a window."""
    s = run.s(out, inp)
    if s is None:
        return None
    pick = _window(run.ghz, f_lo, f_hi)
    if pick.size < 4:
        return None
    phase = np.unwrap(np.angle(s[pick]))
    slope = np.polyfit(2e9 * np.pi * run.ghz[pick], phase, 1)[0]      # radians per (rad/s)
    return float((C0 * abs(slope) / (length_mm * 1e-3)) ** 2)


def _far(run, f, port, key):
    far = run.far_field(f, port)
    return None if far is None else far["summary"].get(key)


def directivity_dbi(run, f=None, port=None):
    return _far(run, f, port, "directivity_dbi")


def gain_dbi(run, f=None, port=None):
    return _far(run, f, port, "gain_dbi")


def realized_gain_dbi(run, f=None, port=None):
    return _far(run, f, port, "realized_gain_dbi")


def radiation_efficiency(run, f=None, port=None):
    return _far(run, f, port, "radiation_efficiency")


def peak_theta_deg(run, f=None, port=None):
    return _far(run, f, port, "peak_theta_deg")


def beamwidth_deg(run, f=None, plane="xz", port=None):
    far = run.far_field(f, port)
    return None if far is None else far["summary"]["beamwidth_deg"].get(plane)


def pattern_dbi(run, f=None, plane="xz", angle_deg=0.0, port=None):
    """Directivity in one direction of a principal plane (angles as in the results chat)."""
    far = run.far_field(f, port)
    if far is None:
        return None
    theta, phi, d = far["theta"], far["phi"], far["d"]
    q = (phi.size - 1) // 4
    if plane == "xy":
        value = _at(phi, d[(theta.size - 1) // 2], angle_deg % 360.0)
    else:
        j = {"xz": 0, "yz": q}[plane] + (2 * q if angle_deg < 0 else 0)
        value = _at(theta, d[:, j], abs(angle_deg))
    return None if value is None or value <= 0 else float(10 * np.log10(value))


def front_to_back_db(run, f=None, plane="xy", angle_deg=0.0, port=None):
    """Directivity in one direction of a principal plane over that in the opposite direction."""
    if plane == "xy":
        opposite = (angle_deg + 180.0) % 360.0
    else:
        opposite = angle_deg - 180.0 if angle_deg > 0 else angle_deg + 180.0
    front = pattern_dbi(run, f, plane, angle_deg, port)
    back = pattern_dbi(run, f, plane, opposite, port)
    return None if front is None or back is None else front - back


def transmittance(run, f=None, through="trans", back="refl"):
    """Share of the incident power that passes: the flux through the far monitor over the sum
    of it and the flux thrown back (the two monitors are found by a part of their names)."""
    t, r = run.flux(through), run.flux(back)
    if t is None or r is None:
        return None
    a, b = _at(t[0], np.abs(t[1]), f), _at(r[0], np.abs(r[1]), f)
    return None if a is None or b is None or a + b <= 0 else float(a / (a + b))


def stop_ghz(run, f_lo=None, f_hi=None, through="trans", back="refl"):
    """Frequency within a window at which the least share of the power passes (see
    :func:`transmittance`)."""
    t, r = run.flux(through), run.flux(back)
    if t is None or r is None or t[0].shape != r[0].shape:
        return None
    a, b = np.abs(t[1]), np.abs(r[1])
    got = _minimum(t[0], a / np.maximum(a + b, 1e-300), f_lo, f_hi)
    return None if got is None else got[0]


MEASURES = {f.__name__: f for f in (
    dip_ghz, dip_db, s_db, min_ghz, max_ghz, peak_db, peak_width_mhz, max_db, cross_ghz,
    bandwidth_mhz, resistance, reactance, effective_permittivity, directivity_dbi, gain_dbi,
    realized_gain_dbi, radiation_efficiency, peak_theta_deg, beamwidth_deg, pattern_dbi,
    front_to_back_db, transmittance, stop_ghz)}


def measure(run: Run, spec: dict):
    """The value of ``{"measure": name, ...arguments}`` for a run; None when it has none."""
    args = {k: v for k, v in spec.items() if k != "measure"}
    try:
        value = MEASURES[spec["measure"]](run, **args)
    except (KeyError, IndexError, ValueError, TypeError):
        return None
    return None if value is None or not np.isfinite(value) else float(value)


def close(value, reference, tolerance: dict) -> bool:
    """Whether ``value`` is within ``{"rel": r}`` and/or ``{"abs": a}`` of ``reference``, or
    inside ``{"below": x}`` / ``{"above": x}`` when there is no reference to meet."""
    if value is None:
        return False
    if "below" in tolerance or "above" in tolerance:
        return (value <= tolerance.get("below", np.inf)) and (value >= tolerance.get("above", -np.inf))
    if reference is None:
        return False
    err = abs(value - reference)
    ok = True
    if "rel" in tolerance:
        ok = ok and err <= tolerance["rel"] * abs(reference)
    if "abs" in tolerance:
        ok = ok and err <= tolerance["abs"]
    return bool(ok)
