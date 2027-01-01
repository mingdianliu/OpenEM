# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Objects in a plane wave, closed cavities and a dipole: pages that report numbers other than
S-parameters. Each function here runs its example in the folder ``out`` and returns the result with the
numbers it has under ``values``, and under ``exact`` what a closed form or a series gives for them; those of
the pages are in :data:`PUBLISHED`, under the same names. ``validation.comsol`` tells what the models
share."""

from __future__ import annotations

import pathlib

import numpy as np

from validation import conductors, tutorials
from validation.comsol.shapes import antenna, many, port, rod

C0 = 299_792_458.0

PUBLISHED = {
    # the plots of the two show the series and the points of the program on it
    "rcs_sphere": {"values": {"error at 0.164 wavelengths, 12 elements": 0.004}},
    "rcs_sphere_bem": {},
    "rcs_sphere_asymptotic": {"values": {"backward dBsm": -21.06}},
    "cylinder_orientation": {"values": {"along the rod dBsm": -12.2743, "across the rod dBsm": -34.3573}},
    "magnetic_frill": {"values": {"resistance": 76.00, "reactance": 15.98}},
    "cavity_resonators": {"values": {
        "box GHz": 9.273, "box Q": 7770, "cylinder GHz": 9.411, "cylinder Q": 8065,
        "sphere GHz": 9.697, "sphere Q": 14641}},
}
SWEEP = {"cavity_resonators": [{"shape": s} for s in ("box", "cylinder", "sphere")]}


def _in_a_wave(name, objects, half, size, low, high, points, polarization, axis, direction, cells,
               materials=None, **mesh) -> dict:
    """``half`` is that of the box that holds the wave and ``size`` the side of the domain, in mm."""
    return {"title": name, "unit": "mm",
            "frequency": {"min": low, "max": high, "unit": "GHz", "points": points},
            "materials": materials or {}, "objects": objects,
            "sources": [{"type": "plane_wave", "axis": axis, "direction": direction,
                         "position": -half if direction == "+" else half, "polarization": polarization}],
            "domain": {"center": [0, 0, 0], "size": [size] * 3},
            "mesh": {"cells_per_wavelength": cells, **mesh}}


def _cross_sections(out, name, description, half) -> tuple:
    """The radar cross-section in m^2 over (frequency, theta, phi), the directions and what the run says."""
    from openem import farfield
    from validation import run as cases

    built, patterns, _, incident, seconds = cases.scattered(out, description, 1e3 * half, name)
    sigma = np.stack([4 * np.pi * 2 * farfield.ETA0 * p.intensity / abs(e) ** 2
                      for p, e in zip(patterns, incident)])
    return (sigma, patterns[0].theta, patterns[0].phi, np.asarray(built.freqs),
            {**cases._grid(built), "seconds": round(seconds, 2)})


def _result(out, which, options, info, values, exact=None, **curves) -> dict:
    from validation import run as cases

    return cases._save(out, {"case": "commercial", "which": which, "options": options, **info,
                             "values": values, "exact": exact or {}}, **curves)


def _sphere(out, which, radius, low, high, points, cells, half, size) -> tuple:
    """A conducting sphere of ``radius`` mm under a wave along +x with its field along z, and the series."""
    ball = {"name": "sphere", "shape": "sphere", "center": [0, 0, 0], "radius": radius, "material": "pec"}
    description = _in_a_wave(which, [ball], half, size, low, high, points, "z", "x", "+", cells,
                               conformal=True)
    sigma, theta, phi, f, info = _cross_sections(out, which, description, half)
    shadow = np.pi * (radius * 1e-3) ** 2
    x = 2 * np.pi * f / C0 * radius * 1e-3
    i, back = theta.size // 2, phi.size // 2                            # theta 90, phi 180 degrees
    grid = np.meshgrid(theta, phi, indexing="ij")
    series = np.stack([shadow * tutorials.sphere_rcs(v, *grid) for v in x])
    return sigma, series, x, (i, back), phi, f, info


def _small_sphere(out, which, radius, x_low, x_high, fine) -> dict:
    """The backward cross-section over the circumference in wavelengths."""
    k = C0 / (2 * np.pi * radius * 1e-3) / 1e9                          # GHz where the circumference is 1
    sigma, series, x, (i, back), _, f, info = _sphere(
        out, which, radius, x_low * k, x_high * k, 61, 20 * fine, 1.875 * radius, 6 * radius)
    got, true = sigma[:, i, back], series[:, i, back]
    error = np.abs(10 * np.log10(got / true))
    shadow = np.pi * (radius * 1e-3) ** 2
    at = int(np.argmin(np.abs(x - 2 * np.pi * 0.16363636)))
    return _result(out, which, {"which": which, "fine": fine}, info, {
        "largest error dB": float(error.max()), "rms error dB": float(np.sqrt(np.mean(error ** 2))),
        "error at 0.164 wavelengths": float(got[at] / true[at] - 1),
        "largest over the shadow": float(got.max() / shadow)},
        {"largest over the shadow": float(true.max() / shadow)},
        freq=f, circumference=x, backward=got, series=true)


def rcs_sphere(out, fine: float = 1.0) -> dict:
    """"Computing the Radar Cross Section of a Perfectly Conducting Sphere": 5 cm of radius, 0.1 to 0.8
    wavelengths."""
    return _small_sphere(out, "rcs_sphere", 50.0, 0.2 * np.pi, 1.6 * np.pi, fine)


def rcs_sphere_bem(out, fine: float = 1.0) -> dict:
    """"RCS of a Metallic Sphere Using the Boundary Element Method": 1 m of radius, with a circumference
    of 0.4 to 4 wavelengths."""
    return _small_sphere(out, "rcs_sphere_bem", 1000.0, 0.4, 4.0, fine)


def rcs_sphere_asymptotic(out, fine: float = 1.0) -> dict:
    """"Fast Asymptotic Radar Cross-Section Analysis of a Conductive Sphere": a radius of five wavelengths at
    30 GHz. The page takes the currents of geometrical optics, this is the whole solution."""
    radius = 5e3 * C0 / 30e9
    sigma, series, _, (i, back), phi, f, info = _sphere(
        out, "rcs_sphere_asymptotic", radius, 29.7, 30.3, 3, 15 * fine, radius + 8, 2 * radius + 32)
    cut, true = sigma[1, i], series[1, i]

    def ends(values):
        return {"backward dBsm": float(10 * np.log10(values[back])),
                "forward dBsm": float(10 * np.log10(values[0]))}

    return _result(out, "rcs_sphere_asymptotic", {"which": "rcs_sphere_asymptotic", "fine": fine}, info,
                   ends(cut), ends(true), freq=f, phi=np.degrees(phi), cut=cut, series=true)


def cylinder_orientation(out, fine: float = 1.0) -> dict:
    """"Detecting the Orientation of a Metallic Cylinder Embedded in a Dielectric Shell": a rod of copper of
    150 mm x 20 mm in a shell of foam, under a wave at 1 GHz across it. The page turns the polarization;
    its cross-section is that of the two polarizations here, along and across the rod, mixed."""
    ball = {"shape": "sphere", "center": [0, 0, 0]}
    objects = [{**ball, "name": "shell", "radius": 160, "material": "foam"},
               {**ball, "name": "inside", "radius": 140, "material": "air"},
               rod("rod", (-75, 75), (0, 0), (0, 0), 10.0, "x")]
    values, info, kept = {}, {}, {}
    for name, polarization in (("along", "x"), ("across", "y")):
        description = _in_a_wave(
            "cylinder_orientation", objects, 200, 600, 0.95, 1.05, 3, polarization, "z", "-", 20 * fine,
            {"foam": {"permittivity": 1.03}}, conformal=True, min_cells={"rod": many((0, 10, 10), fine)})
        sigma, _, _, f, info = _cross_sections(
            pathlib.Path(out) / name, "cylinder_orientation", description, 200)
        kept[name] = sigma[1]
        values[f"{name} the rod dBsm"] = float(10 * np.log10(sigma[1, 0].mean()))       # back, towards +z
    return _result(out, "cylinder_orientation", {"which": "cylinder_orientation", "fine": fine}, info, values,
                   freq=f, **kept)


def magnetic_frill(out, fine: float = 1.0) -> dict:
    """"Dipole Antenna Impedance with a Magnetic Frill": a dipole of 0.47 wavelengths at 1 GHz. The ring of
    magnetic current of the page is a port in a gap of 1 mm here, without the capacitor of its ends."""
    from validation import run as cases
    from validation.commercial import without_capacitor

    half, r, gap = 70.5, 1.5, 1.0
    arms = [rod(n, (0, 0), (0, 0), sorted((s * gap / 2, s * half)), r, "z")
            for n, s in (("upper", 1), ("lower", -1))]
    feed = port("feed", (0, 0, 0), (1.4 * r, 1.4 * r, gap))
    description = antenna("magnetic_frill", arms, feed, 0.9, 1.1, 41, [0.99931], 120, fine=fine,
                          max_step={}, run={"shutoff": 1e-7})
    description["mesh"].update(
        conformal=True, min_cells={n: many((8, 8, 40), fine) for n in ("upper", "lower")})
    result, curves = cases._antenna("commercial", "magnetic_frill", out, description,
                                    {"which": "magnetic_frill", "fine": fine})
    s = without_capacitor(curves["freq"], curves["s"][:, 0, 0], r * 1e-3, gap * 1e-3)
    z = 50 * (1 + s) / (1 - s)
    at = [float(np.interp(0.99931e9, curves["freq"], part)) for part in (z.real, z.imag)]
    return cases._save(out, {**result, "values": {"resistance": at[0], "reactance": at[1]}, "exact": {}},
                       **curves)


def cavity_resonators(out, fine: float = 1.0, shape: str = "box") -> dict:
    """"Computing Q Factors and Resonant Frequencies of Cavity Resonators": a box of 0.9 in x 0.9 in x 0.4 in,
    a cylinder of the same height and a sphere, with walls of 5.7e7 S/m."""
    from validation import run as cases

    sigma, inch = 5.7e7, 25.4
    if shape == "box":
        a, b = 0.9 * inch, 0.4 * inch
        r = cases.cavity_q(out, sigma, a=a, b=b, d=a, cells=tuple(many((24, 12, 24), fine)))
        got, true = (r["resonance_hz"], r["q"]), (r["resonance_closed_form_hz"], r["q_closed_form"])
    elif shape == "cylinder":
        r = cases.round_cavity_q(out, sigma, radius=0.48 * inch, height=0.4 * inch,
                                 cells=tuple(many((30, 30, 12), fine)))
        got, true = (r["resonance_hz"], r["q"]), (r["resonance_closed_form_hz"], r["q_closed_form"])
    else:
        radius, root = 13.5, 2.743707                       # the lowest TM mode: d/dx (x j1(x)) = 0
        f = root * C0 / (2 * np.pi * radius * 1e-3)
        rs = float(conductors.surface_resistance(sigma, f))
        q = conductors.ETA0 / (2 * rs) * root * (1 - 2 / root ** 2)
        description = conductors.round_cavity(
            sigma, radius=radius, height=2 * radius, cells=tuple(many((30,) * 3, fine)),
            time=np.log(1 / conductors.DECAY) * q / (2 * np.pi * f))
        description["objects"][1] = {"name": "inside", "shape": "sphere", "center": [0, 0, 0],
                                     "radius": radius, "material": "air"}
        description["frequency"].update(min=f / 1e9 - 0.75, max=f / 1e9 + 0.75)
        two = cases.resonance(out, description, "Ez", (0.5e3 * radius, 0, 0.5e3 * radius), f, q)
        r = {**cases._grid(two["built"]), "seconds": round(two["seconds"], 2)}
        got, true = (two["f"], two["q"]), (f, q)
    info = {k: r[k] for k in ("cells", "grid", "time_steps", "seconds")}

    def named(pair):
        return {f"{shape} GHz": pair[0] / 1e9, f"{shape} Q": pair[1]}

    options = {"which": "cavity_resonators", "fine": fine, "shape": shape}
    return _result(out, "cavity_resonators", options, info, named(got), named(true))


MEASURES = (
    rcs_sphere,
    rcs_sphere_bem,
    rcs_sphere_asymptotic,
    cylinder_orientation,
    magnetic_frill,
    cavity_resonators)
