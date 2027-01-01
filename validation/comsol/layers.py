# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""More modes of cross-sections, as in ``validation.comsol.modes``: of flat layers, whose exact index is a
zero of the transfer matrix, and of square cores."""

from __future__ import annotations

import time

import numpy as np

from openem import em
from validation.comsol.gratings import transfer
from validation.comsol.modes import C0, _both, _index, _lines, _modes, _result

#: What the pages report: printed, or read off their plots.
PUBLISHED = {
    "directional_coupler": {"values": {
        "even, along y": 3.4716717, "odd, along y": 3.4714219,
        "even, along x": 3.47166, "odd, along x": 3.47142}},
    "optically_anisotropic_waveguide": {"values": {
        "along y at 6": 2.126, "along y at 10": 2.209, "along y at 15": 2.254,
        "along x at 6": 2.067, "along x at 10": 2.111, "along x at 15": 2.143}},
    "metal_air_surface_plasmon_polariton": {"values": {
        "passed over 2 um at 400 nm": 0.61, "passed over 2 um at 500 nm": 0.907,
        "passed over 2 um at 600 nm": 0.96}},
    "thin_metal_surface_plasmon_polariton": {"values": {
        "1e8/m at 5.00 eV": 0.43, "1e8/m at 6.01 eV": 0.815, "1e8/m at 6.43 eV": 1.17,
        "1e8/m at 8.54 eV": 0.54}},
}
#: Metal is averaged by volume: its flat faces lie on lines of the grid.
FLAT = em.SubpixelSpec(metal=em.VolumetricAveraging())


def layered_index(wavelength: float, pol: str, permittivities, thicknesses, guess: complex) -> complex:
    """The index of the mode of a stack of layers next to ``guess``, by the secant method."""
    def f(n):
        return transfer(wavelength, n, pol, permittivities, thicknesses)[0][0, 0]

    a, b = complex(guess), guess * 1.001 + 1e-4j
    fa, fb = f(a), f(b)
    for _ in range(100):
        a, b, fa = b, b - fb * (b - a) / (fb - fa), fb
        fb = f(b)
        if abs(b - a) < 1e-12 * abs(b):
            return b
    raise ValueError(f"no mode found next to {guess}")


def _slab(low: float, high: float, medium):
    return em.Structure(geometry=em.Box.from_bounds((low, -em.inf, -em.inf), (high, em.inf, em.inf)),
                        medium=medium)


NOTHING = np.array([-0.5, 0.5])                           # one cell along an axis where nothing changes


def dielectric_slab_waveguide(out, fine: float = 1.0) -> dict:
    """"Dielectric Slab Waveguide": a slab of 1 um with an index of 1.5 in air at 1.55 um, E along the slab.
    The page compares with the same exact index."""
    started, step = time.perf_counter(), 0.05 / fine
    modes = _modes(_both((0, step), (1, step), (6, 1)), NOTHING, em.Medium(),
                   [_slab(-0.5, 0.5, em.Medium(permittivity=2.25))], C0 / 1.55, 2, 1.3)
    e = np.abs(modes.Ey.values[:, 0, 0, 0]).max(axis=0) > np.abs(modes.Ex.values[:, 0, 0, 0]).max(axis=0)
    return _result(out, "dielectric_slab_waveguide", {"fine": fine}, modes, started,
                   {"index": float(_index(modes)[e][0].real)},
                   {"index": layered_index(1.55, "s", [1, 2.25, 1], [1.0], 1.3).real})


def directional_coupler(out, fine: float = 1.0) -> dict:
    """"Directional Coupler": two cores of 3 um x 3 um, 3 um apart, 0.005 above the index of 3.47 around
    them, at 1.15 um. The light goes over from one to the other in half a wavelength over the difference of
    the even and the odd index."""
    started, step, values = time.perf_counter(), 0.25 / fine, {}
    cores = [em.Structure(geometry=em.Box(center=(s * 3, 0, 0), size=(3, 3, em.inf)),
                          medium=em.Medium(permittivity=3.475 ** 2)) for s in (-1, 1)]
    for name, walls in (("even, along y", (1, -1)), ("odd, along y", (-1, -1)), ("even, along x", (-1, 1)),
                        ("odd, along x", (1, 1))):
        modes = _modes(_both((0, step), (1.5, step), (4.5, step), (9, 1)),
                       _both((0, step), (1.5, step), (6, 1)), em.Medium(permittivity=3.47 ** 2), cores,
                       C0 / 1.15, 1, 3.475, symmetry=walls)
        values[name] = float(_index(modes)[0].real)
    return _result(out, "directional_coupler", {"fine": fine}, modes, started, values)


def optically_anisotropic_waveguide(out, fine: float = 1.0) -> dict:
    """"Optically Anisotropic Waveguide", the first of its two cases: a square core whose permittivity is 2.19
    along x and 2.31 across, in 2.05, at 1.55 um. The square of the index of the two lowest modes, polarized
    along y and x, where the width is 6, 10 and 15 over the wave number."""
    started, values = time.perf_counter(), {}
    low, high = em.Medium(permittivity=2.19), em.Medium(permittivity=2.31)
    for across in (6, 10, 15):
        half = across * 1.55 / (4 * np.pi)
        cell = half / round(10 * fine)
        x = _both((0, cell), (half, cell), (2 * half, 2 * cell), (half + 5, 1))
        core = em.Structure(geometry=em.Box(size=(2 * half, 2 * half, em.inf)),
                            medium=em.AnisotropicMedium(xx=low, yy=high, zz=high))
        for name, walls in (("y", (1, -1)), ("x", (-1, 1))):
            modes = _modes(x, x, em.Medium(permittivity=2.05), [core], C0 / 1.55, 1, 1.52, symmetry=walls)
            values[f"along {name} at {across}"] = float(_index(modes)[0].real ** 2)
    return _result(out, "optically_anisotropic_waveguide", {"fine": fine}, modes, started, values)


def metal_air_surface_plasmon_polariton(out, fine: float = 1.0) -> dict:
    """"Simulation of Metal-Air Surface Plasmon Polariton Propagation and Dispersion": the wave along a flat
    face of silver (Johnson and Christy), and what is left of its power after 2 um."""
    started, values, exact = time.perf_counter(), {}, {}
    table = np.array([[0.3974, 0.05, 2.07], [0.4959, 0.05, 3.093], [0.5821, 0.05, 3.858],
                      [0.6168, 0.06, 4.152]])
    x = _lines((-0.4, 0.01 / fine), (-0.1, 0.0025 / fine), (0.1, 0.01 / fine), (0.6, 0.05 / fine), (5, 1))
    for wl in (0.4, 0.5, 0.6):
        n, k = (np.interp(wl, table[:, 0], table[:, i]) for i in (1, 2))
        eps = complex(n, k) ** 2
        silver = em.medium_from_nk(float(n), float(k), C0 / wl)
        known = complex(np.sqrt(eps / (1 + eps)))
        modes = _modes(x, NOTHING, em.Medium(), [_slab(-10, 0, silver)], C0 / wl, 1, known.real,
                       subpixel=FLAT)
        for into, index in ((values, complex(_index(modes)[0])), (exact, known)):
            into[f"index at {1e3 * wl:.0f} nm"] = index.real
            into[f"passed over 2 um at {1e3 * wl:.0f} nm"] = float(np.exp(-8 * np.pi / wl * abs(index.imag)))
    return _result(out, "metal_air_surface_plasmon_polariton", {"fine": fine}, modes, started, values, exact)


def thin_metal_surface_plasmon_polariton(out, fine: float = 1.0) -> dict:
    """"Dispersion of Surface Plasmon Polariton in Thin Metal Embedded in Dielectric": 12 nm of aluminium
    between layers of 4 nm with an index of 2, in air. The propagation constant of the slow wave at three
    energies of the light, and of the fast one at the last."""
    started, values, exact = time.perf_counter(), {}, {}
    metal = em.material_library["Al"]["RakicLorentzDrude1998"]
    step = 0.0005 / fine
    x = _both((0, step), (0.012, step), (0.05, 4 * step), (0.3, 20 * step), (2, 1))
    layers = [_slab(-0.010, 0.010, em.Medium(permittivity=4)), _slab(-0.006, 0.006, metal)]
    for energy, guess in ((5.0, 1.7), (6.01, 2.6), (6.43, 3.4), (8.54, 1.25)):
        wl = 1.2398419 / energy
        eps = [1, 4, complex(metal.eps_model(C0 / wl)), 4, 1]
        known = layered_index(wl, "p", eps, [0.004, 0.012, 0.004], guess + 0.1j)
        modes = _modes(x, NOTHING, em.Medium(), layers, C0 / wl, 1, known.real, subpixel=FLAT)
        for into, index in ((values, complex(_index(modes)[0])), (exact, known)):
            into[f"1e8/m at {energy:.2f} eV"] = 0.02 * np.pi / wl * index.real
            into[f"reach at {energy:.2f} eV, nm"] = 1e3 * wl / (4 * np.pi * abs(index.imag))
    return _result(out, "thin_metal_surface_plasmon_polariton", {"fine": fine}, modes, started, values, exact)


MEASURES = (dielectric_slab_waveguide, directional_coupler, optically_anisotropic_waveguide,
            metal_air_surface_plasmon_polariton, thin_metal_surface_plasmon_polariton)
