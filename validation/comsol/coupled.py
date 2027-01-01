# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Optics whose materials are set by other physics: by stress, sound, a voltage or the light itself. OpenEM
solves the optics. The other part comes from a closed form, which each function names, and for the liquid
crystal from a small solver here. Each function runs its example in the folder ``out``, with ``fine`` times
the cells of its usual mesh, and returns the numbers under ``values`` and under ``exact`` what a closed form
gives for them; those of the pages are in :data:`PUBLISHED`, under the same names. ``validation.comsol`` tells
what the models share."""

from __future__ import annotations

import time

import numpy as np

from openem import em
from validation.comsol.beams import SIDES, _extent, _flat, _plate, _pulse, _slab
from validation.comsol.gratings import _result as _saved
from validation.comsol.gratings import transfer
from validation.comsol.layers import layered_index
from validation.comsol.modes import C0, ETA0, _index, _lines, _modes, _result
from validation.comsol.optics import _run

#: What the pages report, read off their plots.
PUBLISHED = {
    # the indices are read off figures 3 of both pages, the birefringence off figure 4 of the second one
    "stress_optical": {"values": {
        "first": 1.45107, "second": 1.45081, "third": 1.44535, "fourth": 1.44508,
        "nx - ny at -10 um": -3.265e-4, "nx - ny at 10 um": -1.95e-4}},
    "stress_optical_generalized": {"values": {
        "first": 1.45142, "second": 1.45116, "third": 1.44570, "fourth": 1.44544,
        "nx - ny at -10 um": -3.225e-4, "nx - ny at 10 um": -1.945e-4}},
    "acousto_optic_modulator": {"values": {
        "largest displacement, nm": 10.0, "largest von Mises stress, Pa": 8.5e9,
        "highest field, V/m": 4.73e4, "lowest field, V/m": -4.63e4,
        "field of order 0 that passes, V/m": 3.1e4}},
    "sesam_laser_heating": {"values": {
        "first peak, V/m": 5.60e4, "second peak, V/m": 4.78e4, "third peak, V/m": 4.05e4,
        "fourth peak, V/m": 3.42e4, "fifth peak, V/m": 2.90e4, "sixth peak, V/m": 2.47e4,
        "extinction in the well": 0.0245}},
    "in_plane_switching_liquid_crystal_cell": {"values": {
        "along z at 0 V": 0.949, "along x at 0 V": 0.030, "higher orders at 0 V": 0.0,
        "along z at 2 V": 0.817, "along x at 2 V": 0.157, "higher orders at 2 V": 0.005,
        "along z at 3 V": 0.354, "along x at 3 V": 0.585, "higher orders at 3 V": 0.037,
        "along z at 4 V": 0.055, "along x at 4 V": 0.803, "higher orders at 4 V": 0.105,
        "along z at 5 V": 0.075, "along x at 5 V": 0.717, "higher orders at 5 V": 0.184,
        "lowest theta at 5 V, deg": -47.0}},
    "mach_zehnder_modulator": {"values": {
        "port 4, bends of 1.3 mm": 0.337, "port 2, bends of 1.3 mm": 0.245,
        "port 4, bends of 2.5 mm": 0.602, "port 2, bends of 2.5 mm": 0.356,
        "difference after 380 um": 0.028,
        "port 4 at 0.0 V": 0.004, "port 2 at 0.0 V": 0.932, "port 4 at 0.2 V": 0.057,
        "port 2 at 0.2 V": 0.885, "port 4 at 0.4 V": 0.271, "port 2 at 0.4 V": 0.676,
        "port 4 at 0.5 V": 0.413, "port 2 at 0.5 V": 0.536, "port 4 at 0.8 V": 0.816,
        "port 2 at 0.8 V": 0.131, "port 4 at 1.0 V": 0.935, "port 2 at 1.0 V": 0.004}},
}


# ------------------------------------------------------------------------------------- stress

#: Silicon and silica on it: from and to in um, Young's modulus in Pa, Poisson's ratio, expansion per kelvin
LAYERS = ((-100, -17, 110e9, 0.19, 2.5e-6), (-17, 13, 78e9, 0.17, 0.35e-6))


def _stress(y, cooled: float, free: bool):
    """The stresses along x and z, in Pa, at the heights ``y`` in the silica of the two :data:`LAYERS`, which
    were free of stress ``cooled`` kelvin ago. This is the theory of a strip of layers far from its ends:
    the strain along x is a line in y without a force or a moment. Along z the strain is zero or, when the
    strip is ``free`` to bend that way too, the same line. Nothing presses on it along y."""
    at, weight = np.polynomial.legendre.leggauss(4)
    sums, heat = np.zeros((2, 2)), np.zeros(2)
    for low, high, young, poisson, grows in LAYERS:
        powers = np.stack([np.ones(4), 0.5 * (low + high + (high - low) * at)])
        # stress along x = stiff (strain along x + poisson strain along z + (1 + poisson) grows cooled)
        stiff = 0.5 * (high - low) * weight * young / (1 - poisson ** 2)
        sums += (powers * stiff) @ powers.T * (1 + poisson * free)
        heat -= powers @ stiff * (1 + poisson) * grows * cooled
    line = np.linalg.solve(sums, heat)
    _, _, young, poisson, grows = LAYERS[1]
    strain = line[0] + line[1] * np.asarray(y)
    along_x, along_z = strain + grows * cooled, strain * free + grows * cooled
    stiff = young / (1 - poisson ** 2)
    return stiff * (along_x + poisson * along_z), stiff * (along_z + poisson * along_x)


def _stressed_guide(out, name, free, fine, stressed) -> dict:
    """Modes of a core of 6 um by 6 um in silica, between conducting walls 20 um apart. The index of every
    layer of 1 um is that in its middle."""
    started, wl, clad = time.perf_counter(), 1.55, 1.445
    core = clad / np.sqrt(1 - 2 * 0.0075)

    def change(y):
        """What the stress adds to the indices along x, y and z."""
        x, z = _stress(y, 980.0, free)
        own, other = 0.65e-12, 4.2e-12
        return -np.array([own * x + other * z, other * (x + z), own * z + other * x]) * stressed

    def block(wide, y, n):
        parts = {2 * a: em.Medium(permittivity=float((n + d) ** 2)) for a, d in zip("xyz", change(y))}
        return em.Structure(geometry=em.Box(center=(0, float(y), 0), size=(wide, 1, em.inf)),
                            medium=em.AnisotropicMedium(**parts))

    layers = np.arange(-9.5, 10)
    lines = _lines((-10, 0.25 / fine), (10, 1))
    modes = _modes(lines, lines, em.Medium(permittivity=clad ** 2),
                   [block(em.inf, y, clad) for y in layers] + [block(6, y, core) for y in layers[7:13]],
                   C0 / wl, 4, core)
    values = {k: float(v.real) for k, v in zip(("first", "second", "third", "fourth"), _index(modes))}
    for y in (-10.0, 10.0):
        nx, ny, _ = change(y)
        values[f"nx - ny at {y:g} um"] = float(nx - ny)
    return _result(out, name, {"fine": fine, "stressed": stressed}, modes, started, values)


def stress_optical(out, fine: float = 1.0, stressed: bool = True) -> dict:
    """"Stress-Optical Effects in a Photonic Waveguide": silica on silicon, 980 K below the temperature at
    which it was made, with no strain along the guide."""
    return _stressed_guide(out, "stress_optical", False, fine, stressed)


def stress_optical_generalized(out, fine: float = 1.0, stressed: bool = True) -> dict:
    """"Stress-Optical Effects with Generalized Plane Strain": the same, free to bend along the guide."""
    return _stressed_guide(out, "stress_optical_generalized", True, fine, stressed)


# ------------------------------------------------------------------------------------- sound

def coupled_waves(wavelength, period, index, thickness, behind, orders=9) -> dict:
    """The shares of light that goes on behind a grating, in every order, by the theory of coupled waves. It
    comes from air at a right angle, its electric field along the lines. ``index`` holds the index of the
    grating at even steps over one ``period``, ``behind`` is that of the half space after it."""
    k0, m = 2 * np.pi / wavelength, np.arange(-orders, orders + 1)
    across = m * wavelength / period
    eps = np.fft.fft(index ** 2) / index.size
    square, w = np.linalg.eig(eps[m[:, None] - m] - np.diag(across ** 2))
    q = np.sqrt(square + 0j)
    before, after = (np.sqrt(n ** 2 - across ** 2 + 0j) for n in (1.0, behind))
    turn = np.exp(1j * k0 * q * thickness)
    # the waves in the grating, forwards from its front and backwards from its back, match at both faces
    faces = np.block([[w * (before[:, None] + q), w * turn * (before[:, None] - q)],
                      [w * turn * (after[:, None] - q), w * (after[:, None] + q)]])
    there, back = np.split(np.linalg.solve(faces, np.r_[2 * before * (m == 0), 0 * before]), 2)
    share = np.abs(w @ (turn * there + back)) ** 2 * after.real
    return {int(k): float(v) for k, v in zip(m, share)}


def acousto_optic_modulator(out, fine: float = 1.0) -> dict:
    """"Acousto-Optic Modulator": light of 441 nm from air on silica, in which a layer of 1 um has a standing
    wave of sound of 0.5 um along it. One side of the layer is held and the other one moves by 0.01 nm, so
    close to a resonance that the sound in it is a thousand times as large: ``u = 0.01 nm sin(q x) / sin(q
    a)``. Its stress changes the index that the light meets."""
    started, wl, a, n, step = time.time(), 0.441, 0.5, 1.445, 0.01 / fine
    young, poisson, density, f0 = 78e9, 0.17, 2203.0, C0 / wl
    along = young * (1 - poisson) / ((1 + poisson) * (1 - 2 * poisson))
    q = 2 * np.pi * (6170 / 0.5e-6) / np.sqrt(along / density) * 1e-6                            # 1/um
    x = np.linspace(0, a, 401)
    strain = 1e-5 * q * np.cos(q * x) / np.sin(q * a)
    sx, sz = along * strain, along * poisson / (1 - poisson) * strain
    index = n - (0.65e-12 * sz + 4.2e-12 * (sx + sz))
    sound = em.CustomMedium(interp_method="linear", permittivity=em.SpatialDataArray(
        index[:, None, None] ** 2, coords={"x": x, "y": [1.5], "z": [0.0]}))
    lines = np.linspace(0, a, round(a / step) + 1), np.linspace(-0.5, 4, round(4.5 / step) + 1)
    data, cells = _run(
        out, "light", **_extent(*lines), grid_spec=_flat(*lines), run_time=1e-12, shutoff=1e-8,
        structures=[_slab((-1, 1), (-9, 1), em.Medium(permittivity=n ** 2)), _slab((0, a), (1, 2), sound)],
        boundary_spec=em.BoundarySpec(
            x=em.Boundary.periodic(), y=em.Boundary.pml(), z=em.Boundary.periodic()),
        sources=[em.PlaneWave(center=(a / 2, 3.5, 0), size=(em.inf, 0, em.inf), direction="-",
                              pol_angle=np.pi / 2, source_time=_pulse(f0))],
        monitors=[em.FieldMonitor(name="e", center=(a / 2, 1.5, 0), size=(a, 3, 0), fields=["Ez"], freqs=[f0],
                                  colocate=False)])
    e = data["e"].Ez.isel(f=0, z=0)
    e = e.isel(x=slice(0, round(a / step)))                                      # one period
    y, k0 = e.y.values, 2 * np.pi / wl

    def part(m, low, high, index):
        """The waves of order ``m`` that go down and up between two heights, at y = 0."""
        ky = np.sqrt((k0 * index) ** 2 - (2 * np.pi * m / a) ** 2)
        here = (y > low) & (y < high)
        mean = np.mean(e.values * np.exp(-2j * np.pi * m * e.x.values / a)[:, None], axis=0)[here]
        waves = np.exp(1j * ky * np.multiply.outer(y[here], [-1, 1]))
        return np.linalg.lstsq(waves, mean, rcond=None)[0], ky / k0

    (comes, _), _ = part(0, 2.1, 2.9, 1.0)
    first = comes * np.exp(-3j * k0)                                             # where it enters, y = 3 um
    # the page sends 1 W per metre through the cell
    volts = e.values / first * np.sqrt(2 * ETA0 / (a * 1e-6))
    passed = {m: part(m, 0.1, 0.9, n) for m in (-1, 0, 1)}
    shares = {m: float(abs(w[0] / comes) ** 2 * ky) for m, (w, ky) in passed.items()}
    true = coupled_waves(wl, a, index[:-1], 1.0, n)
    names = {0: "passed in order 0", 1: "passed in order 1", -1: "passed in order -1"}
    return _saved(out, "acousto_optic_modulator", fine, cells, started, {
        "largest displacement, nm": float(1e-2 / abs(np.sin(q * a))),
        "largest von Mises stress, Pa": float(np.abs(sx - sz).max()),
        "highest field, V/m": float(volts.real.max()), "lowest field, V/m": float(volts.real.min()),
        "field of order 0 that passes, V/m": float(
            abs(passed[0][0][0] / comes) * np.sqrt(2 * ETA0 / (a * 1e-6))),
        **{names[m]: v for m, v in shares.items()}}, {names[m]: true[m] for m in names})


# ------------------------------------------------------------------------------------- heat

def sesam_laser_heating(out, fine: float = 1.0) -> dict:
    """"Thermal Heating of a Semiconductor Saturable Absorber Mirror": the light of 1.03 um in the middle of a
    beam of 1 W on 30 pairs of layers of GaAs and AlAs with a quantum well of 30 nm in the first one. The well
    absorbs less the more light runs through it, which takes a few runs. The temperature and the shape of the
    mirror are not computed: the beam is 250 um wide, so that the light in the layers is that of a plane
    wave, and its surface rises by about 0.3 um only."""
    started, wl, step = time.time(), 1.03, 0.004 / fine
    gallium, aluminium, well = (3.4738808, 0.0147113680), (2.9466027, 2.80605e-5), (3.5198176, 0.1327492)
    f0, a, b, thin = C0 / wl, 0.07412, 0.08739, 0.030
    marks = np.concatenate([[0, a - thin], *([i * (a + b) + a, (i + 1) * (a + b)] for i in range(30))])
    z = _lines((-0.6, 0.01), *((float(m), step) for m in marks), (marks[-1] + 0.4, 1))
    lit = np.sqrt(2 * ETA0 * (1 / 250e-6) / (250e-6 * np.sqrt(np.pi / 2)))            # V/m, 1 W over 250 um
    less, before = 1.0, 0.0
    while abs(less - before) > 1e-4:
        before = less
        layers = [(gallium, 0, a - thin), ((well[0], well[1] * less), a - thin, a)]
        for i in range(30):
            layers += [(aluminium, marks[2 * i + 2], marks[2 * i + 3]),
                       (gallium, marks[2 * i + 3], marks[2 * i + 4] if i < 29 else 99)]
        data, cells = _run(
            out, "light", center=(0, 0, (z[0] + z[-1]) / 2), size=(0, 0, z[-1] - z[0]), run_time=2e-12,
            shutoff=1e-9, structures=[
                em.Structure(geometry=em.Box.from_bounds((-1, -1, low), (1, 1, high)),
                             medium=em.medium_from_nk(*nk, f0)) for nk, low, high in layers],
            grid_spec=em.GridSpec(grid_x=em.UniformGrid(dl=step), grid_y=em.UniformGrid(dl=step),
                                  grid_z=em.CustomGridBoundaries(coords=z)),
            boundary_spec=em.BoundarySpec(x=em.Boundary.periodic(), y=em.Boundary.periodic(),
                                          z=em.Boundary.pml(num_layers=40)),
            sources=[em.PlaneWave(center=(0, 0, -0.4), size=(em.inf, em.inf, 0), direction="+",
                                  source_time=_pulse(f0))],
            monitors=[em.FieldMonitor(name="e", size=(0, 0, em.inf), fields=["Ex", "Hy"], freqs=[f0])])
        at, e, h = data["e"].Ex.z.values, data["e"].Ex.values.ravel(), data["e"].Hy.values.ravel()
        comes = np.mean(np.abs(e + ETA0 * h)[(at > -0.3) & (at < -0.05)]) / 2
        # the part of the wave in the well that goes on, from E and H there
        on = np.mean(np.abs(e + ETA0 / well[0] * h)[(at > a - thin) & (at < a)]) / 2 * lit / comes
        less = 1 / (1 + well[0] * on ** 2 / (2 * ETA0) / (1e6 * 1e-12) / (0.6 / 1e-12))

    def size(places):
        """The exact field at places in the layers, from the waves behind them all."""
        eps = [1, *(complex(*nk) ** 2 for nk, *_ in layers)]
        m, _ = transfer(wl, 0, "s", eps, np.diff(marks))
        ends, waves = [*marks, 99], []
        for p in places:
            i = int(np.searchsorted(marks, p, "right"))                      # in the layer i, after i faces
            after, _ = transfer(wl, 0, "s", [eps[i], *eps[i:]], [ends[i] - p, *np.diff(marks[i:])])
            waves.append(abs(after[0, 0] + after[1, 0]) / abs(m[0, 0]) * lit)
        return np.array(waves)

    e = np.abs(e) * lit / comes
    tops = [i for i in range(1, at.size - 1) if at[i] > 0 and e[i] > e[i - 1] and e[i] >= e[i + 1]][:6]
    words = ("first", "second", "third", "fourth", "fifth", "sixth")
    return _saved(out, "sesam_laser_heating", fine, cells, started, {
        **{f"{w} peak, V/m": float(e[i]) for w, i in zip(words, tops)},
        "first peak at, um": float(at[tops[0]]), "extinction in the well": float(well[1] * less)},
        {f"{w} peak, V/m": float(v) for w, v in zip(words, size(at[tops]))}, z=at, field=e)


# ------------------------------------------------------------------------------------- voltage

def _bends(radius, length) -> tuple:
    """The middle of the upper guide of a coupler: its points (x, y), its slope there, as an angle, and where
    the bends end. It comes down from 20.5 um to 2.5 um, stays there for ``length`` um and goes up again."""
    turn = np.arccos((radius - 9) / radius)
    s, end = np.linspace(0, turn, 101), length / 2 + 2 * radius * np.sin(turn)
    # a bend up from the middle, and then the same one turned around
    x = np.concatenate([length / 2 + radius * np.sin(s), end - radius * np.sin(s[-2::-1]), [end + 20]])
    y = np.concatenate([2.5 + radius * (1 - np.cos(s)), 20.5 - radius * (1 - np.cos(s[-2::-1])), [20.5]])
    lean = np.concatenate([s, s[-2::-1], [0]])
    return *(np.concatenate([sign * v[::-1], v]) for v, sign in ((x, -1), (y, 1), (lean, -1))), end


def _coupler(out, name, radius, length, step) -> tuple:
    """Two guides of 2 um, 41 um apart, that come together to 5 um for ``length`` um and part again, in bends
    of ``radius`` um. Gives the amplitudes of the mode of one guide that stay in it and that cross, and the
    number of cells."""
    x, y, lean, end = _bends(radius, length)
    sides = [np.stack([x - t * np.sin(lean), y + t * np.cos(lean)], 1) for t in (1, -1)]
    guide = np.concatenate([sides[0], sides[1][::-1]])
    f0, half = C0 / 1.55, np.ceil((end + 8) / step) * step
    # over a thousand wavelengths it is the size of the cells along the way that counts
    lines = np.linspace(-half, half, round(2 * half / step) + 1), np.linspace(-29, 29, 465)
    inside = em.Medium(permittivity=2.22 ** 2)
    across = {"size": (0, 14, em.inf), "mode_spec": em.ModeSpec(num_modes=1, target_neff=2.21)}
    data, cells = _run(
        out, name, **_extent(*lines), grid_spec=_flat(*lines), boundary_spec=SIDES, shutoff=1e-6,
        medium=em.Medium(permittivity=2.2 ** 2), run_time=2.4 * 2 * half / C0 + 1.5e-12,
        structures=[_plate((guide * [1, sign]).tolist(), inside) for sign in (1, -1)],
        sources=[em.ModeSource(center=(-half + 2, 20.5, 0), direction="+", source_time=_pulse(f0, 0.03),
                               **across)],
        monitors=[em.ModeMonitor(name=k, center=(half - 2, v, 0), freqs=[f0], **across)
                  for k, v in (("stays", 20.5), ("crosses", -20.5))])
    return *(complex(data[k].amps.sel(direction="+").values[0, 0]) for k in ("stays", "crosses")), cells


def propagated(radius, length, dy=0.05, dx=0.5) -> tuple:
    """The same two amplitudes by the propagation of a beam: the field steps from one x to the next with the
    root of the wave operator as ``1 + X / 2 / (1 + X / 4)``, which holds for waves near the axis."""
    from scipy.linalg import eigh_tridiagonal, solve_banded

    k, y = 2 * np.pi / 1.55, np.arange(-45, 45 + dy / 2, dy)
    px, py, lean, end = _bends(radius, length)
    absorbs = 0.02j * (np.maximum(np.abs(y) - 35, 0) / 10) ** 2

    def eps(middles, half):
        """With the share of each cell that is in the guides."""
        full = sum(np.clip((c + half - y) / dy + 0.5, 0, 1) - np.clip((c - half - y) / dy + 0.5, 0, 1)
                   for c in middles)
        return 2.2 ** 2 + full * (2.22 ** 2 - 2.2 ** 2)

    side = np.full(y.size - 1, 1 / dy ** 2)
    mode = eigh_tridiagonal(k ** 2 * eps([20.5], 1) - 2 / dy ** 2, side, select="i",
                            select_range=(y.size - 1, y.size - 1))[1][:, 0]
    steps = np.linspace(-end - 3, end + 3, round((2 * end + 6) / dx) + 1)
    beta, field, dx = 2.2105 * k, mode.astype(complex), steps[1] - steps[0]
    for x in (steps[1:] + steps[:-1]) / 2:
        middle = np.interp(x, px, py)
        here = k ** 2 * (eps([middle, -middle], 1 / np.cos(np.interp(x, px, lean))) + absorbs)
        across = np.stack([np.r_[0, side], here - 2 / dy ** 2 - beta ** 2, np.r_[side, 0]]) / beta ** 2
        on, back = (0.25 + sign * 0.25j * beta * dx for sign in (1, -1))
        right = (1 + on * across[1]) * field
        right[1:] += on * across[0, 1:] * field[:-1]
        right[:-1] += on * across[2, :-1] * field[1:]
        field = solve_banded((1, 1), back * across + np.array([[0], [1], [0]]), right)
    return mode @ field, mode[::-1] @ field


def mach_zehnder_modulator(out, fine: float = 1.0) -> dict:
    """"Mach-Zehnder Modulator": two couplers with two arms of 20 mm between them, one of which has a voltage
    across it. Each coupler, 1.2 mm long, is one run. The arms are straight, 41 um apart, and only turn the
    phase, by the index of their mode, which a voltage across 4 um changes by ``-n^3 r E / 2``. In the place
    of exact values stand those of :func:`propagated`, a calculation of its own. The plots of the page have
    the two equal arms 0.13 rad apart without a voltage, which shifts its curves by 0.04 V."""
    started, step, size = time.time(), 0.5 / round(8 * fine), 0

    def index(volts):
        change = [n - 0.5 * n ** 3 * 30e-12 * volts / 4e-6 for n in (2.2, 2.22)]
        layers = np.square([2.2, change[0], change[1], change[0], 2.2])
        return layered_index(1.55, "s", layers, [1, 2, 1], 2.2107).real

    def device(couplers) -> dict:
        """The powers at both ends of the device; the light came into the guide without the voltage."""
        values = {}

        def add(end, both, volts):
            stays, crosses = both
            turned = crosses * np.exp(2j * np.pi / 1.55 * (index(volts) - index(0)) * 2e4)
            values[f"port 4{end}"] = float(abs(stays ** 2 + crosses * turned) ** 2)
            values[f"port 2{end}"] = float(abs(stays * (crosses + turned)) ** 2)

        add(", bends of 1.3 mm", couplers[0], 0.0)
        add(", bends of 2.5 mm", couplers[1], 0.0)
        shares = np.abs(couplers[2]) ** 2
        values["difference after 380 um"] = float(abs(shares[0] - shares[1]))
        for volts in (0.0, 0.2, 0.4, 0.5, 0.8, 1.0):
            add(f" at {volts} V", couplers[2], volts)
        return values

    shapes, ran = {"small": (1300.0, 90.0), "large": (2500.0, 90.0), "half": (2500.0, 380.0)}, []
    for name, shape in shapes.items():
        *both, cells = _coupler(out, name, *shape, step)
        ran.append(both)
        size = max(size, cells)
    return _saved(out, "mach_zehnder_modulator", fine, size, started, device(ran),
                  device([propagated(*shape) for shape in shapes.values()]))


def _director(volts, nx, ny, start=None) -> np.ndarray:
    """The angles theta and phi, in radians, of the molecules of the liquid crystal, over the nodes
    ``(nx, ny + 1)`` of elements of 24 um by 4 um. They make the elastic energy of Oseen and Frank less the
    energy of the static field as small as it gets:

        K11 (div n)^2 / 2 + K22 (n . curl n)^2 / 2 + K33 |n x curl n|^2 / 2 - E . eps E / 2,
        n = (cos theta cos phi, sin theta cos phi, sin phi)

    with bilinear elements and the angles held at both walls. Each step solves for the field, in which the
    energy is stationary, so that only the angles enter the gradient. ``start`` holds angles to begin with."""
    from scipy import optimize, sparse
    from scipy.sparse.linalg import spsolve

    splay, twist, bend, eps0, across, more = 9.2, 6.1, 14.6, 8.8541878128, 5.2, 10.3       # pN, pN/V^2
    hx, hy, count, walls = 24 / nx, 4 / ny, nx * (ny + 1), np.radians([2.0, 80.0])
    i, j = (a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij"))
    corner = np.stack([(i + a) % nx * (ny + 1) + j + b for a, b in ((0, 0), (1, 0), (0, 1), (1, 1))])
    gauss = 0.5 + np.array([-0.5, 0.5]) / np.sqrt(3)
    u, v = (a.ravel() for a in np.meshgrid(gauss, gauss, indexing="ij"))
    value = np.stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v], 1)             # (points, corners)
    dx, dy = (np.stack([v - 1, 1 - v, -v, v], 1) / hx, np.stack([u - 1, -u, 1 - u, u], 1) / hy)
    x, weight = np.arange(nx) * hx - 12, hx * hy / 4
    held, known, free = np.zeros(count, bool), np.zeros(count), np.zeros((nx, ny + 1), bool)
    free[:, 1:-1] = True
    free = free.ravel()
    for left, potential in ((-8, volts), (4, 0.0)):                                       # 4 um of electrode
        at = np.flatnonzero((x > left - 1e-9) & (x < left + 4 + 1e-9)) * (ny + 1)
        held[at], known[at] = True, potential

    def dot(a, b):
        return np.sum(a * b, axis=0)

    def potential_in(n):
        exx, exy, eyy = (across * (p == q) + more * n[p] * n[q] for p, q in ((0, 0), (0, 1), (1, 1)))
        m = sum(np.einsum("pa,pb,pc->abc", a, b, c) for a, b, c in (
            (dx, dx, exx), (dx, dy, exy), (dy, dx, exy), (dy, dy, eyy)))
        rows, cols = (np.broadcast_to(a, m.shape).ravel() for a in (corner[:, None], corner[None]))
        m, out = sparse.csr_matrix((m.ravel(), (rows, cols)), (count, count)), known.copy()
        out[~held] = spsolve(m[~held][:, ~held].tocsc(), -(m[~held] @ known))
        return out

    def energy(z):
        """In pN, per um of depth and with its gradient."""
        angles = np.tile(walls[:, None], count)
        angles[:, free] = z.reshape(2, -1)
        (t, f), (tx, fx), (ty, fy) = ((s @ angles[0][corner], s @ angles[1][corner]) for s in (value, dx, dy))
        ct, st, cf, sf, o = np.cos(t), np.sin(t), np.cos(f), np.sin(f), 0 * t
        n, nt, nf = np.stack([ct * cf, st * cf, sf]), np.stack([-st * cf, ct * cf, o]), np.stack(
            [-ct * sf, -st * sf, cf])
        ntt, ntf, nff = np.stack([-ct * cf, -st * cf, o]), np.stack([st * sf, -ct * sf, o]), -n
        pot = potential_in(n)[corner]
        field = np.stack([-dx @ pot, -dy @ pot, o])
        nx_, ny_ = nt * tx + nf * fx, nt * ty + nf * fy                                  # d n / dx, d n / dy
        div, curl = nx_[0] + ny_[1], np.stack([ny_[2], -nx_[2], nx_[1] - ny_[0]])
        turns, along = dot(n, curl), dot(n, field)
        total = weight * np.sum(splay * div ** 2 + (twist - bend) * turns ** 2 + bend * dot(curl, curl)
                                - eps0 * (across * dot(field, field) + more * along ** 2)) / 2
        by_curl = bend * curl + (twist - bend) * turns * n
        by_n = (twist - bend) * turns * curl - eps0 * more * along * field
        by_x = np.stack([splay * div, by_curl[2], -by_curl[1]])
        by_y = np.stack([-by_curl[2], splay * div, by_curl[0]])
        slope = []
        for one, both_x, both_y in ((nt, ntt * tx + ntf * fx, ntt * ty + ntf * fy),
                                    (nf, ntf * tx + nff * fx, ntf * ty + nff * fy)):
            own = dot(by_n, one) + dot(by_x, both_x) + dot(by_y, both_y)
            at = weight * (value.T @ own + dx.T @ dot(by_x, one) + dy.T @ dot(by_y, one))
            slope.append(np.bincount(corner.ravel(), at.ravel(), count)[free])
        return total, np.concatenate(slope)

    begin = np.tile(walls[:, None], count) if start is None else start.reshape(2, -1)
    got = optimize.minimize(energy, begin[:, free].ravel(), jac=True, method="L-BFGS-B", options={
        "maxiter": 5000, "maxfun": 6000, "ftol": 1e-13, "gtol": 1e-6, "maxcor": 30})
    if not got.success:
        raise RuntimeError(f"the angles of the liquid crystal at {volts} V were not found: {got.message}")
    angles = np.tile(walls[:, None], count)
    angles[:, free] = got.x.reshape(2, -1)
    return angles.reshape(2, nx, ny + 1)


def in_plane_switching_liquid_crystal_cell(out, fine: float = 1.0, blocks: int = 4) -> dict:
    """"In-Plane Switching of a Liquid Crystal Cell": 4 um of a liquid crystal between glass, with electrodes
    of 4 um on one side whose voltage turns its molecules, for light of 632 nm polarized along those at the
    walls. :func:`_director` finds the molecules. The light meets the full tensor ``no^2 + (ne^2 - no^2) n
    n``, one for each element of the solution, ``blocks`` to 1 um. Shares of the light that goes straight on,
    with its electric field along z and along x, which the page calls order 0 and order 0, orthogonal, and of
    all other orders. The glass has the permittivity 1.5621, as in the model; that is the extraordinary
    index."""
    started, wl, ordinary, extra, step = time.time(), 0.632, 1.4771, 1.5621, 0.025 / fine
    f0, nx, ny, wide, values, angles = C0 / wl, 24 * blocks, 4 * blocks, 1 / blocks, {}, None
    # A tensor is not averaged over a cell, so the faces of the layer lie halfway between two points.
    lines = np.linspace(-12, 12, round(24 / step) + 1), step / 2 + np.linspace(
        -3.2, 3.2, round(6.4 / step) + 1)
    for volts in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0):
        angles = _director(volts, nx, ny, angles)
        t, f = (angles[:, :, 1:] + angles[:, :, :-1]) / 2
        t, f = ((a + np.roll(a, -1, axis=0)) / 2 for a in (t, f))                        # in the middles
        n = np.stack([np.cos(t) * np.cos(f), np.sin(t) * np.cos(f), np.sin(f)], -1)
        eps = ordinary ** 2 * np.eye(3) + (extra ** 2 - ordinary ** 2) * n[..., None] * n[..., None, :]
        data, cells = _run(
            out, f"at{volts:g}", **_extent(*lines), grid_spec=_flat(*lines), run_time=3e-12, shutoff=1e-8,
            medium=em.Medium(permittivity=extra), structures=[
                _slab((-12 + i * wide, -12 + (i + 1) * wide), (-2 + j * wide, -2 + (j + 1) * wide),
                      em.FullyAnisotropicMedium(permittivity=eps[i, j]))
                for i in range(nx) for j in range(ny)],
            boundary_spec=em.BoundarySpec(
                x=em.Boundary.periodic(), y=em.Boundary.pml(), z=em.Boundary.periodic()),
            sources=[em.PlaneWave(center=(0, -2.8, 0), size=(em.inf, 0, em.inf), direction="+",
                                  pol_angle=np.radians(80), source_time=_pulse(f0))],
            monitors=[em.FieldMonitor(name="e", center=(0, 2.6, 0), size=(em.inf, 0, 0), freqs=[f0]),
                      em.FluxMonitor(name="all", center=(0, 2.6, 0), size=(em.inf, 0, em.inf), freqs=[f0])])
        ex, ez, hx, hz = (np.mean(getattr(data["e"], k).values.ravel()[:lines[0].size - 1])
                          for k in ("Ex", "Ez", "Hx", "Hz"))
        straight = {"z": 12 * (ez * hx.conj()).real, "x": -12 * (ex * hz.conj()).real}  # of 1 W, over 24 um
        values |= {f"along {k} at {volts:g} V": float(v) for k, v in straight.items()}
        values[f"higher orders at {volts:g} V"] = float(data["all"].flux.values[0] - sum(straight.values()))
    values["lowest theta at 5 V, deg"] = float(np.degrees(angles[0].min()))
    # without a voltage it is a uniform layer, in which the light has the extraordinary index
    passed = 1 / abs(transfer(wl, 0, "s", [extra, extra ** 2, extra], [4.0])[0][0, 0]) ** 2
    return _saved(out, "in_plane_switching_liquid_crystal_cell", fine, cells, started, values, {
        "along z at 0 V": passed * np.sin(np.radians(80)) ** 2,
        "along x at 0 V": passed * np.cos(np.radians(80)) ** 2, "higher orders at 0 V": 0.0})


MEASURES = (stress_optical, stress_optical_generalized, acousto_optic_modulator, sesam_laser_heating,
            mach_zehnder_modulator, in_plane_switching_liquid_crystal_cell)
