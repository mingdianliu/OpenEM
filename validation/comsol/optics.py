# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Light in flat structures and around a small sphere. What is the same all along z is one cell deep here,
with the electric field along z. Lengths are in um; ``validation.comsol`` tells what the examples share."""

from __future__ import annotations

import pathlib
import time

import numpy as np

from openem import em
from validation.comsol.gratings import _result, stack

C0 = em.C_0                                                                                     # um/s

#: What the pages report, read off their plots. Of the sphere the page takes a quarter.
PUBLISHED = {
    "scattering_nanosphere": {"values": {
        "1e-17 W at 400 nm": 6.64, "1e-17 W at 450 nm": 6.83, "1e-17 W at 500 nm": 7.06,
        "1e-17 W at 550 nm": 4.04, "1e-17 W at 600 nm": 1.88, "1e-17 W at 650 nm": 1.11,
        "1e-17 W at 700 nm": 0.78}},
    "bandgap_photonic_crystal": {"values": {
        f"band {n + 1} at {k}, THz": 100 * f for k, row in (
            (0.1, (4.10, 4.455, 4.74, 6.59, 6.84)), (0.2, (3.91, 4.355, 5.08, 6.61, 6.75)),
            (0.3, (3.87, 4.23, 5.385, 6.60, 6.66)), (0.4, (3.985, 4.125, 5.525, 6.62, 6.755)))
        for n, f in enumerate(row)}},
    "optical_ring_resonator": {"values": {
        "darkest, um": 1.56025, "passed there": 0.015, "width at half its depth, nm": 0.74}},
    "tapered_waveguide": {"values": {
        "passed by 0.1 wavelengths": 0.836, "passed by 1 wavelengths": 0.832,
        "passed by 10 wavelengths": 0.771, "passed by 100 wavelengths": 0.915}},
    "time_to_frequency_fft_distributed_bragg_reflector": {"values": {
        "passed at 158.0 THz": 0.747, "passed at 184.5 THz": 0.695, "passed at 209.5 THz": 0.601,
        "passed at 231.5 THz": 0.428, "passed at 247.5 THz": 0.130, "passed at 300.0 THz": 0.0}},
    "quarter_wave_transformer": {"values": {
        "S11 at 0.5 GHz, dB": -6.57, "S11 at 0.6 GHz, dB": -7.85, "S11 at 0.7 GHz, dB": -9.80,
        "S11 at 0.8 GHz, dB": -12.91, "S11 at 0.9 GHz, dB": -18.61}},
    "beam_splitter": {"values": {"passed": 0.464, "reflected": 0.472}},
    "drude_lorentz_media": {"values": {"highest wave that returns": 0.74, "when, fs": 92.7}},
}


def _run(out, name: str, **fields):
    """One simulation of ``openem.em`` with its raw files in ``out``."""
    from openem.nb import backend

    backend.WORK_DIR = pathlib.Path(out) / "work"
    sim = em.Simulation(**fields)
    return backend.run(sim, task_name=name, verbose=False), int(np.prod(sim.grid.num_cells))


# --------------------------------------------------------------------------------- a sphere

def mie_absorption(size: float, index: complex) -> float:
    """The cross-section for absorption of a sphere over the area of its shadow: ``size`` is its
    circumference in wavelengths, ``index`` that of its medium over the one around (Bohren and Huffman 1983,
    section 4.4)."""
    from scipy.special import spherical_jn, spherical_yn

    n = np.arange(1, int(size + 4 * size ** (1 / 3) + 5))

    def psi(z):
        return z * spherical_jn(n, z), spherical_jn(n, z) + z * spherical_jn(n, z, True)

    (p, dp), (q, dq) = psi(size), psi(index * size)
    y, dy = spherical_yn(n, size), spherical_yn(n, size, True)
    xi, dxi = p + 1j * size * y, dp + 1j * (y + size * dy)
    a = (index * q * dp - p * dq) / (index * q * dxi - xi * dq)
    b = (q * dp - index * p * dq) / (q * dxi - index * xi * dq)
    return float(2 / size ** 2 * np.sum((2 * n + 1) * ((a + b).real - abs(a) ** 2 - abs(b) ** 2)))


def scattering_nanosphere(out, fine: float = 1.0) -> dict:
    """"Optical Scattering by Gold Nanospheres": a sphere of 100 nm of radius in a wave of 1 V/m, and the
    heat in it. The index of gold is read off the plot of the page."""
    started, values, exact, r = time.time(), {}, {}, 0.1
    gold = {400: (1.517, 1.833), 450: (1.364, 1.777), 500: (0.854, 1.856), 550: (0.412, 2.34),
            600: (0.241, 2.922), 650: (0.185, 3.432), 700: (0.173, 3.874)}
    power = 1e5 / (2 * 376.730313668)                    # of 1 V/m through 1 um^2, in units of 1e-17 W
    for nm, (n, k) in gold.items():
        f0, step = C0 / nm * 1e3, 0.005 / fine
        pulse = em.GaussianPulse(freq0=f0, fwidth=f0 / 10)
        # the net power into a box around the sphere that stands within the one that holds the wave
        data, cells = _run(
            out, f"at{nm}", size=(0.5, 0.5, 0.5), run_time=1e-13, shutoff=1e-7,
            grid_spec=em.GridSpec.uniform(dl=step),
            structures=[em.Structure(geometry=em.Sphere(radius=r), medium=em.medium_from_nk(n, k, f0))],
            sources=[em.TFSF(size=(0.34, 0.34, 0.34), source_time=pulse, injection_axis=0, direction="+")],
            monitors=[em.FluxMonitor(name="out", size=(0.27, 0.27, 0.27), freqs=[f0])],
            boundary_spec=em.BoundarySpec.all_sides(boundary=em.PML()))
        values[f"1e-17 W at {nm} nm"] = -power * float(data["out"].flux.values[0])
        exact[f"1e-17 W at {nm} nm"] = power * np.pi * r ** 2 * mie_absorption(
            2e3 * np.pi * r / nm, complex(n, k))
    return _result(out, "scattering_nanosphere", fine, cells, started, values, exact)


# --------------------------------------------------------------------------------- a photonic crystal

def band_frequencies(period: float, radius: float, index, k: tuple, around: float, count: int,
                     waves: int = 10) -> np.ndarray:
    """Frequencies of waves in a square lattice of rods in air with the electric field along them, by an
    expansion in plane waves. ``index`` is that of the rods as a function of the frequency, taken at
    ``around``; ``k`` is the wave vector in units of ``2 pi / period``."""
    from scipy.linalg import eigh
    from scipy.special import j1

    g = np.array([(a, b) for a in range(-waves, waves + 1) for b in range(-waves, waves + 1)], dtype=float)
    far = 2 * np.pi / period * np.linalg.norm(g[:, None] - g[None], axis=-1) * radius
    share = np.pi * radius ** 2 / period ** 2
    with np.errstate(invalid="ignore"):
        eps = (index(around) ** 2 - 1) * share * np.where(far > 0, 2 * j1(far) / far, 1.0) + np.eye(len(g))
    size = ((g + np.array(k)) ** 2).sum(axis=1) * (2 * np.pi / period) ** 2
    return C0 / (2 * np.pi) * np.sqrt(eigh(np.diag(size), eps, eigvals_only=True,
                                           subset_by_index=(0, count - 1)).clip(0))


def bandgap_photonic_crystal(out, fine: float = 1.0) -> dict:
    """"Bandgap Analysis of a Photonic Crystal": rods of GaAs of 70 nm of radius every 375 nm, and five of
    their bands for wave vectors towards the corner of the zone. The bands are where a few dipoles in one
    cell go on ringing. The rods have the index of the page and its slope at the middle of each of three
    parts of the spectrum."""
    from openem import resonance

    started, values, exact = time.time(), {}, {}
    period, radius, step = 0.375, 0.07, 0.375 / round(50 * fine)

    def index(f):
        return 3.8359 - 0.33285 * C0 / f

    spots = ((0.03, 0.02), (-0.11, 0.05), (0.08, -0.13))
    for k in (0.1, 0.2, 0.3, 0.4):
        found, known = [], []
        for low, high in ((3.6e14, 4.65e14), (4.65e14, 6.0e14), (6.2e14, 7.3e14)):
            f0 = 0.5 * (low + high)
            rod = em.Sellmeier.from_dispersion(n=index(f0), freq=f0, dn_dwvl=-0.33285)
            pulse = em.GaussianPulse(freq0=f0, fwidth=0.5 * (high - low))
            side = em.Boundary.bloch(bloch_vec=k)
            data, cells = _run(
                out, f"k{k}_{f0:.3g}", size=(period, period, 0), run_time=6e-13, shutoff=0,
                grid_spec=em.GridSpec.uniform(dl=step),
                structures=[em.Structure(geometry=em.Cylinder(radius=radius, length=em.inf, axis=2),
                                         medium=rod)],
                sources=[em.PointDipole(center=(x, y, 0), polarization="Ez",
                                        source_time=pulse.updated_copy(phase=phase))
                         for (x, y), phase in zip(spots, (0.0, 1.0, 2.5))],
                monitors=[em.FieldTimeMonitor(name=f"m{i}", center=(-y, x, 0), size=(0, 0, 0), fields=["Ez"],
                                              start=2.5 / (high - low)) for i, (x, y) in enumerate(spots)],
                boundary_spec=em.BoundarySpec(x=side, y=side, z=em.Boundary.periodic()))
            ez = [data[f"m{i}"].Ez for i in range(len(spots))]
            rings = resonance.find(ez[0].t.values, [e.values.ravel() for e in ez], (low, high), weakest=1e-3)
            found += list(rings.freq)
            for f in band_frequencies(period, radius, index, (k, k), f0, 6):
                for _ in range(8):                       # the index at the band itself
                    at = band_frequencies(period, radius, index, (k, k), f, 6)
                    f = at[np.argmin(abs(at - f))]
                if low < f < high and not any(abs(f - other) < 1e-6 * f for other in known):
                    known.append(f)
        for into, freqs in ((values, sorted(found)), (exact, sorted(known))):
            into |= {f"band {n + 1} at {k}, THz": 1e-12 * float(f) for n, f in enumerate(freqs[:5])}
    return _result(out, "bandgap_photonic_crystal", fine, cells, started, values, exact)


# --------------------------------------------------------------------------------- layers and slits

def _through(out, name: str, permittivities, thicknesses, freqs, steps) -> tuple:
    """What plane layers let through at normal incidence, the first and the last of the
    ``permittivities`` being those before and behind them; none of them has a loss. ``steps`` is the
    number of cells of each layer. Lengths are in um."""
    edges = np.concatenate([[0.0], np.cumsum(thicknesses)])
    low, high = min(freqs), max(freqs)
    first, last = (C0 / high / np.sqrt(e) / 30 for e in (permittivities[0], permittivities[-1]))
    lines = np.concatenate([
        -first * np.arange(60, 0, -1),
        *(np.linspace(a, b, n + 1)[:-1] for a, b, n in zip(edges, edges[1:], steps)),
        edges[-1] + last * np.arange(41)])
    away, behind, far = -20 * first, edges[-1] + 20 * last, 2 * lines[-1]
    layers = [em.Structure(geometry=em.Box.from_bounds((-em.inf, -em.inf, a), (em.inf, em.inf, b)),
                           medium=em.Medium(permittivity=e))
              for a, b, e in zip(edges, [*edges[1:], far], permittivities[1:])]
    pulse = em.GaussianPulse(freq0=0.5 * (low + high), fwidth=0.35 * (high - low))
    edge = em.Boundary(minus=em.PML(num_layers=40), plus=em.PML(num_layers=40))
    data, cells = _run(
        out, name, center=(0, 0, 0.5 * (lines[0] + lines[-1])), size=(0, 0, lines[-1] - lines[0]),
        structures=layers, medium=em.Medium(permittivity=permittivities[0]), run_time=400 / low,
        shutoff=1e-9,
        grid_spec=em.GridSpec(grid_x=em.UniformGrid(dl=first), grid_y=em.UniformGrid(dl=first),
                              grid_z=em.CustomGridBoundaries(coords=lines)),
        sources=[em.PlaneWave(center=(0, 0, away), size=(em.inf, em.inf, 0), direction="+",
                              source_time=pulse)],
        monitors=[em.FluxMonitor(name=n, center=(0, 0, z), size=(em.inf, em.inf, 0), freqs=list(freqs),
                                 normal_dir=d)
                  for n, z, d in (("back", 1.5 * away, "-"), ("on", behind, "+"))],
        boundary_spec=em.BoundarySpec(x=em.Boundary.periodic(), y=em.Boundary.periodic(), z=edge))
    back, on = (data[n].flux.values for n in ("back", "on"))
    return on / (on + back), cells


def time_to_frequency_fft_distributed_bragg_reflector(out, fine: float = 1.0) -> dict:
    """"Time to Frequency FFT Analysis of a Distributed Bragg Reflector": 41 layers a quarter of a wavelength
    of 1 um thick, with an index of 2.5 and 1.5 in turn, on a substrate of 1.5: what passes at the minima
    below the gap, and inside it."""
    started, index = time.time(), [2.5, 1.5] * 20 + [2.5]
    freqs, thick = np.arange(150, 450.5, 0.5) * 1e12, [0.25 / n for n in index]
    eps = [1.0] + [n ** 2 for n in index] + [2.25]
    passed, cells = _through(out, "mirror", eps, thick, freqs, [round(12 * fine)] * len(index))
    exact = np.array([stack(C0 / f, 0, "s", eps, thick)[1] for f in freqs])
    pick = {f"passed at {f} THz": int(np.argmin(abs(freqs - f * 1e12)))
            for f in (158.0, 184.5, 209.5, 231.5, 247.5, 300.0)}
    values, known = ({k: float(curve[i]) for k, i in pick.items()} for curve in (passed, exact))
    return _result(out, "time_to_frequency_fft_distributed_bragg_reflector", fine, cells, started,
                   values, known, freq=freqs, passed=passed, formula=exact)


def quarter_wave_transformer(out, fine: float = 1.0) -> dict:
    """"Quarter-Wave Transformer": a line of 100 ohm, a quarter of a wavelength long at 1 GHz, between one of
    50 ohm and a load of 200 ohm. Plane waves in media with indices of 4, 2 and 1 see the same ratios."""
    started, thick = time.time(), [C0 / 1e9 / 8]
    freqs, eps = np.linspace(0.5e9, 1.5e9, 101), [16.0, 4.0, 1.0]
    passed, cells = _through(out, "line", eps, thick, freqs, [round(20 * fine)])
    values, exact = {}, {}
    for f in (0.5, 0.6, 0.7, 0.8, 0.9):
        i = int(np.argmin(abs(freqs - f * 1e9)))
        values[f"S11 at {f} GHz, dB"] = float(10 * np.log10(1 - passed[i]))
        exact[f"S11 at {f} GHz, dB"] = float(10 * np.log10(stack(C0 / freqs[i], 0, "s", eps, thick)[0]))
    return _result(out, "quarter_wave_transformer", fine, cells, started, values, exact,
                   freq=freqs, passed=passed)


def beam_splitter(out, fine: float = 1.0) -> dict:
    """"Beam Splitter": light of 700 nm in glass, in a beam of 3.5 um of waist, on 13 nm of silver at 45
    degrees, with the electric field along the film. The exact numbers are those of a plane wave; the page
    takes the film for a boundary condition that does not know of the angle."""
    started, wl, eps, thick = time.time(), 0.7, (-16.5 + 1.06j), 0.013
    f0, glass, step = C0 / wl, em.Medium(permittivity=2.25), 0.02 / fine
    n = np.sqrt(eps)
    film = em.Structure(geometry=em.Box(size=(em.inf, em.inf, thick)),
                        medium=em.medium_from_nk(n.real, n.imag, f0))
    inner = thick / round(4 * fine)
    grow = inner * 1.2 ** np.arange(1, 1 + int(np.log(step / inner) / np.log(1.2)))
    half = thick / 2 + np.concatenate([[0.0], np.cumsum(grow)])
    half = np.concatenate([half, half[-1] + step * np.arange(1, int((9 - half[-1]) / step))])
    within = np.linspace(-thick / 2, thick / 2, round(thick / inner) + 1)[1:-1]
    lines = np.concatenate([-half[::-1], within, half])
    everywhere = (em.inf, em.inf, 0)
    beam = em.GaussianBeam(center=(-7.0, 0, 7.0), size=everywhere, direction="-", waist_radius=3.5,
                           angle_theta=np.pi / 4, angle_phi=np.pi, pol_angle=np.pi / 2,
                           source_time=em.GaussianPulse(freq0=f0, fwidth=f0 / 10))
    powers = {}
    for name, there in (("with", [film]), ("without", [])):
        data, cells = _run(
            out, name, size=(36, 0, lines[-1] - lines[0]), medium=glass, structures=there, run_time=1e-12,
            shutoff=1e-7, subpixel=em.SubpixelSpec(metal=em.VolumetricAveraging()), sources=[beam],
            grid_spec=em.GridSpec(grid_x=em.UniformGrid(dl=step), grid_y=em.UniformGrid(dl=step),
                                  grid_z=em.CustomGridBoundaries(coords=lines)),
            monitors=[em.FluxMonitor(name=k, center=(0, 0, z), size=everywhere, freqs=[f0], normal_dir=d)
                      for k, z, d in (("back", 8.0, "+"), ("on", -8.0, "-"))],
            boundary_spec=em.BoundarySpec(x=em.Boundary.pml(), y=em.Boundary.periodic(), z=em.Boundary.pml()))
        powers[name] = {k: float(data[k].flux.values[0]) for k in ("back", "on")}
    back, on = stack(wl, 45, "s", [2.25, eps, 2.25], [thick])
    return _result(out, "beam_splitter", fine, cells, started, {
        "passed": powers["with"]["on"] / powers["without"]["on"],
        "reflected": powers["with"]["back"] / powers["without"]["on"]}, {"passed": on, "reflected": back})


def drude_lorentz_media(out, fine: float = 1.0) -> dict:
    """"Time-Domain Modeling of Dispersive Drude-Lorentz Media": a slab of 1 um with a slit of 0.5 um every
    6 um and a pulse of 1 um of wavelength, with the electric field across the slits: the wave that returns
    to where the pulse came in, as a part of the pulse."""
    started, f0, step = time.time(), C0, 0.02 / fine
    plasma, resonance = 1.5 * f0, 0.75 * f0
    metal = em.Lorentz(eps_inf=4.0, coeffs=[((plasma / resonance) ** 2, resonance, 0.05 * resonance)])
    width = 1 / (2 * np.pi * 10e-15 / np.sqrt(2))
    pulse = em.GaussianPulse(freq0=f0, fwidth=width, offset=25e-15 * 2 * np.pi * width)
    sides = [em.Structure(geometry=em.Box.from_bounds((-0.5, a, -1), (0.5, b, 1)), medium=metal)
             for a, b in ((-3, -0.25), (0.25, 3))]
    data, cells = _run(
        out, "slits", center=(-4, 0, 0), size=(13, 6, 0), structures=sides, run_time=1e-13, shutoff=0,
        grid_spec=em.GridSpec.uniform(dl=step),
        sources=[em.PlaneWave(center=(-10.1, 0, 0), size=(0, em.inf, em.inf), direction="+", pol_angle=0,
                              source_time=pulse)],
        monitors=[em.FieldTimeMonitor(name="in", center=(-10, step - 3, 0), size=(0, 0, 0), fields=["Ey"])],
        boundary_spec=em.BoundarySpec(x=em.Boundary.pml(num_layers=24), y=em.Boundary.periodic(),
                                      z=em.Boundary.periodic()))
    t, e = data["in"].Ey.t.values, data["in"].Ey.values.ravel().real
    e = e / np.abs(e[t < 50e-15]).max()
    later = t > 60e-15
    i = np.flatnonzero(later)[np.abs(e[later]).argmax()]
    return _result(out, "drude_lorentz_media", fine, cells, started, {
        "highest wave that returns": float(abs(e[i])), "when, fs": float(1e15 * t[i])}, time=t, field=e)


# --------------------------------------------------------------------------------- guides in a plane

def optical_ring_resonator(out, fine: float = 1.0, ends: float | None = 1.0) -> dict:
    """"Optical Ring Resonator Notch Filter": a ring of 6.2 um of radius next to a straight guide, both 0.2 um
    wide with an index of 2.5 in 1.5, their middles 0.717 um apart. The transmission around the resonance
    at 1.56 um. On the page the medium around the guides ends 1 um from their middles, in a boundary that
    takes up what arrives. Here it goes on so far (``ends``, um), and then into one with the same wave
    impedance and losses, in which a wave is gone after a few cells. The ring keeps 90.8 % of its power in one
    turn, as the modes of a bent guide give, and as much is lost as the guide supplies, so that nothing passes
    in the resonance. With None the medium has no end: 99.6 % stay, and 85 % pass."""
    started, r, wide, apart, step = time.time(), 6.2, 0.2, 0.71666, 0.02 / fine
    wavelengths = np.linspace(1.550, 1.572, 1101)
    f0 = C0 / 1.56
    pulse = em.GaussianPulse(freq0=f0, fwidth=f0 / 40)
    core, clad = em.Medium(permittivity=2.5 ** 2), em.Medium(permittivity=1.5 ** 2)
    middle = (apart + r, 0, 0)
    discs = [em.Structure(geometry=em.Cylinder(center=middle, radius=a, length=em.inf, axis=2), medium=m)
             for a, m in ((r + wide / 2, core), (r - wide / 2, clad))]
    guide = em.Structure(geometry=em.Box(size=(wide, em.inf, em.inf)), medium=core)
    if ends is not None:
        loss = 2 * np.pi * f0 * 8.8541878128e-18 * clad.permittivity * 5
        dark = em.Medium(permittivity=clad.permittivity, conductivity=loss,
                         magnetic_conductivity=loss * em.ETA_0 ** 2 / clad.permittivity)
        x, y = r + apart - 1, r + ends + 0.1
        discs = [em.Structure(geometry=em.Box(center=(x, 0, 0), size=(2 * r + 4.4, 2 * y, em.inf)),
                              medium=dark),
                 em.Structure(geometry=em.Box(size=(2 * ends, em.inf, em.inf)), medium=clad),
                 em.Structure(geometry=em.Cylinder(center=middle, radius=r + ends, length=em.inf, axis=2),
                              medium=clad), *discs,
                 em.Structure(geometry=em.Cylinder(center=middle, radius=r - ends, length=em.inf, axis=2),
                              medium=dark)]
    across = {"size": (4, 0, em.inf), "mode_spec": em.ModeSpec(num_modes=1, target_neff=2.0)}
    data, cells = _run(
        out, "ring", center=(r + apart - 1, 0, 0), size=(2 * r + 5, 2 * r + 5, 0), medium=clad,
        structures=[*discs, guide], run_time=4e-11, shutoff=1e-7, grid_spec=em.GridSpec.uniform(dl=step),
        sources=[em.ModeSource(center=(0, -8, 0), direction="+", mode_index=0, source_time=pulse, **across)],
        monitors=[em.ModeMonitor(name="on", center=(0, 8, 0), freqs=list(C0 / wavelengths), **across)],
        boundary_spec=em.BoundarySpec(x=em.Boundary.pml(), y=em.Boundary.pml(), z=em.Boundary.periodic()))
    passed = np.abs(data["on"].amps.sel(direction="+").values[:, 0]) ** 2
    i = int(passed.argmin())
    half = [np.interp(0.5 * (1 + passed[i]), side, where) for side, where in (
        (passed[:i + 1][::-1], wavelengths[:i + 1][::-1]), (passed[i:], wavelengths[i:]))]
    return _result(out, "optical_ring_resonator", fine, cells, started, {
        "darkest, um": float(wavelengths[i]), "passed there": float(passed[i]),
        "width at half its depth, nm": float(1e3 * (half[1] - half[0]))},
        wavelength=wavelengths, passed=passed)


def tapered_waveguide(out, fine: float = 1.0) -> dict:
    """"Tapered Waveguide": a guide with an index of 1.55 in 1.5 that goes from two wavelengths of 1.55 um
    to a fifth of one, and the share of its mode that arrives for some lengths of the taper."""
    started, wl, step, values = time.time(), 1.55, 0.05 / fine, {}
    f0, core, clad = C0 / wl, em.Medium(permittivity=1.55 ** 2), em.Medium(permittivity=1.5 ** 2)
    pulse = em.GaussianPulse(freq0=f0, fwidth=f0 / 10)
    across = {"size": (0, em.inf, em.inf), "mode_spec": em.ModeSpec(num_modes=1, target_neff=1.53)}
    for length in (0.1, 1, 10, 100):
        end, first, last = length * wl, wl, 0.1 * wl
        outline = [(-20, -first), (0, -first), (end, -last), (end + 20, -last),
                   (end + 20, last), (end, last), (0, first), (-20, first)]
        data, cells = _run(
            out, f"taper{length}", center=(end / 2, 0, 0), size=(end + 12, 50, 0), medium=clad,
            symmetry=(0, 1, 0), run_time=3e-13 + 1.5e-14 * end, shutoff=1e-7,
            structures=[em.Structure(geometry=em.PolySlab(vertices=outline, slab_bounds=(-1, 1), axis=2),
                                     medium=core)], grid_spec=em.GridSpec.uniform(dl=step),
            sources=[em.ModeSource(center=(-4, 0, 0), direction="+", mode_index=0, source_time=pulse,
                                   **across)],
            monitors=[em.ModeMonitor(name="on", center=(end + 4, 0, 0), freqs=[f0], **across)],
            boundary_spec=em.BoundarySpec(x=em.Boundary.pml(), y=em.Boundary.pml(), z=em.Boundary.periodic()))
        values[f"passed by {length} wavelengths"] = float(
            abs(data["on"].amps.sel(direction="+").values[0, 0]) ** 2)
    return _result(out, "tapered_waveguide", fine, cells, started, values)


MEASURES = (scattering_nanosphere, bandgap_photonic_crystal, optical_ring_resonator, tapered_waveguide,
            time_to_frequency_fft_distributed_bragg_reflector, quarter_wave_transformer, beam_splitter,
            drude_lorentz_media)
