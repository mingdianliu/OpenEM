# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Beams through lenses, prisms and rows of rods, and bent or disturbed guides, in a plane: everything is the
same along z and one cell deep. Lengths are in um; ``validation.comsol`` tells what the examples share."""

from __future__ import annotations

import time

import numpy as np

from openem import em
from validation.comsol.gratings import _result
from validation.comsol.modes import _lines
from validation.comsol.optics import C0, _run

#: What the pages report: in their text, or read off their plots and the ends of their colour scales.
PUBLISHED = {
    "waveguide_with_scatterer": {"values": {
        "highest field, 1e4 V/m": 2.72, "densest heat, 1e11 W/m^3": 2.6}},
    "waveguide_s_bend": {"values": {"highest field, 1e4 V/m": 2.15}},
    "fabry_perot_resonator": {"values": {"peak, GHz": 0.5915, "width at half, GHz": 0.0257}},
    "focusing_lens": {"values": {"field in the focus": 3.15, "beside it": 0.72}},
    "fresnel_lens": {"values": {"field in the focus": 6.55, "beside it": 1.45}},
    "gaussian_beam_propagation_optical_prism": {"values": {
        "reflected, s": 0.0105, "passed, s": 0.9856, "reflected, p": 0.0089, "passed, p": 0.9893}},
    "nanorods": {"values": {"highest field across the rods": 2.22, "highest field along the rods": 1.46,
                            "field after rod 27, 1e-4": 2.37, "field after rod 39, 1e-4": 1.36}},
}

SIDES = em.BoundarySpec(x=em.Boundary.pml(), y=em.Boundary.pml(), z=em.Boundary.periodic())
FLAT = ("z-", "z+")


def _flat(x, y) -> em.GridSpec:
    """The lines of a grid that is one cell deep."""
    return em.GridSpec(grid_x=em.CustomGridBoundaries(coords=x), grid_y=em.CustomGridBoundaries(coords=y),
                       grid_z=em.UniformGrid(dl=float(min(np.diff(x).min(), np.diff(y).min()))))


def _extent(x, y) -> dict:
    return {"center": ((x[0] + x[-1]) / 2, (y[0] + y[-1]) / 2, 0), "size": (x[-1] - x[0], y[-1] - y[0], 0)}


def _glass(index):
    return em.Medium(permittivity=index ** 2)


def _rod(x, y, radius, medium):
    return em.Structure(geometry=em.Cylinder(center=(x, y, 0), radius=radius, length=em.inf, axis=2),
                        medium=medium)


def _slab(x, y, medium):
    return em.Structure(geometry=em.Box.from_bounds((x[0], y[0], -1), (x[1], y[1], 1)), medium=medium)


def _plate(corners, medium):
    return em.Structure(geometry=em.PolySlab(vertices=corners, slab_bounds=(-1, 1), axis=2), medium=medium)


def _field(center, size, f0, fields=("Ez",), **options):
    return em.FieldMonitor(name="e", center=center, size=size, fields=list(fields), freqs=[f0], **options)


def _pulse(f0, part=0.1):
    return em.GaussianPulse(freq0=f0, fwidth=part * f0)


def onward(y, field, wavelength, distance):
    """The field along a line in a plane, ``distance`` farther on in empty space, as the sum of the plane
    waves that it is made of. ``field`` stands at the evenly spaced ``y`` and goes as ``exp(-i w t)``."""
    n = 8 * y.size
    across = 2 * np.pi * np.fft.fftfreq(n, y[1] - y[0])
    along = np.sqrt((2 * np.pi / wavelength) ** 2 - across ** 2 + 0j)
    return np.fft.ifft(np.fft.fft(field, n) * np.exp(1j * along * distance))[:y.size]


# --------------------------------------------------------------------------------- guides

def waveguide_with_scatterer(out, fine: float = 1.0) -> dict:
    """"Modeling a Scatterer Near an Optical Waveguide": a guide of 1.25 um with an index of 1.5 in air, and
    a wire of gold of 0.125 um of radius beside it. Where the power of its first mode goes, for 1 W/m."""
    started, wl, half, (r, above) = time.time(), 1.55, 0.625, (0.125, 0.8125)
    f0, far, near = C0 / wl, 0.02 / fine, 0.0025 / fine
    x = _lines((-5, far), (-0.5, far / 2), (-0.25, far / 4), (-0.15, near), (0.15, far / 4), (0.25, far / 2),
               (0.5, far), (5, far))
    y = _lines((-4.5, far), (0.3, far / 2), (0.55, far / 4), (above - 0.15, near), (above + 0.15, far / 4),
               (1.1, far / 2), (1.4, far), (4.5, far))
    gold = em.medium_from_nk(0.524, 10.742, f0)
    across = {"size": (0, 8, em.inf), "mode_spec": em.ModeSpec(num_modes=4, target_neff=1.5)}
    data, cells = _run(
        out, "wire", **_extent(x, y), grid_spec=_flat(x, y), boundary_spec=SIDES, run_time=1e-12,
        shutoff=1e-8, structures=[
            _slab((-9, 9), (-half, half), _glass(1.5)), _rod(0, above, r, gold)],
        sources=[em.ModeSource(center=(-4, 0, 0), direction="+", source_time=_pulse(f0), **across)],
        monitors=[_field((0, 0, 0), (7, 7, 0), f0),
                  em.ModeMonitor(name="on", center=(3.5, 0, 0), freqs=[f0], **across),
                  em.ModeMonitor(name="back", center=(-3.5, 0, 0), freqs=[f0], **across),
                  em.FluxMonitor(name="heat", center=(0, above, 0), size=(0.29, 0.29, em.inf), freqs=[f0],
                                 exclude_surfaces=FLAT)])
    field = data["e"].Ez
    size = np.abs(field.values.squeeze()) * 1e3                             # V/m for 1 W/m
    turn = np.linspace(0, 2 * np.pi, 361)
    rim = np.abs([complex(field.interp(x=r * np.cos(a), y=above + r * np.sin(a)).values.squeeze())
                  for a in turn]) * 1e3
    loss = np.pi * f0 * 8.8541878128e-12 * 2 * 0.524 * 10.742               # per |E|^2
    on, back = (np.abs(data[n].amps.sel(direction=d).values[0]) ** 2 for n, d in (("on", "+"), ("back", "-")))
    own = np.flatnonzero(on > 1e-9)[:2]                                     # the modes with the field along z
    return _result(out, "waveguide_with_scatterer", fine, cells, started, {
        "highest field, 1e4 V/m": float(1e-4 * size.max()),
        "densest heat, 1e11 W/m^3": float(1e-11 * loss * rim.max() ** 2),
        "stays in the first mode": float(on[own[0]]), "into the second mode": float(on[own[1]]),
        "back in the first mode": float(back[own[0]]), "back in the second mode": float(back[own[1]]),
        "turned into heat": -float(data["heat"].flux.values[0])},
        x=field.x.values, y=field.y.values, field=size)


def waveguide_s_bend(out, fine: float = 1.0) -> dict:
    """"Waveguide S-Bend": a guide of 1.35 um with an index of 1.55 in 1.4 that moves over by 5.17 um along
    40 um, in two arcs. Its field for 1 W/m and the share that stays in its first mode."""
    started, wl, wide, step = time.time(), 1.55, 1.35, 0.03 / fine
    f0, run, over = C0 / wl, 40.0, (40 + wide) / 8
    turn = 2 * np.arctan(over / run)
    radius = run / 2 / np.sin(turn)
    a = np.linspace(0, turn, 201)
    first = np.stack([radius * np.sin(a), radius * (np.cos(a) - 1), np.sin(a), np.cos(a)], axis=1)
    second = first[::-1] * [-1, -1, 1, 1] + [run, -over, 0, 0]
    line = np.concatenate([[[-20, 0, 0, 1]], first, second[1:], [[run + 20, -over, 0, 1]]])
    edge = [line[:, :2] + s * wide / 2 * line[:, 2:] for s in (1, -1)]
    across = {"size": (0, 12, em.inf), "mode_spec": em.ModeSpec(num_modes=1, target_neff=1.55)}
    data, cells = _run(
        out, "bend", center=(run / 2, -over / 2, 0), size=(run + 14, 30, 0), boundary_spec=SIDES,
        run_time=1.5e-12, shutoff=1e-8, grid_spec=em.GridSpec.uniform(dl=step), medium=_glass(1.4),
        structures=[_plate(np.concatenate([edge[0], edge[1][::-1]]).tolist(), _glass(1.55))],
        sources=[em.ModeSource(center=(-6, 0, 0), direction="+", source_time=_pulse(f0), **across)],
        monitors=[_field((run / 2, -over / 2, 0), (run + 10, 28, 0), f0),
                  em.ModeMonitor(name="on", center=(run + 5, -over, 0), freqs=[f0], **across)])
    field = data["e"].Ez
    size = np.abs(field.values.squeeze()) * 1e3
    return _result(out, "waveguide_s_bend", fine, cells, started, {
        "highest field, 1e4 V/m": float(1e-4 * size.max()),
        "stays in its mode": float(np.abs(data["on"].amps.sel(direction="+").values[0, 0]) ** 2)},
        x=field.x.values, y=field.y.values, field=size)


# --------------------------------------------------------------------------------- mirrors and lenses

def fabry_perot_resonator(out, fine: float = 1.0) -> dict:
    """"Fabry-Perot Resonator": two mirrors 50 mm apart, each a film of 10 nm with an index of 15, for
    light of 1 um. 50,000 wavelengths are too long to step through: the reflection of one mirror is
    simulated, and what the pair lets through is the sum over the passes between them. The mirrors are
    bent to twice their distance, and a beam between them gains a phase of a sixth of pi in each pass."""
    started, thick, index = time.time(), 0.01, 15.0
    near = thick / round(10 * fine)
    grow = np.cumsum(near * 1.15 ** np.arange(1, 100))
    grow = np.concatenate([grow[np.diff(grow, prepend=0) < 0.02 / fine], []])
    rest = np.arange(1, int(4 * fine / 0.02)) * 0.02 / fine + grow[-1]
    after = thick + np.concatenate([grow, rest])
    x = np.concatenate([(thick - after)[::-1], np.linspace(0, thick, round(thick / near) + 1), after])
    found = {}
    for name, there in (("with", [_slab((0, thick), (-1, 1), _glass(index))]),
                        ("without", [])):
        data, cells = _run(
            out, name, center=((x[0] + x[-1]) / 2, 0, 0), size=(x[-1] - x[0], 0, 0), structures=there,
            run_time=1e-12, shutoff=1e-10,
            grid_spec=em.GridSpec(grid_x=em.CustomGridBoundaries(coords=x), grid_y=em.UniformGrid(dl=0.01),
                                  grid_z=em.UniformGrid(dl=0.01)),
            sources=[em.PlaneWave(center=(-2, 0, 0), size=(0, em.inf, em.inf), direction="+",
                                  pol_angle=np.pi / 2, source_time=_pulse(C0))],
            monitors=[em.FieldMonitor(name=n, center=(at, 0, 0), size=(0, 0, 0), fields=["Ez"], freqs=[C0])
                      for n, at in (("front", 0.0), ("behind", thick))],
            boundary_spec=em.BoundarySpec(x=em.Boundary.pml(num_layers=30), y=em.Boundary.periodic(),
                                          z=em.Boundary.periodic()))
        found[name] = [complex(data[n].Ez.values.ravel()[0]) for n in ("front", "behind")]
    back = found["with"][0] / found["without"][0] - 1
    on = found["with"][1] / found["without"][0]
    film = np.sqrt(1 - index ** 2 + 0j), 2 * np.pi * index * thick
    bounce = (1 - index) / (1 + index)
    known = bounce * (1 - np.exp(2j * film[1])) / (1 - bounce ** 2 * np.exp(2j * film[1]))

    def passed(f, back, through):
        turns = 4 * np.pi * 0.05 * f * 1e9 / 299792458.0 - np.pi / 3          # beyond a whole number of turns
        return through ** 2 / np.abs(1 - back ** 2 * np.exp(1j * turns)) ** 2

    f = np.linspace(0, 2.9979, 299791)
    numbers = []
    for r, t in ((back, abs(on) ** 2), (known, 1 - abs(known) ** 2)):
        share = passed(f, r, t)
        above = f[share > 0.5 * share.max()]
        numbers.append({"peak, GHz": float(f[share.argmax()]), "reflected by a mirror": float(abs(r) ** 2),
                        "width at half, GHz": float(above[-1] - above[0])})
    return _result(out, "fabry_perot_resonator", fine, cells, started, *numbers, freq=f[::100],
                   passed=passed(f[::100], back, abs(on) ** 2))


def _focus(y, field, wavelength, distance) -> tuple:
    """The field at the focus, and the next highest one beside it."""
    there = np.abs(onward(y, field, wavelength, distance))
    top = int(there.argmax())
    peaks = np.flatnonzero((there[1:-1] > there[:-2]) & (there[1:-1] > there[2:])) + 1
    return there, {"field in the focus": float(there[top]),
                   "beside it": float(max(there[i] for i in peaks if i != top))}


def focusing_lens(out, fine: float = 1.0) -> dict:
    """"Focusing Lens": a lens with an index of 1.5, a radius of 500 um and a thickness of 15 um between
    films against reflection, and a beam of 100 um of width and 1 um of wavelength. The field that leaves
    it is taken 0.94 mm on."""
    started, step, lens, r = time.time(), 0.03 / fine, 15.0, 500.0
    film = 1 / 4 / np.sqrt(1.5)
    coat, beyond = _glass(np.sqrt(1.5)), (2 * r + 9, (-r - 9, r + 9))
    shapes = [_rod(r + 1, 0, r + film, coat), _rod(r + 1, 0, r, _glass(1.5)),
              _slab((lens, beyond[0]), beyond[1], coat),
              _slab((lens + film, beyond[0]), beyond[1], em.Medium())]
    fields = {}
    for name, there in (("with", shapes), ("without", [])):
        data, cells = _run(
            out, name, center=(8, 0, 0), size=(20, 220, 0), structures=there, run_time=5e-13, shutoff=1e-7,
            grid_spec=em.GridSpec.uniform(dl=step), boundary_spec=SIDES,
            sources=[em.PlaneWave(center=(0, 0, 0), size=(0, 100, em.inf), direction="+", pol_angle=np.pi / 2,
                                  source_time=_pulse(C0))],
            monitors=[_field((16.0 if there else 0.5, 0, 0), (0, 210, 0), C0)])
        fields[name] = data["e"].Ez
    y = fields["with"].y.values
    sent = np.abs(fields["without"].values.ravel()[np.abs(fields["without"].y.values) < 20]).mean()
    there, values = _focus(y, fields["with"].values.ravel() / sent, 1.0, 939.0)
    return _result(out, "focusing_lens", fine, cells, started, values, y=y, focus=there)


def fresnel_lens(out, fine: float = 1.0) -> dict:
    """"Fresnel Lens": a lens of 50 um of width and 150 um of focal length for light of 0.5 um, folded into
    zones of 1 um of height and cut into 16 steps. The field that leaves it is taken to the focus."""
    started, wl, r, half, d, step = time.time(), 0.5, 75.0, 25.0, 1.0, 0.0125 / fine
    f0, dm, glass = C0 / wl, d / 16, _glass(1.5)
    base = np.sqrt(r * r - half * half)
    # from the middle outwards, where the height of the lens passes a multiple of a step
    levels = np.arange(int((r - base) / dm), -1, -1) * dm
    ends = np.minimum(np.sqrt(r * r - (base + levels) ** 2), half)
    shapes = [_slab((-9, -dm), (-half - 9, half + 9), glass)]
    for level, inner, outer in zip(levels, [0.0, *ends[:-1]], ends):
        shapes += [_slab((-dm, level % d), (a, b), glass) for a, b in ((inner, outer), (-outer, -inner))]
    fields = {}
    for name, there in (("with", shapes), ("without", [_slab((-9, 9), (-half - 9, half + 9), glass)])):
        data, cells = _run(
            out, name, center=(0.25, 0, 0), size=(2.5, 2 * half + 4, 0), structures=there, run_time=5e-13,
            shutoff=1e-7, grid_spec=em.GridSpec.uniform(dl=step), boundary_spec=SIDES,
            sources=[em.PlaneWave(center=(-0.6, 0, 0), size=(0, 2 * half, em.inf), direction="+",
                                  pol_angle=np.pi / 2, source_time=_pulse(f0))],
            monitors=[_field((1.0 if name == "with" else -0.5, 0, 0), (0, 2 * half + 3, 0), f0)])
        fields[name] = data["e"].Ez
    y = fields["with"].y.values
    sent = np.abs(fields["without"].values.ravel()[np.abs(y) < half / 2]).mean()
    there, values = _focus(y, fields["with"].values.ravel() / sent, wl, 149.0)
    return _result(out, "fresnel_lens", fine, cells, started, values, y=y, focus=there)


# --------------------------------------------------------------------------------- a prism, a row of rods

def gaussian_beam_propagation_optical_prism(out, fine: float = 1.0) -> dict:
    """"Gaussian Beam Propagation Through an Optical Prism": a beam of 1 um of wavelength and 3 um of waist
    through a prism of 30 degrees with an index of 1.5 and films against reflection on both faces."""
    started, step, high, back, lean = time.time(), 0.025 / fine, 25.4558, 5.0, np.tan(np.pi / 6)
    films = {"s": ((1.21439, 0.225901), (1.22204, 0.209875)), "p": ((1.24041, 0.220231), (1.22775, 0.20895))}
    low, top = (back - high * lean, -high / 2), (back, high / 2)
    out_of = np.array([-np.cos(np.pi / 6), np.sin(np.pi / 6)])               # away from the slanted face
    values = {}
    for pol, ((n1, d1), (n2, d2)) in films.items():
        # the faces go on past the domain
        a, b = np.array(low) - 9 * np.array([lean, 1]), np.array(top) + 9 * np.array([lean, 1])
        prism = [_plate([tuple(a + d1 * out_of), tuple(b + d1 * out_of), tuple(b), tuple(a)], _glass(n1)),
                 _plate([tuple(a), tuple(b), (30, b[1]), (30, a[1])], _glass(1.5)),
                 _slab((back, 40), (-40, 40), _glass(n2)),
                 _slab((back + d2, 40), (-40, 40), em.Medium())]
        powers = {}
        for name, there in (("with", prism), ("without", [])):
            data, cells = _run(
                out, f"{name}_{pol}", size=(38, 34, 0), structures=there, run_time=6e-13, shutoff=1e-7,
                grid_spec=em.GridSpec.uniform(dl=step), boundary_spec=SIDES,
                sources=[em.GaussianBeam(center=(-17, 0, 0), size=(0, 32, em.inf), direction="+",
                                         waist_radius=3.0, waist_distance=-17.0, source_time=_pulse(C0),
                                         pol_angle=np.pi / 2 if pol == "s" else 0.0)],
                monitors=[em.FluxMonitor(name="on", center=(12, 0, 0), size=(0, 32, em.inf), freqs=[C0]),
                          em.FluxMonitor(name="up", center=(-9, 14, 0), size=(14, 0, em.inf), freqs=[C0]),
                          em.FluxMonitor(name="back", center=(-18, 0, 0), size=(0, 32, em.inf), freqs=[C0],
                                         normal_dir="-")])
            powers[name] = {k: float(data[k].flux.values[0]) for k in ("on", "up", "back")}
        sent = powers["without"]["on"]
        values[f"passed, {pol}"] = powers["with"]["on"] / sent
        values[f"reflected, {pol}"] = (powers["with"]["up"] + powers["with"]["back"]) / sent
    return _result(out, "gaussian_beam_propagation_optical_prism", fine, cells, started, values)


def nanorods(out, fine: float = 1.0) -> dict:
    """"Nanorods": 40 rods of 20 nm of radius every 150 nm with a permittivity of -20, and a beam of 750 nm of
    wavelength and waist on the first of them. The highest field as a multiple of that in the middle of the
    beam, with the field of the beam across and along the rods; for the first one also the field in the middle of
    two gaps far outside the beam, which the rods carry there."""
    started, wl, r, pitch, near, far = time.time(), 0.75, 0.02, 0.15, 0.002 / fine, 0.016 / fine
    f0 = C0 / wl
    metal = em.Drude(eps_inf=1.0, coeffs=[(np.sqrt(21) * f0, 1e-6 * f0)])
    rods = [_rod(n * pitch, 0, r, metal) for n in range(40)]
    x = _lines((-3.75, far), (-0.2, far / 2), (-0.1, far / 4), (-0.05, near), (39 * pitch + 0.05, far / 4),
               (39 * pitch + 0.1, far / 2), (39 * pitch + 0.2, far), (7.02, far))
    y = _lines((-1.8, far), (-0.2, far / 2), (-0.1, far / 4), (-0.05, near), (0.05, far / 4), (0.1, far / 2),
               (0.2, far), (1.8, far))
    values, curves = {}, {}
    for pol, names, angle in (("across", ("Ex", "Ey"), 0.0), ("along", ("Ez",), np.pi / 2)):
        sizes, first = {}, {}
        for name, there in (("with", rods), ("without", [])):
            data, cells = _run(
                out, f"{name}_{pol}", **_extent(x, y), structures=there, run_time=1e-12, shutoff=1e-7,
                grid_spec=_flat(x, y), boundary_spec=SIDES,
                sources=[em.GaussianBeam(center=(0, 1.6, 0), size=(7, 0, em.inf), direction="-",
                                         waist_radius=wl, waist_distance=1.6, pol_angle=angle,
                                         source_time=_pulse(f0))],
                monitors=[_field((1.5, 0, 0), (9, 3, 0), f0, names, colocate=True)])
            sizes[name] = np.sqrt(sum(np.abs(getattr(data["e"], k).values.squeeze()) ** 2 for k in names))
            at = getattr(data["e"], names[0])
            first[name] = np.abs(at.values.squeeze())[:, np.abs(at.y.values).argmin()]
        middle = sizes["without"][np.abs(at.x.values).argmin(), np.abs(at.y.values).argmin()]
        values[f"highest field {pol} the rods"] = float(sizes["with"].max() / middle)
        if pol == "across":
            values |= {f"field after rod {n}, 1e-4":
                       1e4 * float(np.interp((n - 0.5) * pitch, at.x.values, first["with"]) / middle)
                       for n in (27, 39)}
        curves |= {"x": at.x.values, "y": at.y.values, pol: sizes["with"] / middle}
    return _result(out, "nanorods", fine, cells, started, values, **curves)


MEASURES = (waveguide_with_scatterer, waveguide_s_bend, fabry_perot_resonator, focusing_lens, fresnel_lens,
            gaussian_beam_propagation_optical_prism, nanorods)
