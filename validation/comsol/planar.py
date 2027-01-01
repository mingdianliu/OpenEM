# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Waves in a plane: beams on walls, gratings, lenses and crystals, and bodies that are the same all along z
in a plane wave. Everything is one cell deep along z, with the electric field along z. Lengths are in um;
those of the examples in metres are written as if they were um, at a frequency as much higher, which changes
nothing where no conductor has a loss. ``validation.comsol`` tells what the examples share."""

from __future__ import annotations

import time

import numpy as np

from openem import em
from validation.comsol.beams import FLAT, SIDES, _extent, _field, _flat, _glass, _plate, _pulse, _rod, _slab
from validation.comsol.gratings import _result, stack
from validation.comsol.modes import _lines
from validation.comsol.optics import C0, _run

#: What the pages report: in their text, or read off their plots and the ends of their colour scales.
PUBLISHED = {
    # the text gives the share that is reflected and the angle, from which the distance of the fringes follows
    "total_internal_reflection": {"values": {
        "stays in the guide": 1.0, "highest field": 2.02, "distance of the fringes, um": 1.9196}},
    "single_bit_hologram": {"values": {
        "highest squared field": 3.99, "stripes begin at, um": 9.1, "stripes end at, um": 33.3}},
    "grating_coupler": {"values": {
        f"{name} at {angle} deg": v for name, row in (
            ("returns", (0.431, 0.431, 0.4205, 0.377, 0.313, 0.269)),
            ("goes on", (0.390, 0.328, 0.295, 0.427, 0.606, 0.692)),
            ("into the guide", (0.082, 0.199, 0.2615, 0.182, 0.072, 0.028)),
            ("into the guide backwards", (0.0795, 0.026, 0.013, 0.005, 0.005, 0.003)))
        for angle, v in zip((0, 6, 12, 18, 24, 30), row)}},
    # the first two are in the text, with more digits in the plot
    "enhanced_mems_mirror_coating": {"values": {
        "bare": 0.873417, "with 31.03 nm": 0.901004, "with 10 nm": 0.7546, "with 30 nm": 0.9002,
        "with 55 nm": 0.6878, "with 75 nm": 0.8726, "with 95 nm": 0.6325, "with 140 nm": 0.56}},
    "mapped_dielectric_distribution": {"values": {
        "at (0, 0) m": 174.5, "at (0.5, 0) m": 150.0, "at (1, 0) m": 127.8, "at (1.35, 0) m": 117.1,
        "at (1.33, 0.6) m": 86.5, "at (1.33, 1) m": 43.6}},
    "single_mode_fiber_coupling": {"values": {
        "passed at -25 um": 0.523, "passed at -10 um": 0.927, "passed at -4 um": 0.997,
        "passed at 0 um": 0.960, "passed at 10 um": 0.698, "passed at 25 um": 0.361}},
    "radar_cross_section": {"values": {
        "dB m at 0 deg": 8.1, "dB m at 15 deg": 8.0, "dB m at 30 deg": 8.1, "dB m at 45 deg": 8.6,
        "dB m at 60 deg": 7.3, "dB m at 90 deg": 22.7, "dB m at 105 deg": 12.7, "dB m at 120 deg": 13.9,
        "dB m at 135 deg": 8.4, "dB m at 150 deg": 3.9}},
    # the curves with the absorbing layer
    "rcs_time_explicit": {"values": {
        "forward at 100 MHz, dB m": 9.75, "backward at 100 MHz, dB m": 4.0,
        "forward at 200 MHz, dB m": 11.3, "backward at 200 MHz, dB m": 3.4,
        "forward at 300 MHz, dB m": 12.3, "backward at 300 MHz, dB m": 3.2}},
    "photonic_crystal": {"values": {
        "first zero along x, um": 0.404, "second": 1.124, "third": 1.828,
        "first zero along y, um": 1.49, "second along y": 2.23, "third along y": 2.95,
        "highest field at 1 um": 1.01, "lowest field at 1 um": -1.05, "highest size at 1.3 um": 2.02}},
    # from the table, over c / (2 d)
    "symmetric_laser_cavity": {"values": {"from mode 0 to 1": 0.39176, "from mode 1 to 2": 0.39170}},
}

#: Those of the RF Module.
RADIO = ("mapped_dielectric_distribution", "radar_cross_section", "rcs_time_explicit")


def _even(low, high, step) -> np.ndarray:
    return np.linspace(low, high, max(1, round((high - low) / step)) + 1)


# --------------------------------------------------------------------------------- beams

def total_internal_reflection(out, fine: float = 1.0) -> dict:
    """"Total Internal Reflection": a guide with an index of 1.5 in air, and a beam of 1 um of wavelength
    that runs at 10 degrees to its walls. The guide of the page is 350 um wide and 20 mm long with a beam of
    75 um of waist, 1e10 cells. Here all of it is a fifth as large, up to the first reflection: the fringes
    at the wall and the share that is reflected depend on the angle alone."""
    started, step, half, waist, long, air = time.time(), 0.05 / fine, 35.0, 15.0, 400.0, 1.0
    lean = np.radians(10)
    hit = half / np.tan(lean)
    data, cells = _run(
        out, "guide", center=(long / 2, 0, 0), size=(long + 4, 2 * (half + air), 0), medium=_glass(1.5),
        structures=[_slab((-99, 999), sorted((s * half, s * 99)), em.Medium()) for s in (1, -1)],
        grid_spec=em.GridSpec.uniform(dl=step), boundary_spec=SIDES, run_time=4e-12, shutoff=1e-7,
        sources=[em.GaussianBeam(center=(0, 0, 0), size=(0, 2 * half, em.inf), direction="+",
                                 angle_theta=lean, waist_radius=waist, waist_distance=0.0,
                                 pol_angle=np.pi / 2, source_time=_pulse(C0))],
        monitors=[_field((hit, half / 2, 0), (0, half, 0), C0), _field(
                      (0.5, 0, 0), (0, 2 * half, 0), C0).updated_copy(name="in"),
                  *(em.FluxMonitor(name=n, center=(at, 0, 0), size=(0, 2 * (half + air), em.inf), freqs=[C0])
                    for n, at in (("sent", 1), ("on", long)))])
    sent = float(np.abs(data["in"].Ez.values).max())
    y, field = data["e"].Ez.y.values, np.abs(data["e"].Ez.values.ravel()) / sent
    near = y > half - 12
    dark = np.flatnonzero((field[1:-1] < field[:-2]) & (field[1:-1] < field[2:]) & near[1:-1]) + 1
    # where a fringe is darkest, between the points of the grid
    at = []
    for i in dark:
        a, b, c = field[i - 1:i + 2] ** 2
        at.append(y[i] + 0.5 * (a - c) / (a - 2 * b + c) * (y[i + 1] - y[i]))
    return _result(out, "total_internal_reflection", fine, cells, started, {
        "stays in the guide": float(data["on"].flux.values[0] / data["sent"].flux.values[0]),
        "highest field": float(field.max()),
        "distance of the fringes, um": float((at[-1] - at[0]) / (len(at) - 1))}, {
        "stays in the guide": 1.0, "distance of the fringes, um": 1 / (2 * 1.5 * np.sin(lean))},
        y=y, field=field)


def _sheet(name, center, along, profile, f0, index):
    """A source on a plane across x or y whose wave has the field ``profile`` along z there."""
    axis = "xy"[center[2]]
    at = {"x": [0.0], "y": [0.0], "z": [0.0], "f": [f0], "yx"[center[2]]: along}
    shape = [len(at[a]) for a in "xyzf"]
    size = [0 if a == axis else (em.inf if a == "z" else along[-1] - along[0]) for a in "xyz"]
    e = em.FieldDataset(
        Ez=_data(profile.reshape(shape), at),
        # n x E = Z H, towards +x or -y
        **{"Hy" if axis == "x" else "Hx": _data(-index / em.ETA_0 * profile.reshape(shape), at)})
    return em.CustomFieldSource(center=(*center[:2], 0), size=size, source_time=_pulse(f0), field_dataset=e)


def _data(values, at):
    import xarray as xr

    return xr.DataArray(values.astype(complex), coords=at, dims=tuple("xyzf"))


def single_bit_hologram(out, fine: float = 1.0) -> dict:
    """"Single-Bit Hologram": two beams of 1 um of wavelength cross in a square of 30 um with an index of
    1.35. Where their squared field is above 0.4 of its highest value the index becomes 0.005 higher, and
    elsewhere lower. Then one beam alone makes the other again."""
    started, n, half, step = time.time(), 1.35, 15.0, 0.05 / fine
    x = np.arange(-half, half + step / 2, step)
    beam = np.exp(-(x / 10) ** 6)
    reference = _sheet("reference", (-half, 0, 0), x, beam, C0, n)
    both = [reference, _sheet("object", (0, half, 1), x, beam, C0, n)]
    everywhere = {"size": (2 * half + 2, 2 * half + 2, 0), "grid_spec": em.GridSpec.uniform(dl=step),
                  "boundary_spec": SIDES, "run_time": 1e-12, "shutoff": 1e-8, "medium": _glass(n)}
    whole = _field((0, 0, 0), (2 * half, 2 * half, 0), C0)
    data, cells = _run(out, "recording", sources=both, monitors=[whole], **everywhere)
    field = data["e"].Ez
    square = np.abs(field.values[:, :, 0, 0]) ** 2
    index = n + 0.01 * ((square > 0.4 * square.max()) - 0.5)
    at = {"x": field.x.values, "y": field.y.values, "z": [0.0]}
    written = em.CustomMedium(permittivity=em.SpatialDataArray(index[:, :, None] ** 2, coords=at))
    lines = [em.FluxMonitor(name="on", center=(half - 0.5, 0, 0), size=(0, 2 * half, em.inf), freqs=[C0]),
             em.FluxMonitor(name="made again", center=(0, 0.5 - half, 0), size=(2 * half, 0, em.inf),
                            normal_dir="-", freqs=[C0])]
    again, _ = _run(out, "retrieval", sources=[reference], monitors=[whole, *lines], structures=[
        _slab((-half, half), (-half, half), written)], **everywhere)
    power = {k: float(again[k].flux.values[0]) for k in ("on", "made again")}
    s = np.linspace(-half, half, 20001)                                      # along x = y, across the stripes
    cut = field.interp(x=("s", s), y=("s", s)).values.ravel()
    above = s[np.abs(cut) ** 2 > 0.4 * square.max()]
    return _result(out, "single_bit_hologram", fine, cells, started, {
        "highest squared field": float(square.max()),
        "stripes begin at, um": float(np.sqrt(2) * (above[0] + half)),
        "stripes end at, um": float(np.sqrt(2) * (above[-1] + half)),
        "share that is made again": power["made again"] / sum(power.values())},
        x=at["x"], recorded=square, retrieved=np.abs(again["e"].Ez.values.squeeze()))


def grating_coupler(out, fine: float = 1.0, before: float = 24.0) -> dict:
    """"Silicon on Insulator Optical Grating Coupler": ten grooves of 0.3 um x 0.125 um, 0.6 um apart, in a
    film of 0.25 um with an index of 3.7 on one of 1.4, and a beam of 1.55 um of wavelength from the air,
    with its waist of 4 um ``before`` um before the axis meets the grating."""
    started, wl, thick, deep, a, step = time.time(), 1.55, 0.25, 0.125, 0.6, 0.02 / fine
    f0, top, wide, start = C0 / wl, 1.55, 21.0, 3.0
    film = [_slab((-99, 99), (-99, 0), _glass(1.4)), _slab((-99, 99), (-thick, 0), _glass(3.7)),
            *(_slab((x - 0.15, x + 0.15), (-deep, 0), em.Medium()) for x in (np.arange(10) - 4.5) * a)]
    across = {"size": (0, 3.35, em.inf), "mode_spec": em.ModeSpec(num_modes=1, target_neff=3.3)}
    lines = {"up": ((0, 5.5), (2 * wide, 0), "+"), "right above": ((wide, 3.25), (0, 4.5), "+"),
             "left above": ((-wide, 3.25), (0, 4.5), "-"), "down": ((0, -6), (2 * wide, 0), "-"),
             "right below": ((wide, -3.5), (0, 5), "+"), "left below": ((-wide, -3.5), (0, 5), "-")}
    values, x = {}, _even(-wide - 1, wide + 1, step)
    y = _even(-7, 6.5, 0.0125 * 2 / max(1, round(2 * fine)))
    for angle in (0, 6, 12, 18, 24, 30):
        lean = np.radians(angle)
        data, cells = _run(
            out, f"at{angle}", **_extent(x, y), grid_spec=_flat(x, y), boundary_spec=SIDES, structures=film,
            run_time=1.5e-12, shutoff=1e-7,
            sources=[em.GaussianBeam(
                center=((top - start) * np.tan(lean), start, 0), size=(2 * wide, 0, em.inf), direction="-",
                angle_theta=lean, angle_phi=np.pi, waist_radius=4.0, pol_angle=np.pi / 2,
                waist_distance=before - (start - top) / np.cos(lean), source_time=_pulse(f0, 0.05))],
            monitors=[*(em.FluxMonitor(name=k, center=(*c, 0), size=(*s, em.inf), normal_dir=d, freqs=[f0])
                        for k, (c, s, d) in lines.items()),
                      *(em.ModeMonitor(name=k, center=(s * (wide - 1), -thick / 2, 0), freqs=[f0], **across)
                        for k, s in (("forwards", 1), ("backwards", -1)))])
        power = {k: float(data[k].flux.values[0]) for k in lines}
        values |= {f"returns at {angle} deg": power["up"] + power["right above"] + power["left above"],
                   f"goes on at {angle} deg": power["down"] + power["right below"] + power["left below"],
                   f"into the guide at {angle} deg": float(
                       np.abs(data["forwards"].amps.sel(direction="+").values[0, 0]) ** 2),
                   f"into the guide backwards at {angle} deg": float(
                       np.abs(data["backwards"].amps.sel(direction="-").values[0, 0]) ** 2)}
    return _result(out, "grating_coupler", fine, cells, started, values)


def single_mode_fiber_coupling(out, fine: float = 1.0) -> dict:
    """"Single Mode Fiber-to-Fiber Coupling": two guides of 4 um with an index of 1.51 in 1.5, 200 um apart,
    with two lenses of 50 um of focal length between them and films against reflection on all faces, for light
    of 1 um. The lenses stand away from the place where their focus is on the guides by what the values are
    named after."""
    started, r, thick, far, step = time.time(), 25.0, 15.0, 100.0, 0.05 / fine
    clad, core, run = _glass(1.5), _glass(1.51), 8.0
    index = 1.50763                                                           # of the mode of the guide
    values = {}
    for off in (-25, -10, -4, 0, 10, 25):
        face = far - 50 - off + thick / 2                                     # the flat faces of the lenses
        shapes = []
        for s in (-1, 1):
            middle = s * (face - thick + r)                                   # of the round faces
            film = 1 / 4 / np.sqrt(1.5)
            shapes += [
                _rod(middle, 0, r + film, _glass(np.sqrt(1.5))), _rod(middle, 0, r, clad),
                _slab(sorted((s * face, s * 400)), (-99, 99), _glass(np.sqrt(1.5))),
                _slab(sorted((s * (face + film), s * 400)), (-99, 99), em.Medium()),
                _slab(sorted((s * (far - 1 / 4 / np.sqrt(index)), s * 400)), (-99, 99),
                      _glass(np.sqrt(index))),
                _slab(sorted((s * far, s * 400)), (-99, 99), clad),
                _slab(sorted((s * far, s * 400)), (-2, 2), core)]
        across = {"size": (0, 38, em.inf), "mode_spec": em.ModeSpec(num_modes=1, target_neff=1.51)}
        data, cells = _run(
            out, f"off{off}", size=(2 * (far + run), 40, 0), symmetry=(0, 1, 0), structures=shapes,
            run_time=3e-12, shutoff=1e-7, grid_spec=em.GridSpec.uniform(dl=step), boundary_spec=SIDES,
            sources=[em.ModeSource(center=(-far - run + 3, 0, 0), direction="+", source_time=_pulse(C0, 0.05),
                                   **across)],
            monitors=[em.ModeMonitor(name="on", center=(far + run - 1, 0, 0), freqs=[C0], **across),
                      em.ModeMonitor(name="back", center=(-far - run + 1, 0, 0), freqs=[C0], **across)])
        values[f"passed at {off} um"] = float(np.abs(data["on"].amps.sel(direction="+").values[0, 0]) ** 2)
        values[f"returned at {off} um"] = float(
            np.abs(data["back"].amps.sel(direction="-").values[0, 0]) ** 2)
    values["index of the mode"] = float(data["on"].n_eff.values.ravel()[0])
    return _result(out, "single_mode_fiber_coupling", fine, cells, started, values)


def mapped_dielectric_distribution(out, fine: float = 1.0) -> dict:
    """"Defining a Mapped Dielectric Distribution of a Material": a beam of 3 GHz with a waist of four
    wavelengths on a lens whose shape and permittivity are those of a rectangle, bent. The field of a current
    sheet of 1 A/m at the waist, in V/m."""
    started, wl, half, step = time.time(), 0.299792458 / 3, 1.4, 0.004 / fine

    def before(x, y):
        """Where the height of a point was in the rectangle."""
        return y / (1 + 0.5 * x ** 2)

    u = np.linspace(-1, 1, 401)
    side = 0.25 * (2 - u ** 2)                                                # of the edges at X = -0.5, 0.5
    flat = 0.25 * np.linspace(-1, 1, 201)                                     # of those at Y = -1, 1
    outline = np.concatenate([
        np.stack([side, u * (1 + 0.5 * side ** 2)], 1), np.stack([flat, 1 + 0.5 * flat ** 2], 1)[::-1][1:],
        np.stack([-side, u * (1 + 0.5 * side ** 2)], 1)[::-1][1:],
        np.stack([flat, -1 - 0.5 * flat ** 2], 1)[1:-1]])
    at = {"x": np.linspace(-0.55, 0.55, 441), "y": np.linspace(-1.05, 1.05, 841), "z": [0.0]}
    eps = (1 + 0.5 * before(*np.meshgrid(at["x"], at["y"], indexing="ij")) ** 2) ** 2
    lens = em.CustomMedium(permittivity=em.SpatialDataArray(eps[:, :, None], coords=at),
                           interp_method="linear", subpixel=True)
    f0, fields = C0 / wl, {}
    for name, there in (("with", [_plate(outline.tolist(), lens)]), ("without", [])):
        data, cells = _run(
            out, name, size=(2 * half + 0.2, 2 * half, 0), structures=there, run_time=5e-14, shutoff=1e-7,
            grid_spec=em.GridSpec.uniform(dl=step), boundary_spec=SIDES,
            sources=[em.GaussianBeam(center=(-half, 0, 0), size=(0, 2 * half, em.inf), direction="+",
                                     waist_radius=4 * wl, pol_angle=np.pi / 2, source_time=_pulse(f0))],
            monitors=[_field((0, 0, 0), (2 * half, 2 * half, 0), f0)])
        fields[name] = data["e"].Ez
    scale = 0.5 * em.ETA_0 / np.abs(complex(fields["without"].interp(x=-half + 0.01, y=0).values.squeeze()))
    return _result(out, "mapped_dielectric_distribution", fine, cells, started, {
        f"at ({x:g}, {y:g}) m": scale * abs(complex(fields["with"].interp(x=x, y=y).values.squeeze()))
        for x, y in ((0, 0), (0.5, 0), (1, 0), (1.35, 0), (1.33, 0.6), (1.33, 1))},
        x=fields["with"].x.values, y=fields["with"].y.values,
        field=scale * np.abs(fields["with"].values.squeeze()))


def gallium_arsenide(wl) -> float:
    """The index at ``wl`` um (Skauli et al., J. Appl. Phys. 94, 6447 (2003))."""
    w = wl ** 2
    return float(np.sqrt(5.372514 + 5.466742 * w / (w - 0.4431307 ** 2) + 0.0242996 * w / (w - 0.8746453 ** 2)
                         + 1.957522 * w / (w - 36.9166 ** 2)))


#: The places of the rods of ``photonic_crystal``, in rows of 375 nm, and the side of its square, um.
PATH = {(i, 2) for i in range(7)} | {(7, j) for j in range(3, 10)} | {(6, 3)}
LATTICE = {(i, j): (i * 0.375, j * 0.375) for i in range(10) for j in range(10) if (i, j) not in PATH}
SIDE = 3.375


def square_crystal(out, name, rods, wl, fine):
    """A square of ``SIDE`` with ``rods`` of gallium arsenide of 70 nm of radius in air, those on its sides
    cut in half, for light of ``wl`` um. The sides take in only what meets them at a right angle: sheets with
    the impedance of a plane wave in what is behind them, and magnetic walls. A current in such a sheet sends
    a wave of 1 V/m in at x = 0, between 0.445 and 1.055 um. Gives the field in V/m and the number of
    cells."""
    n, f0, r, step = gallium_arsenide(wl), C0 / wl, 0.07, 0.375 / round(25 * fine)

    def sheet(index):
        return em.Medium2D(**{k: em.Medium(conductivity=index / em.ETA_0) for k in ("ss", "tt")})

    ends = [_slab(*((v, v), (0, SIDE))[::way], sheet(1.0)) for v in (0, SIDE) for way in (1, -1)]
    cut = [_slab(*((v, v), (u - r, u + r))[::way], sheet(n))
           for x, y in rods for v, u, way in ((x, y, 1), (y, x, -1)) if v in (0, SIDE)]
    data, cells = _run(
        out, name, center=(SIDE / 2, SIDE / 2, 0), size=(SIDE + 2 * step, SIDE + 2 * step, 0),
        structures=[_rod(x, y, r, _glass(n)) for x, y in rods] + ends + cut, run_time=1.5e-12, shutoff=1e-7,
        grid_spec=em.GridSpec.uniform(dl=step), boundary_spec=em.BoundarySpec(
            x=em.Boundary.pmc(), y=em.Boundary.pmc(), z=em.Boundary.periodic()),
        sources=[em.UniformCurrentSource(center=(0, 0.75, 0), size=(0, 0.61, em.inf), polarization="Ez",
                                         source_time=_pulse(f0))],
        monitors=[_field((SIDE / 2, SIDE / 2, 0), (SIDE, SIDE, 0), f0)])
    return data["e"].Ez.squeeze() / (-0.5 * em.ETA_0), cells                   # 1 A/um in the sheet


def crossings(field, along, at, low) -> np.ndarray:
    """Where the real part of ``field`` is zero on the line ``at`` along one axis, above ``low``."""
    line = field.interp(at).real
    v, e = line[along].values, line.values
    i = np.flatnonzero((e[1:] * e[:-1] < 0) & (v[1:] > low))
    return v[i] - e[i] * (v[i + 1] - v[i]) / (e[i + 1] - e[i])


def photonic_crystal(out, fine: float = 1.0) -> dict:
    """"Photonic Crystal": rods of gallium arsenide every 375 nm in air, without those along a path with a
    corner, for light of 1 and of 1.3 um. The places of the rods, which are on a lattice, are read off the
    plots."""
    started = time.time()
    field, cells = square_crystal(out, "at1", list(LATTICE.values()), 1.0, fine)
    stopped, _ = square_crystal(out, "at1.3", list(LATTICE.values()), 1.3, fine)
    values = {"highest field at 1 um": float(field.real.max()),
              "lowest field at 1 um": float(field.real.min()),
              "highest size at 1.3 um": float(np.abs(stopped).max())}
    for along, at, low, names in (("x", {"y": 0.75}, 0.1, ("first zero along x, um", "second", "third")), (
            "y", {"x": 2.625}, 1.2, ("first zero along y, um", "second along y", "third along y"))):
        values |= dict(zip(names, map(float, crossings(field, along, at, low))))
    return _result(out, "photonic_crystal", fine, cells, started, values, x=field.x.values, y=field.y.values,
                   field_1=field.values, field_13=stopped.values)


# --------------------------------------------------------------------------------- mirrors

def enhanced_mems_mirror_coating(out, fine: float = 1.0) -> dict:
    """"Enhanced Coating for a Microelectromechanical Mirror": what aluminium reflects at 157 nm, bare and
    under films of lanthanum fluoride. Both indices are those that the page takes from its library."""
    started, wl, values, exact = time.time(), 0.157, {}, {}
    metal, film, f0 = (0.096922, 1.363608), (1.790368, 0.008165), C0 / wl
    cases = {"bare": 0.0, "with 31.03 nm": 31.03125, **{f"with {t} nm": t for t in (10, 30, 55, 75, 95, 140)}}
    for name, t in cases.items():
        t = 1e-3 * t
        near, far = 0.001 / fine, 0.002 / fine
        z = np.concatenate([_lines((-0.4, far), (0, near), (t + 0.05, near))[:-1] if t == 0 else
                            _lines((-0.4, far), (0, near), (t, near), (t + 0.05, near))[:-1],
                            _even(t + 0.05, t + 0.15, near)])
        layers = [(t, 9.0, metal)] + ([(0.0, t, film)] if t else [])
        data, cells = _run(
            out, name.replace(" ", "_"), center=(0, 0, (z[0] + z[-1]) / 2), size=(0, 0, z[-1] - z[0]),
            structures=[em.Structure(geometry=em.Box.from_bounds((-1, -1, a), (1, 1, b)),
                                     medium=em.medium_from_nk(*nk, f0)) for a, b, nk in layers],
            subpixel=em.SubpixelSpec(metal=em.VolumetricAveraging()), run_time=1e-13, shutoff=1e-9,
            grid_spec=em.GridSpec(grid_x=em.UniformGrid(dl=near), grid_y=em.UniformGrid(dl=near),
                                  grid_z=em.CustomGridBoundaries(coords=z)),
            sources=[em.PlaneWave(center=(0, 0, -0.2), size=(em.inf, em.inf, 0), direction="+",
                                  source_time=_pulse(f0))],
            monitors=[em.FluxMonitor(name=n, center=(0, 0, at), size=(em.inf, em.inf, 0), freqs=[f0],
                                     normal_dir=d) for n, at, d in (("back", -0.3, "-"), ("on", -0.1, "+"))],
            boundary_spec=em.BoundarySpec(
                x=em.Boundary.periodic(), y=em.Boundary.periodic(),
                z=em.Boundary(minus=em.PML(num_layers=40), plus=em.PECBoundary())))
        back, on = (float(data[n].flux.values[0]) for n in ("back", "on"))
        values[name] = back / (back + on)
        eps = [complex(*nk) ** 2 for nk in ((1, 0), film, metal)]
        exact[name] = stack(wl, 0, "s", eps, [t])[0]
    return _result(out, "enhanced_mems_mirror_coating", fine, cells, started, values, exact)


def symmetric_laser_cavity(out, fine: float = 1.0) -> dict:
    """"Transverse Modes for a Symmetric Laser Cavity": two mirrors with a radius of one and a half times
    their distance, for light of 1 um. The metre between the mirrors of the page is 2e6 half waves; here they
    are 20 um apart. The distance of the modes over ``c / (2 d)`` follows from the shape alone, as long as
    the beam is many wavelengths wide, and here it is 2."""
    from openem import resonance

    started, d, step = time.time(), 20.0, 0.05 / fine
    r, high, c = 1.5 * d, 10.0, C0
    waist = np.sqrt(d / (2 * np.pi) * np.sqrt(2.0))
    y = np.linspace(-high - 3, high + 3, 401)
    face = np.sqrt(r * r - y * y) - r + d / 2
    back = d / 2 + 4
    mirrors = [_plate([*zip((s * face).tolist(), y.tolist()), (s * back, y[-1]), (s * back, y[0])], em.PEC)
               for s in (-1, 1)]
    fsr, freqs, exact, q = c / (2 * d), [], [], round(2 * d)
    across = np.linspace(-high, high, 401)
    u = np.sqrt(2) * across / waist
    for n, shape in enumerate((1 + 0 * u, 2 * u, 4 * u ** 2 - 2)):
        near = fsr * (q + (1 + 2 * n) / np.pi * np.arctan(np.sqrt(0.5)))
        beam = shape * np.exp(-(across / waist) ** 2)
        beam = beam / np.abs(beam).max()
        at = {"x": [0.0], "y": across, "z": [0.0], "f": [near]}
        # a little away from the middle, where either every second mode or the others have no field
        source = em.CustomCurrentSource(
            center=(0.13, 0, 0), size=(0, 2 * high, em.inf), source_time=em.GaussianPulse(
                freq0=near, fwidth=0.3 * fsr),
            current_dataset=em.FieldDataset(Ez=_data(beam.reshape(1, -1, 1, 1), at)))
        data, cells = _run(
            out, f"mode{n}", size=(d + 0.5, 2 * high, 0), structures=mirrors, run_time=18 / fsr, shutoff=0,
            subpixel=em.SubpixelSpec(pec=em.PECConformal()), attrs={"openem": {"conformal": True}},
            sources=[source],
            grid_spec=em.GridSpec.uniform(dl=step), boundary_spec=em.BoundarySpec(
                x=em.Boundary.pec(), y=em.Boundary.pml(), z=em.Boundary.periodic()),
            monitors=[em.FieldTimeMonitor(name=f"p{i}", center=(0.13, v, 0), size=(0, 0, 0), fields=["Ez"],
                                          start=3.5 / fsr) for i, v in enumerate((0.0, 1.3, 2.6, -1.3))])
        ez = [data[f"p{i}"].Ez for i in range(4)]
        rings = resonance.find(ez[0].t.values, [e.values.ravel() for e in ez],
                               (near - 0.6 * fsr, near + 0.6 * fsr), weakest=1e-3)
        size = np.abs(rings.amplitude).sum(axis=0)
        freqs.append(float(rings.freq[int(size.argmax())]))
        exact.append(float(near))
    return _result(out, "symmetric_laser_cavity", fine, cells, started, *(
        {"from mode 0 to 1": (f[1] - f[0]) / fsr, "from mode 1 to 2": (f[2] - f[1]) / fsr,
         "mode 0, THz": 1e-12 * f[0], "mode 1, THz": 1e-12 * f[1], "mode 2, THz": 1e-12 * f[2]}
        for f in (freqs, exact)))


# --------------------------------------------------------------------------------- bodies in a plane wave

def cylinder_width(size: float, angles) -> np.ndarray:
    """The scattering width of a conducting cylinder over its radius, for a wave with its electric field along
    it: ``size`` is the circumference in wavelengths, ``angles`` those from the direction of the wave in
    radians (Balanis, Advanced Engineering Electromagnetics, section 11.5)."""
    from scipy.special import hankel1, jv

    n = np.arange(int(size + 4 * size ** (1 / 3) + 12))
    part = np.where(n == 0, 1, 2) * jv(n, size) / hankel1(n, size)
    return 4 / size * np.abs(np.cos(np.multiply.outer(angles, n)) @ part) ** 2


def _width(data, name, lean=0.0) -> np.ndarray:
    """``2 pi r`` times the power that is scattered over that of the wave, over (phi, frequency), in the unit
    of length: the radar cross-section per length. The source sends 1 W/um^2 through its face."""
    return data[name].radar_cross_section.values[0, 0] * np.cos(lean)


def radar_cross_section(out, fine: float = 1.0) -> dict:
    """"Radar Cross Section": a boat of 14 m x 4 m in a wave of 100 MHz with its electric field upright, from
    several sides: how much returns to where the wave comes from."""
    started, step, values, widths = time.time(), 0.05 / fine, {}, {}
    f0, w = C0 / 2.99792458, 1 / np.sqrt(2)
    turn, t = np.linspace(-np.pi / 2, np.pi / 2, 61), np.linspace(0, 1, 41)[:, None]
    # the bow is a curve of the second order with three weights, 1, 1 / sqrt(2) and 1
    bow = ((1 - t) ** 2 * [-4, 2] + 2 * w * t * (1 - t) * [-6, 2] + t ** 2 * [-8, 0]) / (
        (1 - t) ** 2 + 2 * w * t * (1 - t) + t ** 2)
    boat = np.concatenate([np.stack([4 + 2 * np.cos(turn), 2 * np.sin(turn)], 1), bow, bow[-2::-1] * [1, -1]])
    phi = np.radians(np.arange(0, 360, 1.0))
    for angle in range(0, 181, 15):
        a = np.radians(angle)
        # the wave goes towards -(cos a, sin a), and enters the box through the face that it meets head on
        axis, direction, lean = ((0, "-", a) if angle <= 45 else (1, "-", np.pi / 2 - a) if angle < 135
                                 else (0, "+", a - np.pi))
        data, cells = _run(
            out, f"at{angle}", center=(-1, 0, 0), size=(20, 10, 0), run_time=3e-13, shutoff=1e-7,
            structures=[_plate(boat.tolist(), em.PEC)], grid_spec=em.GridSpec.uniform(dl=step),
            boundary_spec=SIDES,
            sources=[em.TFSF(center=(-1, 0, 0), size=(15.5, 5.5, 1), injection_axis=axis, direction=direction,
                             angle_theta=abs(lean), angle_phi=0.0 if lean >= 0 else np.pi,
                             pol_angle=np.pi / 2, source_time=_pulse(f0, 0.2))],
            monitors=[em.FieldProjectionAngleMonitor(
                name="far", center=(-1, 0, 0), size=(17.5, 7.5, em.inf), freqs=[f0], theta=[np.pi / 2],
                phi=phi, exclude_surfaces=FLAT)])
        widths[angle] = _width(data, "far", lean)[:, 0]
        values[f"dB m at {angle} deg"] = float(10 * np.log10(widths[angle][angle]))
    return _result(out, "radar_cross_section", fine, cells, started, values, phi=phi,
                   width=np.stack(list(widths.values())))


def rcs_time_explicit(out, fine: float = 1.0) -> dict:
    """"Wideband RCS Calculation Using Time-Domain Simulation and FFT": a conducting cylinder of 0.7 m of
    radius in a pulse around 200 MHz with its electric field along it."""
    started, r, step = time.time(), 0.7, 0.025 / fine
    freqs, phi = C0 * np.array([100.0, 200.0, 300.0]) / 299.792458, np.radians(np.arange(0, 361, 1.0))
    data, cells = _run(
        out, "cylinder", size=(5, 5, 0), run_time=1e-13, shutoff=1e-8, boundary_spec=SIDES,
        structures=[_rod(0, 0, r, em.PEC)], grid_spec=em.GridSpec.uniform(dl=step),
        sources=[em.TFSF(size=(2, 2, 1), injection_axis=0, direction="+", pol_angle=np.pi / 2,
                         source_time=_pulse(freqs[1], 0.35))],
        monitors=[em.FieldProjectionAngleMonitor(
            name="far", size=(3, 3, em.inf), freqs=freqs, theta=[np.pi / 2], phi=phi, exclude_surfaces=FLAT)])
    got = _width(data, "far")
    true = np.stack([r * cylinder_width(2 * np.pi * r * f / C0, phi) for f in freqs], axis=1)
    return _result(out, "rcs_time_explicit", fine, cells, started, *({
        f"{name} at {mhz} MHz, dB m": float(10 * np.log10(width[at, i]))
        for i, mhz in enumerate((100, 200, 300)) for name, at in (("forward", 0), ("backward", 180))}
        for width in (got, true)), phi=phi, width=got, series=true)


MEASURES = (total_internal_reflection, single_bit_hologram, grating_coupler, single_mode_fiber_coupling,
            mapped_dielectric_distribution, photonic_crystal, enhanced_mems_mirror_coating,
            symmetric_laser_cavity, radar_cross_section, rcs_time_explicit)
