# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Horns, probes and antennas that are the same all around the z axis and are fed in the middle by a round
guide or a cable. The pages compute them in the plane of the radius and the axis, here they stand in all three
dimensions, of which two planes of symmetry leave a quarter. Lengths are in mm.

The feed ends inside the open space around the antenna, as on the pages: a plate closes it, a plane in front
of the plate takes up what comes back, and before that stand the source of the mode and the plane on which the
waves of both directions are read, the port of the page. ``validation.comsol`` tells what the models share."""

from __future__ import annotations

import time

import numpy as np

from openem import em, farfield
from openem.scene.wavespeed import recorded_frequencies
from validation.comsol.gratings import _result
from validation.comsol.modes import _both, _lines, fibre_index
from validation.comsol.optics import C0, _run

#: What the pages report. The gain of the first horn is from the largest far field on its colour scale, in V/m
#: at 1 m for 1 W: 39.9 dB is a realized gain of 22.1 dBi.
PUBLISHED = {
    "conical_horn_lens_antenna": {"values": {
        "realized gain, dBi": 22.1, "first sidelobe, dB": -22.0}},
    "conical_horn_lens_antenna_shape_optimization": {"values": {"more gain, dB": 1.3}},
    # the gain is the end of the colour scale of its figure 2; the ratios are from the text
    "corrugated_circular_horn_antenna": {"values": {
        "realized gain, dBi": 20.6, "Ex over Ey in the guide": 5.0, "Ex over Ey in the mouth": 40.0}},
    # from its figure 3, whose largest far field is 2.51 x 200 V/m at 1 m; for 1 W that is 36.2 dBi
    "parabolic_reflector": {"values": {"realized gain, dBi": 36.2}},
    # the end of the colour scale of its figure 5
    "radome_spherical": {"values": {"realized gain with the radome, dBi": 16.2}},
    # from its table 2
    "conical_dielectric_probe": {"values": {
        "S11 alone, dB": -29.4, "S11 on skin, dB": -9.83, "S11 on a tumor, dB": -8.97}},
    # read off its figure 2
    "conical_antenna": {"values": {
        "highest resistance": 130.0, "at, GHz": 0.275, "resistance at 0.425 GHz": 28.0,
        "resistance at 0.625 GHz": 76.0, "reactance at 0.3 GHz": -45.5, "reactance at 0.575 GHz": 27.0,
        "resistance at 1.5 GHz": 44.0, "reactance at 1.5 GHz": 5.0}},
    # read off its figure 5, in W/kg, 2.5 mm from the axis, by the height over the tip
    "microwave_cancer_therapy": {"values": {
        "largest SAR": 3018.0, "at, mm": 7.3, "SAR at 2 mm": 1731.0, "SAR at 15 mm": 1910.0,
        "SAR at 30 mm": 568.0}},
    # the index at the radius of the bend and the radius of the mode, from the steps of the page
    "step_index_fiber_bend": {"values": {
        "index straight": 1.4444, "index bent": 1.4455, "radius of the mode, mm": 3.004}},
    # read off its figure 5, in THz
    "whispering_gallery_mode_resonator": {"values": {
        "TE, l = 1": 287.0, "TE, l = 2": 297.0, "TE, l = 3": 305.3, "TM, l = 1": 287.8, "TM, l = 2": 297.8,
        "TM, l = 3": 306.1, "Q of TE, l = 3, at 10 um": 7e5, "Q of TM, l = 3, at 10 um": 4.5e5}},
}

MM = 1e3                                                                    # um


def turned(profile, medium):
    """The body that the closed outline ``profile``, points (radius, z), sweeps around the z axis: between two
    neighbouring heights of its corners it is a pile of cones with smaller cones taken out of them."""
    ends = MM * np.array([profile, [*profile[1:], profile[0]]], dtype=float)
    heights = np.unique(ends[..., 1])
    more = 1e-9 * np.ptp(heights)                                   # so that no gap is left between two

    def cone(radii, low, high):
        angle = np.arctan((radii[0] - radii[1]) / (high - low))
        return em.Cylinder(center=(0, 0, (low + high) / 2), length=high - low + 2 * more, axis=2,
                           radius=sum(radii) / 2, sidewall_angle=angle)

    parts = []
    for low, high in zip(heights, heights[1:]):
        walls = []
        for (r0, z0), (r1, z1) in zip(*ends):
            if min(z0, z1) <= low and max(z0, z1) >= high:
                walls.append([r0 + (r1 - r0) * (z - z0) / (z1 - z0) for z in (low, high)])
        walls.sort(key=sum)
        for inner, outer in zip(walls[::2], walls[1::2]):
            body = cone(outer, low, high)
            parts.append(body if not any(inner) else em.ClipOperation(
                operation="difference", geometry_a=body, geometry_b=cone(inner, low, high)))
    return em.Structure(geometry=em.GeometryGroup(geometries=parts), medium=medium)


def _tube(inner, outer, low, high, medium=None):
    """A round pipe along z."""
    return turned([(inner, low), (outer, low), (outer, high), (inner, high)], medium or em.PECMedium())


def _dielectric(eps, freq):
    """The medium with a complex permittivity at ``freq``."""
    index = np.sqrt(complex(eps))
    return em.medium_from_nk(index.real, index.imag, freq) if index.imag else em.Medium(permittivity=eps)


def fed(out, name, structures, x, z, freqs, *, pulse, wide, feed, index, symmetry, run_time, mode=True,
        medium=None, far=(), objects=None, monitors=(), shutoff=1e-7, long=False) -> tuple:
    """One run of an antenna on a feed along z.

    Args:
        x, z: Lines of the grid in mm, the same along x and y.
        wide: Half the side of a square that holds the cross-section of the feed.
        feed: Heights of the plate that closes the feed, of its source and of the plane of the port.
        index: The effective index of the mode of the feed.
        medium: What is all around, air if not given.
        mode: Whether the waves on the feed have the index of its mode, or (a cable) of its medium.
        far: Frequencies of the far field.
        objects: The largest radius, and the lowest and highest point of what stands in the open.
        long: Whether the wave goes so far that its speed on the grid counts. The far field is then recorded
            where the wave on the grid has the true length, as :mod:`openem.scene.wavespeed` does it, and the
            waves on the feed have that frequency as a second one.

    Returns ``(reflection, record of the far field, data, cells)``; the source sends 1 W."""
    f0, (plate, source, port) = pulse.freq0, feed
    across = {"size": (2 * wide * MM, 2 * wide * MM, 0)}
    spec = em.ModeSpec(num_modes=1, target_neff=index)
    last = z[np.argmin(abs(z - plate)) + 1]                     # one cell in front of the plate
    edge = em.ModeABCBoundary(plane=em.Box(center=(0, 0, MM * port), **across), mode_spec=spec,
                              freq_spec=f0) if mode else em.ABCBoundary()
    setting = dict(
        center=(0, 0, MM * (z[0] + z[-1]) / 2),
        size=(MM * 2 * x[-1], MM * 2 * x[-1], MM * (z[-1] - z[0])), run_time=run_time, shutoff=shutoff,
        symmetry=(*symmetry, 0), structures=structures, medium=medium or em.Medium(),
        grid_spec=em.GridSpec(grid_x=em.CustomGridBoundaries(coords=MM * x),
                              grid_y=em.CustomGridBoundaries(coords=MM * x),
                              grid_z=em.CustomGridBoundaries(coords=MM * z)),
        sources=[em.ModeSource(center=(0, 0, MM * source), direction="+", mode_spec=spec, mode_index=0,
                               source_time=pulse, **across)],
        internal_absorbers=[em.InternalAbsorber(center=(0, 0, MM * last), direction="-", boundary_spec=edge,
                                                **across)],
        boundary_spec=em.BoundarySpec.all_sides(boundary=em.PML()),
        subpixel=em.SubpixelSpec(pec=em.PECConformal()), attrs={"openem": {"conformal": True}})
    record, faces = None, []
    if len(far):
        r, low, high = objects
        side, bottom, top = 0.5 * (r + x[-1]), 0.5 * (low + z[0]), 0.5 * (high + z[-1])
        at = recorded_frequencies(em.Simulation(**setting), far) if long else far
        freqs = [*freqs, *at] if long else freqs
        record, faces = farfield.box("far", at, MM * np.array([-side, -side, bottom]),
                                     MM * np.array([side, side, top]), origin=(0, 0, 0))
        record["true"] = list(far)
    data, cells = _run(
        out, name, **setting, monitors=[
            em.ModeMonitor(name="port", center=(0, 0, MM * port), freqs=list(freqs), mode_spec=spec,
                           **across),
            *faces, *monitors])
    waves = data["port"].amps
    onward, back = (waves.sel(direction=d).values[:, 0] for d in "+-")
    return np.stack([onward, back]), record, data, cells


def _round(data, record, sent: float, number: int = 0) -> dict:
    """The far field of a wave that turns around the axis, which the pages report, from that of one along x:
    its two parts are the cuts along and across x. Gains over the power ``sent``, by the angle in degrees."""
    faces, f = farfield.faces_of(data, record)[number], record["true"][number]
    parts = []
    for phi in (0.0, np.pi / 2):
        theta, *fields = farfield.cut_field(faces, f, phi)
        parts.append(sum(np.abs(e) ** 2 for e in fields))
    gain = [4 * np.pi * p / (2 * farfield.ETA0) / sent for p in (*parts, sum(parts) / 2)]
    db = [10 * np.log10(np.maximum(g, 1e-12)) for g in gain]
    return {"theta": np.degrees(theta), "along": db[0], "across": db[1], "round": db[2]}


def _sidelobe(theta, db) -> float:
    """How far the first maximum beside the beam on the axis lies below it."""
    k = np.flatnonzero((db[1:-1] > db[:-2]) & (db[1:-1] > db[2:]) & (theta[1:-1] > 3))[0] + 1
    return float(db[k] - db.max())


# ------------------------------------------------------------------------------------- horns

#: The outline of the lens after the optimization of the page, (radius, z) in mm, read off its figure 2
#: from the axis outwards along the lower face and back along the upper one.
SHAPED = [(0.0, 92.7), (1.7, 92.6), (3.8, 92.1), (6.0, 91.0), (8.0, 89.4), (9.7, 87.5), (10.8, 85.6),
          (11.9, 83.3), (12.8, 82.8), (13.9, 83.3), (15.5, 85.2), (17.2, 86.9), (19.2, 87.8), (22.3, 88.3),
          (29.2, 88.6), (32.0, 89.3), (35.5, 91.2), (39.5, 93.4), (43.0, 94.8), (46.5, 95.6), (47.8, 95.9),
          (48.4, 95.2), (49.1, 92.4), (50.4, 89.7), (52.3, 88.0), (54.5, 87.3), (59.2, 87.0), (59.8, 96.0),
          (60.4, 102.1), (56.0, 104.3), (53.6, 105.9), (52.9, 107.0), (53.5, 108.6), (55.2, 110.1),
          (56.6, 111.6), (57.3, 113.8), (57.0, 115.5), (56.0, 116.8), (54.7, 117.1), (53.2, 116.8),
          (51.0, 116.2), (48.9, 115.8), (46.7, 115.4), (43.5, 115.0), (41.6, 115.2), (39.5, 115.9),
          (36.5, 117.1), (32.3, 118.8), (28.3, 121.3), (26.5, 122.9), (25.5, 124.0), (23.8, 125.5),
          (21.7, 125.9), (19.5, 126.3), (17.0, 126.0), (14.9, 125.3), (11.4, 124.7), (8.0, 124.0),
          (4.5, 123.5), (0.0, 123.4)]


def _lens_horn(out, name, lens, fine) -> tuple:
    """A horn of 100 mm with a half angle of 29.5 degrees on a guide of 10 mm of radius, with a ``lens`` of
    PTFE in its mouth."""
    r, wall, tall, mouth = 10.0, 5.0, 100 * np.cos(np.radians(29.5)), 10 + 100 * np.sin(np.radians(29.5))
    f0, step = 1.2 * 1.841 * C0 / (2 * np.pi * r * MM), 1.0 / fine
    x, z = _both((0, step), (82, 1)), _lines((-48, step), (150, 1))
    horn = turned([(r, -30), (r, 0), (mouth, tall), (mouth + wall, tall), (r + wall, 0), (r + wall, -30)],
                  em.PECMedium())
    waves, record, data, cells = fed(
        out, name, [turned(lens(tall, mouth), em.Medium(permittivity=2.1)), horn], x, z, [f0],
        pulse=em.GaussianPulse(freq0=f0, fwidth=f0 / 15), wide=r + 2, feed=(-30, -26, -18),
        index=np.sqrt(1 - 1 / 1.44), symmetry=(-1, 1), run_time=1.5e-8, far=[f0],
        objects=(mouth + wall, -30, 128))
    return waves, _round(data, record, abs(waves[0, 0]) ** 2), cells


def _convex(tall, mouth) -> list:
    """The lens of the page: a disk of 10 mm and a paraboloid of 30.5 mm of height on it."""
    s = np.linspace(mouth, 0, 41)
    return [(0, tall), (mouth, tall), *zip(s, tall + 10 + 30.5 * (1 - (s / mouth) ** 2))]


def conical_horn_lens_antenna(out, fine: float = 1.0) -> dict:
    """"Fast Numerical Modeling of a Conical Horn Lens Antenna": 10.54 GHz."""
    started = time.time()
    waves, cut, cells = _lens_horn(out, "horn", _convex, fine)
    return _result(out, "conical_horn_lens_antenna", fine, cells, started, {
        "realized gain, dBi": float(cut["round"][0]),
        "first sidelobe, dB": _sidelobe(cut["theta"], cut["round"]),
        "S11, dB": float(20 * np.log10(abs(waves[1, 0] / waves[0, 0])))}, **cut)


def conical_horn_lens_antenna_shape_optimization(out, fine: float = 1.0) -> dict:
    """"Optimizing the Front End of a Conical Horn Lens Antenna": the same horn with its lens before and after
    the optimization of the page, whose result is read off a picture. The optimization itself is not done."""
    started, gains, curves = time.time(), {}, {}
    for name, lens in (("before", _convex), ("after", lambda *_: SHAPED)):
        _, cut, cells = _lens_horn(out, name, lens, fine)
        gains[name] = float(cut["round"][0])
        curves |= {f"{k} {name}": v for k, v in cut.items()}
    return _result(out, "conical_horn_lens_antenna_shape_optimization", fine, cells, started, {
        "gain before, dBi": gains["before"], "gain after, dBi": gains["after"],
        "more gain, dB": gains["after"] - gains["before"]}, **curves)


def corrugated_circular_horn_antenna(out, fine: float = 1.0) -> dict:
    """"Corrugated Circular Horn Antenna": a horn of 4 m with a half angle of 17 degrees on a guide of 183 mm
    of radius at 576 MHz, with 16 rings on its wall and two deep grooves before them. The linear superposition
    of the page is the wave along x here."""
    from scipy.special import j1, jvp

    started, r, slope = time.time(), 183.0, np.tan(np.radians(17))
    f0, tall = 1.2 * 1.841 * C0 / (2 * np.pi * r * MM), 4000 * np.cos(np.radians(17))
    step, mouth = 105 / 4 / fine, r + tall * slope
    x = _both((0, r / round(7 * fine)), (r, step), (r + step * round(75 * fine), 1))
    first = 477.5                                       # the lower face of the first ring: 105 mm each way
    z = _lines((first - 105 * 18, step), (first + 105 * 36, 1))

    def inner(h):
        return r + h * slope

    outline = [(r, -1000), (r, 0)]                      # the inner wall from the guide to the mouth
    for middle in (215.0, 425.0):                       # the grooves, whose floor is at 534 mm
        outline += [(inner(middle - 52.5), middle - 52.5), (534, middle - 52.5), (534, middle + 52.5)]
        outline += [(inner(middle + 52.5), middle + 52.5)] if middle < 400 else []
    for n in range(16):
        edge, low = 390 - 347.7 / 2 + 210 * slope * n, first + 210 * n
        outline += [(edge, low), (edge, low + 105), (inner(low + 105), low + 105),
                    (inner(low + 210), low + 210)]
    outline[-1] = (mouth, tall)
    horn = turned([*outline, (mouth + 500, tall), (r + 500, 0), (r + 300, 0), (r + 300, -1000)],
                  em.PECMedium())
    planes = [em.FieldMonitor(name=n, center=(0, 0, MM * h), size=(2 * MM * w, 2 * MM * w, 0),
                              fields=["Ex", "Ey"], freqs=[f0])
              for n, h, w in (("guide", -850, r), ("mouth", tall, mouth))]
    waves, record, data, cells = fed(
        out, "horn", [horn], x, z, [f0], pulse=em.GaussianPulse(freq0=f0, fwidth=f0 / 15), wide=r + 40,
        feed=(-1000, -920, -850), index=np.sqrt(1 - 1 / 1.44), symmetry=(-1, 1), run_time=4e-7, far=[f0],
        objects=(mouth + 500, -1000, tall), monitors=planes)
    ratios = {}
    for name, radius in (("guide", r), ("mouth", mouth)):
        field = data[name]
        size = {}
        for key in ("Ex", "Ey"):
            e = getattr(field, key)
            u, v = (e[a].values / MM for a in "xy")
            area = np.outer(np.gradient(u), np.gradient(v)) * (np.hypot(u[:, None], v[None]) < radius)
            size[key] = np.sum(np.abs(e.values[:, :, 0, 0]) * area)
        ratios[name] = float(size["Ex"] / size["Ey"])
    # of the wave TE11 itself
    q, phi = np.meshgrid(np.linspace(1e-6, 1.8412, 400), np.linspace(0, np.pi / 2, 400), indexing="ij")
    along, turning = j1(q) / q * np.cos(phi), -jvp(1, q) * np.sin(phi)
    ex, ey = along * np.cos(phi) - turning * np.sin(phi), along * np.sin(phi) + turning * np.cos(phi)
    cut = _round(data, record, abs(waves[0, 0]) ** 2)
    return _result(out, "corrugated_circular_horn_antenna", fine, cells, started, {
        "realized gain, dBi": float(cut["round"][0]), "Ex over Ey in the guide": ratios["guide"],
        "Ex over Ey in the mouth": ratios["mouth"],
        "S11, dB": float(20 * np.log10(abs(waves[1, 0] / waves[0, 0])))},
        {"Ex over Ey in the guide": float(np.sum(np.abs(ex) * q) / np.sum(np.abs(ey) * q))}, **cut)


# ------------------------------------------------------------------------------------- a probe

def conical_dielectric_probe(out, fine: float = 1.0) -> dict:
    """"Modeling a Conical Dielectric Probe for Skin Cancer Diagnosis": a guide of 3 mm of radius at 35 GHz
    with a double cone of PTFE in its end, alone, with its tip on skin, and on skin with a tumor of 0.7 mm of
    thickness. The fields; the heat that the page follows from them is not computed."""
    started, r, f0, step, values = time.time(), 3.0, 35e9, 0.2 / fine, {}
    tip, tall = 0.58, 12.8
    x = _both((0, tip / round(3 * fine)), (tip, step), (3.18, 1.25 * step), (17, 1))
    z = _lines((-25, step), (tall, step / 2), (tall + 1.4, step), (25, 1))
    bend = np.linspace(0, np.pi / 2, 7)
    probe = turned([(0, -tall), (tip, -tall), (r, 0), (4, 0),
                    *zip(3.5 + 0.5 * np.cos(bend), 0.5 + 0.5 * np.sin(bend)), (r - (r - tip) / tall, 1),
                    (tip, tall), (0, tall)], em.Medium(permittivity=2.1))
    wall = _tube(r, r + 1, -22, 0)

    def layer(radius, thick, eps):
        return em.Structure(geometry=em.Cylinder(center=(0, 0, MM * (tall + thick / 2)), radius=MM * radius,
                                                 length=MM * thick, axis=2), medium=_dielectric(eps, f0))

    skin, tumor = layer(35, 32.2, 5 + 10j), layer(6.5, 0.7, 8 + 15j)
    for name, below in (("alone", []), ("on skin", [skin]), ("on a tumor", [skin, tumor])):
        waves, _, _, cells = fed(
            out, name.replace(" ", "_"), [*below, probe, wall], x, z, [f0],
            pulse=em.GaussianPulse(freq0=f0, fwidth=f0 / 15), wide=r + 0.5, feed=(-22, -20, -18),
            index=np.sqrt(1 - (1.841184 * C0 / (2 * np.pi * r * MM * f0)) ** 2), symmetry=(-1, 1),
            run_time=4e-9)
        values[f"S11 {name}, dB"] = float(20 * np.log10(abs(waves[1, 0] / waves[0, 0])))
    return _result(out, "conical_dielectric_probe", fine, cells, started, values)


# ------------------------------------------------------------------------------------- a cone on a cable

def conical_antenna(out, fine: float = 1.0) -> dict:
    """"Conical Antenna": a cone of 0.2 m with an angle of 90 degrees on the inner conductor of a cable, over
    a disk of 0.282 m of radius, from 0.2 to 1.5 GHz. The length of the cable, 0.1 m below the disk, and the
    thickness of the disk, 10 mm, are read off a picture: they are in a file that the page does not show."""
    started, a, b, tall, disk, end = time.time(), 1.5, 4.916, 200.0, 282.0, -100.0
    freqs = np.arange(0.2, 1.501, 0.025) * 1e9
    near = 0.5 / fine
    x = _both((0, near), (b + 1, 2 * near), (12, 4 * near), (40, 8 * near), (100, 16 * near), (400, 1))
    z = np.concatenate([-_lines((0, near), (4, 2 * near), (20, 4 * near), (96, 2 * near), (116, 8 * near),
                                (220, 1))[:0:-1],
                        _lines((0, near), (6, 2 * near), (20, 4 * near), (60, 8 * near), (320, 1))])
    back = end - 12.0
    metal = em.PECMedium()
    parts = [_tube(b, b + 1, back, 0), turned([(b, -10), (disk, -10), (disk, 0), (b, 0)], metal),
             _tube(a, b, back, 0, em.Medium(permittivity=2.07)),
             turned([(0, back), (a, back), (a, a), (tall, tall), (0, tall)], metal)]
    waves, _, _, cells = fed(
        out, "cone", parts, x, z, freqs, pulse=em.GaussianPulse(freq0=0.85e9, fwidth=0.35e9), wide=b + 0.5,
        feed=(back, end - 6, end), index=np.sqrt(2.07), symmetry=(1, 1), run_time=1e-7, mode=False)
    s = np.conj(waves[1] / waves[0])
    impedance = 50 * (1 + s) / (1 - s)

    def at(f, part):
        return float(part[np.argmin(abs(freqs - 1e9 * f))])

    i = int(impedance.real.argmax())
    return _result(out, "conical_antenna", fine, cells, started, {
        "highest resistance": float(impedance.real[i]), "at, GHz": float(1e-9 * freqs[i]),
        **{f"resistance at {f} GHz": at(f, impedance.real) for f in (0.425, 0.625, 1.5)},
        **{f"reactance at {f} GHz": at(f, impedance.imag) for f in (0.3, 0.575, 1.5)}},
        freq=freqs, impedance=impedance)


def microwave_cancer_therapy(out, fine: float = 1.0) -> dict:
    """"Microwave Heating of a Cancer Tumor": a cable with a slot of 1 mm in its outer conductor, 5.5 mm above
    its closed tip, in a sleeve in liver, at 2.45 GHz with 10 W. The power that the tissue takes along a line;
    the temperature is not computed."""
    started, f0 = time.time(), 2.45e9
    a, b, c, sleeve, slot = 0.135, 0.47, 0.595, 0.895, 5.5
    x = np.concatenate([_lines((0, a / round(6 * fine)), (a, (b - a) / round(14 * fine)),
                               (b, (c - b) / round(6 * fine)), (c, (sleeve - c) / round(12 * fine)),
                               (sleeve, 0.08 / fine), (3, 0.2 / fine), (8, 0.6 / fine), (36, 1))])
    x = np.concatenate([-x[:0:-1], x])
    step = 0.05 / fine
    z = _lines((-78, 8 * step), (-slot - 2, 2 * step), (-slot - 1, step), (-slot, 2 * step), (-0.1, step),
               (0, step), (0.5, 2 * step), (2, 8 * step), (20, 1))
    metal, back = em.PECMedium(), -74.0
    parts = [_tube(0, sleeve, back, 0.5, em.Medium(permittivity=2.6)), _tube(0, c, back, 0),
             _tube(a, b, back, -0.1, em.Medium(permittivity=2.03)),
             _tube(b, c, -slot - 1, -slot, em.Medium()), _tube(0, a, back, 0, metal)]
    liver = em.Medium(permittivity=43.03, conductivity=1.69e-6)
    line = em.FieldMonitor(name="line", center=(2500.0, 0, MM * (z[0] + z[-1]) / 2), freqs=[f0],
                           size=(0, 0, MM * (z[-1] - z[0])), fields=["Ex", "Ey", "Ez"])
    waves, _, data, cells = fed(
        out, "cable", parts, x, z, [f0], pulse=em.GaussianPulse(freq0=f0, fwidth=f0 / 3), wide=0.5,
        feed=(back, back + 2, back + 4), index=np.sqrt(2.03), symmetry=(1, 1), run_time=8e-9, mode=False,
        medium=liver, monitors=[line])
    field = data["line"]
    squared = sum(np.abs(getattr(field, k).values.squeeze()) ** 2 for k in ("Ex", "Ey", "Ez"))
    # V/um to V/m, for 10 W sent
    sar = 0.5 * 1.69 / 1079 * 1e12 * squared * 10 / abs(waves[0, 0]) ** 2
    above = -field.Ez.z.values / MM
    return _result(out, "microwave_cancer_therapy", fine, cells, started, {
        "largest SAR": float(sar.max()), "at, mm": float(above[sar.argmax()]),
        **{f"SAR at {h} mm": float(np.interp(-h, -above, sar)) for h in (2, 15, 30)},
        "S11, dB": float(20 * np.log10(abs(waves[1, 0] / waves[0, 0])))}, above=above, sar=sar)


# ------------------------------------------------------------------------------------- guides in a circle

def _bent(x, y, structures, medium, freq, radius, target, mirror, number=1, pml=0):
    """The modes that go around the y axis, which stands at ``x = -radius``, on a plane in um; their index
    counts at ``x = 0``. ``mirror``: how the field continues over ``y = 0``."""
    dz = 1e-3 * C0 / freq                    # E and H stand half a cell apart along z: a short one
    middle = 0.5 * (x[0] + x[-1])
    sim = em.Simulation(
        center=(middle, 0, 0), size=(x[-1] - x[0], y[-1] - y[0], 4 * dz), medium=medium,
        structures=structures, run_time=1e-12, symmetry=(0, mirror, 0),
        boundary_spec=em.BoundarySpec.all_sides(em.PECBoundary()),
        grid_spec=em.GridSpec(grid_x=em.CustomGridBoundaries(coords=x),
                              grid_y=em.CustomGridBoundaries(coords=y), grid_z=em.UniformGrid(dl=dz)))
    modes = em.ModeSolver(
        simulation=sim, plane=em.Box(center=(middle, 0, 0), size=(em.inf, em.inf, 0)), freqs=[freq],
        colocate=False, mode_spec=em.ModeSpec(
            num_modes=number, target_neff=target * radius / (radius + middle), num_pml=(pml, 0),
            bend_radius=radius + middle, bend_axis=1)).solve()
    return modes, modes.n_complex.values[0] * (radius + middle) / radius


def step_index_fiber_bend(out, fine: float = 1.0) -> dict:
    """"Step-Index Fiber Bend": a fiber of 8 um of radius with the indices 1.4457 and 1.4378 at 1.55 um,
    straight and in a circle of 3 mm."""
    started, a, lam, radius = time.time(), 8.0, 1.55, 3000.0
    core, clad = (em.Medium(permittivity=n ** 2) for n in (1.4457, 1.4378))
    step = 0.4 / fine
    x, y = _lines((-32, step), (52, 1)), _both((0, step), (32, 1))
    fibre = em.Structure(geometry=em.Cylinder(radius=a, length=em.inf, axis=2), medium=core)
    straight, n0 = _bent(x, y, [fibre], clad, C0 / lam, 1e9, 1.4444, 1)
    bent, n = _bent(x, y, [fibre], clad, C0 / lam, radius, 1.4455, 1, pml=16)
    flow = (bent.Ex * bent.Hy.conj().values).real.isel(f=0, z=0, mode_index=0)
    at = flow.x.values
    inside = at < 32                                                        # without the absorber
    mode = radius + float((flow.values * at[:, None])[inside].sum() / flow.values[inside].sum())
    return _result(out, "step_index_fiber_bend", fine, int(x.size * y.size), started, {
        "index straight": float(n0[0].real), "index bent": float(n[0].real),
        "radius of the mode, mm": 1e-3 * mode},
        {"index straight": fibre_index(a, 1.4457, 1.4378, lam)})


def whispering(index: float, order: int, radial: int, electric: bool) -> complex:
    """The circumference in wavelengths at which a sphere of this index rings in air, with ``order`` waves
    around it and ``radial`` maxima along its radius. ``electric``: whether the electric field has no part
    along the radius (TE) or the magnetic one (TM). The closed form for a sphere, Bohren and Huffman 1983,
    section 4.4; its imaginary part is the decay."""
    from scipy.optimize import newton
    from scipy.special import ai_zeros, hankel1, hankel1e, jve

    nu = order + 0.5

    def slope(f, z):                      # of z^(1/2) f(z) over itself
        return f(nu - 1, z) / f(nu, z) - order / z

    def equation(x):
        inner, outer = slope(jve, index * x), slope(hankel1e if x.real > nu else hankel1, x)
        return (index * inner - outer if electric else inner / index - outer) / index

    wall = index if electric else 1 / index
    guess = (nu - ai_zeros(radial)[0][-1] * (nu / 2) ** (1 / 3) - wall * (index ** 2 - 1) ** -0.5) / index
    return newton(equation, guess, tol=1e-14, maxiter=200)


def whispering_gallery_mode_resonator(out, fine: float = 1.0) -> dict:
    """"Whispering Gallery Mode Resonator": light around the equator of a glass sphere of 30 um of radius with
    an index of 1.4457, 250 waves in one turn, by the number l of maxima along the radius; the frequencies in
    THz. And the loss by radiation of a sphere of 10 um with 80 waves and l = 3."""
    started, index, values, exact = time.time(), 1.4457, {}, {}
    step = 0.06 / fine

    def turning(radius, order, radial, electric, deep, high, pml=0):
        """The frequency at which ``order`` waves go around, and what is stored over what is lost in a
        radian."""
        x = _lines((-deep, step), (-0.5, step / 2), (0.5, step), (high, 1))
        y = _both((0, 1.5 * step), (5 * radius / np.sqrt(order), 1))
        sphere = em.Structure(geometry=em.Sphere(center=(-radius, 0, 0), radius=radius),
                              medium=em.Medium(permittivity=index ** 2))
        f = C0 * whispering(index, order, radial, electric).real / (2 * np.pi * radius)
        slope, last = order / f, None
        for _ in range(5):
            waves = 2 * np.pi * radius * f / C0                                     # around at an index of 1
            _, n = _bent(x, y, [sphere], em.Medium(), f, radius, order / waves, -1 if electric else 1,
                         pml=pml)
            miss = n[0].real * waves - order
            if last:
                slope = (miss - last[1]) / (f - last[0])
            if abs(miss) < 1e-6:
                break
            last, f = (f, miss), f - miss / slope
        return f, 0.5 * f * slope / (n[0].imag * waves), x.size * y.size

    for name, electric in (("TE", True), ("TM", False)):
        for radial in (1, 2, 3):
            f, _, cells = turning(30.0, 250, radial, electric, 6.0, 2.1)
            values[f"{name}, l = {radial}"] = float(1e-12 * f)
            exact[f"{name}, l = {radial}"] = float(
                1e-12 * C0 * whispering(index, 250, radial, electric).real / (2 * np.pi * 30.0))
        key, rings = f"Q of {name}, l = 3, at 10 um", whispering(index, 80, 3, electric)
        values[key] = float(turning(10.0, 80, 3, electric, 4.5, 4.5, pml=20)[1])
        exact[key] = float(-0.5 * rings.real / rings.imag)
    return _result(out, "whispering_gallery_mode_resonator", fine, int(cells), started, values, exact)


# ------------------------------------------------------------------------------------- large antennas

def _ball(radius, center, low, high, medium):
    """The part of a ball around a point of the axis that lies between two heights."""
    return em.Structure(medium=medium, geometry=em.ClipOperation(
        operation="intersection", geometry_a=em.Sphere(center=(0, 0, MM * center), radius=MM * radius),
        geometry_b=em.Box(center=(0, 0, MM * (low + high) / 2),
                          size=(4 * MM * radius, 4 * MM * radius, MM * (high - low)))))


def parabolic_reflector(out, fine: float = 1.0) -> dict:
    """"Parabolic Reflector Antenna": a horn with a mouth of 30 mm of radius on a guide of 10 mm at 9.66 GHz,
    before a dish that is a piece of a ball of 850 mm, 53 degrees to each side, 365 mm from the mouth. The
    horn sends towards +z here, the dish back towards -z."""
    started, r, dish = time.time(), 10.0, 850.0
    f0, step = 1.1 * 1.841 * C0 / (2 * np.pi * r * MM), 1.0 / fine
    middle, wall = 365 - dish, 6.0
    rim = middle + dish * np.cos(np.radians(53))
    x = _both((0, step), (36, 2 * step), (740, 1))
    z = _lines((-110, 2 * step), (-62, step), (10, 2 * step), (430, 1))
    horn = turned([(r, -60), (r, -28), (30, 0), (33, 0), (r + 3, -28), (r + 3, -60)], em.PECMedium())
    shell = em.Structure(medium=em.PECMedium(), geometry=em.ClipOperation(
        operation="difference", geometry_a=_ball(dish + wall, middle, rim, 400, em.PECMedium()).geometry,
        geometry_b=em.Sphere(center=(0, 0, MM * middle), radius=MM * dish)))
    waves, record, data, cells = fed(
        out, "dish", [horn, shell], x, z, [f0], pulse=em.GaussianPulse(freq0=f0, fwidth=f0 / 30), wide=r + 2,
        feed=(-60, -56, -48), index=np.sqrt(1 - 1 / 1.21), symmetry=(-1, 1), run_time=3e-8, far=[f0],
        objects=(690, -60, 371), long=True)
    cut = _round(data, record, abs(waves[0, 1]) ** 2)
    back = 180 - cut["theta"][::-1]
    return _result(out, "parabolic_reflector", fine, cells, started, {
        "realized gain, dBi": float(cut["round"][-1]),
        "first sidelobe, dB": _sidelobe(back, cut["round"][::-1]),
        "S11, dB": float(20 * np.log10(abs(waves[1, 0] / waves[0, 0])))}, **cut)


def radome_spherical(out, fine: float = 1.0) -> dict:
    """"Spherical Radome": a horn with a mouth of 0.4 m of radius on a guide of 0.1 m at 1 GHz, on a metal
    base of 6.5 m, under a ball of foam of 7.5 m of radius and 5 cm of thickness with a skin of 2 mm. The skin
    is a layer of one cell here with the same polarization and the same loss along it. The same horn on its
    base without the radome is the second run. What the skin returns goes down to the base and up again, 70
    wavelengths in all, so the speed of the wave along the axis is corrected for the grid (``long``)."""
    started, r, f0, step = time.time(), 100.0, 1e9, 25.0 / fine
    skin = 2.0 / step
    x = _both((0, step / 2), (450, step), (8000, 1))
    z = _lines((-1400, step), (-25, step / 2), (1150, step), (12000, 1))
    horn = turned([(r, 0), (r, 500), (400, 1100), (430, 1100), (r + 30, 500), (r + 30, 0)], em.PECMedium())
    base = em.Structure(medium=em.PECMedium(), geometry=em.Cylinder(
        center=(0, 0, -500 * MM), radius=6500 * MM, length=1000 * MM, axis=2))
    shells = [em.Structure(geometry=em.Sphere(center=(0, 0, 4000 * MM), radius=size * MM), medium=medium)
              for size, medium in ((7500 + step, _dielectric(1 + skin * (3 + 0.04j), f0)),
                                   (7500, _dielectric(1.05 * (1 + 0.0005j), f0)), (7450, em.Medium()))]
    shells.append(em.Structure(medium=em.Medium(), geometry=em.Box.from_bounds(
        (-em.inf, -em.inf, -5000 * MM), (em.inf, em.inf, 0))))
    values, curves = {}, {}
    for name, bodies in (("with the radome", shells), ("without", [])):
        waves, record, data, cells = fed(
            out, name.replace(" ", "_"), [*bodies, base, horn], x, z, [f0],
            pulse=em.GaussianPulse(freq0=f0, fwidth=f0 / 30), wide=r + 20, feed=(0, 50, 150),
            index=np.sqrt(1 - (1.8412 * C0 / (2 * np.pi * r * MM) / f0) ** 2), symmetry=(-1, 1),
            run_time=3e-7, far=[f0],
            objects=(7500 + step, -1000, 11500 + step), long=True)
        cut = _round(data, record, abs(waves[0, -1]) ** 2)
        reflected = float(20 * np.log10(abs(waves[1, -1] / waves[0, -1])))
        values |= {f"realized gain {name}, dBi": float(cut["round"][0]), f"S11 {name}, dB": reflected}
        curves |= {f"{k} {name}": v for k, v in cut.items()}
    return _result(out, "radome_spherical", fine, cells, started, values, **curves)


MEASURES = (conical_horn_lens_antenna, conical_horn_lens_antenna_shape_optimization,
            corrugated_circular_horn_antenna, conical_dielectric_probe, conical_antenna,
            microwave_cancer_therapy, parabolic_reflector, radome_spherical, step_index_fiber_bend,
            whispering_gallery_mode_resonator)
