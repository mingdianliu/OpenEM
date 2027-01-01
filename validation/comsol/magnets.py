# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Ferrites in a static field, and a medium whose permittivity and permeability are both negative. Lengths are
in um, as everywhere in ``openem.em``; the static fields are in A/um. Each function runs its example in the
folder ``out``, with ``fine`` times the cells of its usual mesh; those of the pages are in :data:`PUBLISHED`.
``validation.comsol`` tells what the models share."""

from __future__ import annotations

import time

import numpy as np

from openem import em
from validation.comsol.beams import SIDES, _extent, _flat
from validation.comsol.gratings import _result
from validation.comsol.optics import _run

C0 = em.C_0
GAMMA = 1.759e11                                                  # rad/(s T), that of the pages

#: What the pages report, read off their plots.
PUBLISHED = {
    "lossy_circulator_3d": {"values": {
        "S11 at 2.8 GHz, dB": -9.95, "S21 at 2.8 GHz, dB": -9.6, "S31 at 2.8 GHz, dB": -1.8,
        "S11 at 2.9 GHz, dB": -14.3, "S21 at 2.9 GHz, dB": -14.2, "S31 at 2.9 GHz, dB": -1.05,
        "S11 at 3.0 GHz, dB": -24.5, "S21 at 3.0 GHz, dB": -28.6, "S31 at 3.0 GHz, dB": -0.65,
        "S11 at 3.1 GHz, dB": -13.8, "S21 at 3.1 GHz, dB": -14.9, "S31 at 3.1 GHz, dB": -0.95,
        "S11 at 3.2 GHz, dB": -9.4, "S21 at 3.2 GHz, dB": -10.2, "S31 at 3.2 GHz, dB": -1.6}},
    "circulator": {"values": {
        "S11 at 1.00, dB": -15.1, "S11 at 1.10, dB": -20.4, "S11 at 1.20, dB": -27.5,
        "S11 at 1.29, dB": -35.1, "S11 at 1.40, dB": -26.3, "S11 at 1.50, dB": -21.2}},
    "negative_refractive_index": {"values": {"angle in the medium, deg": -30.0}},
}


def _turned(points, angle: float) -> list:
    """Points of the plane turned about the origin, the angle in degrees."""
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    return [(c * x - s * y, s * x + c * y) for x, y in points]


def _prism(points, medium):
    return em.Structure(geometry=em.PolySlab(vertices=points, axis=2, slab_bounds=(-em.inf, em.inf)),
                        medium=medium)


def _triangle(radius: float, medium):
    """The triangle with equal sides whose corners lie ``radius`` from the origin, in the middles of the arms
    of :func:`_junction`."""
    return _prism([(radius * np.cos(t), radius * np.sin(t)) for t in np.deg2rad((60, 180, 300))], medium)


def _junction(out, name: str, wide: float, inside: list, freqs, width: float, cell: float,
              run_time: float) -> tuple:
    """``(S11, S21, S31)`` at ``freqs`` of three guides, ``wide`` across, that meet at 120 degrees, with the
    bodies ``inside`` at the middle, and the number of cells. The guide of port 1 goes off to -x, those of 2
    and 3 to 300 and to 60 degrees. What is in them is the same along z, and so is the wave, whose E
    is along z: one cell is enough, between two conducting walls that it does not notice.

    The amplitudes of the wave that comes in and of the one that goes out of every guide are those of its
    lowest mode, by least squares from the field on lines across the guide. The three arms look the same from
    the middle, so the S-matrix has three numbers, and the three amplitudes that go out give them from the
    three that come in, whatever the ends of the guides send back."""
    far, half = 6 * wide, wide / 2
    arm = [(-2 * far, -half), (0, -half), (0, half), (-2 * far, half)]
    walls = em.Structure(geometry=em.Box(size=(em.inf,) * 3), medium=em.PEC)
    arms = [_prism(_turned(arm, angle), em.Medium()) for angle in (0, 120, 240)]
    n = int(np.ceil(far / cell))
    x, y = (np.arange(-n, n + 1) * cell for _ in range(2))
    run, cells = _run(
        out, name, **_extent(x, y), run_time=run_time, shutoff=1e-7, grid_spec=_flat(x, y),
        boundary_spec=SIDES, structures=[walls, *arms, *inside],
        sources=[em.UniformCurrentSource(
            center=(-5 * wide, 0, 0), size=(0, wide, 0), polarization="Ez",
            source_time=em.GaussianPulse(freq0=float(np.mean(freqs)), fwidth=width))],
        monitors=[em.FieldMonitor(name="e", size=(em.inf, em.inf, 0), freqs=list(freqs), fields=["Ez"])])
    field = run["e"].Ez.isel(z=0)
    along, across = np.linspace(2.5 * wide, 4.0 * wide, 31), (np.arange(40) + 0.5) / 40 * wide - half
    shape = np.cos(np.pi * across / wide)
    came, went = np.zeros((2, 3, len(freqs)), dtype=complex)
    k = np.sqrt((2 * np.pi * np.asarray(freqs) / C0) ** 2 - (np.pi / wide) ** 2)
    for port, angle in enumerate((180, 300, 60)):
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        at = along[:, None] * np.array([c, s])[:, None, None] + across * np.array([-s, c])[:, None, None]
        ez = _between(field.x.values, field.y.values, field.values, *at)
        mode = np.tensordot(shape, ez, axes=(0, 1)) * 2 / across.size
        for i, beta in enumerate(k):
            waves = np.exp(1j * beta * np.outer(along, (-1, 1)))
            (came[port, i], went[port, i]), *_ = np.linalg.lstsq(waves, mode[:, i], rcond=None)
    # out of port p comes the sum of S[p - q] times what came in at q
    found = [np.linalg.solve([[a[(p - m) % 3] for m in range(3)] for p in range(3)], b)
             for a, b in zip(came.T, went.T)]
    return np.array(found).T, cells


def _between(x, y, values, px, py):
    """Linear interpolation of ``values`` ``(x, y, ...)`` at the points ``px, py``."""
    i, j = (np.clip(np.searchsorted(v, p) - 1, 0, v.size - 2) for v, p in ((x, px), (y, py)))
    u, v = (px - x[i]) / (x[i + 1] - x[i]), (py - y[j]) / (y[j + 1] - y[j])
    u, v = (w.reshape(w.shape + (1,) * (values.ndim - 2)) for w in (u, v))
    return ((1 - u) * (1 - v) * values[i, j] + u * (1 - v) * values[i + 1, j]
            + (1 - u) * v * values[i, j + 1] + u * v * values[i + 1, j + 1])


def _decibels(s) -> np.ndarray:
    return 20 * np.log10(np.abs(s))


def lossy_circulator_3d(out, fine: float = 1.0) -> dict:
    """"Impedance Matching of a Lossy Ferrite 3-Port Circulator": a three-sided post of aluminium garnet
    where three guides of 66.7 mm meet, with the corners between them cut off; the design at the end of the
    page. What goes in at port 1 comes out of port 3."""
    started, wide = time.time(), 2e5 / 3
    corner = wide / np.sqrt(3)                                    # from the middle to where two guides meet
    loss = 2 * np.pi * 3e9 * em.EPSILON_0 * 14.5 * 2e-4
    garnet = em.Medium(permittivity=14.5, conductivity=loss, permeability=em.Ferrite(
        saturation=5.41e-2, bias=(0, 0, 7.96e-3), line_width=3.18e-3, frequency=3e9,
        gyromagnetic_ratio=GAMMA))
    freqs = np.linspace(2.8e9, 3.2e9, 21)
    s, cells = _junction(out, "lossy_circulator_3d", wide,
                         [_triangle(3 * corner, em.Medium()), _triangle(0.518 * corner, garnet)],
                         freqs, 0.3e9, 1000 / fine, 2e-7)
    db = _decibels(s)
    values = {f"S{p}1 at {freqs[i] / 1e9:.1f} GHz, dB": float(db[p - 1, i])
              for i in (0, 5, 10, 15, 20) for p in (1, 2, 3)}
    return _result(out, "lossy_circulator_3d", fine, cells, started, values, frequency=freqs, s=s)


def circulator(out, fine: float = 1.0) -> dict:
    """"Three-Port Ferrite Circulator": a round post of magnesium ferrite without a loss where three guides of
    20 mm meet, at 10 GHz, close above the resonance of the ferrite at 9.57 GHz. Each guide is filled up to
    20 mm from the middle with a dielectric, whose permittivity is stepped. What the page does not state is
    the radius of the post: it is in a file of the geometry and can be seen in a drawing alone, where it
    measures 2.28 mm within 0.03. That is taken as it is, and with it the reflection at 1.29 is more than
    20 dB above the published one. Those 0.03 mm decide between -12.5 and -33 dB there, and the result is
    not settled in the mesh either, because this close to the resonance short waves run around the post."""
    started, wide, f0 = time.time(), 2e4, 10e9
    corner = wide / np.sqrt(3)
    made = em.Medium(permittivity=12.9, permeability=em.Ferrite(
        saturation=0.239, bias=(0, 0, 0.27195), gyromagnetic_ratio=GAMMA))
    post = em.Structure(geometry=em.Cylinder(radius=2280, length=em.inf, axis=2), medium=made)
    values, cells = {}, 0
    for eps in (1.0, 1.1, 1.2, 1.29, 1.4, 1.5):
        block = [(-wide, -wide / 2), (-corner / 2, -wide / 2), (-corner / 2, wide / 2), (-wide, wide / 2)]
        filling = [_prism(_turned(block, angle), em.Medium(permittivity=eps)) for angle in (0, 120, 240)]
        s, cells = _junction(out, f"circulator_{eps:.2f}", wide, [*filling, post], [f0], 0.3e9,
                             125 / fine, 4e-7)
        db = _decibels(s)[:, 0]
        values[f"S11 at {eps:.2f}, dB"] = float(db[0])
        values |= {f"S{p}1 at {eps:.2f}, dB": float(db[p - 1]) for p in (2, 3)}
    return _result(out, "circulator", fine, cells, started, values)


def negative_refractive_index(out, fine: float = 1.0) -> dict:
    """"Modeling a Negative Refractive Index": a plane wave of 1 m from empty space at 30 degrees on a half
    space whose permittivity and permeability are both -1. Free charges and their magnetic counterpart (Drude)
    make that at one frequency; a medium that did so at every frequency would give out energy. Behind the
    surface the wave goes back to the side that it came from, and nothing is reflected."""
    started, name = time.time(), "negative_refractive_index"
    wave, angle, f0 = 1e6, np.pi / 6, C0 / 1e6
    k0, dl, high = 2 * np.pi / wave, wave / (40 * fine), 6 * wave
    drude = {"coeffs": [(np.sqrt(2) * f0, 1e-5 * f0)]}
    medium = em.Structure(geometry=em.Box(center=(0, 0, 5 * wave), size=(em.inf, em.inf, 10 * wave)),
                          medium=em.Drude(**drude, permeability=em.Drude(**drude)))
    source = em.PlaneWave(center=(0, 0, -1.25 * wave), size=(em.inf, em.inf, 0), direction="+",
                          pol_angle=np.pi / 2, angle_theta=angle,
                          source_time=em.GaussianPulse(freq0=f0, fwidth=0.05 * f0))
    heights = np.array([-0.5, 0.25, 0.5]) * wave
    fields, cells = [], 0
    for task, structures in ((name, [medium]), (f"{name}_empty", [])):
        run, cells = _run(
            out, task, center=(0, 0, high / 2 - 0.75 * wave), size=(4 * dl, 0, high + 1.5 * wave),
            run_time=400 / f0, shutoff=1e-7, grid_spec=em.GridSpec.uniform(dl=dl),
            structures=structures, sources=[source],
            # the charges of a metal are averaged at the surface as a dielectric is
            subpixel=em.SubpixelSpec(metal=em.VolumetricAveraging()),
            boundary_spec=em.BoundarySpec(
                x=em.Boundary.bloch_from_source(source=source, domain_size=4 * dl, axis=0),
                y=em.Boundary.periodic(),
                z=em.Boundary(minus=em.PML(), plus=em.Absorber(num_layers=int(200 * fine)))),
            monitors=[em.FieldMonitor(name=f"z{i}", center=(0, 0, z), size=(0, 0, 0), freqs=[f0],
                                      fields=["Ey"]) for i, z in enumerate(heights)])
        fields.append(np.array([complex(np.ravel(run[f"z{i}"].Ey.values)[0]) for i in range(heights.size)]))
    full, empty = fields
    at_surface = empty[0] * np.exp(-1j * k0 * np.cos(angle) * heights[0])
    along = np.angle(full[2] / full[1]) / (heights[2] - heights[1])            # kz in the medium
    values = {"angle in the medium, deg": float(np.rad2deg(np.arctan(k0 * np.sin(angle) / along))),
              "amplitude in the medium": float(abs(full[1] / at_surface)),
              "amplitude reflected": float(abs(full[0] / empty[0] - 1))}
    return _result(out, name, fine, cells, started, values,
                   {"angle in the medium, deg": -30.0, "amplitude in the medium": 1.0,
                    "amplitude reflected": 0.0})


MEASURES = (lossy_circulator_3d, circulator, negative_refractive_index)
