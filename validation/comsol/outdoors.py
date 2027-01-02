# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Fields in a room and over the ground: an antenna in an anechoic chamber, one towed through the sea, and
lightning beside a line. Each function runs its example in the folder ``out``, with ``fine`` times the cells
of its usual mesh, and returns the numbers under ``values``; those of the pages are in :data:`PUBLISHED`.
``validation.comsol`` tells what the models share. Lengths are in m, those of the chamber in mm."""

from __future__ import annotations

import pathlib
import time

import numpy as np
from scipy.optimize import brentq
from scipy.special import j0, j1

from openem import em
from validation.comsol.arrays import biconical_frame_antenna
from validation.comsol.gratings import _result
from validation.comsol.light import _grid
from validation.comsol.modes import _both, _lines
from validation.comsol.optics import _run

M = 1e6                                                                     # um
EPS0 = 8.8541878128e-12

PUBLISHED = {
    # read off its figure 2: the field on the sea floor in dB over 1 V/m, by the distance along the antenna
    "marine_csem": {"values": {
        "with oil at 1 km": -105.8, "with oil at 2 km": -124.5, "with oil at 3 km": -152.8,
        "without at 1 km": -107.5, "without at 2 km": -137.5, "without at 3 km": -165.3}},
    # of its text, and its figure 2 is a circle
    "anechoic_chamber": {"values": {"S11 in the room, dB": -10.0, "uneven in the room, dB": 0.0}},
    # the simulation of its figure 4; what was measured is at most 1.63 V and at least -1.33 V
    "lightning_induced_voltage_overhead_lines": {"values": {
        "close end at 60 ns, V": 0.94, "close end at 120 ns, V": 1.57, "close end at 200 ns, V": 1.36,
        "remote end at 140 ns, V": -0.63, "remote end at 170 ns, V": -0.92,
        "remote end at 240 ns, V": -0.76}},
}


# ------------------------------------------------------------------------------- a dipole in the sea

def over_layers(r: float) -> float:
    """The field in V/m on the floor of the sea of :func:`marine_csem` without oil, ``r`` m along the antenna:
    the sum over all plane waves of a short current in layers that conduct. ``u`` is how fast a wave fades
    with height. H over E along the floor goes with ``u`` for a current across the direction of the wave (TE)
    and with ``sigma / u`` for one along it (TM)."""
    sigma, omega_mu, depth, height = (1e-3, 3.0, 1.5), 2 * np.pi * 4e-7 * np.pi, 1000.0, 150.0
    lam = (np.arange(400000) + 0.5) * 5e-7                                  # 1/m
    u = [np.sqrt(lam ** 2 - 1j * omega_mu * s) for s in sigma]

    def floor(source, answer):
        air, sea, rock = answer
        top, bottom = (sea - air) / (sea + air), (sea - rock) / (sea + rock)
        down, up = np.exp(-u[1] * height), np.exp(-2 * u[1] * (depth - height))
        return source * down * (1 + bottom) * (1 + top * up) / (1 - top * bottom * np.exp(-2 * u[1] * depth))

    te = floor(1j * omega_mu / (2 * u[1]), u)
    tm = floor(-u[1] / (2 * sigma[1]), [s / v for s, v in zip(sigma, u)])
    x = lam * r
    along = np.sum(lam * (tm * (j0(x) - j1(x) / x) + te * j1(x) / x))
    rock = np.sum(lam ** 2 / u[2] * tm * j1(x))
    across = 0.5 * rock * (1 + sigma[2] / sigma[1])                         # in the rock and in the sea
    return float(np.hypot(abs(along), abs(across)) * 1e4 * 20 / (2 * np.pi) * (lam[1] - lam[0]))


def marine_csem(out, fine: float = 1.0) -> dict:
    """"Simulation of an Electromagnetic Sounding Method for Oil Prospecting": a current of 10 kA over 20 m at
    1 Hz, 150 m above the sea floor, over rock with and without a layer of oil 200 to 300 m down. The sea is
    1 km deep as in the steps of the page (its text says 100 m), and air has its 1 mS/m.

    At 1 Hz only the conduction counts: a permittivity that carries a few thousandths of the current in the
    sea and the rock, and a few hundredths in the oil and the air, changes little of what is read here. That
    of the air would be 5e5. Maxwell's equations stay the same when permittivities and conductivities are
    divided by the square of a number and lengths are multiplied by it, so the model is made larger until the
    air has a permittivity of 1, which makes the time steps as long as they can be. The same current then
    leaves the same electric field.

    The field across the floor is twice as strong in the rock as in the sea. What is read is the field along
    the floor and the mean of the two across it; ``exact`` has that without oil, see :func:`over_layers`."""
    started, step = time.time(), 20.0 / fine
    large = np.sqrt(0.03 * 1e-3 / (2 * np.pi * EPS0))
    m = M * large

    def stuff(sigma, share):
        return em.Medium(conductivity=sigma / large ** 2 / M,
                         permittivity=max(1.0, share * sigma / (2 * np.pi * EPS0) / large ** 2))

    sea, rock, oil, air = stuff(3, 0.003), stuff(1.5, 0.003), stuff(0.01, 0.03), stuff(1e-3, 0.03)
    x = _both((0, step), (400, 2 * step), (4600, 8 * step), (7000, 800), (25000, 1))
    y = _both((0, step), (200, 2 * step), (1200, 8 * step), (3000, 800), (25000, 1))
    z = _lines((-25000, 800), (-3000, 8 * step), (-800, 2 * step), (-400, step), (250, 2 * step),
               (400, 4 * step), (1200, 8 * step), (3000, 800), (25000, 1))
    layers = [em.Structure(medium=medium, geometry=em.Box.from_bounds((-em.inf, -em.inf, m * low),
                                                                      (em.inf, em.inf, m * high)))
              for low, high, medium in ((-1e5, 0, rock), (0, 1000, sea))]
    block = em.Structure(geometry=em.Box(center=(0, 0, -250 * m), size=(4000 * m, 1000 * m, 100 * m)),
                         medium=oil)
    source = em.UniformCurrentSource(
        center=(0, 0, 150 * m), size=(20 * m, 0, 0), polarization="Ex", current_amplitude_definition="total",
        source_time=em.GaussianPulse(freq0=1.0, fwidth=0.6))
    at = np.arange(200.0, 4501.0, 50.0)
    values, curves = {}, {"x": at, "without_by_sum": 20 * np.log10([over_layers(r) for r in at])}
    for name, bodies in (("with oil", [*layers, block]), ("without", layers)):
        data, cells = _run(
            out, name.replace(" ", "_"), **_grid(m * x, m * y, m * z), medium=air, structures=bodies,
            run_time=4.0, shutoff=0, symmetry=(-1, 1, 0), sources=[source],
            monitors=[em.FieldMonitor(name="floor", center=(0, 0, 0), size=(10000 * m, 0, 4 * step * m),
                                      fields=["Ex", "Ez"], freqs=[1.0], colocate=False)],
            boundary_spec=em.BoundarySpec.all_sides(boundary=em.PECBoundary()))

        def size(part, heights):
            """The strength at ``heights`` in cells from the floor, over the distances ``at``."""
            rows = [part.values[:, 0, np.argmin(abs(part.z.values / m - h * step)), 0] for h in heights]
            return [np.exp(np.interp(at, part.x.values / m, np.log(np.abs(row) + 1e-300))) for row in rows]

        along, (below, deeper, above, higher) = size(data["floor"].Ex, [0])[0], size(
            data["floor"].Ez, [-0.5, -1.5, 0.5, 1.5])
        across = 0.5 * (1.5 * (below + above) - 0.5 * (deeper + higher))
        db = curves[name.replace(" ", "_")] = 20 * np.log10(1e4 * M * np.hypot(along, across))
        values |= {f"{name} at {d} km": float(np.interp(1e3 * d, at, db)) for d in (1, 2, 3)}
    exact = {f"without at {d} km": float(20 * np.log10(over_layers(1e3 * d))) for d in (1, 2, 3)}
    return _result(out, "marine_csem", fine, cells, started, values, exact, **curves)


# ------------------------------------------------------------------------------- lightning beside a line

#: The current of the page, (ns, A), rounded
CURRENT = [
    (0, 0), (1.33, 0.033), (6.97, 0.148), (12.65, 0.303), (14.75, 0.441), (15.37, 0.56), (17.21, 0.666),
    (19.54, 0.784), (21.56, 0.905), (23.67, 0.97), (25.65, 0.986), (37.9, 1.035), (50.2, 1.071),
    (58.3, 1.096), (77.6, 1.104), (106.4, 1.113), (116.6, 1.107), (129, 1.088), (143, 1.06), (153, 1.053),
    (165.6, 1.036), (187.7, 1.022), (198.6, 0.996), (217, 0.981), (253.7, 0.955), (307.6, 0.921),
    (335.9, 0.922), (371.3, 0.893), (431.4, 0.875)]


def lightning_induced_voltage_overhead_lines(out, fine: float = 1.0, soil: float = 0.06) -> dict:
    """"Lightning-Induced Voltage of an Overhead Line Over Lossy Ground": a wire of 0.25 mm of radius and 25 m
    of length, 0.5 m over ground of ``soil`` S/m, and a current that climbs at 125 m/us along a channel 7.5 m
    beyond its end. At either end a sheet leads down to two plates, 0.1 m apart, that make 20 pF, and to
    430 ohm between them. The page spreads the wire over cells of 0.1 m with a changed permittivity; here the
    lines of the grid close in on the wire until it is as thick as an edge of the cells acts."""
    started, half, height, radius, gap, wide = time.time(), 12.5, 0.5, 0.25e-3, 0.1, 0.5
    plate = 20e-12 * gap / EPS0 / wide
    first, count = radius / 0.2, round(8 * fine)        # a conducting edge is as thick as a fifth of a cell
    grow = brentq(lambda q: first * (q ** count - 1) / (q - 1) - gap, 1.001, 10)
    away = first * (grow ** np.arange(count + 1) - 1) / (grow - 1)
    near = np.concatenate([-away[:0:-1], away])
    step = 0.25 / fine
    x = np.concatenate([np.linspace(-50, -half - 0.5, round(18 / step))[:-1],
                        _lines((-half - 0.5, step / 4), (-half, step / 4), (-half + plate, step / 2),
                               (-half + 1, step), (half - 1, step / 2), (half - plate, step / 4),
                               (half, step / 4), (half + 0.5, step), (30, 1))])
    y = np.concatenate([_lines((-25, 4 * step), (-5, 2 * step), (-1, step / 2), (-wide / 2, step / 5),
                               (-gap, 1))[:-1], near,
                        _lines((gap, step / 5), (wide / 2, step / 2), (1, 2 * step), (5, 4 * step),
                               (25, 1))[1:]])
    z = np.concatenate([_lines((-10, 2 * step), (-2, step / 2), (-0.5, step / 5), (0, 0.05 / fine),
                               (gap, step / 5), (height - gap, 1))[:-1], height + near,
                        _lines((height + gap, step / 2), (1, 2 * step), (5, 4 * step), (70, 1))[1:]])
    metal = em.PECMedium()

    def sheet(low, high):
        return em.Structure(geometry=em.Box.from_bounds(*(tuple(M * v for v in end) for end in (low, high))),
                            medium=metal)

    bodies = [em.Structure(geometry=em.Box.from_bounds((-em.inf, -em.inf, -100 * M), (em.inf, em.inf, 0)),
                           medium=em.Medium(permittivity=10, conductivity=soil / M)),
              sheet((-half, 0, height), (half, 0, height))]
    loads, gauges = [], []
    for name, at, way in (("remote", -half, 1), ("close", half, -1)):
        low, high = sorted((at, at + way * plate))
        bodies += [sheet((low, -wide / 2, h), (high, wide / 2, h)) for h in (0, gap)]
        bodies += [sheet((at, -wide / 2, gap), (at, wide / 2, height - gap)),
                   sheet((at, -gap, height - gap), (at, gap, height))]
        loads.append(em.LumpedResistor(name=f"{name} load", center=(M * at, 0, M * gap / 2), voltage_axis=2,
                                       size=(0, M * wide, M * gap), resistance=430))
        gauges.append(em.FieldTimeMonitor(name=name, center=(M * at, 0, M * gap / 2), size=(0, 0, M * gap),
                                          fields=["Ez"], interval=200, colocate=False))
    t, current = (np.array(v) for v in zip(*CURRENT))
    even, sources = np.arange(0, 431, 0.5), []
    for low in range(56):
        late = (low + 0.5) / 0.125                                          # ns, at 0.125 m/ns
        sources.append(em.UniformCurrentSource(
            center=(M * (half + 7.5), M * 1.5, M * (low + 0.5)), size=(0, 0, M), polarization="Ez",
            current_amplitude_definition="total", source_time=em.BasebandCustomSourceTime.from_values(
                np.interp(even - late, t, current), dt=0.5e-9)))
    data, cells = _run(
        out, "line", **_grid(M * x, M * y, M * z), structures=bodies, lumped_elements=loads, run_time=3e-7,
        shutoff=0, sources=sources, monitors=gauges,
        boundary_spec=em.BoundarySpec.all_sides(boundary=em.PML()))
    values, curves = {}, {}
    for name, times in (("close", (60, 120, 200)), ("remote", (140, 170, 240))):
        field = data[name].Ez.squeeze()
        field = field.isel(z=(field.z.values > 0) & (field.z.values < M * gap))         # between the plates
        t, volt = 1e9 * field.t.values, -M * gap * field.mean("z").values.real
        curves |= {"t": t, name: volt}
        values |= {f"{name} end at {at} ns, V": float(np.interp(at, t, volt)) for at in times}
    return _result(out, "lightning_induced_voltage_overhead_lines", fine, cells, started, values, **curves)


# ------------------------------------------------------------------------------- a room without echoes

def anechoic_chamber(out, fine: float = 1.0) -> dict:
    """"Modeling an Anechoic Chamber": the antenna of :func:`validation.comsol.arrays.biconical_frame_antenna`
    in a room of 3.9 m x 3.9 m x 3.3 m with walls of metal and 20 x 20 pyramids of 40 cm on each of them, and
    the same antenna in the open. At 240 MHz its reflection and, around its axis, the evenness of its far
    field."""
    from openem import farfield, rf
    from openem import spec as sp
    from openem.nb import backend
    from validation import run as cases

    started, f0 = time.time(), 0.24e9
    backend.WORK_DIR = pathlib.Path(out) / "work"
    alone = biconical_frame_antenna(fine)
    alone["frequency"] = {"min": 0.2, "max": 0.28, "unit": "GHz", "points": 81}
    alone.pop("monitors")
    # the part of each cube of 25 mm that the foam fills: slabs of 50 mm, and pyramids that end 400 mm above
    size, half = 25.0, (1950, 1950, 1650)
    at = [np.arange(-far + size / 2, far, size) for far in half]
    foam = np.zeros([a.size for a in at])
    for axis, far in enumerate(half):
        u, v = (at[a] for a in range(3) if a != axis)
        deep = far - np.abs(at[axis])
        for shift in np.linspace(-0.5, 0.5, 13)[1::2] * size:               # planes through a cube
            wide = 75 * np.clip(1 - (deep + shift - 50) / 400, 0, 1)        # half a pyramid, 75 in the slab
            parts = [np.clip(np.minimum(from_middle + size / 2, wide[:, None])
                             - np.maximum(from_middle - size / 2, -wide[:, None]), 0, size) / size
                     * (np.abs(a) < 1500) for a in (u, v) for from_middle in [np.mod(a, 150) - 75]]
            foam += np.moveaxis(parts[0][:, :, None] * parts[1][:, None, :], 0, axis) / 6
    coords = {c: 1e3 * a for c, a in zip("xyz", at)}
    foam = em.Structure(geometry=em.Box(size=(em.inf, em.inf, em.inf)), medium=em.CustomMedium(
        permittivity=em.SpatialDataArray(np.ones(foam.shape), coords=coords), interp_method="linear",
        conductivity=em.SpatialDataArray(0.5 / M * foam, coords=coords)))
    room = {**alone, "domain": {"center": [0, 0, 0], "size": [3900, 3900, 3300]},
            "boundaries": dict.fromkeys("xyz", "pec"),
            "mesh": {**alone["mesh"], "max_cells": 2e8}}       # of a grid that the one below replaces
    steps = np.array([1.75, 2.5, 6, 20]) / fine
    values, curves = {}, {}
    for name, description, ends in (("in the open", alone, (800, 1000)), ("in the room", room, (1950, 1650))):
        x = _both(*zip((0, 3.5, 12.5, 410, ends[0]), (*steps, 1)))
        # with planes on both sides of the plates at the ends of the antenna
        z = _both(*zip((0, 2.5, 25, 667.5, 672.5, 685, ends[1]), (*steps[:3], 2.5 / fine, *steps[2:], 1)))
        record, planes = farfield.box("far", [f0], (-6e5, -6e5, -8e5), (6e5, 6e5, 8e5), origin=(0, 0, 0))
        built = sp.build(description)
        sim = built.sim.updated_copy(monitors=planes, run_time=2.5e-7, **_grid(1e3 * x, 1e3 * x, 1e3 * z))
        if description is room:
            sim = sim.updated_copy(structures=[foam, *sim.structures])
        data = rf.solve(sim, built.ports, built.freqs, task_name=name.replace(" ", "_"), verbose=False)
        s11, around = data.s_param("feed", "feed"), np.radians(np.arange(0, 360, 5))
        faces_of = farfield.faces_of(data.sim_data["feed"], record)[0]
        e = farfield.transform(faces_of, f0, np.array([np.pi / 2]), around)
        size = np.sqrt(sum(np.abs(part) ** 2 for part in e))
        values |= {f"S11 {name}, dB": float(np.interp(f0, data.freqs, cases._db(s11))),
                   f"uneven {name}, dB": float(20 * np.log10(size.max() / size.min()))}
        curves |= {"freq": data.freqs, f"s {name}": s11, f"around {name}": size[0]}
    return _result(out, "anechoic_chamber", fine, int(np.prod(sim.grid.num_cells)), started, values, **curves)


MEASURES = (anechoic_chamber, marine_csem, lightning_induced_voltage_overhead_lines)
