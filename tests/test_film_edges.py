# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Strips of a film, side by side in free space under a wave that comes straight down, against the sum of the
field of their current: the edges of a film act where they are drawn."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import jv, spherical_jn

from openem import em, spec
from openem.scene import meshing

WAVE = 30.0                                                  # mm
FREQ = em.C_0 / (WAVE * 1e3)
PERIOD, WIDTH = 0.6 * WAVE, 0.3 * WAVE


def strips(z: complex, across: bool, modes: int = 20, orders: int = 6000) -> tuple:
    """``(passed, reflected)``, as shares of the power, of strips with the impedance ``z`` per square for
    exp(-i w t). Their current is a sum of functions that vanish at the edges as the root of the distance
    where it flows towards them, and of polynomials where it flows along them (Galerkin's method)."""
    k, n, m = 2 * np.pi / WAVE, np.arange(-orders, orders + 1), np.arange(modes)[:, None]
    kx = 2 * np.pi * n / PERIOD
    kz = np.sqrt((k * k - kx * kx).astype(complex))
    a = kx * WIDTH / 2
    if across:
        a[orders] = 1e-12
        found = np.pi * (m + 1) * jv(m + 1, a) / a
        x, weight = np.polynomial.legendre.leggauss(200)
        turn = (x + 1) * np.pi / 2
        sines = np.sin((m + 1) * turn)
        own, air = (sines * np.sin(turn) * weight * np.pi / 2) @ sines.T, kz / k
    else:
        found = np.array([2 * spherical_jn(q, np.abs(a)) * np.where(a < 0, (-1) ** q, 1)
                          for q in range(modes)])
        own, air = np.diag(2 / (2 * m[:, 0] + 1)), k / kz
    found = found * (-1j) ** m * WIDTH / 2
    push = found[:, orders]
    matrix = z * own * WIDTH / 2 + (found.conj() * air) @ found.T * em.ETA_0 / 2 / PERIOD
    back = -em.ETA_0 / 2 * (push @ np.linalg.solve(matrix, push.conj())) / PERIOD
    return abs(1 + back) ** 2, abs(back) ** 2


def description(ohm: float, more: float, across: bool, cells: int) -> dict:
    """The strips, with ``more`` ohm of reactance at the one frequency."""
    f = FREQ / 1e9
    film = {"sheet_resistance": ohm, **({"sheet_inductance": more / (2 * np.pi * FREQ)} if more else {})}
    return {"unit": "mm",
            "frequency": {"min": f * (1 - 1e-6), "max": f * (1 + 1e-6), "points": 1, "unit": "GHz"},
            "materials": {"film": film},
            "objects": [{"name": "strip", "shape": "box", "center": [0, 0, 0], "size": [WIDTH, 100, 0],
                         "material": "film"}],
            "sources": [{"type": "plane_wave", "axis": "z", "direction": "-", "position": 16,
                         "polarization": "x" if across else "y"}],
            "monitors": [{"name": n, "type": "flux", "center": [0, 0, z], "size": [100, 100, 0]}
                         for n, z in (("passed", -18), ("reflected", 21))],
            "domain": {"center": [0, 0, 0], "size": [PERIOD, 2, 48]},
            "boundaries": {"x": "periodic", "y": "periodic", "z": "pml"},
            "mesh": {"cells_per_wavelength": cells, "one_cell": "y"}}


@pytest.fixture(params=["cpu", "gpu"])
def solver(request, monkeypatch):
    if request.param == "gpu":
        pytest.importorskip("cupy")
    monkeypatch.setenv("OPENEM_ENGINE", request.param)


@pytest.mark.parametrize("across", [True, False], ids=["across", "along"])
@pytest.mark.parametrize("ohm, more", [(10, 0), (100, 0), (1000, 0), (10, 100), (0, 100)])
def test_strips_of_a_film(ohm, more, across, solver):
    """Twenty cells in a wavelength, seven of them across a strip."""
    import openem
    data = openem.run(spec.build(description(ohm, more, across, 20)).sim, verbose=False)
    found = [abs(float(data[name].flux.values[0])) for name in ("passed", "reflected")]
    missed = 0.07 if more and across else 0.03               # the wave along such a strip is short
    assert found == pytest.approx(strips(ohm - 1j * more, across), abs=missed)


def test_the_last_line_lies_inside_and_counts_with_the_part_that_is_covered():
    sim = spec.build(description(100, 0, False, 20)).sim
    x = np.asarray(sim.grid.boundaries.x) / 1e3
    at = int(np.flatnonzero(x < WIDTH / 2)[-1])
    beyond, inside = x[at + 1] - x[at], x[at] - x[at - 1]
    assert (WIDTH / 2 - x[at]) / beyond == pytest.approx(1 / 3, rel=0.02)
    drawn = meshing.film_edges(sim.updated_copy(structures=sim.structures[:1]))
    (low, high, along), = [edge[2:] for edge in drawn if edge[1] == 0]
    assert (low, high) == (-WIDTH / 2 * 1e3, WIDTH / 2 * 1e3) and along[1] - along[0] == 1e5
    strip = sim.structures[2]
    assert strip.geometry.center[0] == pytest.approx(x[at] * 1e3)
    share = (WIDTH / 2 - x[at] + inside / 2) / ((inside + beyond) / 2)
    assert strip.medium.ss.conductivity == pytest.approx(share / 100)


def test_a_film_between_two_conductors_keeps_its_length():
    d = description(100, 0, False, 20)
    d["objects"] += [{"name": n, "shape": "box", "center": [s * (WIDTH / 2 + 2), 0, 0], "size": [4, 100, 0],
                      "material": "pec"} for n, s in (("left", -1), ("right", 1))]
    sim = spec.build(d).sim
    x = np.asarray(sim.grid.boundaries.x) / 1e3
    assert min(abs(x - WIDTH / 2)) < 1e-9 and min(abs(x + WIDTH / 2)) < 1e-9
    assert len(sim.structures) == 3


def test_a_film_gives_way_to_the_edge_of_a_conductor():
    """The cells of the grid reach through the whole domain: a film far above a strip of metal must not take
    the place at the edges of the strip."""
    d = description(100, 0, False, 20)
    d["objects"] = [{"name": "line", "shape": "box", "center": [0, 0, -8], "size": [3, 100, 0],
                     "material": "pec"},
                    {"name": "film", "shape": "box", "center": [0, 0, 8], "size": [5, 100, 0],
                     "material": "film"}]
    d["domain"]["size"][0] = 30
    built = spec.build(d)
    x = np.asarray(built.sim.grid.boundaries.x) / 1e3
    above = int(np.searchsorted(x, 1.5))
    assert (1.5 - x[above - 1]) / (x[above] - x[above - 1]) == pytest.approx(1 / 3, abs=0.02)
    assert min(abs(x - 2.5)) < 1e-9 and not [w for w in built.warnings if "apart along x" in w]
