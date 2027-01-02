# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A resistive film on the first line of the grid: on a periodic axis, and on a magnetic wall."""

from __future__ import annotations

import numpy as np
import pytest

import openem
import openem.em as em

WAVE = 10.0                                                  # um, the length of the wave
DL = 0.05                                                    # um, the cells along the wave
FILM = 1.0                                                   # um, the length of the film along the wave
SHEET = 1 / 120.0                                            # S, its conductance per square
PERIODIC, WALL = em.Boundary.periodic(), em.Boundary.pmc()


@pytest.fixture(autouse=True)
def a_solver(monkeypatch, tmp_path):
    """The solver on the processor where there is no CuPy, and the raw files of the runs out of the way."""
    from openem.nb import backend
    try:
        import cupy  # noqa: F401
    except ImportError:
        monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)


def absorbed(x: em.Boundary, low: float, high: float, dx: float, at: float, sheet=SHEET, **more) -> float:
    """The part of the power of a wave along z that stays in a film at x = ``at`` along it and along E, in a
    domain from ``low`` to ``high`` with cells of ``dx``."""
    f0, middle, every = em.C_0 / WAVE, (low + high) / 2, (em.inf, em.inf, 0)
    film = em.Medium2D(ss=em.Medium(conductivity=sheet), tt=em.Medium(conductivity=sheet))
    # its ends lie in the middle between two lines, so that the lines in it have its length between them
    box = em.Box(center=(at, 0, DL / 2), size=(0, em.inf, FILM - DL / 50))
    flux = []
    for structures in ([], [em.Structure(medium=film, geometry=box)]):
        data = openem.run(em.Simulation(
            center=(middle, 0, 0), size=(high - low, 2 * DL, 4.0), run_time=4e-13, structures=structures,
            grid_spec=em.GridSpec(grid_x=em.CustomGridBoundaries(coords=np.arange(low, high, dx)),
                                  grid_y=em.UniformGrid(dl=DL), grid_z=em.UniformGrid(dl=DL)),
            sources=[em.PlaneWave(center=(middle, 0, -1.5), size=every, direction="+", pol_angle=np.pi / 2,
                                  source_time=em.GaussianPulse(freq0=f0, fwidth=f0 / 4))],
            monitors=[em.FluxMonitor(center=(middle, 0, z), size=every, freqs=[f0], name=name)
                      for name, z in (("before", -1.0), ("behind", 1.0))],
            boundary_spec=em.BoundarySpec(x=x, y=PERIODIC, z=em.Boundary.pml()), **more), verbose=False)
        flux.append([float(data[name].flux.values.ravel()[0]) for name in ("before", "behind")])
    return (flux[1][0] - flux[1][1]) / flux[0][0]


def test_on_a_periodic_axis_it_absorbs_as_one_cell_further_in():
    first, second = (absorbed(PERIODIC, 0, 0.5, 0.05, at) for at in (0, 0.05))
    assert first == pytest.approx(second, rel=1e-5)


def test_in_a_wall_it_is_half_of_the_film_and_its_image():
    """Twice the film in the middle of a periodic domain of twice the width has the same field: a half of it
    stands on either side of the plane."""
    n, dx = 10, 0.05
    wall = absorbed(WALL, 0, (n - 0.5) * dx, dx, 0)
    assert wall == pytest.approx(absorbed(PERIODIC, -(n - 1) * dx, n * dx, dx, 0, 2 * SHEET), rel=1e-5)
    assert wall != pytest.approx(absorbed(WALL, 0, (n - 0.5) * dx, dx, 0, SHEET / 2), rel=0.05)
    # towards the wall the field along the film changes a little, by less with smaller cells
    assert wall == pytest.approx(absorbed(WALL, 0, (n - 0.5) * dx, dx, dx), rel=0.02)


@pytest.mark.parametrize("x", [PERIODIC, WALL])
def test_films_close_together_act_as_a_lossy_layer(x):
    """The closer they stand, the more alike is the field on them and between them: with the same conductivity
    spread over the width, it is 2.6 % off this closed form in a domain of 0.5 um between the walls, 0.8 % in
    one of 0.25 um and 0.3 % here, however fine the cells across it are."""
    n, width = 10, 0.125
    mean = SHEET / 0.5                                       # S/um
    dx = width / (n if x == PERIODIC else n - 0.5)
    eta, k = 376.730313668, 2 * np.pi / WAVE
    index = np.sqrt(1 + 1j * mean * eta / k)
    edge, along = (1 - index) / (1 + index), np.exp(1j * index * k * FILM)
    back = edge * (1 - along ** 2) / (1 - edge ** 2 * along ** 2)
    on = (1 - edge ** 2) * along / (1 - edge ** 2 * along ** 2)
    expected = 1 - abs(back) ** 2 - abs(on) ** 2
    assert absorbed(x, 0, width, dx, 0, mean * width) == pytest.approx(expected, rel=0.005)


def test_in_a_plane_of_symmetry_it_is_the_film_of_the_whole_domain():
    whole, mirrored = (absorbed(PERIODIC, -0.5, 0.5, 0.05, 0, symmetry=(sign, 0, 0)) for sign in (0, 1))
    assert mirrored == pytest.approx(whole, rel=1e-5)
