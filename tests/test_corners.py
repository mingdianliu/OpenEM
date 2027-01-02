# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The corner of a hollow that lies within a cell and pokes through the middle of a grid edge, and the side
of a round hollow that touches one, in the conformal treatment (:meth:`openem.scene.conformal._Window._tips`):
against the closed forms of a square tube and a round guide, and beside a slot narrower than a cell, which
has the same edges and stays open.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from openem import cpu_solver, em, resonance
from openem.scene import build

C0 = 299_792_458.0
SIDE = 20e3             # um


def _metal(f0: float, lossy: bool):
    if not lossy:
        return em.PECMedium()
    return em.LossyMetalMedium(conductivity=1.0, frequency_range=(0.8 * f0, 1.2 * f0))


def _hollow(hole, f0: float, cell: float, across: float, dipole: tuple, probe: tuple, lossy: bool):
    """A hollow one cell deep in metal that is ``across`` wide on the grid, with an H along the axis."""
    width = (math.ceil(across / cell - 1e-6) + 6) * cell
    return em.Simulation(
        size=(width, width, 0), run_time=64.0 / f0, shutoff=0.0,
        structures=[em.Structure(geometry=em.Box(size=(em.inf,) * 3), medium=_metal(f0, lossy)),
                    em.Structure(geometry=hole, medium=em.Medium())],
        sources=[em.PointDipole(center=dipole, polarization="Hz",
                                source_time=em.GaussianPulse(freq0=f0, fwidth=0.1 * f0))],
        monitors=[em.FieldTimeMonitor(center=probe, size=(0, 0, 0), fields=["Hz"], name="probe", interval=1)],
        grid_spec=em.GridSpec.uniform(dl=cell),
        boundary_spec=em.BoundarySpec(x=em.Boundary.pec(), y=em.Boundary.pec(), z=em.Boundary.periodic()),
        subpixel=em.SubpixelSpec(pec=em.PECConformal(),
                                 lossy_metal=em.SurfaceImpedance(timestep_reduction=0.3)),
        attrs={"openem": {"conformal": True}})


def _error(sim, f0: float) -> float:
    """How far the resonance next to ``f0`` is from it, over ``f0``."""
    sc = build.from_simulation(sim)
    samples = np.asarray(cpu_solver.run(sc, use_shutoff=False, verbose=False).time_samples["probe"])
    field = np.moveaxis(samples, 1, 0).reshape(samples.shape[1], -1).sum(axis=1)
    time = sc.dt * np.arange(field.size)
    late = time > 8.0 / f0                                       # the pulse is over
    found = resonance.find(time[late], field[late], (0.88 * f0, 1.12 * f0), weakest=1e-2)
    return min(abs(found.freq / f0 - 1.0))


@pytest.mark.parametrize("lossy", (False, True), ids=("perfect", "lossy"))
@pytest.mark.parametrize("past", (0.0, 0.3, 0.6))
def test_a_square_tube_along_the_grid(past, lossy):
    """The mode TE11 of a tube whose four inner corners lie on nodes (``past`` 0) or that part of a cell past
    them: what is open of a cell there is a rectangle. As a triangle it came 0.9, 0.3 and 0.5 % off."""
    n, f0 = 20, C0 / (math.sqrt(2.0) * SIDE * 1e-6)
    cell = SIDE / (n + past)
    at = 0.5 * (1.0 + past) * cell if past else 0.0             # the two low walls are on grid lines
    dipole, probe = ((x * SIDE, y * SIDE, 0.0) for x, y in ((-0.3, -0.28), (0.33, 0.31)))
    hole = em.Box(center=(at, at, 0.0), size=(SIDE, SIDE, 10 * SIDE))
    sim = _hollow(hole, f0, cell, SIDE, dipole, probe, lossy)
    if not past:                                            # a pipe in the metal, for a surface that is cut
        out = 0.5 * SIDE + 1.5 * cell
        pipe = em.Cylinder(center=(out, out, 0.0), radius=0.9 * cell, length=10 * SIDE, axis=2)
        sim = sim.updated_copy(structures=(*sim.structures, em.Structure(geometry=pipe, medium=em.Medium())))
    assert _error(sim, f0) < 2e-3


@pytest.mark.parametrize("lossy", (False, True), ids=("perfect", "lossy"))
@pytest.mark.parametrize("n, degrees", ((22, 45.0), (24, 45.0), (22, 20.0)))
def test_a_square_tube_turned_on_the_grid(n, degrees, lossy):
    """The mode TE11, whose H runs along the corners and is largest there, with the middle of the tube in
    the middle of a cell. With the corners left open it came 1.5, 1.2 and 1.3 % low."""
    cell, angle = SIDE / n, math.radians(degrees)
    f0 = C0 / (math.sqrt(2.0) * SIDE * 1e-6)
    turn = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    dipole, probe = ((*(turn @ at * SIDE + 0.5 * cell), 0.0) for at in ((-0.3, -0.28), (0.33, 0.31)))
    hole = em.Box(size=(SIDE, SIDE, 10 * SIDE)).rotated(angle, 2).translated(0.5 * cell, 0.5 * cell, 0.0)
    across = SIDE * (math.cos(angle) + math.sin(angle))
    assert _error(_hollow(hole, f0, cell, across, dipole, probe, lossy), f0) < 4e-3


@pytest.mark.parametrize("lossy", (False, True), ids=("perfect", "lossy"))
def test_a_round_guide_that_touches_the_lines_of_the_grid(lossy):
    """The cut-off of the mode TE11 of a round guide 15 cells wide, whose four widest places lie on grid
    lines between two nodes. With the edges there left open that of a perfect conductor came 1.8 % low."""
    radius, cell = 0.5 * SIDE, SIDE / 15
    f0 = 1.8411837813406593 * C0 / (2 * math.pi * radius * 1e-6)
    hole = em.Cylinder(center=(0, 0, 0), axis=2, radius=radius, length=em.inf)
    sim = _hollow(hole, f0, cell, SIDE, (0.6 * radius, 0, 0), (-0.55 * radius, 0.1 * radius, 0), lossy)
    assert _error(sim, f0) < 5e-3


def test_a_slot_narrower_than_a_cell_stays_open():
    """A slot of 0.4 cells between two blocks lies around the middles of a row of edges, whose ends are all
    in the blocks. It opens into the air on one side and ends in metal on the other: every one of the edges
    stays as open as the staircase has it."""
    cell = 1e3
    bounds = (((-6e3, -4.3e3, -em.inf), (-0.7e3, 4.3e3, em.inf)),
              ((-0.3e3, -4.3e3, -em.inf), (6e3, 4.3e3, em.inf)),
              ((-6e3, -4.3e3, -em.inf), (6e3, -2.3e3, em.inf)))
    blocks = [em.Structure(geometry=em.Box.from_bounds(*ends), medium=em.PEC) for ends in bounds]
    sim = em.Simulation(
        size=(20e3, 20e3, 0), run_time=1e-10, structures=blocks, grid_spec=em.GridSpec.uniform(dl=cell),
        sources=[em.PointDipole(center=(0, 7e3, 0), polarization="Ex",
                                source_time=em.GaussianPulse(freq0=1e10, fwidth=3e9))],
        boundary_spec=em.BoundarySpec(x=em.Boundary.pec(), y=em.Boundary.pec(), z=em.Boundary.periodic()),
        subpixel=em.SubpixelSpec(pec=em.PECConformal()), attrs={"openem": {"conformal": True}})
    shape = tuple(sim.grid.num_cells)
    x, y = (np.asarray(getattr(sim.grid.boundaries, a)) for a in "xy")
    column = int(np.argmin(np.abs(x + 1e3)))                        # the edges around the middle of the slot

    def is_open(of: em.Simulation) -> np.ndarray:
        mask = np.ones(int(np.prod(shape)), dtype=bool)
        mask[build.from_simulation(of).pec_ex] = False
        return mask.reshape(shape)[column, :, 0]

    in_slot = (y[:-1] > -2.3e3) & (y[:-1] < 4.3e3)
    assert in_slot.sum() == 7 and is_open(sim)[in_slot].all()
    np.testing.assert_array_equal(is_open(sim), is_open(sim.updated_copy(attrs={})))
