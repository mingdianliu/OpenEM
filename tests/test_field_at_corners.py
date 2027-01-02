# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The field beside the edges of conductors with a volume (``openem.scene.corners``): bars against closed
forms and converged static fields, along every axis, and the time stepping with it."""

import numpy as np
import pytest

from openem import cpu_solver, em, resonance
from openem.scene import boundaries, build, conformal, corners, guided

C0, ETA0 = 299_792_458.0, 376.730313668
PEC = em.PECMedium()


def line(h, size, bar, axis=2, corner=True, polygon=False, turned=0.0, cut=True, steps=4):
    """A conducting bar in the middle of a conducting box, both endless along ``axis``, on cells of ``h``.
    ``size`` and ``bar`` are the sizes across it in um, ``turned`` the angle of the bar in degrees."""
    across = [a for a in range(3) if a != axis]
    grids, full = [None] * 3, [0.0] * 3
    for a, s in zip(across, size):
        n = round(s / h)
        assert abs(n * h - s) < 1e-9 * s
        grids[a], full[a] = em.CustomGridBoundaries(coords=np.linspace(-s / 2, s / 2, n + 1)), s
    grids[axis] = em.CustomGridBoundaries(coords=h * (np.arange(steps + 1) - steps / 2))
    full[axis] = steps * h
    if polygon or turned:
        c, s = np.cos(np.radians(turned)), np.sin(np.radians(turned))
        points = [(c * x - s * y, s * x + c * y) for x, y in np.array(
            [(-1, -1), (1, -1), (1, 1), (-1, 1)]) * np.array(bar) / 2]
        shape = em.PolySlab(vertices=np.array(points), slab_bounds=(-10 * h, 10 * h), axis=axis)
    else:
        sides = [20.0 * h] * 3
        for a, s in zip(across, bar):
            sides[a] = s
        shape = em.Box(size=tuple(sides))
    wall = {a: em.Boundary.pec() if i != axis else em.Boundary.periodic() for i, a in enumerate("xyz")}
    asks = {"conformal": cut, **({"corners": True} if corner else {})}
    return em.Simulation(
        size=tuple(full), run_time=1e-12, medium=em.Medium(), boundary_spec=em.BoundarySpec(**wall),
        grid_spec=em.GridSpec(**{f"grid_{a}": g for a, g in zip("xyz", grids)}),
        structures=[em.Structure(geometry=shape, medium=PEC)],
        subpixel=em.SubpixelSpec(pec=em.PECConformal()), attrs={"openem": asks})


def capacitance(sim, axis=2):
    """C / eps0 per length of the line of :func:`line`, from the impedance of its mode."""
    size = [em.inf] * 3
    size[axis] = 0
    this = guided.cut(sim, boundaries.build_grid(sim), em.Box(size=tuple(size)))
    modes = guided.solve(this, em.ModeSpec(num_modes=1, target_neff=1.0), C0 / 200e-6)
    np.testing.assert_allclose(modes.n_eff, 1.0, atol=1e-4)
    return ETA0 / float(np.real(np.ravel(guided.line_impedance(this, modes))[0]))


def thick_strip(wide, thick, gap):
    """C / eps0 of a wide strip of a thickness in the middle between two planes (S. B. Cohn, IRE Transactions
    on Microwave Theory and Techniques 2, 52, 1954): the exact field at each side by itself."""
    a = 1.0 / (1.0 - thick / gap)
    side = (2 * a * np.log(a + 1) - (a - 1) * np.log(a * a - 1)) / np.pi
    return 4 * (wide / gap * a + side)


def test_the_two_factors_at_a_right_angle():
    """From the corner itself q = 2^(-1/3) for an edge along either side's normal; far off a uniform field."""
    corner, = (c for c in corners.of(em.Box(center=(-5, -5, 0), size=(10, 10, 10)))
               if c.axis == 2 and c.at == (0.0, 0.0))
    assert corner.outside == pytest.approx(1.5 * np.pi)
    lines = np.arange(-4.0, 5.0)
    found = corners.factors(corner, lines, lines)
    for way in (0, 1):
        i, j = 4 - found.first[0], 4 - found.first[1]
        assert found.part[way][i, j] == pytest.approx(2 ** (1 / 3), rel=1e-12)
    assert corners.factors(corner._replace(sides=(0.9, 5.0)), lines, lines) is None


def test_every_edge_of_a_box_and_of_a_polygon():
    """A polygon drawn like a box has its twelve edges, one with a corner that points inwards not that one."""
    box = corners.of(em.Box(size=(2, 3, 4)))
    points = np.array([(-1, -1.5), (1, -1.5), (1, 1.5), (-1, 1.5)])
    for vertices in (points, points[::-1]):
        slab = corners.of(em.PolySlab(vertices=vertices, slab_bounds=(-2, 2), axis=2))
        assert len(box) == len(slab) == 12
        for c in box:
            same, = (s for s in slab if s.axis == c.axis and np.allclose(s.at, c.at))
            assert (same.low, same.high) == (c.low, c.high)
            assert np.cos(same.start - c.start) == pytest.approx(1.0)
            assert same.outside == pytest.approx(1.5 * np.pi)
    angle = np.array([(0, 0), (3, 0), (3, 1), (1, 1), (1, 3), (0, 3)])
    along = [c for c in corners.of(em.PolySlab(vertices=angle, slab_bounds=(0, 1), axis=1)) if c.axis == 1]
    assert sorted(c.at for c in along) == [(0, 0), (0, 3), (1, 3), (3, 0), (3, 1)]


@pytest.mark.parametrize("cells, most", [(1, 0.6), (2, 0.15), (3, 0.08), (4, 0.06)])
def test_a_thick_strip_between_two_planes(cells, most):
    """Without the correction it is off by 1.5 % with one cell through the strip and by 0.4 % with four."""
    exact = thick_strip(10.0, 1.0, 5.0)
    found = capacitance(line(1.0 / cells, (26.0, 5.0), (10.0, 1.0)))
    assert abs(found / exact - 1.0) < most / 100


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("polygon", [False, True])
def test_a_bar_along_every_axis(axis, polygon):
    """4 x 1 in a box of 12 x 5: 6.7963 with cells of 1/32 and 1/64, carried on to zero."""
    found = [capacitance(line(0.5, (12.0, 5.0), (4.0, 1.0), axis, corner, polygon), axis)
             for corner in (False, True)]
    assert found[0] / 6.7963 - 1.0 > 0.025
    assert abs(found[1] / 6.7963 - 1.0) < 0.002


def test_a_turned_bar():
    """A square turned by 20 degrees, with four cells across; 4.8467 is the converged static field."""
    sims = [line(0.25, (4.0, 4.0), (1.0, 1.0), corner=c, turned=20.0) for c in (False, True)]
    found = [abs(capacitance(s) / 4.8467 - 1.0) for s in sims]
    assert found[1] < 0.008 and found[0] > 2 * found[1]


def test_a_gap_of_one_cell():
    """A bar over a plate, 4 wide and 0.5 above it. With one cell in the gap all four nodes of a face there
    are in a conductor; the face is open all the same. Taken as closed, the wave goes at 0.8 of its speed."""
    found = []
    for cells in (1, 4):
        sim = line(0.5 / cells, (8.0, 6.0), (4.0, 1.5))
        plate = em.Box(center=(0, -6, 0), size=(40, 10, 20))
        bar = em.Box(center=(0, 0.25, 0), size=(4, 1.5, 20))
        sim = sim.updated_copy(structures=[em.Structure(geometry=g, medium=PEC) for g in (plate, bar)])
        found.append(capacitance(sim))                          # which asks for the speed of light as well
    assert found[0] == pytest.approx(found[1], rel=2e-3)


def _lossy(sim, freq, ohm):
    """``sim`` with a bar that has a surface resistance of ``ohm`` at ``freq``."""
    mu0 = 4e-7 * np.pi
    metal = em.LossyMetalMedium(conductivity=1e-6 * np.pi * freq * mu0 / ohm ** 2,
                                frequency_range=(0.9 * freq, 1.1 * freq))
    bar, = sim.structures
    return sim.updated_copy(
        structures=(bar.updated_copy(medium=metal),),
        subpixel=em.SubpixelSpec(pec=em.PECConformal(),
                                 lossy_metal=em.SurfaceImpedance(timestep_reduction=0.3)))


def _attenuation(sim, freq=1.5e12, ohm=0.1):
    """The attenuation in 1/m of the line of :func:`line` when the bar has a surface resistance of ``ohm``."""
    sim = _lossy(sim, freq, ohm)
    this = guided.cut(sim, boundaries.build_grid(sim), em.Box(size=(em.inf, em.inf, 0)))
    modes = guided.solve(this, em.ModeSpec(num_modes=1, target_neff=1.0), freq)
    return float(guided.attenuation(this, modes, freq)[0])


@pytest.mark.parametrize("cells, most", [(1, 2.0), (2, 1.0), (4, 0.6)])
def test_the_loss_of_a_thick_strip(cells, most):
    """Wheeler's rule: a wall with the surface resistance Rs adds Rs / mu0 times the derivative of the
    inductance with respect to its place to the resistance. Without the correction the loss is 26, 20 and 16 %
    too low."""
    d = 1e-4                                                                                # um
    low, c, high = (thick_strip(10.0 - 2 * s, 1.0 - 2 * s, 5.0) for s in (-d, 0.0, d))
    exact = 0.1 * (1.0 / high - 1.0 / low) / (2e-6 * d) * c / (2 * ETA0)
    sims = [line(1.0 / cells, (26.0, 5.0), (10.0, 1.0), corner=corner) for corner in (False, True)]
    assert _attenuation(sims[0]) / exact - 1.0 < -0.15
    assert abs(_attenuation(sims[1]) / exact - 1.0) < most / 100


def test_the_loss_does_not_hang_on_the_place_of_the_bar():
    """A square bar moved over the grid by parts of a cell, with four cells across: cut cells alone are 11 to
    35 % too low."""
    found = []
    for shift in ((0.0, 0.0), (0.3, 0.1), (0.5, 0.5), (0.1, 0.7)):
        sim = line(0.25, (4.0, 4.0), (1.0, 1.0), polygon=True)
        bar, = sim.structures
        moved = bar.geometry.updated_copy(
            vertices=np.asarray(bar.geometry.vertices) + 0.25 * np.array(shift))
        found.append(_attenuation(sim.updated_copy(structures=(bar.updated_copy(geometry=moved),))))
    assert np.ptp(found) / np.mean(found) < 0.05


def _samples(engine, sc):
    """The field at the probe of ``sc`` in every time step, ``(components, steps)``."""
    how = {"use_shutoff": False, "verbose": False}
    if engine == "gpu":
        pytest.importorskip("cupy")
        from openem import solver
        from openem.device import Kernels
        got = solver.run(sc, kernels=Kernels(), **how)
    else:
        got = cpu_solver.run(sc, **how)
    field = np.moveaxis(np.asarray(got.time_samples["probe"]), 1, 0)
    return field.reshape(field.shape[0], -1).T


@pytest.mark.parametrize("engine", ["cpu", "gpu"])
def test_a_line_that_rings_loses_what_its_mode_does(engine):
    """Half a wave on a square bar between two perfect walls: Q = beta / (2 alpha) with the attenuation of the
    mode solver. Cut cells alone give a Q a fifth higher."""
    length, steps, h = 5.0, 20, 0.25
    freq, found = C0 / (2e-6 * length), {}
    for corner in (False, True):
        sim = _lossy(line(h, (4.0, 4.0), (1.0, 1.0), corner=corner, steps=steps), freq, 0.2)
        sim = sim.updated_copy(
            boundary_spec=em.BoundarySpec.all_sides(em.PECBoundary()), run_time=100 / freq, shutoff=0.0,
            sources=[em.PointDipole(center=(0, 1.25, 0), polarization="Ey",
                                    source_time=em.GaussianPulse(freq0=freq, fwidth=0.1 * freq))],
            monitors=[em.FieldTimeMonitor(center=(0, -1.25, 0.5), size=(0, 0, 0), name="probe", fields=["Ey"],
                                          interval=1)])
        sc = build.from_simulation(sim)
        field = _samples(engine, sc)
        time = sc.dt * np.arange(field.shape[1])
        late = time > 12.0 / freq                                                   # the pulse is over
        rings = resonance.find(time[late], field[:, late], (0.9 * freq, 1.1 * freq), weakest=1e-2)
        found[corner] = float(rings.q[np.argmin(np.abs(rings.freq - freq))])
        beta = 2 * np.pi * freq / C0
        loss = _attenuation(line(h, (4.0, 4.0), (1.0, 1.0), corner=corner), freq, 0.2)
        assert found[corner] == pytest.approx(beta / (2 * loss), rel=0.01)
    assert found[False] > 1.1 * found[True]


@pytest.mark.parametrize("engine", ["cpu", "gpu"])
@pytest.mark.parametrize("eps", [1.0, 4.0])
def test_it_stays_bounded(eps, engine):
    """A box with its faces within the cells, in a closed cavity without loss and on uneven cells: the field
    at the end of a long run is no larger than after the pulse."""
    rng = np.random.default_rng(5)
    lines = [np.concatenate([[0.0], np.cumsum(np.exp(rng.uniform(-0.35, 0.35, 12)))]) for _ in range(3)]
    lines = [10.0 * (x / x[-1] - 0.5) for x in lines]
    sim = em.Simulation(
        size=(10, 10, 10), run_time=1e-12, shutoff=0.0, medium=em.Medium(permittivity=eps),
        boundary_spec=em.BoundarySpec(**{a: em.Boundary.pec() for a in "xyz"}),
        grid_spec=em.GridSpec(**{f"grid_{a}": em.CustomGridBoundaries(coords=x)
                                 for a, x in zip("xyz", lines)}),
        structures=[em.Structure(geometry=em.Box(center=(0.13, -0.21, 0.17), size=(4.1, 3.3, 2.2)),
                                 medium=PEC)],
        sources=[em.PointDipole(center=(3.2, 3.4, 3.1), polarization="Ez",
                                source_time=em.GaussianPulse(freq0=2e13, fwidth=1e13))],
        monitors=[em.FieldTimeMonitor(center=(-3.1, -3.3, -3.0), size=(0, 0, 0), name="probe",
                                      fields=["Ex", "Ey", "Ez"], interval=1)],
        subpixel=em.SubpixelSpec(pec=em.PECConformal()),
        attrs={"openem": {"conformal": True, "corners": True}})
    sim = sim.updated_copy(run_time=6000 * float(sim.dt))
    sc = build.from_simulation(sim)
    assert sc.conformal.edge_part.max() > 1.0                                   # beside the edges
    field = np.abs(_samples(engine, sc)).max(axis=0)
    assert 0.3 < field[-1500:].max() / field[1000:2500].max() < 1.5


def test_nothing_changes_without_it():
    """Flat metal along the grid has no table without the option, and none where the corners are not free."""
    assert conformal.cut(line(0.5, (12.0, 5.0), (4.0, 1.0), corner=False)) is None
    sim = line(0.5, (12.0, 5.0), (4.0, 1.0))
    assert conformal.cut(sim).has_corners
    jacket = em.Structure(geometry=em.Box(size=(6.0, 2.0, 10.0)), medium=PEC)
    table = conformal.cut(sim.updated_copy(structures=(jacket, *sim.structures)))
    assert sorted({c.at for w in table.windows for c in corners.of(jacket.geometry) if c.axis == 2}) == [
        (-3.0, -1.0), (-3.0, 1.0), (3.0, -1.0), (3.0, 1.0)]
    inner = table.windows[0].beside_corner[0][0]
    assert np.count_nonzero(np.isfinite(inner)) == np.count_nonzero(np.isfinite(
        conformal.cut(sim.updated_copy(structures=(jacket,))).windows[0].beside_corner[0][0]))
