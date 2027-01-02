# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""What a perfectly matched layer sends back, at any angle, against the exact solution of the steps.

A plane wave with its E across the plane of incidence meets the layers under an angle. On the grid it is one
line of cells across the layers: the steps in time turn each equation into one with constant coefficients, and
what comes back follows from a march from the wall behind the layers to the front, without a simulation. The
solver has to give the same, and the layers have to be as strong as Tidy3D documents them.
"""
import numpy as np
import pytest

from openem import cpml
from openem.grid import Axis, Grid
from openem.model import FieldTimeMonitor, PointDipole, Scene
from openem.waveform import Waveform

CELL = 1e-3


def _stretched(c: cpml.PMLCoeffs, plain: int, turn: complex) -> tuple[np.ndarray, np.ndarray]:
    """1/s on the lines and in the cells of ``plain`` cells and the layers behind them, for fields that go
    as ``turn`` to the power of the step."""
    return tuple(np.r_[np.ones(plain), k + a / (1 - b / turn)]
                 for k, a, b in ((c.inv_kappa_E, c.a_E, c.b_E), (c.inv_kappa_H, c.a_H, c.b_H)))


def _square(eps: float, angle: float, per_wave: float, dt: float) -> float:
    """The square of the wave number along the axis, as the steps in time and across have it."""
    k = 2 * np.pi / (per_wave * CELL)
    in_time = 2 * np.sin(k / np.sqrt(eps) * cpml.C_0 * dt / 2) / dt / cpml.C_0
    across = 2 * np.sin(k * np.sin(angle) * CELL / 2) / CELL
    return eps * in_time ** 2 - across ** 2


def _back(near: complex, far: complex, square: float) -> float:
    """The amplitude that comes back over the one that goes in, from E on two lines a cell apart."""
    p = np.exp(-2j * np.arcsin(np.sqrt(square + 0j) * CELL / 2))
    back = (far - near * p) / (1 / p - p)
    return abs(back / (near - back))


def exact(c: cpml.PMLCoeffs, cells, eps: float, angle: float, per_wave: float, dt: float) -> float:
    """What comes back to the first of ``cells``, the last of which are the layers of ``c``, in front of
    metal."""
    w = 2 * np.pi * cpml.C_0 / (np.sqrt(eps) * per_wave * CELL)
    line, cell = _stretched(c, cells.size - c.num_layers, np.exp(1j * w * dt))
    square = _square(eps, angle, per_wave, dt)
    far, near = 0j, 1 + 0j                                             # E on the wall, and a line before it
    for j in range(cells.size - 1, 0, -1):
        rise = cell[j] * (far - near) / cells[j] + square * 0.5 * (cells[j] + cells[j - 1]) * near / line[j]
        far, near = near, near - rise * cells[j - 1] / cell[j - 1]
    return _back(near, far, square)


def _layers(num: int, eps: float, last: float, dt: float, **more) -> cpml.PMLCoeffs:
    return cpml.build(cpml.PMLParams(num_layers=num, **more), last, "hi", dt, 1 / np.sqrt(eps))


def _time_step(smallest: float = 1.0) -> float:
    return 0.99 * smallest * CELL / np.sqrt(3) / cpml.C_0


def _cells(plain: int, num: int, grow: float = 1.0) -> np.ndarray:
    """``plain`` even cells, then each a tenth larger than the one before up to ``grow``, then the layers."""
    sizes = np.minimum(1.1 ** np.arange(1, 1 + int(np.ceil(np.log(grow) / np.log(1.1) - 1e-9))), grow)
    return CELL * np.r_[np.ones(plain), sizes, np.full(num, grow)]


def _scene(eps, angle, num, per_wave, grow, smallest, steps) -> Scene:
    """A sheet of current 18 cells before the cells change, one cell across, with the phase of the angle from
    one side to the other, and a time step for cells of ``smallest`` somewhere else in the grid."""
    n, dt = np.sqrt(eps), _time_step(smallest)
    w = 2 * np.pi * cpml.C_0 / (n * per_wave * CELL)
    cells = np.r_[np.full(num, CELL), _cells(24, num, grow)]
    grid = Grid(Axis(np.array([0, CELL]), "BlochBoundary", "BlochBoundary"),
                Axis(np.array([0, CELL]), "Periodic", "Periodic"),
                Axis(np.r_[0, np.cumsum(cells)], "PML", "PML"))
    width = 8 / w

    def pulse(t):
        return np.exp(-0.5 * ((t - 5 * width) / width) ** 2 - 1j * w * (t - 5 * width))

    at, half = (pulse((np.arange(steps + 1) + part) * dt) for part in (0.0, 0.5))
    wave = Waveform(amp_int=at.real, amp_half=half.real, amp_int_complex=at, dt=dt, amp_half_complex=half)
    media = {key: np.full(grid.shape, eps) for key in ("eps_ex", "eps_ey", "eps_ez")}
    pml = {(2, side): cpml.build(cpml.PMLParams(num_layers=num), last, side, dt, 1 / n)
           for side, last in (("lo", CELL), ("hi", cells[-1]))}
    return Scene(
        grid=grid, dt=dt, num_time_steps=steps, shutoff=0.0, pml=pml, **media,
        dipoles=[PointDipole(component=1, indices=np.array([[0, 0, num + 6]]), coef=np.array([1 / CELL ** 3]),
                             waveform=wave, magnetic=False)],
        field_time_monitors=[FieldTimeMonitor(
            name="at", comps=(1,), origin=(0, 0, num + 12), box=(1, 1, 2), step_begin=0, step_end=steps + 1,
            interval=1, num_slots=steps + 1)],
        bloch_k=(np.sin(angle) / per_wave, 0.0, 0.0))


#: permittivity, degrees, layers, cells to a wavelength, size of the last cells, smallest cell, steps
RUNS = [(1.0, 0, 12, 20, 1.0, 1.0, 3000), (1.0, 0, 30, 20, 1.0, 1.0, 3000), (2.1, 0, 12, 20, 2.0, 1.0, 3000),
        (1.0, 0, 12, 20, 1.0, 0.05, 30000), (1.0, 60, 12, 10, 1.0, 1.0, 30000),
        (1.0, 80, 12, 10, 1.0, 1.0, 30000), (1.0, 86, 12, 10, 1.0, 1.0, 40000)]


@pytest.mark.parametrize("engine", ["cpu", "gpu"])
@pytest.mark.parametrize("eps, degrees, num, per_wave, grow, smallest, steps", RUNS)
def test_a_run_sends_back_what_the_exact_solution_does(
        engine, eps, degrees, num, per_wave, grow, smallest, steps):
    if engine == "gpu":
        pytest.importorskip("cupy")
        from openem import solver
        from openem.device import Kernels
        more = {"kernels": Kernels()}
    else:
        from openem import cpu_solver as solver
        more = {}
    angle = np.radians(degrees)
    sc = _scene(eps, angle, num, per_wave, grow, smallest, steps)
    run = solver.run(sc, use_shutoff=False, verbose=False, **more)
    field = np.asarray(run.time_samples["at"]).reshape(-1, 2).astype(np.complex128)
    w = 2 * np.pi * cpml.C_0 / (np.sqrt(eps) * per_wave * CELL)
    near, far = np.conj(np.exp(1j * w * sc.dt * np.arange(len(field))) @ field)
    got = _back(near, far, _square(eps, angle, per_wave, sc.dt))
    cells = np.diff(sc.grid.axes[2].edges)[num + 12:]
    want = exact(sc.pml[(2, "hi")], cells, eps, angle, per_wave, sc.dt)
    assert got == pytest.approx(want, rel=0.03, abs=3e-7)


@pytest.mark.parametrize("eps", [1.0, 1.45 ** 2])
@pytest.mark.parametrize("num, most", [(12, {0: 1e-4, 60: 5e-5, 80: 4e-4, 86: 4e-2}),
                                       (30, {0: 2e-5, 60: 6e-6, 80: 3e-6, 86: 3e-4})])
def test_the_layers_take_up_slanted_waves(eps, num, most):
    """10 to 100 cells to a wavelength in the medium, with cells at the edge up to 200 times the smallest.
    A sigma that goes with the speed of the wave over the cell, as in the mode solver, sends back up to .21 at
    80 degrees and .52 at 86 from 12 layers, .02 and .2 from 30."""
    for degrees, limit in most.items():
        for per_wave in (10, 20, 40, 100):
            for smallest in (1.0, 0.3, 0.1, 0.005):
                dt = _time_step(smallest)
                got = exact(_layers(num, eps, CELL, dt), _cells(10, num), eps, np.radians(degrees),
                            per_wave, dt)
                assert got < limit, (degrees, per_wave, smallest)


def test_the_limit_of_the_loss_has_the_smallest_worst_case(monkeypatch):
    """Waves head on want less loss in a cell, grazing ones more: over 0 to 80 degrees, coarse and fine cells
    and edges 3 to 30 times as coarse as the smallest cell, no other limit does better with 12 layers."""
    def worst(limit):
        monkeypatch.setattr(cpml, "LOSS_MOST", limit)
        most = 0.0
        for dt in (_time_step(1 / ratio) for ratio in (3, 10, 30)):
            layers = _layers(12, 1.0, CELL, dt)
            most = max(most, *(exact(layers, _cells(10, 12), 1.0, np.radians(degrees), per_wave, dt)
                               for degrees in range(0, 81, 10) for per_wave in (10, 14, 20, 30, 100, 1000)))
        return most

    own = worst(cpml.LOSS_MOST)
    assert own < 1e-4
    for limit, more in ((5.0, 50), (8.0, 3), (20.0, 2), (30.0, 3)):
        assert worst(limit) > more * own, limit


def test_cells_that_grow_before_the_layers_reflect_more_than_the_layers():
    """Uneven cells in front of the layers send back something of their own; the layers, no more than that."""
    dt = _time_step()
    for degrees in (0, 60, 80, 86):
        angle = np.radians(degrees)
        endless, usual = (exact(_layers(num, 1.0, 2 * CELL, dt), _cells(10, num, 2.0), 1.0, angle, 20, dt)
                          for num in (120, 12))
        assert usual == pytest.approx(endless, rel=0.2, abs=1e-4)


#: The preset of ``StablePML``.
STABLE = cpml.PMLParams(num_layers=40, sigma_max=1.0, kappa_max=5.0, alpha_max=0.9)


def test_the_layers_of_stable_pml_are_weaker():
    """What is strong enough at 80 degrees makes the waves on a film of metal grow
    (tests/test_nb_nonfinite_guard.py), so these keep a loss of ``sigma_max`` in the last cell. 10 to 100
    cells to a wavelength."""
    dt = _time_step()
    for speed in (1.0, 0.5):
        assert cpml.units(STABLE, CELL, dt, speed, stable=True)[0] == pytest.approx(speed / cpml.ETA_0 / CELL)
    for degrees, limit in {0: 1e-5, 40: 3e-6, 60: 1.6e-4, 80: 4.8e-2}.items():
        got = 0.0
        for per_wave in (10, 20, 40, 100):
            w = 2 * np.pi * cpml.C_0 / (per_wave * CELL)
            layers = cpml.build(STABLE, CELL, "hi", dt, 1.0, w, stable=True)
            got = max(got, exact(layers, _cells(10, 40), 1.0, np.radians(degrees), per_wave, dt))
        print(f"{degrees} degrees: {got:.1e}")
        assert got < limit, degrees


def test_sigma_and_alpha_are_in_the_documented_units():
    """2 eps0 / dt, whatever the medium and the cells, up to the two limits."""
    params = cpml.PMLParams(num_layers=12, alpha_max=1e-3)
    dt, unit = _time_step(), 2 * cpml.EPSILON_0 / _time_step()
    for speed in (1.0, 0.5):
        assert cpml.units(params, CELL, dt, speed, omega=0.1 / dt) == (unit, unit)
    sigma, kappa, alpha = cpml.profile(params, "lo", "E", unit, unit)
    assert (sigma[0], kappa[0], alpha[0]) == pytest.approx((1.5 * unit, 3.0, 1e-3 * unit))
    # a time step for cells a hundred times smaller, and the alpha of StablePML
    assert cpml.units(params, CELL, dt / 100)[0] == pytest.approx(
        cpml.LOSS_MOST / cpml.ETA_0 / CELL / params.sigma_max)
    strong = STABLE
    w = 2 * np.pi * cpml.C_0 / (20 * CELL)
    largest = cpml.ALPHA_MOST * w * cpml.EPSILON_0
    assert cpml.units(strong, CELL, dt, 1.0, w)[1] * 0.9 == pytest.approx(largest)
    got = exact(cpml.build(strong, CELL, "hi", dt, 1.0, w), _cells(10, 40), 1.0, 0.0, 20, dt)
    assert got < 1e-6 and exact(cpml.build(strong, CELL, "hi", dt), _cells(10, 40), 1.0, 0.0, 20, dt) > 0.4


def test_a_sigma_that_does_not_start_from_zero_is_refused():
    with pytest.raises(NotImplementedError, match="sigma_min"):
        _layers(12, 1.0, CELL, _time_step(), sigma_min=0.1)


@pytest.mark.parametrize("sigma_max, fine, said",
                         [(3.0, True, True), (3.0, False, False), (1.5, True, False)])
def test_a_sigma_by_hand_past_the_limit_is_told(sigma_max, fine, said, capsys, monkeypatch):
    """Behind cells much larger than the smallest the strength is held at ``LOSS_MOST``: a user who sets
    ``sigma_max`` is told what it is there, and nobody else."""
    import openem.em as em
    from openem.scene import from_simulation, unread

    monkeypatch.setattr(unread, "_SAID", set())
    edge = em.PML(parameters=em.PMLParams(
        sigma_order=3, sigma_min=0.0, sigma_max=sigma_max, kappa_order=3, kappa_min=1.0, kappa_max=3.0,
        alpha_order=1, alpha_min=0.0, alpha_max=0.0))
    lines = np.r_[np.linspace(-1, -0.05, 20), np.linspace(-0.04, 0.04, 81) if fine else 0.0,
                  np.linspace(0.05, 1, 20)]
    sim = em.Simulation(
        size=(1, 1, 1.9), run_time=1e-14, boundary_spec=em.BoundarySpec.all_sides(edge),
        grid_spec=em.GridSpec(grid_x=em.UniformGrid(dl=0.05), grid_y=em.UniformGrid(dl=0.05),
                              grid_z=em.CustomGridBoundaries(coords=lines)),
        sources=[em.PointDipole(polarization="Ex", source_time=em.GaussianPulse(freq0=2e14, fwidth=2e13))])
    from_simulation(sim)
    assert ("sigma_max=3 of a PML is taken as" in capsys.readouterr().out) is said
