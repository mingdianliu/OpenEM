# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A plane wave whose angle is the same at every frequency (openem/tilted.py), against the closed
form of a stack of layers over a whole band."""

from __future__ import annotations

import numpy as np
import pytest

import openem
from openem import em
from openem.units import C_UM

F0 = 3e14
FREQS = np.linspace(2.2e14, 3.8e14, 9)
SLAB = 0.3


def _stack(index, freqs, theta, polarization, outside=1.0):
    """Power through a layer of ``index`` (complex, one value per frequency), :data:`SLAB` thick,
    between two half spaces of ``outside``."""
    k0 = 2 * np.pi * np.asarray(freqs) / C_UM
    along = outside * np.sin(theta)
    out, inside = (np.sqrt(np.asarray(n, complex) ** 2 - along ** 2) for n in (outside, index))
    if polarization == "p":
        r = (index ** 2 * out - outside ** 2 * inside) / (index ** 2 * out + outside ** 2 * inside)
    else:
        r = (out - inside) / (out + inside)
    turn = np.exp(1j * k0 * inside * SLAB)
    return np.abs((1 - r ** 2) * turn / (1 - r ** 2 * turn ** 2)) ** 2


def _sim(medium, theta=0.6, phi=0.5, pol=0.0, direction="+", axis=2, monitors=(), outside=1.0,
         dl=0.02, structures=None, run_time=1.2e-13, **kw):
    def turned(u, v, w):
        out = [0.0, 0.0, 0.0]
        out[(axis + 1) % 3], out[(axis + 2) % 3], out[axis] = u, v, w
        return tuple(out)

    side = 1.0 if direction == "+" else -1.0
    sides = [em.Boundary.periodic()] * 3
    sides[axis] = em.Boundary.pml(num_layers=16)
    if structures is None:
        structures = [em.Structure(geometry=em.Box(size=turned(em.inf, em.inf, SLAB)),
                                   medium=medium)]
    return em.Simulation(
        size=turned(0.08, 0.06, 2.0), run_time=run_time, shutoff=0,
        grid_spec=em.GridSpec.uniform(dl=dl), medium=em.Medium(permittivity=outside ** 2),
        structures=structures,
        sources=[em.PlaneWave(center=turned(0.0, 0.0, -0.7 * side), size=turned(em.inf, em.inf, 0),
                              direction=direction, angle_theta=theta, angle_phi=phi,
                              pol_angle=pol, angular_spec=em.FixedAngleSpec(),
                              source_time=em.GaussianPulse(freq0=F0, fwidth=6e13))],
        monitors=[em.FluxMonitor(name="through", center=turned(0, 0, 0.7 * side),
                                 size=turned(em.inf, em.inf, 0), freqs=FREQS),
                  em.FluxMonitor(name="back", center=turned(0, 0, -0.8 * side),
                                 size=turned(em.inf, em.inf, 0), freqs=FREQS), *monitors],
        boundary_spec=em.BoundarySpec(**dict(zip("xyz", sides))), **kw)


GLASS = em.Medium(permittivity=4.0)


@pytest.fixture(autouse=True)
def _on_the_cpu(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))


@pytest.mark.parametrize("pol, name", [(0.0, "p"), (np.pi / 2, "s")])
@pytest.mark.parametrize("theta", [0.35, 0.9])
def test_a_layer_at_every_frequency(theta, pol, name):
    data = openem.run(_sim(GLASS, theta=theta, pol=pol))
    through = np.asarray(data["through"].flux)
    exact = _stack(2.0, FREQS, theta, name)
    assert np.abs(through - exact).max() < 0.012
    assert np.abs(through - np.asarray(data["back"].flux) - 1.0).max() < 0.004


def test_the_error_goes_with_the_square_of_the_cells():
    exact = _stack(2.0, FREQS, 0.9, "s")
    coarse, fine = (np.abs(np.asarray(openem.run(_sim(GLASS, theta=0.9, pol=np.pi / 2, dl=dl))
                                      ["through"].flux) - exact).max() for dl in (0.025, 0.0125))
    assert fine < 0.3 * coarse


def test_media_with_loss_and_with_poles():
    lossy = em.Medium(permittivity=3.0, conductivity=0.02)
    poles = em.Lorentz(eps_inf=2.0, coeffs=[(1.5, 5e14, 2e13)])
    for medium in (lossy, poles):
        index = np.sqrt(np.conj(np.asarray(medium.eps_model(FREQS))).conj())
        got = np.asarray(openem.run(_sim(medium, theta=0.5))["through"].flux)
        assert np.abs(got - _stack(index, FREQS, 0.5, "p")).max() < 0.012


@pytest.mark.parametrize("axis, direction", [(0, "+"), (1, "-"), (2, "-")])
def test_every_axis_and_both_directions(axis, direction):
    data = openem.run(_sim(GLASS, axis=axis, direction=direction, pol=0.4))
    exact = (_stack(2.0, FREQS, 0.6, "p") * np.cos(0.4) ** 2
             + _stack(2.0, FREQS, 0.6, "s") * np.sin(0.4) ** 2)
    sign = 1 if direction == "+" else -1
    assert np.abs(sign * np.asarray(data["through"].flux) - exact).max() < 0.01


def test_the_fields_are_those_of_the_wave():
    """In an empty domain every component is that of the plane wave at each frequency, with the
    phase of the point, although the run knows only one period and one time."""
    theta, phi, pol = 0.5, 0.7, 0.3
    freqs = [2.4e14, 3e14, 3.6e14]
    sim = _sim(GLASS, theta=theta, phi=phi, pol=pol, structures=[],
               monitors=[em.FieldMonitor(name="f", center=(0, 0, 0.3), size=(0.04, 0.04, 0),
                                         freqs=freqs)])
    data = openem.run(sim)["f"]
    from openem.scene import waves
    src = sim.sources[0]
    area = 0.08 * 0.06
    unit = np.sqrt(2 * 376.730313668 / (area * np.cos(theta)))
    for i, f in enumerate(freqs):
        for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
            got = getattr(data, name)
            want = unit * waves.plane_wave_field(src, 1.0, f, got.x, got.y, got.z)[name]
            size = unit / (1.0 if name[0] == "E" else 376.73)
            assert np.abs(np.asarray(got)[..., i] - want).max() < 0.01 * size, (name, f)


def _grating(axis=2, direction="+", conductor=True, theta=0.6):
    """Everything the step takes, in a cell of 0.6 by 0.4 um: a layer with loss, a ball of a
    medium with poles (its surface is slanted, partly), and a block of a perfect conductor. The
    cells along the surface have two widths."""
    def turned(u, v, w):
        out = [0.0, 0.0, 0.0]
        out[(axis + 1) % 3], out[(axis + 2) % 3], out[axis] = u, v, w
        return tuple(out)

    side = 1.0 if direction == "+" else -1.0
    sides = [em.Boundary.periodic()] * 3
    sides[axis] = em.Boundary.pml(num_layers=8)
    poles = em.Lorentz(eps_inf=2.0, coeffs=[(1.5, 5e14, 2e13)])
    structures = [
        em.Structure(geometry=em.Box(center=turned(0, 0, 0.1), size=turned(em.inf, em.inf, 0.2)),
                     medium=em.Medium(permittivity=3.0, conductivity=0.01)),
        em.Structure(geometry=em.Sphere(center=turned(0.05, 0, -0.15), radius=0.13), medium=poles)]
    if conductor:
        structures.append(em.Structure(
            geometry=em.Box(center=turned(-0.2, 0.1, 0.35), size=turned(0.1, 0.1, 0.1)),
            medium=em.PECMedium()))
    plane = turned(em.inf, em.inf, 0)
    grids = [em.UniformGrid(dl=0.04)] * 3
    grids[(axis + 1) % 3] = em.CustomGrid(dl=(0.05,) * 6 + (0.03,) * 10)
    return em.Simulation(
        size=turned(0.6, 0.4, 1.6), run_time=6e-14, shutoff=0,
        grid_spec=em.GridSpec(**{f"grid_{a}": g for a, g in zip("xyz", grids)}), structures=structures,
        sources=[em.PlaneWave(center=turned(0, 0, -0.55 * side), size=plane, direction=direction,
                              angle_theta=theta, angle_phi=0.4, pol_angle=0.3,
                              angular_spec=em.FixedAngleSpec(),
                              source_time=em.GaussianPulse(freq0=F0, fwidth=6e13))],
        monitors=[em.FluxMonitor(name="flux", center=turned(0, 0, 0.6), size=plane, freqs=FREQS),
                  em.FieldMonitor(name="all", size=(em.inf,) * 3, freqs=[2.5e14, F0])],
        boundary_spec=em.BoundarySpec(**dict(zip("xyz", sides))))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_the_energy_is_a_positive_form_on_unequal_cells(axis):
    """E and H of a time level are a symmetric function of its U and Q for the sum over the volume,
    and U.E + Q.H is positive; the step can only be stable then."""
    from openem import tilted
    from openem.cpml import EPSILON_0, MU_0
    from openem.scene import from_simulation

    sc = from_simulation(_grating(axis, conductor=False))
    step, rng = tilted.NumpyStep(sc, 10), np.random.default_rng(0)
    # E and D = eps0 U lie on lines along two axes and in the middle of the third, H the other way
    sizes = [(np.asarray(a.dl), 0.5 * (np.asarray(a.dl) + np.roll(a.dl, 1))) for a in sc.grid.axes]
    volume = [[np.einsum("i,j,k", *(sizes[a][int((a == c) == (field == "h"))] for a in range(3)))
               for c in range(3)] for field in "eh"]
    states = []
    for _ in range(2):
        level = step.levels[len(states)]
        for f, size in ((level.u, 1.0), (level.q, (EPSILON_0 / MU_0) ** 0.5)):
            for a in f:
                a[...] = size * rng.normal(size=a.shape)
                a[tuple(slice(0, 1) if q == axis else slice(None) for q in range(3))] = 0  # the wall
        step._solve(level)
        states.append(level)

    def product(a, b):
        return sum(float((v * EPSILON_0 * a.u[c] * b.e[c]).sum() + (w * MU_0 * a.q[c] * b.h[c]).sum())
                   for c, (v, w) in enumerate(zip(*volume)))

    one, two = states
    size = (product(one, one) * product(two, two)) ** 0.5
    assert product(one, one) > 0 and abs(product(one, two) - product(two, one)) < 1e-6 * size


def test_the_orders_of_a_grating_carry_the_power():
    """A block of glass in every cell: the light it lets through and throws back, order by order,
    is that of the flux, all of it is that of the wave, and the order 0 keeps its direction."""
    theta, phi = 0.4, 0.5
    plane = (em.inf, em.inf, 0)
    freqs = [2.6e14, 3e14, 3.4e14]
    sim = em.Simulation(
        size=(1.2, 0.3, 2.4), run_time=3e-13, shutoff=1e-6, grid_spec=em.GridSpec.uniform(dl=0.05),
        structures=[em.Structure(geometry=em.Box(center=(0.1, 0, 0), size=(0.5, em.inf, 0.4)),
                                 medium=GLASS)],
        sources=[em.PlaneWave(center=(0, 0, -0.8), size=plane, direction="+", angle_theta=theta,
                              angle_phi=phi, pol_angle=0.3, angular_spec=em.FixedAngleSpec(),
                              source_time=em.GaussianPulse(freq0=F0, fwidth=5e13))],
        monitors=[em.FluxMonitor(name="t", center=(0, 0, 0.9), size=plane, freqs=freqs),
                  em.FluxMonitor(name="r", center=(0, 0, -1.0), size=plane, freqs=freqs),
                  em.DiffractionMonitor(name="up", center=(0, 0, 0.9), size=plane, freqs=freqs),
                  em.DiffractionMonitor(name="down", center=(0, 0, -1.0), size=plane, freqs=freqs,
                                        normal_dir="-")],
        boundary_spec=em.BoundarySpec(x=em.Boundary.periodic(), y=em.Boundary.periodic(),
                                      z=em.Boundary.pml(num_layers=24)))
    data = openem.run(sim)
    up, down = (np.asarray(data[n].power.sum(["orders_x", "orders_y"])) for n in ("up", "down"))
    assert np.abs(up - np.asarray(data["t"].flux)).max() < 0.004
    assert np.abs(down + np.asarray(data["r"].flux)).max() < 0.004
    assert np.abs(up + down - 1.0).max() < 0.006
    assert np.asarray(data["up"].power.sel(orders_x=-1, orders_y=0)).min() > 0.02
    for got, want in zip(data["up"].angles, (theta, phi)):
        assert np.allclose(np.asarray(got.sel(orders_x=0, orders_y=0)), want, atol=1e-9)


@pytest.mark.parametrize("axis, direction", [(0, "-"), (1, "+"), (2, "+")])
def test_the_gpu_solver_gives_the_same_fields(axis, direction):
    pytest.importorskip("cupy")
    from openem import cpu_solver, solver
    from openem.scene import from_simulation
    sc = from_simulation(_grating(axis, direction))
    assert sc.any_dispersion and sc.any_dispersion_mix and sc.pec_ex is not None
    steps = 1200
    gpu = solver.run(sc, num_steps=steps, use_shutoff=False, verbose=False, return_fields=True)
    cpu = cpu_solver.run(sc, num_steps=steps, use_shutoff=False, verbose=False, return_fields=True)
    pairs = [(gpu.fields[n], cpu.fields[n]) for n in cpu.fields]
    pairs += [(gpu.field_phasors["all"], cpu.field_phasors["all"]),
              (gpu.phasors["flux"].data, cpu.phasors["flux"].data)]
    for got, want in pairs:
        size = np.linalg.norm(want)
        assert size > 0 and np.linalg.norm(got - want) < 2e-4 * size


@pytest.mark.parametrize("level, run_time, decays", [(1e-3, 6e-13, True), (1e-12, 6e-14, False)])
def test_the_gpu_solver_ends_a_run_at_the_same_step(level, run_time, decays):
    """Both solvers look at the energy on the way, whether the run ends by its decay or by its time."""
    pytest.importorskip("cupy")
    from openem import cpu_solver, solver
    from openem.scene import from_simulation
    sc = from_simulation(_grating(2, "+").updated_copy(shutoff=level, run_time=run_time))
    gpu, cpu = (s.run(sc, verbose=False) for s in (solver, cpu_solver))
    assert gpu.shutoff_triggered == cpu.shutoff_triggered == decays
    assert gpu.steps_run == cpu.steps_run and (gpu.steps_run < sc.num_time_steps) == decays


def test_what_a_check_reads_of_a_plan_has_a_default():
    """A setup that does not know of an entry, as that of these waves, must not fail at the first look."""
    import ast
    from pathlib import Path
    tree = ast.parse((Path(openem.__file__).parent / "solver.py").read_text())
    plan = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "StepPlan")
    given = {t.id for n in plan.body if isinstance(n, ast.Assign) for t in n.targets}
    read = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Attribute) and n.value.attr == "plan"}
    assert read and read <= given


def test_the_scene_file_keeps_the_time_of_the_wave(tmp_path):
    from openem import serialize
    from openem.scene import from_simulation
    sc = from_simulation(_sim(GLASS))
    serialize.save(sc, tmp_path / "scene.npz")
    back = serialize.load(tmp_path / "scene.npz")
    assert back.tilt.axis == sc.tilt.axis and back.tilt.shift == sc.tilt.shift
    assert np.array_equal(back.tilt.amp_e, sc.tilt.amp_e)
    assert np.array_equal(back.tilt.amp_h, sc.tilt.amp_h)


def _layers(indices, depths, freqs, theta, polarization):
    """Power through layers in air: ``indices`` one array over the frequencies per layer. The
    fields along the surface go from one side of every layer to the other by a 2x2 matrix."""
    k0 = 2 * np.pi * np.asarray(freqs) / C_UM

    def admittance(n):
        cos = np.sqrt(n ** 2 - np.sin(theta) ** 2) / n
        return (n * cos if polarization == "s" else n / cos), n * cos

    m = np.array([[np.ones(k0.size), np.zeros(k0.size)], [np.zeros(k0.size), np.ones(k0.size)]],
                 dtype=complex)
    for n, depth in zip(indices, depths):
        y, across = admittance(np.asarray(n, dtype=complex))
        turn = k0 * across * depth
        layer = np.array([[np.cos(turn), -1j * np.sin(turn) / y], [-1j * y * np.sin(turn),
                                                                   np.cos(turn)]])
        m = np.einsum("abf,bcf->acf", m, layer)
    y0, _ = admittance(np.ones(k0.size, dtype=complex))
    return np.abs(2 * y0 / (y0 * m[0, 0] + y0 ** 2 * m[0, 1] + m[1, 0] + y0 * m[1, 1])) ** 2


def test_layers_of_four_materials_from_tidy3d_objects():
    """Loss, a complex index, a Sellmeier medium and a glass with poles, one on the other."""
    td = pytest.importorskip("tidy3d")
    theta, pol = np.deg2rad(20), np.deg2rad(40)
    f0, depths = 3e14, (0.4, 0.2, 0.6, 0.3)
    media = [td.Medium(permittivity=4.0, conductivity=0.01), td.Medium.from_nk(n=3, k=0.1, freq=f0),
             td.Sellmeier.from_dispersion(n=2, dn_dwvl=-0.1, freq=f0),
             td.material_library["BK7"]["Zemax"]]
    freqs = np.linspace(2.4e14, 3.6e14, 7)
    top, structures = -0.75, []
    for medium, depth in zip(media, depths):
        structures.append(td.Structure(medium=medium, geometry=td.Box(
            center=(0, 0, top + depth / 2), size=(td.inf, td.inf, depth))))
        top += depth
    plane = (td.inf, td.inf, 0)
    sim = td.Simulation(
        size=(0.025, 0.025, 3.0), run_time=1.5e-13, shutoff=1e-6, structures=structures,
        grid_spec=td.GridSpec.uniform(dl=0.0125),
        sources=[td.PlaneWave(center=(0, 0, -1.2), size=plane, direction="+", angle_theta=theta,
                              angle_phi=np.deg2rad(30), pol_angle=pol,
                              angular_spec=td.FixedAngleSpec(),
                              source_time=td.GaussianPulse(freq0=f0, fwidth=5e13))],
        monitors=[td.FluxMonitor(name="t", center=(0, 0, 1.2), size=plane, freqs=freqs)],
        boundary_spec=td.BoundarySpec(x=td.Boundary.periodic(), y=td.Boundary.periodic(),
                                      z=td.Boundary.pml(num_layers=16)))
    index = [np.sqrt(np.array([m.eps_model(f) for f in freqs])) for m in media]
    exact = (_layers(index, depths, freqs, theta, "p") * np.cos(pol) ** 2
             + _layers(index, depths, freqs, theta, "s") * np.sin(pol) ** 2)
    got = np.asarray(openem.run(sim)["t"].flux)
    assert np.abs(got - exact).max() < 0.006


def test_what_it_cannot_do_is_refused():
    air = [em.Structure(geometry=em.Box(size=(em.inf, em.inf, 0.3)), medium=em.Medium())]
    with pytest.raises((NotImplementedError, ValueError), match="cannot travel"):
        openem.run(_sim(None, theta=1.0, outside=1.5, structures=air))
