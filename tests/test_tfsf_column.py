# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The box of a plane wave at an angle, whose incident wave is stepped as one column of cells
(openem/tfsf_column.py): what gets out of an empty box, the power and the phase of the wave in it,
layers that the box stands in, boxes without sides, and the two solvers beside each other."""

import numpy as np
import pytest

import openem
from openem import cpu_solver, em, scene, serialize
from openem.cpml import C_0, ETA_0

F0 = 3.0e14
PULSE = em.GaussianPulse(freq0=F0, fwidth=4e13)
FREQS = (0.93 * F0, F0, 1.07 * F0)


@pytest.fixture(autouse=True)
def _on_the_cpu(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))


def turned(axis, x, y, z):
    """(along the first other axis, along the second, along ``axis``) as (x, y, z)."""
    out = [x, y]
    out.insert(axis, z)
    return tuple(out)


def box(axis=2, size=(1.0, 1.0, 1.0), **kw):
    kw = {"direction": "+", "angle_theta": 0.5, "angle_phi": 0.4, **kw}
    return em.TFSF(center=(0, 0, 0), size=turned(axis, *size), source_time=PULSE,
                   injection_axis=axis, **kw)


def simulation(source, axis=2, size=(1.8, 1.8, 2.2), dl=0.05, run_time=1.2e-13, monitors=(),
               structures=(), sides=None, **kw):
    pml = em.Boundary.pml(num_layers=10)
    sides = sides or (pml, pml)
    return em.Simulation(
        size=turned(axis, *size), grid_spec=em.GridSpec.uniform(dl), run_time=run_time,
        sources=[source], monitors=list(monitors), structures=list(structures), shutoff=0,
        boundary_spec=em.BoundarySpec(**dict(zip("xyz", turned(axis, *sides, pml)))), **kw)


def outside(sc, fields):
    """The largest field a cell or more away from the box, over the largest one of all."""
    t = sc.tfsf_sources[0]
    out = np.ones(sc.shape, dtype=bool)
    out[tuple(slice(None) if q in t.open_axes else slice(t.box_lo[q] - 2, t.box_hi[q] + 3)
              for q in range(3))] = False
    return (max(float(np.abs(fields[c][out]).max()) for c in ("Ex", "Ey", "Ez"))
            / max(float(np.abs(fields[c]).max()) for c in ("Ex", "Ey", "Ez")))


def in_the_box(sc):
    """A step at which the middle of the pulse is in the box: 1 um on from where it came in."""
    return int(np.argmax(np.abs(sc.tfsf_sources[0].ex_inc)) + 1e-6 / C_0 / sc.dt)


def after(sc, steps):
    return cpu_solver.run(sc, num_steps=steps, use_shutoff=False, verbose=False,
                          return_fields=True).fields


@pytest.mark.parametrize("axis, kw", [
    (2, {}), (0, {"direction": "-", "pol_angle": 0.7}),
    (1, {"angle_theta": 1.0, "angle_phi": 2.0, "pol_angle": np.pi / 2})])
def test_an_empty_box_lets_nothing_out(axis, kw):
    sc = scene.from_simulation(simulation(box(axis, **kw), axis))
    assert sc.tfsf_sources[0].column is not None
    assert outside(sc, after(sc, in_the_box(sc))) < 5e-6


def test_the_wave_carries_unit_power_at_every_frequency_and_has_the_phase_of_the_pulse():
    monitors = [em.FluxMonitor(name="flux", center=(0, 0, 0), size=(0.6, 0.6, 0), freqs=FREQS),
                em.FieldMonitor(name="point", center=(0, 0, -0.3), size=(0, 0, 0), freqs=FREQS)]
    index, theta = 1.5, 0.6
    sim = simulation(box(pol_angle=0.5, angle_theta=theta), dl=0.04, monitors=monitors,
                     medium=em.Medium(permittivity=index ** 2))
    data = openem.run(sim)
    assert np.asarray(data["flux"].flux) == pytest.approx(0.36, rel=1e-3)
    at_f0 = np.array([np.asarray(getattr(data["point"], c)).squeeze()[1] for c in ("Ex", "Ey", "Ez")])
    e = np.array([np.cos(theta) * np.cos(0.4), np.cos(theta) * np.sin(0.4), -np.sin(theta)])
    s = np.array([-np.sin(0.4), np.cos(0.4), 0.0])
    want = (np.cos(0.5) * e + np.sin(0.5) * s) * np.sqrt(2 * ETA_0 / index / np.cos(theta))
    want = want * np.exp(2j * np.pi * F0 / C_0 * index * np.cos(theta) * 0.2e-6)   # from the face
    assert np.abs(at_f0 - want).max() < 0.015 * np.abs(want).max()


def layers(eps, theta, freqs, pol, n0):
    """Power through layers ``[(permittivity(f), thickness)]`` between half spaces: that of the
    index ``n0`` in front, and the last permittivity (without a thickness) behind. The wave vector
    along the layers is that of the angle ``theta`` at the centre frequency."""
    out = []
    for f in freqs:
        k0 = 2 * np.pi * f / C_0 * 1e-6
        along = 2 * np.pi * F0 / C_0 * 1e-6 * n0 * np.sin(theta)
        media = [n0 ** 2, *(e(f) for e, _ in eps)]
        kz = [np.sqrt(complex(e) * k0 ** 2 - along ** 2) for e in media]
        # the admittance of each medium for the tangential fields
        y = [k / k0 if pol == "s" else e * k0 / k for e, k in zip(media, kz)]
        m = np.eye(2, dtype=complex)
        for (_, d), k, a in zip(eps[:-1], kz[1:], y[1:]):
            c, s = np.cos(k * d), np.sin(k * d)
            m = m @ np.array([[c, -1j * s / a], [-1j * a * s, c]])
        b, c = m @ np.array([1.0, y[-1]])
        t = 2 * y[0] / (y[0] * b + c)
        out.append(abs(t) ** 2 * y[-1].real / y[0].real)
    return np.array(out)


LORENTZ = em.Lorentz(eps_inf=2.0, coeffs=[(1.0, 5e14, 2e13)])
LOSSY = em.Medium(permittivity=3.0, conductivity=0.01)



@pytest.mark.parametrize("pol, name", [(0.0, "p"), (np.pi / 2, "s")])
@pytest.mark.parametrize("sides", [True, False])
def test_layers_that_the_box_stands_in(pol, name, sides):
    """A layer with loss and one with poles on glass, the box down in the glass: nothing gets out,
    and the wave behind the layers is that of the closed form at every frequency."""
    def slab(z0, z1, medium):
        return em.Structure(medium=medium, geometry=em.Box(
            center=(0, 0, (z0 + z1) / 2), size=(em.inf, em.inf, z1 - z0)))
    structures = [slab(-0.4, -0.2, LOSSY), slab(-0.2, 0.1, LORENTZ),
                  slab(0.1, 10.0, em.Medium(permittivity=2.25))]
    theta, size = 0.6, 1.0 if sides else em.inf
    source = box(size=(size, size, 1.6), angle_theta=theta, pol_angle=pol)
    wide, across = 0.6 if sides else 0.1, 1.8 if sides else 0.1
    bloch = [em.Boundary.bloch(float(k)) for k in
             F0 / C_0 * 1e-6 * np.sin(theta) * across * np.array([np.cos(0.4), np.sin(0.4)])]
    sim = simulation(source, size=(across, across, 2.6), dl=0.025 if not sides else 0.05,
                     structures=structures, sides=None if sides else bloch, run_time=1.6e-13,
                     monitors=[em.FluxMonitor(name="in", center=(0, 0, 0.6), freqs=FREQS,
                                              size=(wide, wide, 0)),
                               em.FluxMonitor(name="out", center=(0, 0, 1.0), freqs=FREQS,
                                              size=(em.inf, em.inf, 0))])
    sc = scene.from_simulation(sim)
    assert outside(sc, after(sc, in_the_box(sc))) < 5e-6
    data = openem.run(sim)
    exact = layers([(LOSSY.eps_model, 0.2), (LORENTZ.eps_model, 0.3), (lambda f: 2.25, None)],
                   theta, FREQS, name, 1.0)
    got = np.asarray(data["in"].flux) / wide ** 2
    assert np.abs(got - exact).max() < (0.015 if sides else 0.005)
    assert np.abs(np.asarray(data["out"].flux)).max() < 1e-8 * wide ** 2


def test_a_surface_between_the_grid_lines_lets_nothing_out():
    """The cells that a dispersive layer fills in part are stepped the same way in the column."""
    slab = em.Structure(medium=LORENTZ, geometry=em.Box(center=(0, 0, 0.03),
                                                        size=(em.inf, em.inf, 0.44)))
    for pol in (0.0, np.pi / 2):
        sc = scene.from_simulation(simulation(box(pol_angle=pol), structures=[slab]))
        assert sc.tfsf_sources[0].column.mix is not None
        assert outside(sc, after(sc, in_the_box(sc))) < 5e-6


def test_the_scene_file_keeps_the_column(tmp_path):
    slab = em.Structure(medium=LORENTZ, geometry=em.Box(center=(0, 0, 0.03),
                                                        size=(em.inf, em.inf, 0.44)))
    sc = scene.from_simulation(simulation(box(), structures=[slab], medium=LOSSY))
    back = serialize.load(serialize.save(sc, str(tmp_path / "scene.npz")))
    a, b = sc.tfsf_sources[0].column, back.tfsf_sources[0].column
    for name in ("k_t", "kappa", "origin", "dl", "eps", "sigma", "first", "sheet", "drive"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    assert all(np.array_equal(x, y) for x, y in zip(a.poles, b.poles))
    assert np.array_equal(a.mix.qb, b.mix.qb) and np.array_equal(a.mix.cell, b.mix.cell)


@pytest.mark.parametrize("phi", [0.0, 0.9])
def test_a_box_at_normal_incidence_without_sides_is_a_plane_wave(phi):
    """With periodic sides and no angle the wave through a layer is that of the closed form."""
    slab = em.Structure(medium=em.Medium(permittivity=4.0),
                        geometry=em.Box(size=(em.inf, em.inf, 0.3)))
    source = box(size=(em.inf, em.inf, 1.6), angle_theta=0.0, angle_phi=phi)
    flux = em.FluxMonitor(name="in", center=(0, 0, 0.6), size=(em.inf, em.inf, 0), freqs=FREQS)
    data = openem.run(simulation(source, size=(0.1, 0.1, 2.6), dl=0.025, structures=[slab],
                                 sides=[em.Boundary.periodic()] * 2, monitors=[flux]))
    exact = layers([(lambda f: 4.0, 0.3), (lambda f: 1.0, None)], 0.0, FREQS, "s", 1.0)
    assert np.asarray(data["in"].flux) / 0.01 == pytest.approx(exact, abs=5e-3)


@pytest.mark.parametrize("sides", [True, False])
def test_the_gpu_solver_steps_like_the_numpy_solver(sides, monkeypatch):
    pytest.importorskip("cupy")
    from openem import solver
    slab = em.Structure(medium=LORENTZ, geometry=em.Box(center=(0, 0, 0.03),
                                                        size=(em.inf, em.inf, 0.44)))
    size, across = (1.0, 1.8) if sides else (em.inf, 0.2)
    bloch = [em.Boundary.bloch(float(k)) for k in
             F0 / C_0 * 1e-6 * np.sin(0.5) * across * np.array([np.cos(0.4), np.sin(0.4)])]
    sc = scene.from_simulation(simulation(
        box(size=(size, size, 1.0)), size=(across, across, 2.2), structures=[slab],
        sides=None if sides else bloch))
    got = solver.run(sc, num_steps=400, use_shutoff=False, verbose=False, return_fields=True).fields
    want = after(sc, 400)
    top = max(float(np.abs(want[c]).max()) for c in ("Ex", "Ey", "Ez"))
    for c in ("Ex", "Ey", "Ez"):
        assert np.abs(got[c] - want[c]).max() < 3e-5 * top, c
