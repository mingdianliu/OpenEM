# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Waves just below the cut-off of a guide that ends in matched layers, and layers with a real loss.

A square guide, closed at one end, holds a piece of dielectric that keeps a TM wave just below the cut-off of
the empty guide. The layers end on metal, and to such a wave they are a negative resistance: it grows.
The exact solution of the stepped equations says how fast. Layers with a real loss do not do it."""
import numpy as np
import pytest

from openem import cpml, em
from openem import scene as scene_mod
from openem.nb import backend
from openem.scene import unread

CELL, WIDE, FILLED, FREE, EPS = 1e-3, 12, 12, 6, 1.05                         # m, and cells
CUTOFF = np.sqrt(2) * 2 / CELL * np.sin(np.pi / 2 / WIDE)                     # of TM11 on the grid, in rad/m


def _far_end(w: complex, dt: float, layers: int, loss: float) -> complex:
    """The transverse E at the metal behind the layers, for a wave that starts from metal at the near end.
    ``loss`` is that of the last layer (:attr:`openem.em.PML.loss`): of E it takes its part of the mean of two
    steps, and what a step leaves of H is a factor."""
    z, iw = np.exp(1j * w * dt), 2j / dt * np.sin(w * dt / 2)
    eps = np.r_[np.full(FILLED, EPS), np.ones(FREE + layers)]
    c = cpml.build(cpml.PMLParams(num_layers=layers), CELL, "hi", dt)
    along = [np.r_[np.ones(FILLED + FREE), k + a / (1 - b / z)]
             for k, a, b in ((c.inv_kappa_E, c.a_E, c.b_E), (c.inv_kappa_H, c.a_H, c.b_H))]
    rate = [loss * cpml.C_0 / CELL / layers * np.r_[np.zeros(FILLED + FREE), np.arange(layers) + at]
            for at in (0.0, 0.5)]                                        # on a grid line, and in a cell
    of_e, of_ez = (iw + r * np.cos(w * dt / 2) for r in rate)
    of_h = (np.exp(1j * w * dt / 2 + rate[1] * dt) - np.exp(-1j * w * dt / 2)) / dt
    e, h = 0j, 1 + 0j
    for j in range(eps.size):
        if j:
            h -= CELL * 0.5 * (eps[j] + eps[j - 1]) * cpml.EPSILON_0 * of_e[j] * along[0][j] ** -1 * e
        of_it = cpml.MU_0 * of_h[j] + CUTOFF ** 2 / (eps[j] * cpml.EPSILON_0 * of_ez[j])
        e -= CELL * of_it * along[1][j] ** -1 * h
    return e


def _growth(dt: float, layers: int, loss: float) -> tuple:
    """``(frequency, growth per period)`` of the wave that the dielectric holds."""
    top = cpml.C_0 * CUTOFF
    a, b = 0.985 * top, 0.99 * top
    fa, fb = _far_end(a, dt, layers, loss), _far_end(b, dt, layers, loss)
    for _ in range(40):
        a, b, fa = b, b - fb * (b - a) / (fb - fa), fb
        fb = _far_end(b, dt, layers, loss)
        if abs(a - b) < 1e-13 * abs(b):
            break
    return b.real / (2 * np.pi), -2 * np.pi * b.imag / b.real


def _sim(far) -> em.Simulation:
    um, f0 = CELL * 1e6, cpml.C_0 * CUTOFF / (2 * np.pi)
    length = FILLED + FREE
    sim = em.Simulation(
        center=(0, 0, length * um / 2), size=(WIDE * um, WIDE * um, length * um), run_time=1, shutoff=0,
        structures=[em.Structure(geometry=em.Box(size=(em.inf, em.inf, 2 * FILLED * um)),
                                 medium=em.Medium(permittivity=EPS))],
        sources=[em.PointDipole(center=(1.5 * um, 0.5 * um, 5 * um), polarization="Ez",
                                source_time=em.GaussianPulse(freq0=f0, fwidth=f0 / 8))],
        monitors=[em.FieldTimeMonitor(name="at", center=(1.5 * um, 0.5 * um, 5.5 * um), size=(0, 0, 0),
                                      fields=["Ez"], interval=5)],
        grid_spec=em.GridSpec.uniform(um),
        boundary_spec=em.BoundarySpec(x=em.Boundary.pec(), y=em.Boundary.pec(),
                                      z=em.Boundary(minus=em.PECBoundary(), plus=far)))
    return sim.updated_copy(run_time=12_000 * sim.dt)


@pytest.mark.parametrize("far, grows", [
    (em.PML(num_layers=10), True), (em.PML(num_layers=10, loss=0.005), False), (em.Absorber(), False)])
def test_a_wave_below_cut_off_grows_without_a_real_loss(far, grows, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    monkeypatch.setattr(unread, "_SAID", set())
    sim = _sim(far)
    at = backend.run(sim, task_name="guide", verbose=False)["at"].Ez
    field, t = np.real(at.values).ravel(), np.asarray(at.t)
    last = t > 0.4 * t[-1]
    top = np.array([np.abs(part).max() for part in np.array_split(field[last], 8)])
    frequency, exact = _growth(sim.dt, 10, getattr(far, "loss", 0.0))
    rate = np.polyfit(np.linspace(0, 7 / 8, 8) * 0.6 * t[-1] * frequency, np.log(top), 1)[0]
    if isinstance(far, em.PML):
        assert abs(exact) > 2e-3 and rate == pytest.approx(exact, rel=0.05)
    assert rate > 0 if grows else rate < -1e-3
    assert ("with a real loss on the sides" in capsys.readouterr().out) is grows


def _column(**more) -> em.Simulation:
    """A sheet of current across z, 20 cells to a wavelength in vacuum, and 20 cells along z."""
    um = CELL * 1e6
    source = em.UniformCurrentSource(size=(em.inf, em.inf, 0), polarization="Ey",
                                     source_time=em.GaussianPulse(freq0=15e9, fwidth=1.5e9))
    return em.Simulation(size=(2 * um, 12 * um, 20 * um), grid_spec=em.GridSpec.uniform(um), run_time=5e-9,
                         sources=[source], **more)


CRYSTAL = em.FullyAnisotropicMedium(permittivity=[[5.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 4.0]])


@pytest.mark.parametrize("medium, eps", [
    (em.Medium(), 1.0), (em.Medium(permittivity=4.0), 4.0), (CRYSTAL, None)], ids=["vacuum", "glass", "crystal"])
def test_the_loss_of_a_matched_layer_is_the_same_for_e_and_h(medium, eps):
    """``PML.loss`` takes E and H down alike, rises to its value at the metal behind the layers, and is not
    there unless it is asked for."""
    def scene(**loss):
        return scene_mod.from_simulation(_column(
            structures=[em.Structure(geometry=em.Box(size=(em.inf,) * 3), medium=medium)], subpixel=False,
            boundary_spec=em.BoundarySpec(x=em.Boundary.periodic(), y=em.Boundary.periodic(),
                                          z=em.Boundary.pml(num_layers=12, **loss))))

    plain, sc = scene(), scene(loss=0.01)
    assert not plain.absorbers and plain.sigma_ex is None and set(plain.pml) == set(sc.pml)
    low, high = sc.absorbers
    nz, depth = sc.shape[2], np.arange(12) / 12
    # the layers take the speed of light in a tensor for that in vacuum, for this loss as for their own
    step = 0.01 * cpml.C_0 * sc.dt / CELL / np.sqrt(eps or 1.0)
    assert (low.g0, high.g0) == (0, nz - 12)
    np.testing.assert_allclose(-np.log(high.decay_half), step * (depth + 0.5 / 12), rtol=1e-5)
    np.testing.assert_allclose(-np.log(high.decay_int), step * depth, rtol=1e-5, atol=1e-9)
    np.testing.assert_allclose(low.decay_half, high.decay_half[::-1], rtol=1e-6)
    step *= cpml.EPSILON_0 / sc.dt
    if eps is None:
        last = (sc.tensor.cell % nz == nz - 1) & (sc.tensor.comp == 2)
        np.testing.assert_allclose(sc.tensor.sigma[last], step * 11.5 / 12 * sc.tensor.eps[last], rtol=1e-5)
    else:
        np.testing.assert_allclose(sc.sigma_ex[1, 1, nz - 12:], step * depth * eps, rtol=1e-5)
        np.testing.assert_allclose(sc.sigma_ez[1, 1, :12], step * (11.5 / 12 - depth) * eps, rtol=1e-5)


@pytest.mark.parametrize("engine", ["cpu", "gpu"])
@pytest.mark.parametrize("metal, part", [(em.PECMedium(), 0.4), (em.LossyMetalMedium(
    conductivity=58.0, frequency_range=(13e9, 17e9)), 0.1)], ids=["perfect", "copper"])
def test_walls_that_cut_the_cells_of_an_absorber(engine, metal, part):
    """A TEM wave between two plates that stand anywhere in their cells is the same everywhere between them,
    in the layers, too: what a step adds to H is divided by the part of a cut face outside the plate, and
    what the layers take is not. Divided as well, it made the field grow."""
    if engine == "gpu":
        pytest.importorskip("cupy")
        from openem import solver
        from openem.device import Kernels
        kernels = {"kernels": Kernels()}
    else:
        from openem import cpu_solver as solver
        kernels = {}
    um, far = CELL * 1e6, 9e4
    plates = [em.Box.from_bounds((-far, a, -far), (far, b, far))
              for a, b in ((-far, -(4 + part) * um), (3.3 * um, far))]
    sc = scene_mod.from_simulation(_column(
        structures=[em.Structure(geometry=plate, medium=metal) for plate in plates],
        subpixel=em.SubpixelSpec(pec=em.PECConformal(),
                                 lossy_metal=em.SurfaceImpedance(timestep_reduction=0.3)),
        attrs={"openem": {"conformal": True}},
        boundary_spec=em.BoundarySpec(x=em.Boundary.periodic(), y=em.Boundary.pec(),
                                      z=em.Boundary.absorber())))
    np.testing.assert_allclose(sorted(set(sc.conformal.face_part)), sorted((part, 0.3)), atol=1e-3)
    top = 0.0
    for steps in (300, 600, 3000):
        run = solver.run(sc, num_steps=steps, use_shutoff=False, verbose=False, return_fields=True, **kernels)
        hx = np.asarray(run.fields["Hx"])[0, 1:10]                    # the cells between the plates
        top = max(top, np.abs(hx).max())
        assert np.abs(hx - hx[4]).max() < 3e-4 * top
    assert np.abs(hx).max() < 1e-5 * top
