# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Waves just below the cut-off of a guide that ends in a perfectly matched layer.

A square guide, closed at one end, holds a piece of dielectric that keeps a TM wave just below the cut-off of
the empty guide. The layers end on metal, and to such a wave they are a negative resistance: it grows.
The exact solution of the stepped equations says how fast. An absorber of real loss does not do it."""
import numpy as np
import pytest

from openem import cpml, em
from openem.nb import backend
from openem.scene import unread

CELL, WIDE, FILLED, FREE, EPS = 1e-3, 12, 12, 6, 1.05                         # m, and cells
CUTOFF = np.sqrt(2) * 2 / CELL * np.sin(np.pi / 2 / WIDE)                     # of TM11 on the grid, in rad/m


def _far_end(w: complex, dt: float, layers: int) -> complex:
    """The transverse E at the metal behind the layers, for a wave that starts from metal at the near end."""
    z, iw = np.exp(1j * w * dt), 2j / dt * np.sin(w * dt / 2)
    eps = np.r_[np.full(FILLED, EPS), np.ones(FREE + layers)]
    c = cpml.build(cpml.PMLParams(num_layers=layers), CELL, "hi", dt)
    along = [np.r_[np.ones(FILLED + FREE), k + a / (1 - b / z)]
             for k, a, b in ((c.inv_kappa_E, c.a_E, c.b_E), (c.inv_kappa_H, c.a_H, c.b_H))]
    e, h = 0j, 1 + 0j
    for j in range(eps.size):
        if j:
            h -= CELL * 0.5 * (eps[j] + eps[j - 1]) * cpml.EPSILON_0 * iw * along[0][j] ** -1 * e
        e -= CELL * (cpml.MU_0 * iw + CUTOFF ** 2 / (eps[j] * cpml.EPSILON_0 * iw)) * along[1][j] ** -1 * h
    return e


def _growth(dt: float, layers: int) -> tuple:
    """``(frequency, growth per period)`` of the wave that the dielectric holds."""
    top = cpml.C_0 * CUTOFF
    a, b = 0.985 * top, 0.99 * top
    fa, fb = _far_end(a, dt, layers), _far_end(b, dt, layers)
    for _ in range(40):
        a, b, fa = b, b - fb * (b - a) / (fb - fa), fb
        fb = _far_end(b, dt, layers)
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


@pytest.mark.parametrize("far, grows", [(em.PML(num_layers=10), True), (em.Absorber(), False)])
def test_a_wave_below_cut_off_grows_behind_matched_layers_alone(far, grows, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    monkeypatch.setattr(unread, "_SAID", set())
    sim = _sim(far)
    at = backend.run(sim, task_name="guide", verbose=False)["at"].Ez
    field, t = np.real(at.values).ravel(), np.asarray(at.t)
    last = t > 0.4 * t[-1]
    top = np.array([np.abs(part).max() for part in np.array_split(field[last], 8)])
    frequency, exact = _growth(sim.dt, 10)
    rate = np.polyfit(np.linspace(0, 7 / 8, 8) * 0.6 * t[-1] * frequency, np.log(top), 1)[0]
    if grows:
        assert exact > 5e-3 and rate == pytest.approx(exact, rel=0.05)
    else:
        assert rate < -1e-3
    assert ("Use Absorber" in capsys.readouterr().out) is grows
