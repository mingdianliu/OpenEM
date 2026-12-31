# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Several sources in one simulation, and what the coefficient and the pulse of a source do to the
results. Maxwell's equations are linear, so the field of two sources is the sum of the fields of
each, whatever kind they are of, and a source twice as strong gives fields twice as large."""

import numpy as np
import pytest

import openem
from openem import em

F0 = 2e14
ALL = (em.inf, em.inf, 0)


@pytest.fixture(autouse=True)
def _cpu(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))


def _pulse(amplitude=1.0, phase=0.0, freq0=F0):
    return em.GaussianPulse(freq0=freq0, fwidth=4e13, amplitude=amplitude, phase=phase)


def _dipole(polarization="Ex", center=(0.2, 0.1, 0.1), **pulse):
    return em.PointDipole(center=center, polarization=polarization, source_time=_pulse(**pulse))


def _wave(z=-0.4, **pulse):
    return em.PlaneWave(center=(0, 0, z), size=ALL, direction="+",
                        source_time=_pulse(**pulse))


def _beam(**pulse):
    return em.GaussianBeam(center=(0, 0, -0.4), size=(1.2, 1.2, 0), waist_radius=0.5,
                           direction="+", source_time=_pulse(**pulse))


def _box(sides=True, **pulse):
    return em.TFSF(center=(0, 0, 0), size=(0.6, 0.6, 0.6) if sides else (em.inf, em.inf, 0.6),
                   injection_axis=2, direction="+", source_time=_pulse(**pulse))


def _run(*sources, normalize_index=0, periodic=False, monitors=()):
    side = em.Periodic() if periodic else em.PML(num_layers=6)
    point = dict(center=(0.1, 0, 0.2), size=(0, 0, 0), fields=["Ex", "Ey"])
    sim = em.Simulation(
        size=(1.2, 1.2, 1.2), run_time=5e-14, shutoff=0, sources=sources,
        normalize_index=normalize_index, grid_spec=em.GridSpec.uniform(dl=0.1),
        boundary_spec=em.BoundarySpec(x=em.Boundary(plus=side, minus=side),
                                      y=em.Boundary(plus=side, minus=side), z=em.Boundary.pml()),
        monitors=[em.FieldTimeMonitor(name="time", interval=1, **point),
                  em.FieldMonitor(name="freq", freqs=[F0], **point), *monitors])
    data = openem.run(sim)
    return data, *(np.array([np.asarray(getattr(data[name], c)).ravel() for c in ("Ex", "Ey")])
                   for name in ("time", "freq"))


def _off(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


@pytest.mark.parametrize("a, b", [
    (_dipole(), _dipole("Ey", (-0.2, 0.1, -0.1), amplitude=2.0)),
    (_wave(amplitude=2.0), _dipole(amplitude=0.03)),
    (_dipole(amplitude=0.03), _wave(amplitude=2.0)),
    (_beam(amplitude=2.0), _dipole(amplitude=0.03)),
    (_box(amplitude=2.0), _dipole(amplitude=0.03)),
    (_dipole(center=(0.4, 0.1, 0.1), amplitude=0.03), _box(amplitude=2.0)),
], ids=["two currents", "wave and current", "current and wave", "beam and current", "box and current",
        "current and box"])
def test_the_field_of_two_sources_is_the_sum_of_both(a, b):
    _, time_a, freq_a = _run(a)
    _, time_b, freq_b = _run(b)
    _, time, freq = _run(a, b)
    assert min(np.abs(time_a).max(), np.abs(time_b).max()) > 0.02 * np.abs(time).max()
    # a box alone comes from a line of cells, whose amplitude is 1.2 % off on this coarse grid
    loose = 4 if "TFSF" in type(a).__name__ + type(b).__name__ else 1
    assert _off(time, time_a + time_b) < (1e-3 if loose == 1 else 0.02)
    assert _off(freq, freq_a + freq_b) < 5e-3 * loose


def test_a_wave_between_two_grid_lines_stays_in_time_with_a_current():
    """The wave starts at the nearest grid line, 0.04 um away, and has to arrive when it would."""
    current = _dipole(amplitude=0.03)
    _, _, wave = _run(_wave(-0.44, amplitude=2.0))
    _, _, alone = _run(current)
    assert _off(_run(_wave(-0.44, amplitude=2.0), current)[2], wave + alone) < 5e-3
    _, _, there = _run(_wave(-0.4, amplitude=2.0))
    assert _off(wave, there * np.exp(2j * np.pi * F0 / 2.99792458e14 * 0.04)) < 5e-3


def test_normalize_index_names_the_source_whose_pulse_divides_out():
    a, b = _dipole(), _dipole("Ey", (-0.2, 0.1, -0.1), freq0=2.3e14, amplitude=2.0)
    data, _, alone_a = _run(a)
    _, _, alone_b = _run(b)
    sim = data.simulation
    t = np.arange(sim.num_time_steps) * sim.dt
    s_a, s_b = (np.sum(np.real(np.asarray(p.amp_time(t))) * np.exp(2j * np.pi * F0 * t))
                for p in (_pulse(), _pulse(freq0=2.3e14)))
    assert _off(_run(a, b)[2], alone_a + alone_b * s_b / s_a) < 5e-3
    assert _off(_run(a, b, normalize_index=1)[2], alone_a * s_a / s_b + alone_b) < 5e-3


def test_diffraction_orders_grow_with_the_source():
    orders = em.DiffractionMonitor(name="orders", freqs=[F0], center=(0, 0, 0.3), size=ALL)
    one, two = (_run(_wave(amplitude=a, phase=p), periodic=True, monitors=[orders])[0]["orders"]
                for a, p in ((1.0, 0.0), (2.0, 0.5)))
    i = np.argmax(np.abs(np.asarray(one.amps)))
    ratio = np.asarray(two.amps).ravel()[i] / np.asarray(one.amps).ravel()[i]
    assert ratio == pytest.approx(2.0 * np.exp(0.5j), rel=1e-2)
    assert np.asarray(two.power).sum() == pytest.approx(4.0 * np.asarray(one.power).sum(), rel=1e-2)


def test_a_current_along_a_conducting_wall_makes_no_field():
    """The wall carries the current that is put on it: of a dipole along the wall that is almost
    on it (a source on the boundary itself is refused) almost nothing is left. A dipole
    across the wall, half a cell away, is not touched."""
    def run(polarization, height):
        sim = em.Simulation(
            size=(1.0, 1.0, 1.0), run_time=2e-14, grid_spec=em.GridSpec.uniform(dl=0.1),
            sources=[em.PointDipole(center=(0.05, 0.05, height), polarization=polarization,
                                    source_time=em.GaussianPulse(freq0=F0, fwidth=F0 / 4))],
            monitors=[em.FieldTimeMonitor(name="t", center=(0.05, 0.05, 0.2), size=(0, 0, 0),
                                          interval=1)],
            boundary_spec=em.BoundarySpec(x=em.Boundary.periodic(), y=em.Boundary.periodic(),
                                          z=em.Boundary.pec()))
        data = openem.run(sim)["t"]
        return max(float(np.abs(np.asarray(getattr(data, c))).max())
                   for c in ("Ex", "Ey", "Ez", "Hx", "Hy"))
    assert run("Ex", -0.5 + 1e-7) < 1e-5 * run("Ex", -0.4)
    assert run("Ez", -0.45) > 0.1 * run("Ez", -0.35)
