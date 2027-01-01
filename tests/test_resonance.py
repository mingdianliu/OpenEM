# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
import numpy as np
import pytest

import openem.em as em
from openem import resonance


def _ringing(t, parts):
    return sum(a * np.exp(-(2j * np.pi * f + np.pi * f / q) * t) for f, q, a in parts)


def test_a_sum_of_decaying_waves():
    """Two that are closer than one over the length of the record, one that decays within a few periods, one
    that hardly does, and one outside the band that is not asked for."""
    t = np.arange(60000) * 2e-17 + 3e-14                          # 1.2 ps
    parts = [(2.000e14, 2000, 1.0), (2.003e14, 1500, 0.5j), (2.3e14, 40, 0.3), (1.8e14, 1e6, 0.02),
             (3.5e14, 300, 2.0)]
    rng = np.random.default_rng(1)
    signals = np.stack([np.real(_ringing(t - t[0], [(f, q, a * s) for (f, q, a), s in zip(parts, scale)]))
                        + 1e-8 * rng.standard_normal(t.size)
                        for scale in ((1, 1, 1, 1, 1), (1, -1, 0.5, 2, 1))])
    got = resonance.find(t, signals, (1.5e14, 2.5e14), weakest=1e-3)
    want = sorted(parts[:4])
    assert len(got) == 4
    for i, (f, q, a) in enumerate(want):
        assert got.freq[i] == pytest.approx(f, rel=1e-6)
        assert got.q[i] == pytest.approx(q, rel=0.02)
        assert 2 * got.amplitude[0, i] == pytest.approx(a, rel=1e-3)
    assert got.error.max() < 1e-5


def test_a_long_record_is_looked_at_in_pieces():
    t = np.arange(200000) * 2e-17                                 # 4 ps: 800 samples over 100 THz
    freqs = np.linspace(1.53e14, 2.47e14, 17)
    got = resonance.find(t, _ringing(t, [(f, 1e4, 1.0) for f in freqs]), (1.5e14, 2.5e14))
    assert got.freq == pytest.approx(freqs, rel=1e-7) and got.q == pytest.approx(1e4, rel=1e-2)
    assert np.abs(got.amplitude) == pytest.approx(1, rel=1e-3)


@pytest.mark.parametrize("times, band, message", [
    (np.arange(100) * 1e-17, (1e14, 2e14), "too short"),
    (np.arange(4000) * 1e-15, (1e14, 9e14), "highest frequency"),
    (np.arange(4000.0) ** 1.1 * 1e-17, (1e14, 2e14), "evenly"),
    (np.arange(4) * 1e-17, (1e14, 2e14), "at least 8"),
])
def test_what_cannot_be_read(times, band, message):
    with pytest.raises(ValueError, match=message):
        resonance.find(times, np.ones(times.size), band)


def test_the_modes_of_a_closed_box(monkeypatch, tmp_path):
    """A flat box of 1.0 um x 0.8 um between conducting walls: every one of its modes up to 600 THz."""
    pytest.importorskip("xarray")
    from openem.nb import backend
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    a, b, pulse = 1.0, 0.8, em.GaussianPulse(freq0=4e14, fwidth=1.5e14)
    probes = [em.FieldTimeMonitor(name=f"at{i}", center=(x, y, 0), size=(0, 0, 0), fields=["Ez"], start=2e-14)
              for i, (x, y) in enumerate(((0.31, 0.17), (-0.23, 0.11)))]
    sim = em.Simulation(
        size=(a, b, 0), run_time=2e-13, shutoff=0, grid_spec=em.GridSpec.uniform(dl=0.02), monitors=probes,
        sources=[em.PointDipole(center=(-0.37, -0.27, 0), polarization="Ez", source_time=pulse)],
        boundary_spec=em.BoundarySpec(x=em.Boundary.pec(), y=em.Boundary.pec(), z=em.Boundary.periodic()))
    data = backend.run(sim, task_name="box", verbose=False)
    fields = [data[p.name].Ez for p in probes]
    got = resonance.find(fields[0].t.values, [e.values.ravel() for e in fields], (2e14, 6e14), weakest=1e-3)
    want = sorted(em.C_0 / 2 * np.hypot(m / a, n / b) for m in range(1, 9) for n in range(1, 9))
    want = [f for f in want if 2e14 < f < 6e14]
    assert got.freq == pytest.approx(want, rel=3e-3)
    assert np.all(np.abs(got.q) > 1e4)


def test_a_band_without_a_resonance_gives_none():
    """Strong resonances beside the band, in single precision: what rounding leaves in the band is not one."""
    t = 5e-14 + np.arange(7500) * 4.67e-17
    beside = sum(a * np.cos(2 * np.pi * f * t + 0.3) for f, a in ((2.3994e14, 1.0), (3.535e14, 1.8)))
    beside = (6e4 * beside).astype(np.float32)
    assert len(resonance.find(t, beside, (2.7e14, 3.3e14))) == 0
    weak = beside + np.float32(0.6 * np.cos(2 * np.pi * 3.1e14 * t))          # 1e-5 of the largest
    assert resonance.find(t, weak, (2.7e14, 3.3e14)).freq == pytest.approx([3.1e14], rel=1e-5)
