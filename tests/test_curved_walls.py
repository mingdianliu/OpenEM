# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The averaging at curved walls against an exact solution: a resonance of a ring in two dimensions,
which is a zero of a determinant of Bessel functions."""

import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

from scipy.special import h1vp, hankel1, jv, jvp, yv, yvp                                    # noqa: E402
from tidy3d.plugins.resonance import ResonanceFinder                                         # noqa: E402

INDEX, INNER, OUTER, ORDER = 3.0, 0.9, 1.3, 9          # the ring (um) in air, and its waves around the circle
LAMBDA = 1.7222726                                     # um; the quality factor is 31,000
DL = 0.05                                              # 11.5 cells per wavelength in the ring


def determinant(k):
    """Zero where a wave with Hz ~ exp(i ORDER phi) fits both walls: Hz and its slope over eps go on there."""
    m, q, w = ORDER, INDEX * k, 1 / INDEX ** 2
    a, b = INNER, OUTER
    rows = np.array([
        [jv(m, k * a), -jv(m, q * a), -yv(m, q * a), 0],
        [k * jvp(m, k * a), -w * q * jvp(m, q * a), -w * q * yvp(m, q * a), 0],
        [0, jv(m, q * b), yv(m, q * b), -hankel1(m, k * b)],
        [0, w * q * jvp(m, q * b), w * q * yvp(m, q * b), -k * h1vp(m, k * b)]], dtype=complex)
    return np.linalg.det(rows / np.abs(rows).max(axis=0))


def resonance(structures):
    """Wavelength (um) of the same resonance on the grid."""
    from openem.nb import backend
    f0, period = td.C_0 / LAMBDA, LAMBDA / td.C_0
    pulse = td.GaussianPulse(freq0=f0, fwidth=f0 / 20)
    angles = 2 * np.pi * np.arange(2 * ORDER) / (2 * ORDER)                   # where the wave has its extrema
    sim = td.Simulation(
        size=(4, 4, 0), grid_spec=td.GridSpec.uniform(dl=DL), structures=structures, run_time=140 * period,
        shutoff=0, boundary_spec=td.BoundarySpec(x=td.Boundary.pml(), y=td.Boundary.pml(),
                                                 z=td.Boundary.periodic()),
        sources=[td.PointDipole(center=(1.1 * np.cos(p), 1.1 * np.sin(p), 0), polarization="Hz",
                                source_time=pulse.updated_copy(phase=np.pi * (i % 2)))
                 for i, p in enumerate(angles)],
        monitors=[td.FieldTimeMonitor(center=(-1.1, 0.02, 0), size=(0, 0, 0), fields=["Hz"], name="t",
                                      start=50 * period)])
    signal = backend.openem_run(sim, verbose=False)["t"]
    found = ResonanceFinder(freq_window=(0.93 * f0, 1.07 * f0), init_num_freqs=40).run(signals=[signal])
    found = found.to_dataframe()
    found = found[(found.index > 0) & (found.Q > 1000)]
    return td.C_0 / found.index.values[np.argmax(found.amplitude.values)]


def test_a_sampled_ring_has_the_resonance_of_two_discs(monkeypatch, tmp_path):
    """The ring as the difference of two cylinders, which is sampled, and as a disc with a disc of air on top,
    which is not: one ring, one resonance. The distance to the exact one is the sum of two errors of opposite
    sign: for cells of 0.02 to 0.05 um it is -150 nm h + 5300 nm h^2 (h in um). The second part is the slower
    wave on the grid; the first is likely the averaging, which leaves out the cross terms of the tensor where
    a wall is slanting. Where the two cancel, the result is good by chance."""
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    k = 2 * np.pi / LAMBDA
    assert abs(determinant(k)) < 1e-2 * abs(determinant(1.01 * k))
    outer, inner = (td.Cylinder(center=(0, 0, 0), axis=2, radius=r, length=1) for r in (OUTER, INNER))
    glass = td.Medium(permittivity=INDEX ** 2)
    sampled = resonance([td.Structure(geometry=outer - inner, medium=glass)])
    exact = resonance([td.Structure(geometry=outer, medium=glass),
                       td.Structure(geometry=inner, medium=td.Medium())])
    assert abs(exact - LAMBDA) < 0.007
    assert abs(sampled - LAMBDA) < 0.008 and abs(sampled - exact) < 0.002, (sampled, exact)
