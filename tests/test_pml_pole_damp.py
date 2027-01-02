# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
# -*- coding: utf-8 -*-
"""Depth-graded damping of ADE poles inside a psi-PML band (boundaries.PML_POLE_DAMP).

Without it a wave guided along the layer grows slowly in a long run. All poles of a cell are moved to
the left by the same distance, which grows as step cubed with depth, so that the medium of the layer
is the medium outside it at a slightly complex frequency and hardly reflects.

The criteria:
1. pole entries inside the band have a strictly smaller |A|, i.e. more decay, while entries outside
   it are bitwise unchanged;
2. Dispersion.g stays consistent with 2*sum Re(B) for the entries that changed;
3. a non-dispersive scene is unchanged, and dispersion shrunk into the domain center is bitwise
   unchanged;
4. setting the environment variable to 0 restores the old behaviour bitwise;
5. an Absorber face does not count as a psi-PML band, so swapping in an Absorber leaves the same
   scene bitwise unchanged;
6. the conductivity of free carriers moves with their pole; in a metal nothing moves, and the waves on
   its surface and on a thin film leave through the layers;
7. the layer keeps the permittivity of the medium, also where strong poles nearly cancel, and
   reflects next to nothing.

CPU only; no GPU needed.
"""
from __future__ import annotations

import os
import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

import openem
from openem import cpml
from openem.scene import boundaries, from_simulation
from openem.scene._util import E_KEYS

FREQ0 = 2e14
LORENTZ = td.Lorentz(eps_inf=2.0, coeffs=[(1.5, 5e14, 0.0)])


def _sim(slab_medium, slab_z=(0.35, 2.0), zb=None):
    if zb is None:
        zb = td.Boundary.pml(num_layers=12)
    return td.Simulation(
        size=(0.1, 0.1, 1.2), grid_spec=td.GridSpec.uniform(dl=0.025),
        subpixel=False,
        structures=[td.Structure(
            geometry=td.Box.from_bounds(
                (-td.inf, -td.inf, slab_z[0]), (td.inf, td.inf, slab_z[1])),
            medium=slab_medium)],
        sources=[td.PlaneWave(
            center=(0, 0, -0.4), size=(td.inf, td.inf, 0), direction="+",
            source_time=td.GaussianPulse(freq0=FREQ0, fwidth=0.2 * FREQ0))],
        monitors=[td.FluxMonitor(center=(0, 0, 0.0), size=(td.inf, td.inf, 0),
                                 freqs=[FREQ0], name="T")],
        run_time=2e-13,
        boundary_spec=td.BoundarySpec(
            x=td.Boundary.periodic(), y=td.Boundary.periodic(), z=zb))


def _band_mask(sc, disp):
    """Whether an entry falls inside the z-axis PML band; in these scenes only z has a PML."""
    nz = sc.shape[2]
    k = disp.cell.astype(np.int64) % nz
    nlo = sc.pml[(2, "lo")].num_layers if (2, "lo") in sc.pml else 0
    nhi = sc.pml[(2, "hi")].num_layers if (2, "hi") in sc.pml else 0
    return (k < nlo) | (k >= nz - nhi)


def _undamped():
    """A reference Dispersion table without damping, with every other mechanism untouched."""
    old = os.environ.get("OPENEM_PML_POLE_DAMP")
    os.environ["OPENEM_PML_POLE_DAMP"] = "0"
    try:
        return from_simulation(_sim(LORENTZ))
    finally:
        if old is None:
            del os.environ["OPENEM_PML_POLE_DAMP"]
        else:
            os.environ["OPENEM_PML_POLE_DAMP"] = old


def test_band_poles_damped_out_of_band_untouched():
    sc = from_simulation(_sim(LORENTZ))
    sc0 = _undamped()
    d, d0 = sc.dispersion, sc0.dispersion
    assert d is not None and d.n_entry > 0
    inb = _band_mask(sc, d)
    assert inb.any() and (~inb).any()
    counts = np.diff(d.pole_ofs).astype(np.int64)
    inb_p = np.repeat(inb, counts)
    # Outside the band, bitwise unchanged
    assert np.array_equal(d.am1[~inb_p], d0.am1[~inb_p])
    assert np.array_equal(d.b[~inb_p], d0.b[~inb_p])
    assert np.array_equal(d.g[~inb], d0.g[~inb])
    # Inside the band, in layers of non-zero depth, |A| is strictly smaller; at the interface layer
    # the profile depth can be small but is non-zero
    changed = d.am1 != d0.am1
    assert changed.any(), "the poles inside the band must actually have changed"
    A, A0 = d.am1 + 1.0, d0.am1 + 1.0
    assert np.all(np.abs(A[changed]) < np.abs(A0[changed]))


def test_g_consistent_with_b():
    sc = from_simulation(_sim(LORENTZ))
    d = sc.dispersion
    counts = np.diff(d.pole_ofs).astype(np.int64)
    seg = np.add.reduceat(2.0 * d.b.real, d.pole_ofs[:-1])
    seg = np.where(counts > 0, seg, 0.0)
    np.testing.assert_allclose(d.g, seg, rtol=0, atol=1e-12)


def test_nondispersive_unchanged():
    sc = from_simulation(_sim(td.Medium(permittivity=2.0)))
    assert sc.dispersion is None


def test_center_confined_bitwise_unchanged():
    sim = _sim(LORENTZ, slab_z=(-0.2, 0.2))
    sc = from_simulation(sim)
    os.environ["OPENEM_PML_POLE_DAMP"] = "0"
    try:
        sc0 = from_simulation(sim)
    finally:
        del os.environ["OPENEM_PML_POLE_DAMP"]
    d, d0 = sc.dispersion, sc0.dispersion
    assert d.n_entry > 0
    assert np.array_equal(d.am1, d0.am1)
    assert np.array_equal(d.b, d0.b)
    assert np.array_equal(d.g, d0.g)


def test_env_zero_restores_old(monkeypatch):
    monkeypatch.setenv("OPENEM_PML_POLE_DAMP", "0")
    sc = from_simulation(_sim(LORENTZ))
    d = sc.dispersion
    monkeypatch.delenv("OPENEM_PML_POLE_DAMP")
    sc1 = from_simulation(_sim(LORENTZ))
    d1 = sc1.dispersion
    assert not np.array_equal(d.am1, d1.am1), "switched off and the default must actually differ"


def test_absorber_face_not_counted():
    """Swapping both z ends for an Absorber leaves no psi-PML face, so the result is bitwise identical
    to the damping switched off.
    """
    zb = td.Boundary(minus=td.Absorber(num_layers=12),
                     plus=td.Absorber(num_layers=12))
    sim = _sim(LORENTZ, zb=zb)
    sc = from_simulation(sim)
    os.environ["OPENEM_PML_POLE_DAMP"] = "0"
    try:
        sc0 = from_simulation(sim)
    finally:
        del os.environ["OPENEM_PML_POLE_DAMP"]
    assert np.array_equal(sc.dispersion.am1, sc0.dispersion.am1)
    assert np.array_equal(sc.dispersion.b, sc0.dispersion.b)


def test_the_layer_keeps_the_permittivity():
    """Two strong poles that nearly cancel, as fits often have: 40 and -39.9 beside each other."""
    w0 = 2 * np.pi * FREQ0
    poles = [((-0.01 + 1j * at) * w0, 0.5j * strength * at * w0) for at, strength in ((3.0, 40.0), (3.9, -39.9))]
    medium = td.PoleResidue(eps_inf=6.0, poles=poles)
    sc = from_simulation(_sim(medium))
    d = sc.dispersion
    z = np.exp(-1j * w0 * sc.dt)
    A, B = d.am1 + 1.0, d.b
    chi = np.add.reduceat(B * (1 + z) / (z - A) + np.conj(B) * (1 + z) / (z - np.conj(A)), d.pole_ofs[:-1])
    band = _band_mask(sc, d)
    outside, inside = chi[~band], chi[band]
    assert np.ptp(outside.real) < 1e-9
    off = np.abs(inside - outside[0]).max()
    print("permittivity in the layer off by", off, "of", abs(6.0 + outside[0]))
    assert 0.0 < off < 0.2 * abs(6.0 + outside[0])


METALS = {"metal": (td.Drude(eps_inf=5.0, coeffs=[(2.1e15, 2e13)]), True),
          "transparent": (td.Drude(eps_inf=5.0, coeffs=[(1.0e14, 2e13)]), False),
          "line": (td.Lorentz(eps_inf=2.1, coeffs=[(1.0, 1.9e14, 1e12)]), False)}


@pytest.mark.parametrize("name", METALS)
def test_the_medium_in_the_layer_is_the_medium_at_the_moved_frequency(name):
    """Free carriers are held as a conductivity and a pole that nearly cancel; in the layer both move. With
    the pole alone moved the square of the plasma frequency would be twice as large there. In a metal
    nothing moves, but a resonance just below the source, which makes the permittivity negative too, does."""
    medium, metal = METALS[name]
    assert (medium.eps_model(FREQ0).real < 0) == (name != "transparent")
    sim = _sim(medium)
    sc = from_simulation(sim)
    d, damping = sc.dispersion, boundaries.pole_damping(sim, sc.grid)
    at = [sc.__dict__.get("sigma_" + E_KEYS[c]) for c in range(3)]
    sigma = np.array([0.0 if at[c] is None else at[c].reshape(-1)[k] for c, k in zip(d.comp, d.cell)])
    z = np.exp(2j * np.pi * FREQ0 * sc.dt)
    s = 2 / sc.dt * (z - 1) / (z + 1)                          # j omega as the trapezoidal rule has it
    A, B = d.am1 + 1.0, d.b
    chi = np.add.reduceat(B * (z + 1) / (z - A) + np.conj(B) * (z + 1) / (z - np.conj(A)), d.pole_ofs[:-1])
    chi = chi + sigma / (cpml.EPSILON_0 * s)
    inside = _band_mask(sc, d)
    assert inside.any()
    moved = s + (0.0 if metal else damping.shift[damping.level[d.cell]])
    np.testing.assert_allclose(chi + medium.eps_inf, _permittivity(medium, moved), rtol=1e-8)
    if name != "line":
        assert (sigma[~inside] > 0).all() and ((sigma[inside] > 0) == metal).all()


def _permittivity(medium, s):
    """That of a Drude or a Lorentz medium at the complex frequency ``s``, rad/s."""
    ((a, f, g),) = medium.coeffs if isinstance(medium, td.Lorentz) else ((1.0, *medium.coeffs[0]),)
    w, g = 2 * np.pi * f, 2 * np.pi * g
    if isinstance(medium, td.Lorentz):
        return medium.eps_inf + a * w ** 2 / (w ** 2 + 2 * g * s + s ** 2)
    return medium.eps_inf + w ** 2 / (s * (s + g))


def _rest(sim, engine, monkeypatch, tmp_path) -> float:
    """What is left of Ez in the last tenth of a run, over its peak."""
    if engine == "gpu":
        pytest.importorskip("cupy")
    monkeypatch.setenv("OPENEM_ENGINE", engine)
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))
    field = np.abs(openem.run(sim)["at"].Ez.values.ravel())
    return field[-field.size // 10:].max() / field.max()


@pytest.mark.parametrize("engine", ["cpu", "gpu"])
def test_the_wave_on_a_metal_leaves_through_the_layers(engine, monkeypatch, tmp_path):
    """The wave on a surface of silver, 40 cells to a wavelength. Where the metal in the layers was another
    one than outside, with the double of its plasma frequency squared, the field grew without limit."""
    f0 = td.C_0 / 0.4
    metal = td.Drude(eps_inf=1.0, coeffs=[(f0 * np.sqrt(5.42), 0.039 * f0)])
    sides = td.Boundary.pml(num_layers=12)
    sim = td.Simulation(
        size=(0.6, 0, 1.2), grid_spec=td.GridSpec.uniform(dl=0.01), run_time=3e-13, shutoff=0,
        boundary_spec=td.BoundarySpec(x=sides, y=td.Boundary.periodic(), z=sides),
        structures=[td.Structure(geometry=td.Box.from_bounds((-td.inf, -td.inf, -5), (td.inf, td.inf, 0)),
                                 medium=metal)],
        sources=[td.PointDipole(center=(-0.1, 0, 0.02), polarization="Ez",
                                source_time=td.GaussianPulse(freq0=f0, fwidth=f0 / 5))],
        monitors=[td.FieldTimeMonitor(center=(0.2, 0, 0.02), size=(0, 0, 0), name="at", fields=["Ez"])])
    assert _rest(sim, engine, monkeypatch, tmp_path) < 1e-4


def test_the_wave_on_a_thin_film_leaves_through_the_layers(monkeypatch, tmp_path):
    """A film of 12 nm between two thin dielectrics. Its waves carry their energy against their phase: in the
    layers it swells a thousandfold and then leaves. A run is refused for that, so the check is off here.
    With a shift of the poles in the layers the field grew without end, e-fold every 480 steps."""
    monkeypatch.setenv("OPENEM_NB_ALLOW_NONFINITE", "1")
    f0 = td.C_0 / 0.29
    metal = td.Drude(eps_inf=1.0, coeffs=[(3.53 * f0, 0.128 * f0)])
    sim = td.Simulation(
        size=(0.82, 0, 0.12), run_time=12_000 * 3.07e-18, shutoff=0,
        grid_spec=td.GridSpec(grid_x=td.UniformGrid(dl=2.74e-3), grid_y=td.UniformGrid(dl=2.74e-3),
                              grid_z=td.UniformGrid(dl=1e-3)),
        boundary_spec=td.BoundarySpec(x=td.Boundary.pml(num_layers=12), y=td.Boundary.periodic(),
                                      z=td.Boundary.pec()),
        structures=[td.Structure(geometry=td.Box(size=(td.inf, td.inf, high)), medium=medium)
                    for high, medium in ((0.02, td.Medium(permittivity=4.0)), (0.012, metal))],
        sources=[td.PointDipole(center=(-0.1, 0, 0.01), polarization="Ez",
                                source_time=td.GaussianPulse(freq0=f0, fwidth=f0))],
        monitors=[td.FieldTimeMonitor(center=(0.2, 0, 0.007), size=(0, 0, 0), name="at", fields=["Ez"])])
    assert _rest(sim, "gpu", monkeypatch, tmp_path) < 0.1


@pytest.mark.parametrize("name", ["silicon", "resonance"])
def test_the_layer_does_not_reflect(name, monkeypatch, tmp_path):
    """A plane wave in a uniform medium, 12 layers: what comes back, as a share of the power."""
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))
    f0, dl, medium = {
        "silicon": (td.C_0 / 1.5, 0.0114, td.material_library["cSi"]["Li1993_293K"]),
        "resonance": (460e12, 0.0143, td.Lorentz(eps_inf=1.0, coeffs=[(1.5, 2600e12, 1e12)]))}[name]
    freqs = f0 * np.array([0.8, 1.0, 1.25])
    sim = td.Simulation(
        size=(0, 0, 1.5), medium=medium, run_time=1e-13, shutoff=1e-8, grid_spec=td.GridSpec.uniform(dl=dl),
        boundary_spec=td.BoundarySpec(x=td.Boundary.periodic(), y=td.Boundary.periodic(),
                                      z=td.Boundary.pml(num_layers=12)),
        sources=[td.PlaneWave(center=(0, 0, -0.404), size=(td.inf, td.inf, 0), direction="+",
                              source_time=td.GaussianPulse(freq0=f0, fwidth=0.35 * f0))],
        monitors=[td.FluxMonitor(center=(0, 0, -0.6), size=(td.inf, td.inf, 0), freqs=freqs, name="back")])
    back = np.abs(openem.run(sim)["back"].flux.values)
    print("reflected", name, back)
    assert back.max() < 6e-7
