# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The kernels that need a switch, a large monitor, a large domain or an unusual kind of scene. Each test
makes the solver launch the kernels it names, which is checked, and compares the fields with those of the
numpy solver or, where that would take too long or does not know the kind of scene, with those of the same
scene on the kernels for the general case."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from openem import em

pytest.importorskip("cupy")

from openem import cpu_solver, solver  # noqa: E402
from openem import scene as scene_mod  # noqa: E402
from openem.device import PROF, Kernels  # noqa: E402

F0, DL = 2e14, 0.05
E, H = ("Ex", "Ey", "Ez"), ("Hx", "Hy", "Hz")
PML, ABSORBER, WALL = em.PML(num_layers=6), em.Absorber(num_layers=8), em.PECBoundary()
GLASS = em.Medium(permittivity=2.2, conductivity=0.01)
ONE_POLE = em.Lorentz(eps_inf=1.5, coeffs=[(1.1, 1.5 * F0, 0.05 * F0)])
TWO_POLES = em.Lorentz(eps_inf=2.0, coeffs=[(1.1, 1.5 * F0, 0.05 * F0), (0.6, 3 * F0, 0.1 * F0)])

ROUNDING = 5e-6                     # of the largest value; the runs below differ by 7e-7 at most


@pytest.fixture(scope="module")
def kernels():
    return Kernels()


def _scene(cells, side, low=GLASS, high=GLASS, around=None, current="Ex", monitors=()):
    """A sheet of current near the lowest corner of the domain, beside a block of the medium ``low`` in the
    corner and through one of ``high`` that stands on the lower end of z and runs through the layers there;
    ``cells`` are those between the layers, ``around`` is the medium of the rest."""
    corner = np.array(cells) * -DL / 2
    x, y, z = corner
    blocks = [(low, corner + 2.3 * DL, corner + 6 * DL),
              (high, (x + 7.6 * DL, y + 7.6 * DL, -99), (0.3, 0.2, z + 12 * DL))]
    sim = em.Simulation(
        size=tuple(np.array(cells) * DL), run_time=1e-12, grid_spec=em.GridSpec.uniform(dl=DL),
        medium=around or em.Medium(), boundary_spec=em.BoundarySpec.all_sides(side), monitors=list(monitors),
        structures=[em.Structure(geometry=em.Box.from_bounds(tuple(lo), tuple(hi)), medium=medium)
                    for medium, lo, hi in blocks],
        sources=[em.UniformCurrentSource(center=(x + 9 * DL, y + 8 * DL, z + 7 * DL),
                                         size=(11 * DL, 9 * DL, 0), polarization=current,
                                         source_time=em.GaussianPulse(freq0=F0, fwidth=F0 / 4, offset=2.5))])
    return scene_mod.from_simulation(sim)


def _run(sc, kernels, monkeypatch, steps, **switches):
    """The result on the GPU with these ``OPENEM_`` switches, and the kernels launched for it."""
    with monkeypatch.context() as patch:
        for name, value in switches.items():
            patch.setenv("OPENEM_" + name, str(value))
        PROF.arm(1)
        try:
            out = solver.run(sc, num_steps=steps, use_shutoff=False, kernels=kernels, verbose=False,
                             return_fields=True)
            return out, set(PROF.calls)
        finally:
            PROF.arm(0)


def _on_the_cpu(sc, steps):
    return cpu_solver.run(sc, num_steps=steps, use_shutoff=False, verbose=False, return_fields=True)


def _off(pairs) -> float:
    """The largest difference between two arrays over the largest value of the second."""
    assert all(np.abs(y).max() > 0 for _, y in pairs)
    return max(float(np.abs(x - y).max() / np.abs(y).max()) for x, y in pairs)


def _fields_off(a, b) -> float:
    """E and H of two runs at their last step."""
    return _off([[np.stack([np.asarray(run.fields[c]) for c in family]) for run in (a, b)]
                 for family in (E, H)])


def _monitors_off(a, b) -> float:
    """E and H of two runs in each monitor, summed up over time at its frequencies. Of a surface for the
    far field only the components along it are kept."""
    pairs = []
    for name, x in a.field_phasors.items():
        normal = "xyz".find(name.partition("__n2f_")[2][:1] or "-")
        for family in (range(0, 3), range(3, 6)):
            along = [c for c in family if c % 3 != normal]
            pairs.append((x[along], b.field_phasors[name][along]))
    for name, x in a.phasors.items():
        pairs += [(x.data[some], b.phasors[name].data[some]) for some in (slice(0, 2), slice(2, 4))]
    return _off(pairs)


@pytest.mark.parametrize("side, layers", [(PML, 8), (PML, 5), (WALL, 8)])
def test_h_and_e_in_one_launch(side, layers, kernels, monkeypatch):
    sc = _scene((24, 21, 42), side)
    fused, seen = _run(sc, kernels, monkeypatch, 100, HE_FUSE=1, HE_NI=layers)
    assert {"update_he_fused", "update_e_lut_edge"} <= seen and "update_h" not in seen
    plain, seen = _run(sc, kernels, monkeypatch, 100)
    assert "update_he_fused" not in seen and _fields_off(fused, plain) < ROUNDING
    assert _fields_off(fused, _on_the_cpu(sc, 100)) < ROUNDING


def _in_two_passes(monkeypatch):
    """Lets the solver step the poles before and after the curl, in two launches instead of one."""
    plan = solver._plan_dispersion

    def planned(P):
        plan(P)
        P.disp_fused = P.disp_fused_dec = P.absorb_e_fold = False

    monkeypatch.setattr(solver, "_plan_dispersion", planned)


def _e_decays_too(sc):
    """The scene with layers in which E is multiplied by the factors of H as well, as scenes saved by
    earlier versions have them."""
    return dataclasses.replace(sc, absorbers=[dataclasses.replace(s, magnetic=False) for s in sc.absorbers])


@pytest.mark.parametrize("name, medium, everywhere, switches", [
    ("dispersion_step_dec", ONE_POLE, False, {}),
    ("dispersion_step_dec", TWO_POLES, False, {"DISP_P2": 0}),
    ("dispersion_step_dec_p2", TWO_POLES, False, {}),
    ("dispersion_step_dec_we", ONE_POLE, True, {}),
    ("dispersion_step_dec_we_p2", TWO_POLES, True, {}),
])
def test_poles_in_layers_where_e_decays(name, medium, everywhere, switches, kernels, monkeypatch):
    media = dict(low=medium, around=medium) if everywhere else {}
    sc = _e_decays_too(_scene((24, 21, 42), ABSORBER, high=medium, **media))
    fast, seen = _run(sc, kernels, monkeypatch, 100, **switches)
    assert name in seen
    _in_two_passes(monkeypatch)
    plain, seen = _run(sc, kernels, monkeypatch, 100)
    assert "dispersion_post" in seen and not any(n.startswith("dispersion_step") for n in seen)
    assert _fields_off(fast, plain) < ROUNDING


LEAN = {"update_e_ade_lean", "update_e_lut_shell"}
LEAN_H = {"update_h_lean", "update_h_shell"}


@pytest.mark.parametrize("names, side, medium, e_decays, current", [
    (LEAN | LEAN_H | {"dispersion_step"}, PML, TWO_POLES, False, "Ex"),
    (LEAN | LEAN_H, WALL, GLASS, False, "Ez"),
    (LEAN | {"update_h_absorb", "dispersion_step_dec"}, ABSORBER, ONE_POLE, True, "Ey"),
    (LEAN | LEAN_H | {"dispersion_step"}, ABSORBER, ONE_POLE, False, "Hy"),
], ids=["pml", "walls", "both decay", "absorber"])
def test_the_inside_apart_from_the_shell(names, side, medium, e_decays, current, kernels, monkeypatch):
    """The split needs 8 million cells. The current flows near a corner, so that the wave is in the layers and
    in the inside after a few steps."""
    sc = _scene((190, 190, 234), side, high=medium, current=current)
    sc = _e_decays_too(sc) if e_decays else sc
    split, seen = _run(sc, kernels, monkeypatch, 70, LEAN=1)
    assert names <= seen
    _in_two_passes(monkeypatch)
    plain, seen = _run(sc, kernels, monkeypatch, 70)
    assert not seen & (LEAN | LEAN_H)
    assert _fields_off(split, plain) < ROUNDING


FREQS = np.linspace(0.8 * F0, 1.2 * F0, 19)
SMALL = dict(DFT_BATCH_MIN=1, DFT_SM_NF=1, DFT_SM_PTS=0)


@pytest.mark.parametrize("name, monitor, switches", [
    ("dft_flush_box_sm2", em.FieldMonitor(size=(0.5, 0.45, 0.7), freqs=FREQS, name="m"), SMALL),
    ("dft_flush_box", em.FieldMonitor(size=(0.5, 0.45, 0.7), freqs=FREQS, name="m"), SMALL | {"DFT_SM2": 0}),
    ("dft_flush_plane", em.FluxMonitor(size=(0, 9, 9), freqs=FREQS, name="m"), SMALL),
    ("dft_flush_plane", em.FluxMonitor(size=(9, 0, 9), freqs=FREQS, name="m"), SMALL),
    ("dft_flush_plane", em.FluxMonitor(size=(9, 9, 0), freqs=FREQS, name="m"), SMALL),
    ("dft_flush_box_pf_sub", em.FieldProjectionAngleMonitor(
        size=(0.5, 0.45, 0.7), freqs=FREQS, theta=[0], phi=[0], name="m"), SMALL),
])
def test_monitors_summed_up_in_batches(name, monitor, switches, kernels, monkeypatch):
    """100 steps: three batches of 32 and the rest."""
    sc = _scene((24, 21, 42), PML, monitors=[monitor])
    batched, seen = _run(sc, kernels, monkeypatch, 100, **switches)
    assert name in seen and ("dft_snap_box_sub" in seen) == name.endswith("_sub")
    assert _monitors_off(batched, _on_the_cpu(sc, 100)) < ROUNDING


def test_large_monitors_without_a_switch(kernels, monkeypatch):
    """The sizes at which the solver takes these kernels by itself, against a sum in every step."""
    plane = dict(freqs=FREQS, size=(99, 99, 0))
    sc = _scene((256, 256, 8), PML, monitors=[
        em.FieldMonitor(name="field", **plane), em.FluxMonitor(name="flux", **plane),
        em.FieldProjectionAngleMonitor(name="far", theta=[0], phi=[0], **plane)])
    batched, seen = _run(sc, kernels, monkeypatch, 100)
    assert {"dft_flush_box_sm2", "dft_flush_plane", "dft_snap_box_sub", "dft_flush_box_pf_sub"} <= seen
    every_step, seen = _run(sc, kernels, monkeypatch, 100, DFT_BATCH=0)
    assert not any(n.startswith(("dft_flush", "dft_snap")) for n in seen)
    assert _monitors_off(batched, every_step) < ROUNDING
