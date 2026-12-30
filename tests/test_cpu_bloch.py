# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The numpy solver with a phase shift between the cells of a periodic axis (complex fields).

Two statements that hold for the discrete equations themselves, so they are checked to rounding
and need no reference solver:

- complex fields without a phase shift are the real run driven by the real part of the source,
  plus ``i`` times the real run driven by its imaginary part;
- N cells in a row with plain periodic ends, driven in the first cell only, hold in cell ``m``
  the mean over ``q`` of the one-cell runs with a phase shift of ``q/N`` turns, each times
  ``exp(2 pi i q m / N)``.

Both are run on a cell with uneven mesh lines, loss, perfect conductors, a dispersive medium and
lossy conductor faces, so every term of the step is exercised with complex values.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from openem import cpml, cpu_solver, wideband
from openem import flux as flux_mod
from openem.grid import Axis, Grid
from openem.model import (Dispersion, FieldMonitor, FieldTimeMonitor, FluxMonitor, ModeSource,
                          PointDipole, Scene, SurfaceLoss)
from openem.waveform import Waveform

from test_cpu_solver import C0, DL, _dt, _edges

F0, FWIDTH = 6e14, 3e14


def _wave(num_steps: int, dt: float, phase: float = 0.0) -> Waveform:
    """A pulse without a mean whose carrier has the phase ``phase``: the real run takes the real
    part of the complex samples, the complex run all of them."""
    n = np.arange(num_steps + 1, dtype=np.float64)
    sig = 1.0 / (2.0 * np.pi * FWIDTH)
    t0 = 5.0 * sig

    def g(t):
        env = np.exp(-0.5 * ((t - t0) / sig) ** 2)
        return env * np.sin(2 * np.pi * F0 * (t - t0)) * np.exp(1j * phase)

    a_int, a_half = g(n * dt), g((n + 0.5) * dt)
    return Waveform(amp_int=a_int.real.copy(), amp_half=a_half.real.copy(), amp_int_complex=a_int,
                    dt=dt, amp_half_complex=a_half)


def _poles(cells: np.ndarray, comp: int, dt: float) -> Dispersion:
    """Two damped resonances on the E component ``comp`` of the given cells: a pole ``q`` and a
    residue ``r`` each, ``dP/dt = q P + r E``, stepped as model.Dispersion says."""
    am1, b = [], []
    for w0, delta, strength in ((2 * np.pi * 7e14, 2 * np.pi * 4e13, 1.5),
                                (2 * np.pi * 4e14, 2 * np.pi * 2e13, 0.6)):
        w1 = np.sqrt(w0 ** 2 - delta ** 2)
        q, r = -delta - 1j * w1, 1j * strength * w0 ** 2 / (2 * w1)
        am1.append((1 + q * dt / 2) / (1 - q * dt / 2) - 1.0)
        b.append((r * dt / 2) / (1 - q * dt / 2))
    n = cells.size
    return Dispersion(comp=np.full(n, comp, np.int32), cell=cells.astype(np.int32),
                      pole_ofs=(2 * np.arange(n + 1)).astype(np.int32),
                      am1=np.tile(am1, n), b=np.tile(b, n),
                      g=np.full(n, 2.0 * float(np.sum(np.real(b)))))


#: The three ways a lossy conductor is stepped (model.SurfaceLoss): a decrement before the curl,
#: after the curl once a face is stiff, and with relaxation terms over a band.
FACES = ("plain", "stiff", "wide")


def _faces(kind: str, cells_h: np.ndarray, cells_e: np.ndarray, dt: float) -> SurfaceLoss:
    """Lossy conductor faces on the Hx of ``cells_h`` and edges of a rim on the Ey of
    ``cells_e`` (conducting cells), with losses large enough to show within a few hundred
    steps: ``a = sigma dt / (2 mu0)`` of a face and ``h = ohm eps0 / dt`` of an edge."""
    a = np.resize([4e-3, 9e-3, 0.5 if kind == "stiff" else 6e-3], cells_h.size)
    h = np.resize([2e-3, 5.0], cells_e.size)       # a metal edge, and one that hardly conducts
    terms = {}
    if kind == "wide":
        fit = wideband.inverse_root(0.5 * F0, 1.6 * F0)
        terms = dict(rates=fit.rates, weights=fit.weights, omega=2 * np.pi * F0)
    return SurfaceLoss(
        comp=np.zeros(cells_h.size, np.int32), cell=cells_h.astype(np.int64),
        sigma=a * 2.0 * cpml.MU_0 / dt, edge_comp=np.ones(cells_e.size, np.int32),
        edge_cell=cells_e.astype(np.int64), edge_ohm=h * dt / cpml.EPSILON_0, **terms)


def _cell(copies: int = 1, shift: float = 0.0, steps: int = 300, phase: float = 0.0,
          seed: int = 5, poles: bool = True, faces: str = "") -> Scene:
    """``copies`` equal cells in a row along x (periodic, with ``shift`` turns of phase from one
    end to the other), conducting walls in y, absorbers in z; the sources stand in the first
    cell. Every cell holds the same uneven mesh, permittivity, conductivity, conducting edges
    and, when asked, a dispersive patch and lossy conductor faces (one of :data:`FACES`)."""
    rng = np.random.default_rng(seed)
    one = (6, 7, 16)
    ex1, ey, ez = _edges(one[0], rng), _edges(one[1], rng), _edges(one[2])
    period = ex1[-1]
    ex = np.concatenate([ex1[:-1] + m * period for m in range(copies)] + [[copies * period]])
    shape = (one[0] * copies, one[1], one[2])
    grid = Grid(Axis(ex, "Periodic", "Periodic"), Axis(ey, "PECBoundary", "PECBoundary"),
                Axis(ez, "PML", "PML"))
    dt = _dt([ex1, ey, ez])
    pml = {(2, s): cpml.build(cpml.PMLParams(num_layers=5), DL, s, dt) for s in ("lo", "hi")}
    eps1 = rng.uniform(1.0, 3.0, one)
    sig1 = rng.uniform(0.0, 400.0, one)
    tile = lambda a: np.tile(a, (copies, 1, 1))                       # noqa: E731
    pec1 = np.array([(2, 3, 7), (3, 3, 7), (4, 2, 9)])
    pec = np.concatenate([np.ravel_multi_index((pec1 + [m * one[0], 0, 0]).T, shape)
                          for m in range(copies)])
    wf = _wave(steps, dt, phase)
    dips = [PointDipole(component=1, indices=np.array([[1, 3, 8], [2, 3, 8]]),
                        coef=np.array([1.0, 0.4]) / DL ** 3, waveform=wf, magnetic=False),
            PointDipole(component=0, indices=np.array([[4, 4, 6]]),
                        coef=np.array([250.0]) / DL ** 3, waveform=wf, magnetic=True)]
    freqs = np.array([0.8, 1.0, 1.3]) * F0
    extra = {}
    if poles:
        d1 = np.array([(0, 5, 10), (1, 5, 10), (5, 1, 5)])
        cells = np.concatenate([np.ravel_multi_index((d1 + [m * one[0], 0, 0]).T, shape)
                                for m in range(copies)])
        extra["dispersion"] = _poles(cells, 2, dt)
    if faces:
        def every(points):
            return np.concatenate([np.ravel_multi_index((np.array(points) + [m * one[0], 0, 0]).T,
                                                        shape) for m in range(copies)])
        # the faces next to the conducting edges, and two of those edges as the rim
        extra["surface_loss"] = _faces(faces, every([(2, 3, 6), (3, 3, 7), (4, 2, 8)]),
                                       every([(2, 3, 7), (4, 2, 9)]), dt)
    return Scene(
        grid=grid, dt=dt, num_time_steps=steps, shutoff=0.0, eps_ex=tile(eps1), eps_ey=tile(eps1),
        eps_ez=tile(eps1), sigma_ex=tile(sig1), sigma_ey=tile(sig1), sigma_ez=tile(sig1),
        pec_ey=pec, pml=pml, dipoles=dips, bloch_k=(shift, 0.0, 0.0),
        field_monitors=[FieldMonitor(name="box", freqs=freqs, origin=(0, 1, 5),
                                     box=(shape[0], 4, 3))],
        flux_monitors=[FluxMonitor(name="plane", axis=2, plane_index=11, normal_dir=1, freqs=freqs,
                                   source_spectrum=np.ones(3, np.complex128))],
        field_time_monitors=[FieldTimeMonitor(
            name="t", comps=(0, 1, 2, 3, 4, 5), origin=(0, 2, 6), box=(shape[0], 3, 2),
            step_begin=0, step_end=steps + 1, interval=1, num_slots=steps + 1)], **extra)


def _close(a, b, tol: float, what: str) -> None:
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, (what, a.shape, b.shape)
    scale = np.linalg.norm(a)
    assert scale > 0, what
    assert np.linalg.norm(a - b) < tol * scale, (what, np.linalg.norm(a - b) / scale)


def _all(res) -> dict:
    """Everything a run returns that depends on the fields, by name; arrays whose first cell
    axis is x come with that axis first."""
    out = {name: res.fields[name] for name in res.fields}
    out["box"] = np.moveaxis(res.field_phasors["box"], 2, 0)
    out["plane"] = np.moveaxis(res.phasors["plane"].data, 2, 0)
    out["t"] = np.moveaxis(res.time_samples["t"], 2, 0)
    return out


@pytest.mark.parametrize("faces", FACES)
def test_complex_fields_without_a_phase_shift_are_two_real_runs(faces):
    """Forcing complex fields changes nothing: the real part is the real run, the imaginary part
    the real run of the source a quarter period later. The poles of the dispersive patch and the
    terms of the lossy faces keep a state for each part, and this is where a mix-up of the two
    would show."""
    steps, phase = 300, 0.7
    run = dict(num_steps=steps, use_shutoff=False, verbose=False, return_fields=True)
    both = _all(cpu_solver.run(_cell(steps=steps, phase=phase, faces=faces), force_complex=True,
                               **run))
    re = _all(cpu_solver.run(_cell(steps=steps, phase=phase, faces=faces), **run))
    im = _all(cpu_solver.run(_cell(steps=steps, phase=phase - np.pi / 2, faces=faces), **run))
    for name in both:
        assert np.iscomplexobj(both[name]), name
        assert np.linalg.norm(im[name]) > 0.05 * np.linalg.norm(re[name]), name
        _close(re[name] + 1j * im[name], both[name], 1e-5, name)


@pytest.mark.parametrize("copies, faces", [(2, "plain"), (4, "wide"), (2, "stiff"), (4, "")])
def test_cells_in_a_row_are_the_mean_of_the_runs_of_one_cell_with_a_phase_shift(copies, faces):
    """``copies`` cells with plain periodic ends, driven in the first cell: its fields in cell
    ``m`` are the mean over ``q`` of the one-cell runs with ``q / copies`` turns of phase, times
    ``exp(2 pi i q m / copies)``. This fixes the sign of the phase at both wrapped differences
    and holds for every term of the step at once."""
    steps = 300
    run = dict(num_steps=steps, use_shutoff=False, verbose=False, return_fields=True)
    row = _all(cpu_solver.run(_cell(copies=copies, steps=steps, faces=faces), **run))
    one = [_all(cpu_solver.run(_cell(shift=q / copies, steps=steps, faces=faces), **run))
           for q in range(copies)]
    assert not np.iscomplexobj(one[0]["Ex"]) and np.iscomplexobj(one[1]["Ex"])
    n = one[0]["Ex"].shape[0]
    for name in row:
        for m in range(copies):
            mean = sum(one[q][name] * np.exp(2j * np.pi * q * m / copies)
                       for q in range(copies)) / copies
            _close(row[name][m * n:(m + 1) * n], mean, 2e-5, f"{name}, cell {m}")
        # the cells differ: a wrong sign of the phase would swap cell 1 and the last one
        if copies > 2:
            a, b = row[name][n:2 * n], row[name][(copies - 1) * n:]
            assert np.linalg.norm(a - b) > 0.05 * np.linalg.norm(a), name


def test_a_plane_wave_at_normal_incidence_is_refused_with_a_phase_shift():
    """The same wave in every cell cannot go with a phase from cell to cell."""
    from openem.model import PlaneWaveSource
    sc = _cell(shift=0.2, steps=40, poles=False)
    wave = PlaneWaveSource(axis=2, plane_index=4, direction=1, pol_axis=0,
                           waveform=_wave(40, sc.dt), angle_theta=0.0, num_freqs=1,
                           ex_inc=np.zeros(41), hy_inc=np.zeros(41))
    with pytest.raises(NotImplementedError, match="phase shift"):
        cpu_solver.run(dataclasses.replace(sc, sources=[wave]), verbose=False)


def _sheet(shape, edges, dt: float, steps: int, kx: float, ks: int, axis: int = 2,
           direction: int = 1) -> ModeSource:
    """A plane wave in vacuum as a profile on one plane normal to ``axis``, polarized along the
    first tangential axis, with ``kx`` turns of phase across the period of that axis: the
    profiles of E on the plane and of H half a cell before it, as scene/modes.py lays them out."""
    t1, t2 = (axis + 1) % 3, (axis + 2) % 3
    x = 0.5 * (edges[t1][:-1] + edges[t1][1:])                        # E of t1 sits mid-cell
    period = edges[t1][-1] - edges[t1][0]
    kt = 2 * np.pi * kx / period
    k0 = 2 * np.pi * F0 / C0
    kn = np.sqrt(k0 ** 2 - kt ** 2)
    # TM to the normal: E along t1 and the normal, H along t2 only
    e1 = (kn / k0) * np.exp(1j * kt * x)[:, None] * np.ones((1, shape[t2]))
    dn = edges[axis][ks] - edges[axis][ks - 1]
    h2 = (np.exp(1j * kt * x) * np.exp(-1j * direction * kn * dn / 2))[:, None] \
        * np.ones((1, shape[t2])) / 376.730313668 * direction
    n = np.arange(steps + 1, dtype=np.float64)
    sig = 1.0 / (2.0 * np.pi * 0.08 * F0)

    def amp(t):
        return np.exp(-0.5 * ((t - 5 * sig) / sig) ** 2) * np.exp(-2j * np.pi * F0 * (t - 5 * sig))

    zero = np.zeros_like(e1)
    return ModeSource(plane_index=ks, direction=direction, ey_inc=e1, ez_inc=zero, hy_inc=zero,
                      hz_inc=h2, amp_e=amp(n * dt), amp_h=amp((n + 0.5) * dt), n_eff=1.0 + 0j,
                      axis=axis)


@pytest.mark.parametrize("axis", [2, 0, 1])
@pytest.mark.parametrize("kx", [0.0, 0.3])
def test_a_profile_on_one_plane_sends_a_plane_wave_one_way(axis, kx):
    """A source given as profiles of E and H on one plane (how modes, beams and plane waves at an
    angle are injected) sends its wave to one side only, in vacuum, for every normal; with a phase
    across the period it is a plane wave at an angle and the fields are complex."""
    n_axis, n_t = 60, 8
    shape = [n_t, n_t, n_t]
    shape[axis] = n_axis
    edges = [_edges(n) for n in shape]
    kinds = ["Periodic"] * 3
    kinds[axis] = "PML"
    grid = Grid(*(Axis(e, k, k) for e, k in zip(edges, kinds)))
    dt = _dt(edges)
    steps = 900
    pml = {(axis, s): cpml.build(cpml.PMLParams(num_layers=10), DL, s, dt) for s in ("lo", "hi")}
    t1 = (axis + 1) % 3
    bloch = [0.0, 0.0, 0.0]
    bloch[t1] = kx
    freqs = np.array([F0])
    planes = [FluxMonitor(name=name, axis=axis, plane_index=k, normal_dir=1, freqs=freqs,
                          source_spectrum=np.ones(1, np.complex128))
              for name, k in (("behind", 20), ("ahead", 40))]
    ones = np.ones(shape)
    # the source plane sits between the two monitors and sends towards "ahead"
    src = _sheet(shape, edges, dt, steps, kx, ks=30, axis=axis)
    sc = Scene(grid=grid, dt=dt, num_time_steps=steps, shutoff=0.0, eps_ex=ones, eps_ey=ones.copy(),
               eps_ez=ones.copy(), pml=pml, mode_sources=[src], bloch_k=tuple(bloch),
               flux_monitors=planes)
    res = cpu_solver.run(sc, num_steps=steps, use_shutoff=False, verbose=False, return_fields=True)
    assert np.iscomplexobj(res.fields["Ex"]) == (kx != 0.0)

    def power(name):
        # plane_flux takes the tangential axes in ascending order, which for a y normal is -S_y
        flux = flux_mod.plane_flux(res.phasors[name].data, sc.grid, axis=axis)[0]
        return float(-flux if axis == 1 else flux)

    ahead, behind = power("ahead"), power("behind")
    assert ahead > 0
    assert abs(behind) < 2e-3 * ahead, (behind / ahead)
    # nothing is left in the box once the pulse has gone through the absorber
    assert max(float(np.abs(f).max()) for f in res.fields.values()) < 1e-3
