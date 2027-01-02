# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The numpy solver (openem.cpu_solver), which runs a scene on a machine without a GPU.

Three layers:

1. **Pure numpy, on scenes built by hand** (these run everywhere, CI included). The update is
   compared with an independent statement of the Yee scheme; walls and the absorber are checked by
   what they have to do physically (a closed conducting box keeps its energy, an absorber lets a
   pulse leave as if the box were not there); the monitors are checked against each other through
   identities that hold to rounding.
2. **Against the GPU solver on the same scene** (needs cupy; skipped elsewhere): fields, monitors
   and time samples agree to single-precision rounding.
3. **Through the whole run path** (needs Tidy3D): ``OPENEM_ENGINE=cpu`` solves a simulation with a
   lumped port, and the result matches the exact answer of the discrete line.
"""
import dataclasses
import json

import numpy as np
import pytest

from openem import cpml, cpu_solver
from openem.grid import Axis, Grid
from openem.model import FieldMonitor, FieldTimeMonitor, FluxMonitor, PointDipole, Scene
from openem.waveform import Waveform

C0 = cpml.C_0
DL = 5e-8


# ------------------------------------------------------------ building blocks

def _wave(num_steps: int, dt: float, f0: float, fwidth: float) -> Waveform:
    """A Gaussian pulse sampled at whole and half steps. The carrier is a sine about the middle
    of the pulse, so the pulse has no mean: a current with a mean leaves charge behind, and the
    static field of that charge would never leave the box."""
    n = np.arange(num_steps + 1, dtype=np.float64)
    sig = 1.0 / (2.0 * np.pi * fwidth)
    t0 = 5.0 * sig

    def g(t):
        return np.exp(-0.5 * ((t - t0) / sig) ** 2) * np.sin(2 * np.pi * f0 * (t - t0))

    a_int, a_half = g(n * dt), g((n + 0.5) * dt)
    return Waveform(amp_int=a_int, amp_half=a_half, amp_int_complex=a_int.astype(np.complex128),
                    dt=dt, amp_half_complex=a_half.astype(np.complex128))


def _edges(n: int, rng=None) -> np.ndarray:
    """Cell boundaries: uniform, or with cells between 0.8 and 1.3 of ``DL`` when ``rng`` is given."""
    dl = np.ones(n) if rng is None else rng.uniform(0.8, 1.3, n)
    return np.concatenate([[0.0], np.cumsum(dl)]) * DL


def _dt(edges) -> float:
    dmin = min(float(np.diff(e).min()) for e in edges)
    return 0.9 * dmin / (C0 * np.sqrt(3.0))


def _box(shape=(20, 18, 22), kinds=("PML", "PML", "PML"), steps=400, n_pml=6, rng=None,
         monitors=True, f0=6e14, fwidth=3e14, shutoff=0.0, eps=None) -> Scene:
    """A box with one electric and one magnetic dipole near its centre, and, when asked, a field
    monitor, two flux monitors and a time monitor around them (``monitors="time"``: the time
    monitor alone). ``kinds`` gives the boundary of each axis (both ends alike)."""
    edges = [_edges(n, rng) for n in shape]
    grid = Grid(*(Axis(e, k, k) for e, k in zip(edges, kinds)))
    dt = _dt(edges)
    params = cpml.PMLParams(num_layers=n_pml)
    pml = {(ax, s): cpml.build(params, float(np.diff(edges[ax])[0 if s == "lo" else -1]), s, dt)
           for ax, k in enumerate(kinds) if k == "PML" for s in ("lo", "hi")}
    eps = np.ones(shape) if eps is None else eps
    cx, cy, cz = (n // 2 for n in shape)
    wf = _wave(steps, dt, f0, fwidth)
    dips = [PointDipole(component=0, indices=np.array([[cx, cy, cz], [cx + 1, cy, cz]]),
                        coef=np.array([1.0, 0.5]) / DL ** 3, waveform=wf, magnetic=False),
            PointDipole(component=2, indices=np.array([[cx - 2, cy + 1, cz - 1]]),
                        coef=np.array([300.0]) / DL ** 3, waveform=wf, magnetic=True)]
    freqs = np.array([0.8, 1.0, 1.3]) * f0
    extra = {}
    if monitors:
        extra = dict(field_time_monitors=[FieldTimeMonitor(
            name="t", comps=(0, 1, 2, 3, 4, 5), origin=(cx - 3, cy - 2, cz - 3), box=(6, 5, 4),
            step_begin=0, step_end=steps + 1, interval=1, num_slots=steps + 1)])
    if monitors and monitors != "time":
        extra.update(
            field_monitors=[FieldMonitor(name="box", freqs=freqs, origin=(cx - 3, cy - 2, cz - 3),
                                         box=(6, 5, 4))],
            flux_monitors=[FluxMonitor(name="plane", axis=2, plane_index=cz + 2, normal_dir=1,
                                       freqs=freqs, source_spectrum=np.ones(3, np.complex128)),
                           FluxMonitor(name="side", axis=0, plane_index=cx - 3, normal_dir=-1,
                                       freqs=freqs[:2], source_spectrum=np.ones(2, np.complex128),
                                       apodization=(60 * dt, None, 15 * dt))])
    return Scene(grid=grid, dt=dt, num_time_steps=steps, shutoff=shutoff, eps_ex=eps.copy(),
                 eps_ey=eps.copy(), eps_ez=eps.copy(), pml=pml, dipoles=dips, **extra)


# ------------------------------------------------------------ 1. pure numpy

def test_update_matches_an_independent_statement_of_the_scheme():
    """Periodic box, uneven cells, a different permittivity and conductivity on every edge, two
    conducting edges, an electric and a magnetic dipole. The reference below is the Yee scheme
    written out with ``np.roll`` in double precision; the solver has to agree with it to
    single-precision rounding in all six components."""
    rng = np.random.default_rng(0)
    shape, steps = (24, 20, 28), 400
    edges = [_edges(n, rng) for n in shape]
    grid = Grid(*(Axis(e, "Periodic", "Periodic") for e in edges))
    dt = _dt(edges)
    eps = [rng.uniform(1.0, 4.0, shape) for _ in range(3)]
    sig = [rng.uniform(0.0, 2e3, shape) for _ in range(3)]
    wf = _wave(steps, dt, 6e14, 3e14)
    dips = [PointDipole(component=0, indices=np.array([[2, 3, 4], [3, 3, 4]]),
                        coef=np.array([1e21, 0.5e21]), waveform=wf, magnetic=False),
            PointDipole(component=2, indices=np.array([[5, 1, 7]]), coef=np.array([2e18]),
                        waveform=wf, magnetic=True)]
    pec = np.array([np.ravel_multi_index(c, shape) for c in ((4, 4, 4), (2, 3, 4))])
    sc = Scene(grid=grid, dt=dt, num_time_steps=steps, shutoff=0.0, eps_ex=eps[0], eps_ey=eps[1],
               eps_ez=eps[2], pml={}, sigma_ex=sig[0], sigma_ey=sig[1], sigma_ez=sig[2],
               pec_ex=pec, dipoles=dips)
    res = cpu_solver.run(sc, use_shutoff=False, verbose=False, return_fields=True)
    assert res.steps_run == steps and not res.shutoff_triggered

    dl = [np.diff(e) for e in edges]
    dd = [0.5 * (d + np.roll(d, 1)) for d in dl]

    def along(v, ax):
        return v.reshape([-1 if a == ax else 1 for a in range(3)])

    def fwd(f, ax):
        return (np.roll(f, -1, ax) - f) / along(dl[ax], ax)

    def bwd(f, ax):
        return (f - np.roll(f, 1, ax)) / along(dd[ax], ax)

    e = [np.zeros(shape) for _ in range(3)]
    h = [np.zeros(shape) for _ in range(3)]
    ca, cb = [], []
    for c in range(3):
        s = sig[c] * dt / (2 * cpml.EPSILON_0)
        ca.append((eps[c] - s) / (eps[c] + s))
        cb.append(dt / cpml.EPSILON_0 / (eps[c] + s))
    ca[0].flat[pec] = 0.0
    cb[0].flat[pec] = 0.0
    ch = dt / cpml.MU_0
    for n in range(steps):
        h[0] -= ch * (fwd(e[2], 1) - fwd(e[1], 2))
        h[1] -= ch * (fwd(e[0], 2) - fwd(e[2], 0))
        h[2] -= ch * (fwd(e[1], 0) - fwd(e[0], 1))
        h[2][5, 1, 7] -= ch * 2e18 * wf.amp_int[n]
        e[0] = ca[0] * e[0] + cb[0] * (bwd(h[2], 1) - bwd(h[1], 2))
        e[1] = ca[1] * e[1] + cb[1] * (bwd(h[0], 2) - bwd(h[2], 0))
        e[2] = ca[2] * e[2] + cb[2] * (bwd(h[1], 0) - bwd(h[0], 1))
        e[0][2, 3, 4] -= cb[0][2, 3, 4] * 1e21 * wf.amp_half[n]
        e[0][3, 3, 4] -= cb[0][3, 3, 4] * 0.5e21 * wf.amp_half[n]
    for name, ref in zip(("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"), e + h):
        err = np.linalg.norm(res.fields[name] - ref) / np.linalg.norm(ref)
        assert err < 2e-5, (name, err)
    assert np.all(res.fields["Ex"].flat[pec] == 0.0)


def _energy(sc: Scene, steps: int) -> float:
    """The quantity the leapfrog scheme conserves in a closed lossless box: the electric energy at
    a whole step plus the magnetic energy as the product of the two half steps around it."""
    a = cpu_solver.run(sc, num_steps=steps, use_shutoff=False, verbose=False, return_fields=True)
    b = cpu_solver.run(sc, num_steps=steps + 1, use_shutoff=False, verbose=False,
                       return_fields=True)
    ve, vh = sc.grid.yee_dual_volumes(), sc.grid.yee_h_dual_volumes()
    eps = (sc.eps_ex, sc.eps_ey, sc.eps_ez)
    w_e = sum(float(np.sum(v * p * a.fields[c].astype(np.float64) ** 2))
              for v, p, c in zip(ve, eps, ("Ex", "Ey", "Ez")))
    w_h = sum(float(np.sum(v * a.fields[c].astype(np.float64) * b.fields[c].astype(np.float64)))
              for v, c in zip(vh, ("Hx", "Hy", "Hz")))
    return 0.5 * (cpml.EPSILON_0 * w_e + cpml.MU_0 * w_h)


def test_a_closed_conducting_box_keeps_its_energy():
    """Conducting walls on all six sides, uneven cells, a dielectric that varies from edge to
    edge. Once the dipoles have stopped, the conserved quantity of the scheme stays where it is;
    a wall that is one cell off, or reads the wrong neighbour, lets it drift or blow up."""
    rng = np.random.default_rng(1)
    shape = (14, 12, 16)
    sc = _box(shape, kinds=("PECBoundary",) * 3, steps=1400, rng=rng, monitors=False,
              eps=rng.uniform(1.0, 3.0, shape))
    assert not sc.pml
    w = [_energy(sc, n) for n in (500, 900, 1300)]
    assert w[0] > 0
    assert abs(w[1] / w[0] - 1) < 2e-4 and abs(w[2] / w[0] - 1) < 2e-4, w


def test_a_pulse_leaves_through_the_absorber_as_if_the_box_were_not_there():
    """The same dipoles in a small box with absorbers and in a box so large that nothing has come
    back from its conducting walls yet. What a probe next to the dipoles records is the same in
    both, to the reflection of the absorber: about a thousandth of the peak here, with only six
    layers that start five cells from the source. A wall instead of the absorber would send back
    a signal of the size of the peak itself."""
    steps, shape = 110, (22, 22, 22)
    small = _box(shape, steps=steps, n_pml=6, monitors="time")
    big = _box(tuple(n + 60 for n in shape), kinds=("PECBoundary",) * 3, steps=steps,
               monitors="time")
    a = cpu_solver.run(small, use_shutoff=False, verbose=False).time_samples["t"]
    b = cpu_solver.run(big, use_shutoff=False, verbose=False).time_samples["t"]
    assert a.shape == b.shape == (6, steps, 6, 5, 4)
    for c, name in enumerate(("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")):
        assert np.abs(a[c] - b[c]).max() < 5e-3 * np.abs(b[c]).max(), name
    # and by the end of a long run the box is empty
    early = cpu_solver.run(_box(shape, steps=40, monitors=False), use_shutoff=False,
                           verbose=False, return_fields=True)
    late = cpu_solver.run(_box(shape, steps=1500, monitors=False), use_shutoff=False,
                          verbose=False, return_fields=True)
    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        assert np.abs(late.fields[name]).max() < 1e-3 * np.abs(early.fields[name]).max(), name
    # the two absorbers of an axis must not run into each other
    with pytest.raises(ValueError, match="overlap"):
        cpu_solver.run(_box((22, 22, 22), steps=20, n_pml=12, monitors=False), verbose=False)


def test_monitors_agree_with_each_other():
    """One run with a time monitor, a field monitor and two flux monitors over the same cells.

    - E of the field monitor is the sum of the time samples times ``exp(+i 2 pi f t)``.
    - A time sample of H is the mean of the two half steps around it, so the same sum over H
      is the field monitor's H times ``cos(pi f dt)``, once the half step left over at the end
      of the run is added.
    - A flux monitor holds the same E on its plane, and H as the mean of the two planes of H
      next to it.
    """
    steps = 333                              # not a multiple of the batch the sums are made in
    sc = _box(steps=steps)
    res = cpu_solver.run(sc, use_shutoff=False, verbose=False, return_fields=True)
    fld, tim = res.field_phasors["box"], res.time_samples["t"]
    freqs = sc.field_monitors[0].freqs
    assert fld.shape == (6, 3, 6, 5, 4) and fld.dtype == np.complex128
    assert tim.shape == (6, steps, 6, 5, 4) and tim.dtype == np.float32
    assert res.time_slots == {"t": steps}
    assert np.all(tim[:, 0][:3] == 0.0)                              # E at t = 0
    m = np.arange(steps, dtype=np.float64)
    phase = np.exp(2j * np.pi * np.outer(freqs, m) * sc.dt)             # (nf, slots)
    cx, cy, cz = (n // 2 for n in sc.shape)
    box = (slice(cx - 3, cx + 3), slice(cy - 2, cy + 3), slice(cz - 3, cz + 1))
    for c, name in enumerate(("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")):
        final = res.fields[name][box].astype(np.float64)
        total = np.tensordot(phase, tim[c].astype(np.float64), axes=(1, 0))
        end = np.exp(2j * np.pi * freqs * steps * sc.dt)[:, None, None, None] * final
        if c < 3:
            want = total + end                       # the last E sample is the final field
        else:
            want = (total + 0.5 * end) / np.cos(np.pi * freqs * sc.dt)[:, None, None, None]
        assert np.abs(fld[c] - want).max() < 2e-6 * np.abs(fld[c]).max(), name

    plane = res.phasors["plane"]
    assert plane.data.shape == (4, 3, sc.shape[0], sc.shape[1])
    k = cz + 2
    full = cpu_solver.run(_with_full_field_monitor(sc), use_shutoff=False, verbose=False)
    whole = full.field_phasors["all"]
    assert np.abs(plane.data[0] - whole[0][:, :, :, k]).max() < 1e-9 * np.abs(plane.data[0]).max()
    assert np.abs(plane.data[1] - whole[1][:, :, :, k]).max() < 1e-9 * np.abs(plane.data[1]).max()
    for comp, src in ((2, 3), (3, 4)):
        mean = 0.5 * (whole[src][:, :, :, k] + whole[src][:, :, :, k - 1])
        assert np.abs(plane.data[comp] - mean).max() < 1e-9 * np.abs(mean).max()
    # a plane normal to x holds (Ey, Ez, Hy, Hz) over (y, z), and its window in time is applied
    side = full.phasors["side"]
    assert side.data.shape == (4, 2, sc.shape[1], sc.shape[2])
    plain = whole[1][:2, cx - 3]
    assert np.abs(side.data[0] - plain).max() > 1e-3 * np.abs(plain).max()


def _with_full_field_monitor(sc: Scene) -> Scene:
    import dataclasses
    mon = FieldMonitor(name="all", freqs=sc.field_monitors[0].freqs, origin=(0, 0, 0),
                       box=tuple(sc.shape))
    return dataclasses.replace(sc, field_monitors=[mon], field_time_monitors=[])


def test_the_window_in_time_of_a_monitor_is_the_one_the_gpu_applies():
    """A monitor with an apodization window against the same sum made by hand from the time
    samples, with :func:`openem.apodization.window` at the instants of E."""
    import dataclasses

    from openem import apodization
    steps = 300
    sc = _box(steps=steps)
    spec = (80 * sc.dt, 220 * sc.dt, 20 * sc.dt)
    mon = dataclasses.replace(sc.field_monitors[0], apodization=spec)
    res = cpu_solver.run(dataclasses.replace(sc, field_monitors=[mon]), use_shutoff=False,
                         verbose=False, return_fields=True)
    freqs = mon.freqs
    t = np.arange(1, steps + 1) * sc.dt                               # E after step n is at (n+1) dt
    tim = res.time_samples["t"].astype(np.float64)
    cx, cy, cz = (n // 2 for n in sc.shape)
    final = res.fields["Ex"][cx - 3:cx + 3, cy - 2:cy + 3, cz - 3:cz + 1].astype(np.float64)
    samples = np.concatenate([tim[0][1:], final[None]])              # E at dt, 2 dt, ..., steps dt
    weight = np.exp(2j * np.pi * np.outer(freqs, t)) * apodization.window(t, spec)[None, :]
    want = np.tensordot(weight, samples, axes=(1, 0))
    got = res.field_phasors["box"][0]
    assert np.abs(got - want).max() < 2e-6 * np.abs(want).max()
    plain = cpu_solver.run(sc, use_shutoff=False, verbose=False).field_phasors["box"][0]
    assert np.abs(got - plain).max() > 0.05 * np.abs(plain).max()     # the window does something


def test_the_run_stops_once_the_field_has_decayed():
    """With a shutoff level the run ends at a check (every 400 steps) after the sources are over,
    says why, and reports progress at every check; pinned to a step count it runs them all."""
    sc = _box(steps=6000, shutoff=1e-5)
    # its short pulse leaves the field of a charge behind, and that of the magnetic dipole a magnetic one as
    # well, which together look like a wave that is still under way. Of a charge the fluxes know nothing, and
    # where they are all that is asked for they end the run (openem.shutoff.PhasorConvergence)
    sc = dataclasses.replace(sc, dipoles=sc.dipoles[:1], field_monitors=[], field_time_monitors=[])
    seen = []
    res = cpu_solver.run(sc, verbose=False, progress=lambda step, total: seen.append((step, total)))
    assert res.shutoff_triggered and res.stop_reason
    assert 0 < res.steps_run < 6000 and res.steps_run % cpu_solver.SHUTOFF_INTERVAL == 0
    assert res.steps_run > res.source_end > 0
    assert seen[0] == (400, 6000) and seen[-1][0] == res.steps_run
    assert [s for s, _ in res.decay_trace] == [s for s, _ in seen]
    energy = [v for s, v in res.energy_trace if s % cpu_solver.SHUTOFF_INTERVAL == 0]
    assert len(energy) == len(seen) and all(b < a for a, b in zip(energy, energy[1:]))
    # a record in time is as long as the run, which here ends by the decay
    res = cpu_solver.run(_box(steps=6000, shutoff=1e-2), verbose=False)
    assert res.shutoff_triggered and res.time_slots["t"] == res.steps_run < 6000
    pinned = cpu_solver.run(sc, num_steps=800, use_shutoff=False, verbose=False)
    assert pinned.steps_run == 800 and not pinned.shutoff_triggered


def test_what_it_does_not_cover_is_refused_before_the_first_step():
    """Fail closed: a scene that needs a feature this solver lacks raises, naming the feature."""
    import dataclasses

    from openem.model import AbsorberSlab
    sc = _box(shape=(8, 8, 12), kinds=("Periodic", "Periodic", "PML"), steps=50, n_pml=4,
              monitors=False)
    slab = AbsorberSlab(axis=2, g0=0, decay_int=np.ones(4), decay_half=np.ones(4))
    with pytest.raises(NotImplementedError, match="absorber"):
        cpu_solver.run(dataclasses.replace(sc, absorbers=[slab]), verbose=False)
    # a run longer than the waveform was sampled for is an error, not a source that goes quiet
    with pytest.raises(ValueError, match="only sampled"):
        cpu_solver.run(sc, num_steps=80, use_shutoff=False, verbose=False)


def test_a_plane_wave_through_a_slab_matches_the_thin_film_formula(monkeypatch, tmp_path):
    """The slab of the builder page from a ``td.Simulation`` to flux spectra on the numpy solver:
    a plane wave at normal incidence, periodic sides, absorbers at both ends. Transmission
    follows the thin-film formula and what is not transmitted is reflected. With cupy at hand
    the GPU solver is run on the same simulation and gives the same spectra."""
    td = pytest.importorskip("tidy3d")
    from openem.nb import backend
    from openem.ui import templates as tpl

    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    n, thickness = 2.0, 0.3
    # 0.02 um is the template's default cell. The spectra converge to the formula with the cell
    # (largest difference 0.052, 0.005 and 0.001 at 0.04, 0.02 and 0.01 um).
    sim = tpl.build("slab", tpl.validate("slab", {"wavelength": 1.0, "n": n, "thickness": thickness,
                                                  "dl": 0.02}))
    data = backend.run(sim, task_name="slab", verbose=False)
    freqs = np.asarray(data["T"].flux.f.values)
    t, r = (np.asarray(data[name].flux.values, dtype=float) for name in ("T", "R"))
    r1 = (1 - n) / (1 + n)
    phase = np.exp(4j * np.pi * n * thickness * freqs / td.C_0)
    exact = 1 - np.abs((r1 - r1 * phase) / (1 - r1 * r1 * phase)) ** 2
    assert exact.max() - exact.min() > 0.1                       # the band is not a flat line
    assert np.max(np.abs(t - exact)) < 0.01
    assert np.max(np.abs(t + r - 1.0)) < 0.002

    try:
        import cupy  # noqa: F401
    except ImportError:
        return
    monkeypatch.setenv("OPENEM_ENGINE", "gpu")
    gpu = backend.run(sim, task_name="slab-gpu", verbose=False)
    for name, ours in (("T", t), ("R", r)):
        np.testing.assert_allclose(ours, np.asarray(gpu[name].flux.values, dtype=float),
                                   rtol=0, atol=1e-4)


def test_a_result_that_is_not_stored_is_not_replaced_by_an_earlier_one(monkeypatch, tmp_path):
    """A result over the size limit is an error, also where a run of the same name left its own."""
    td = pytest.importorskip("tidy3d")
    from openem.nb import backend

    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    pulse = td.GaussianPulse(freq0=2e14, fwidth=4e13)
    sim = td.Simulation(
        size=(1, 1, 1), grid_spec=td.GridSpec.uniform(dl=0.1), run_time=2e-14,
        sources=[td.PointDipole(center=(0, 0, 0), source_time=pulse, polarization="Ez")],
        monitors=[td.FluxMonitor(center=(0, 0, 0.3), size=(1, 1, 0), freqs=[2e14], name="top")])
    assert backend.run(sim, task_name="box", verbose=False)["top"].flux.size == 1
    monkeypatch.setenv("OPENEM_OUT_MAX_GB", "0")
    with pytest.raises(RuntimeError, match="produced no"):
        backend.run(sim, task_name="box", verbose=False)


def test_engine_constants_match_the_gpu_modules():
    """The numpy solver repeats two constants of GPU modules it must not import (they pull in
    cupy). Read them from the source text so that a change on either side is noticed."""
    import pathlib
    import re

    import openem
    root = pathlib.Path(openem.__file__).parent
    interval = re.search(r"^SHUTOFF_INTERVAL\s*=\s*(\d+)", (root / "solver.py").read_text(), re.M)
    assert int(interval.group(1)) == cpu_solver.SHUTOFF_INTERVAL
    psi = re.search(r"^_PSI_AX\s*=\s*\(([^)]*)\)", (root / "coeffs.py").read_text(), re.M)
    assert tuple(int(v) for v in psi.group(1).split(",")) == cpu_solver.PSI_AXIS


def test_the_solver_and_the_worker_load_without_cupy():
    """A machine without a GPU has no cupy: neither the solver nor the module that chooses the
    engine may import it."""
    import subprocess
    import sys
    code = ("import openem.cpu_solver, openem.nb.solve_worker, sys\n"
            "bad = sorted(m for m in sys.modules if m.split('.')[0] == 'cupy')\n"
            "assert not bad, bad\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_the_worker_runs_the_engine_it_is_told_to(tmp_path, monkeypatch):
    """``OPENEM_ENGINE=cpu`` sends a stored scene through the numpy solver and writes the same
    result file as a GPU run; an unknown engine is an error."""
    from openem import serialize
    from openem.nb import solve_worker
    sc = _box(shape=(12, 12, 14), steps=120, n_pml=4)
    serialize.save(sc, tmp_path / "scene.npz")
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    seen = []
    monkeypatch.setattr(solve_worker, "on_progress", lambda step, total: seen.append(step))
    out = solve_worker.solve_dir(tmp_path, tmp_path, steps=120)
    with np.load(out, allow_pickle=False) as z:
        keys = set(z.files)
        direct = cpu_solver.run(sc, num_steps=120, use_shutoff=False, verbose=False)
        assert np.array_equal(z["fld:box"], direct.field_phasors["box"])
        assert np.array_equal(z["tim:t"], direct.time_samples["t"])
        assert np.array_equal(z["mon:plane"], direct.phasors["plane"].data)
    assert {"fld:box", "tim:t", "mon:plane", "monf:plane", "mon:side", "__meta"} <= keys

    # the scene handed over in memory: the same results, and no file is asked for
    memory = tmp_path / "memory"
    with np.load(solve_worker.solve_dir(memory, memory, steps=120, scene=sc)) as z, np.load(out) as f:
        assert set(z.files) == keys and not (memory / "scene.npz").exists()
        assert all(np.array_equal(z[k], f[k]) for k in keys - {"__meta"})
        about = json.loads(z["__meta"].item())
    assert about["shape"] == list(sc.shape) and about["num_time_steps"] == sc.num_time_steps
    monkeypatch.setenv("OPENEM_ENGINE", "fast")
    with pytest.raises(ValueError, match="OPENEM_ENGINE"):
        solve_worker.solve_dir(tmp_path, tmp_path, steps=120)


# ------------------------------------------------------------ 2. against the GPU solver

@pytest.mark.parametrize("kinds", [("PML", "PML", "PML"), ("Periodic", "PECBoundary", "PML"),
                                   ("PMCBoundary", "PML", "PECBoundary")])
def test_same_scene_same_answer_as_the_gpu_solver(kinds):
    """The two solvers on one scene (uneven cells, conductivity, conducting edges, both kinds of
    dipole, every kind of monitor), for the three families of boundary tables."""
    pytest.importorskip("cupy")
    from openem import solver
    from openem.device import Kernels
    rng = np.random.default_rng(3)
    shape, steps = (20, 18, 22), 500
    sc = _box(shape, kinds=kinds, steps=steps, rng=rng, eps=rng.uniform(1.0, 3.0, shape))
    sigma = rng.uniform(0.0, 500.0, shape)
    pec = np.array([np.ravel_multi_index(c, shape) for c in ((9, 9, 9), (9, 10, 9), (12, 8, 13))])
    sc = dataclasses.replace(sc, sigma_ex=sigma, sigma_ey=sigma.copy(), sigma_ez=sigma.copy(),
                             pec_ey=pec)
    gpu = solver.run(sc, num_steps=steps, use_shutoff=False, kernels=Kernels(), verbose=False,
                     return_fields=True)
    cpu = cpu_solver.run(sc, num_steps=steps, use_shutoff=False, verbose=False, return_fields=True)

    def close(a, b, tol, what):
        a, b = np.asarray(a), np.asarray(b)
        assert a.shape == b.shape, (what, a.shape, b.shape)
        scale = np.linalg.norm(a)
        assert scale > 0, what
        assert np.linalg.norm(a - b) < tol * scale, (what, np.linalg.norm(a - b) / scale)

    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        close(gpu.fields[name], cpu.fields[name], 1e-4, name)
    close(gpu.field_phasors["box"], cpu.field_phasors["box"], 1e-4, "field monitor")
    for name in ("plane", "side"):
        close(gpu.phasors[name].data, cpu.phasors[name].data, 1e-4, name)
    close(gpu.time_samples["t"], cpu.time_samples["t"], 1e-4, "time monitor")
    assert gpu.time_slots == cpu.time_slots


def test_stops_at_the_same_step_as_the_gpu_solver():
    """With early termination on, both solvers leave the loop at the same check."""
    pytest.importorskip("cupy")
    from openem import solver
    from openem.device import Kernels
    sc = _box(steps=6000, shutoff=1e-5)
    # as in the test of the stop above
    sc = dataclasses.replace(sc, dipoles=sc.dipoles[:1], field_monitors=[], field_time_monitors=[])
    gpu = solver.run(sc, kernels=Kernels(), verbose=False)
    cpu = cpu_solver.run(sc, verbose=False)
    assert gpu.shutoff_triggered and cpu.shutoff_triggered
    assert gpu.steps_run == cpu.steps_run and gpu.stop_reason == cpu.stop_reason
    assert gpu.source_end == cpu.source_end
