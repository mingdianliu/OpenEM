# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Media of different kinds in one scene: conductors, dispersive media, fully anisotropic media and
media that change in time, touching one another.

1. The numpy solver against the equation each kind of cell has to satisfy, written out in double
   precision from the fields before and after one step.
2. The GPU solver against the numpy solver, which shares no code with it in the time loop.
3. Scenes built from a simulation: a resonance with a closed form, and pairs of simulations that
   have to give the same answer.
"""
import dataclasses

import numpy as np
import pytest

from openem import cpml, cpu_solver, serialize
from openem.grid import Axis, Grid
from openem.model import Dispersion, DispersionMix, PointDipole, Scene, TensorEps, TimeModulation
from test_cpu_solver import DL, _dt, _edges, _wave

SHAPE = (12, 11, 13)
CELLS = int(np.prod(SHAPE))
#: The cells whose medium is a full tensor, and those the averages around them reach
BLOCK, AROUND = (slice(3, 6),) * 3, (slice(1, 8),) * 3


def _tables(rng, picks, poles):
    """Component, cell, offsets and stable poles ``(A - 1, B)`` for the picked cells of each
    component."""
    comp = np.concatenate([np.full(p.size, c, np.int32) for c, p in enumerate(picks)])
    cell = np.concatenate(picks).astype(np.int32)
    ofs = (poles * np.arange(comp.size + 1)).astype(np.int32)
    n = poles * comp.size
    a = rng.uniform(0.9, 0.99, n) * np.exp(1j * rng.uniform(-0.3, 0.3, n))
    return comp, cell, ofs, a - 1.0, rng.uniform(0.002, 0.02, n) * np.exp(1j * rng.uniform(-1, 1, n))


def _scene(steps: int, kinds=("Periodic",) * 3, tensor=True) -> Scene:
    """Every kind of medium on randomly chosen edges of a small box: each edge has one of them,
    or a permittivity and a conductivity of its own; a dipole on an edge of each kind."""
    rng = np.random.default_rng(5)
    edges = [_edges(n, rng) for n in SHAPE]
    grid = Grid(*(Axis(e, k, k) for e, k in zip(edges, kinds)))
    dt = _dt(edges)
    eps = [rng.uniform(1.5, 3.0, SHAPE) for _ in range(3)]
    sig = [rng.uniform(0.0, 1e3, SHAPE) for _ in range(3)]
    block, around = np.zeros(SHAPE, bool), np.zeros(SHAPE, bool)
    if tensor:
        block[BLOCK] = around[AROUND] = True
    pec, disp, mix, mod = [], [], [], []
    for c in range(3):
        draw = rng.random(SHAPE)
        held = draw < 0.05
        poled = ~held & ~block & (draw < 0.4)
        mixed = ~held & ~block & ~poled & (draw < 0.5)
        moving = ~held & ~around & ~mixed & (rng.random(SHAPE) < 0.4)
        pec.append(np.flatnonzero(held))
        disp.append(np.flatnonzero(poled))
        mix.append(np.flatnonzero(mixed))
        mod.append(np.flatnonzero(moving))
        eps[c][held], sig[c][held | mixed] = 1.0, 0.0
    comp, cell, ofs, am1, b = _tables(rng, disp, 2)
    dispersion = Dispersion(comp=comp, cell=cell, pole_ofs=ofs, am1=am1, b=b,
                            g=np.add.reduceat(2.0 * b.real, ofs[:-1]))
    comp, cell, p_ofs, pa, pb = _tables(rng, mix, 1)
    _, _, q_ofs, qa, qb = _tables(rng, mix, 2)
    inf = rng.uniform(1.5, 3.0, comp.size)
    slanted = DispersionMix(comp=comp, cell=cell, p_ofs=p_ofs, pa=pa, pb=pb, q_ofs=q_ofs, qa=qa,
                            qb=-0.2 * qb, beta=rng.uniform(0.1, 0.9, comp.size), eps_inf=inf,
                            zeta_inf=1.0 / inf)
    comp = np.concatenate([np.full(m.size, c, np.int32) for c, m in enumerate(mod)])
    n = comp.size
    modulation = TimeModulation(
        freq=np.array([5e13, 8e13]), comp=comp, cell=np.concatenate(mod).astype(np.int32),
        amp=rng.uniform(0.0, 0.3, n), phase=rng.uniform(-3, 3, n),
        which=rng.integers(0, 2, n).astype(np.int32), sigma_amp=rng.uniform(0.0, 500.0, n),
        sigma_phase=rng.uniform(-3, 3, n), sigma_which=rng.integers(0, 2, n).astype(np.int32))
    full = None
    if tensor:
        turned = np.array([[2.5, 0.3, -0.2], [0.3, 2.0, 0.25], [-0.2, 0.25, 3.0]])
        lossy = np.array([[300.0, 80.0, 0.0], [-80.0, 200.0, 40.0], [0.0, -40.0, 100.0]])
        g = dispersion.g_dense(SHAPE)
        parts = {k: [] for k in ("comp", "cell", "eps", "sigma", "g")}
        for c in range(3):
            skip = np.zeros(CELLS, bool)
            skip[pec[c]] = skip[mix[c]] = True
            at = np.flatnonzero(around.ravel() & ~skip)
            inside = block.ravel()[at]
            e, s = np.tile(np.eye(3), (at.size, 1, 1)), np.zeros((at.size, 3, 3))
            e[:, c, c], s[:, c, c] = eps[c].ravel()[at], sig[c].ravel()[at]
            e[inside], s[inside] = turned, lossy
            for k, v in (("comp", np.full(at.size, c, np.int32)), ("cell", at.astype(np.int32)),
                         ("eps", e), ("sigma", s), ("g", g[c].ravel()[at])):
                parts[k].append(v)
        full = TensorEps(**{k: np.concatenate(v) for k, v in parts.items()})
    wf = _wave(steps, dt, 6e14, 3e14)
    spots = [mod[0][7], mix[1][5], disp[2][11]]
    spots += [np.ravel_multi_index((4, 4, 4), SHAPE)] if tensor else [mod[0][90]]
    dips = [PointDipole(component=c, indices=np.array([np.unravel_index(at, SHAPE)]),
                        coef=np.array([1.0]) / DL ** 3, waveform=wf, magnetic=False)
            for c, at in zip((0, 1, 2, 0), spots)]
    sc = Scene(grid=grid, dt=dt, num_time_steps=steps, shutoff=0.0, eps_ex=eps[0], eps_ey=eps[1],
               eps_ez=eps[2], sigma_ex=sig[0], sigma_ey=sig[1], sigma_ez=sig[2], pml={},
               pec_ex=pec[0], pec_ey=pec[1], pec_ez=pec[2], dispersion=dispersion,
               dispersion_mix=slanted, modulation=modulation, tensor=full, dipoles=dips)
    return sc


# ------------------------------------------------------------ 1. the equations themselves

def test_one_step_satisfies_the_equation_of_every_medium():
    """After the sources have ended, the fields before and after one step fit, for each cell, the
    equation of its medium: with M1 and M2 of the full tensor and the averages of E and of the
    curl of H around it, whatever the neighbours are made of; with eps and sigma at the times
    that belong to a time-varying cell."""
    n = 110
    sc = _scene(n + 2)
    a, b = (cpu_solver.run(sc, num_steps=m, use_shutoff=False, verbose=False,
                           return_fields=True).fields for m in (n, n + 1))
    old = [a[k].astype(float) for k in ("Ex", "Ey", "Ez")]
    new = [b[k].astype(float) for k in ("Ex", "Ey", "Ez")]
    h = [b[k].astype(float) for k in ("Hx", "Hy", "Hz")]
    dual = [ax.dl_dual for ax in sc.grid.axes]

    def d(f, ax):
        return (f - np.roll(f, 1, ax)) / dual[ax].reshape([-1 if k == ax else 1 for k in range(3)])

    curl = [d(h[(c + 2) % 3], (c + 1) % 3) - d(h[(c + 1) % 3], (c + 2) % 3) for c in range(3)]
    for c, held in enumerate((sc.pec_ex, sc.pec_ey, sc.pec_ez)):
        assert np.all(new[c].ravel()[held] == 0.0)
        curl[c].reshape(-1)[held] = 0.0

    def moved(f, a, b):
        """Component b averaged onto the places of component a."""
        up = f[b] + np.roll(f[b], -1, a)
        return 0.25 * (up + np.roll(up, 1, b))

    t = sc.tensor
    m1, m2 = t.rows(sc.dt)
    true = t.coupled_mask()
    for a_ in range(3):
        pick = true & (t.comp == a_)
        assert pick.sum() > 20
        at = t.cell[pick]
        want = sum(m1[pick, b_] * (old[a_] if b_ == a_ else moved(old, a_, b_)).ravel()[at]
                   + m2[pick, b_] * (curl[a_] if b_ == a_ else moved(curl, a_, b_)).ravel()[at]
                   for b_ in range(3))
        got = new[a_].ravel()[at]
        assert np.linalg.norm(got - want) < 2e-5 * np.linalg.norm(got), a_

    m = sc.modulation
    poled = np.isin(m.comp * CELLS + m.cell, sc.dispersion.comp * CELLS + sc.dispersion.cell)
    assert 50 < poled.sum() < m.n_entry - 50
    for c in range(3):
        pick = ~poled & (m.comp == c)
        at = m.cell[pick]
        om = 2 * np.pi * m.freq[m.which[pick]]
        e0, e1 = ([sc.eps_ex, sc.eps_ey, sc.eps_ez][c].ravel()[at]
                  + m.amp[pick] * np.cos(om * k * sc.dt - m.phase[pick]) for k in (n, n + 1))
        s = ([sc.sigma_ex, sc.sigma_ey, sc.sigma_ez][c].ravel()[at] + m.sigma_amp[pick] * np.cos(
            2 * np.pi * m.freq[m.sigma_which[pick]] * (n + 0.5) * sc.dt - m.sigma_phase[pick]))
        e_old, e_new = old[c].ravel()[at], new[c].ravel()[at]
        left = cpml.EPSILON_0 * (e1 * e_new - e0 * e_old) / sc.dt + s * (e_new + e_old) / 2
        size = np.linalg.norm(cpml.EPSILON_0 * e1 * e_new / sc.dt)
        assert np.linalg.norm(left - curl[c].ravel()[at]) < 2e-5 * size, c


def test_tables_survive_the_scene_file(tmp_path):
    sc = _scene(20)
    back = serialize.load(serialize.save(sc, tmp_path / "scene.npz"))
    for name in ("modulation", "tensor"):
        one, two = getattr(sc, name), getattr(back, name)
        for f in dataclasses.fields(one):
            np.testing.assert_array_equal(getattr(one, f.name), getattr(two, f.name), err_msg=f.name)


SHIFT = 0.2


def _with_phase(sc: Scene, m: int = 0) -> Scene:
    """``sc`` on periodic axes with a phase of ``SHIFT`` turns from one period to the next along
    x, its first ``m`` cells along x moved to the end, where they are those of the next period."""
    turn = np.exp(2j * np.pi * SHIFT)
    size = SHAPE[0]

    def cells(flat):
        i, j, k = np.unravel_index(np.asarray(flat, dtype=np.int64), SHAPE)
        return np.ravel_multi_index(((i - m) % size, j, k), SHAPE).astype(np.int32)

    def dipole(d):
        at, wave = d.indices.copy(), d.waveform
        over = bool(at[0, 0] < m)
        at[:, 0] = (at[:, 0] - m) % size
        amps = {k: getattr(wave, k) * (turn if over else 1.0)
                for k in ("amp_int_complex", "amp_half_complex")}
        return dataclasses.replace(d, indices=at, waveform=dataclasses.replace(wave, **amps))

    x = sc.grid.axes[0]
    x = Axis(np.concatenate([[0.0], np.cumsum(np.roll(np.diff(x.edges), -m))]),
             "BlochBoundary", "BlochBoundary")
    maps = {k: np.roll(getattr(sc, k), -m, axis=0) for k in (
        "eps_ex", "eps_ey", "eps_ez", "sigma_ex", "sigma_ey", "sigma_ez")}
    tables = {k: dataclasses.replace(getattr(sc, k), cell=cells(getattr(sc, k).cell))
              for k in ("dispersion", "dispersion_mix", "modulation", "tensor")}
    return dataclasses.replace(
        sc, grid=Grid(x, *sc.grid.axes[1:]), bloch_k=(SHIFT, 0.0, 0.0), **maps, **tables,
        dipoles=[dipole(d) for d in sc.dipoles],
        **{k: np.sort(cells(getattr(sc, k))) for k in ("pec_ex", "pec_ey", "pec_ez")})


def test_a_phase_between_periods_goes_with_the_averages_of_a_tensor():
    """Where the period begins is free: with its first cells taken as those of the next period,
    which turns their phase, every field stays what it was. The averages of the full tensor then
    read across the end of the period, which they did not before."""
    steps, m = 120, 4
    how = dict(num_steps=steps, use_shutoff=False, verbose=False, return_fields=True)
    one = cpu_solver.run(_with_phase(_scene(steps)), **how).fields
    two = cpu_solver.run(_with_phase(_scene(steps), m), **how).fields
    for name, field in one.items():
        want = np.roll(field, -m, axis=0)
        want[-m:] *= np.exp(2j * np.pi * SHIFT)
        assert np.abs(want.imag).max() > 0.1 * np.abs(want.real).max()
        assert np.linalg.norm(two[name] - want) < 1e-4 * np.linalg.norm(want), name


# ------------------------------------------------------------ 2. against the GPU solver

@pytest.mark.parametrize("tensor", [True, False])
@pytest.mark.parametrize("kinds", [("Periodic",) * 3, ("PECBoundary", "Periodic", "PMCBoundary"),
                                   ("BlochBoundary", "Periodic", "Periodic")])
def test_the_gpu_solver_gives_the_same_fields(kinds, tensor):
    pytest.importorskip("cupy")
    from openem import solver
    from openem.device import Kernels
    steps = 300
    if kinds[0] == "BlochBoundary":
        sc = _with_phase(_scene(steps), 4)
        sc = sc if tensor else dataclasses.replace(sc, tensor=None)
    else:
        sc = _scene(steps, kinds, tensor)
    gpu = solver.run(sc, num_steps=steps, use_shutoff=False, kernels=Kernels(), verbose=False,
                     return_fields=True)
    cpu = cpu_solver.run(sc, num_steps=steps, use_shutoff=False, verbose=False, return_fields=True)
    for name, want in cpu.fields.items():
        size = np.linalg.norm(want)
        assert size > 0 and np.linalg.norm(gpu.fields[name] - want) < 1e-4 * size, name


# ------------------------------------------------------------ 3. from a simulation

@pytest.fixture
def scene_of():
    pytest.importorskip("tidy3d")
    from openem import scene
    return scene.from_simulation


def _spectrum_peak(trace: np.ndarray, dt: float, lo: float, hi: float) -> float:
    """The frequency between ``lo`` and ``hi`` where a windowed time trace is strongest."""
    t = np.arange(trace.size) * dt
    f = np.linspace(lo, hi, 4001)
    power = np.abs(np.exp(2j * np.pi * np.outer(f, t)) @ (trace * np.hanning(trace.size)))
    return float(f[np.argmax(power)])


def test_a_conducting_cavity_filled_with_a_dispersive_medium(scene_of):
    """A layer of a lossless Lorentz medium between two blocks of a perfect conductor, uniform
    across: it rings where ``f n(f) = c / 2L``, with the n of the medium at that frequency."""
    import tidy3d as td
    med = td.Lorentz(eps_inf=2.0, coeffs=[(1.5, 6e14, 0.0)])
    length = 0.5
    f = np.linspace(1e14, 4e14, 200001)
    n = np.sqrt(np.real(med.eps_model(f)))
    want = float(f[np.argmin(np.abs(f * n - 2.99792458e14 / (2 * length)))])
    sim = td.Simulation(
        size=(0.05, 0.05, 1.0), grid_spec=td.GridSpec.uniform(dl=0.0125), run_time=4e-13,
        structures=[td.Structure(geometry=td.Box(size=(td.inf, td.inf, length)), medium=med),
                    *(td.Structure(geometry=td.Box(center=(0, 0, s * 0.5), size=(td.inf, td.inf, 0.5)),
                                   medium=td.PECMedium()) for s in (-1, 1))],
        sources=[td.UniformCurrentSource(size=(td.inf, td.inf, 0), center=(0, 0, 0.1),
                                         polarization="Ex",
                                         source_time=td.GaussianPulse(freq0=want, fwidth=want / 3))],
        monitors=[td.FieldTimeMonitor(size=(0, 0, 0), center=(0, 0, -0.1), name="t", fields=["Ex"])],
        boundary_spec=td.BoundarySpec.all_sides(td.Periodic()), shutoff=0)
    sc = scene_of(sim)
    assert sc.any_dispersion and sc.pec_ex is not None
    res = cpu_solver.run(sc, use_shutoff=False, verbose=False)
    trace = res.time_samples["t"].reshape(res.time_slots["t"], -1)[:, 0]
    assert _spectrum_peak(trace[trace.size // 5:], sc.dt, 0.8 * want, 1.2 * want) == pytest.approx(
        want, rel=2e-3)


def _pair(extra):
    """A layer of an anisotropic medium with ``extra`` structures, its medium once a full tensor
    (with a diagonal one) and once three media for the three axes."""
    import tidy3d as td
    e, s = (2.0, 3.0, 4.0), (1e-4, 2e-4, 3e-4)
    media = [td.FullyAnisotropicMedium(permittivity=np.diag(e).tolist(),
                                       conductivity=np.diag(s).tolist()),
             td.AnisotropicMedium(**{a * 2: td.Medium(permittivity=p, conductivity=q)
                                     for a, p, q in zip("xyz", e, s)})]
    return [td.Simulation(
        size=(0.6, 0.6, 2.0), grid_spec=td.GridSpec.uniform(dl=0.05), run_time=5e-14,
        structures=[td.Structure(geometry=td.Box(center=(0, 0, 0.3), size=(td.inf, td.inf, 0.6)),
                                 medium=m), *extra],
        sources=[td.PointDipole(center=(0.1, 0, -0.3), polarization=p,
                                source_time=td.GaussianPulse(freq0=3e14, fwidth=1e14))
                 for p in ("Ex", "Ez")],
        monitors=[td.FieldMonitor(size=(td.inf,) * 3, freqs=[3e14], name="all")],
        boundary_spec=td.BoundarySpec.all_sides(td.Periodic()), subpixel=False, shutoff=0)
        for m in media]


def _same(scenes, tol=1e-5):
    full, plain = (cpu_solver.run(sc, use_shutoff=False, verbose=False).field_phasors["all"]
                   for sc in scenes)
    assert np.linalg.norm(plain) > 0
    assert np.linalg.norm(full - plain) < tol * np.linalg.norm(plain)


def test_a_conductor_in_a_fully_anisotropic_medium(scene_of):
    import tidy3d as td
    post = td.Structure(geometry=td.Box(center=(0, 0, 0.1), size=(0.2, 0.2, 0.6)),
                        medium=td.PECMedium())
    scenes = [scene_of(sim) for sim in _pair([post])]
    assert scenes[0].any_tensor and scenes[0].pec_ex is not None and not scenes[1].any_tensor
    _same(scenes)


def test_a_dispersive_medium_against_a_fully_anisotropic_one(scene_of):
    import tidy3d as td
    post = td.Structure(geometry=td.Box(center=(0, 0, 0.0), size=(0.2, 0.2, 0.6)),
                        medium=td.Lorentz(eps_inf=2.0, coeffs=[(1.0, 5e14, 2e13)]))
    cap = td.Structure(geometry=td.Box(center=(0, 0, -0.1), size=(0.1, 0.3, 0.2)),
                       medium=td.PECMedium())
    scenes = [scene_of(sim) for sim in _pair([post, cap])]
    assert scenes[0].any_tensor and scenes[0].any_dispersion and scenes[0].tensor.g is not None
    _same(scenes)


def _wobbling(eps=2.0, freq=5e13, amp=0.3, **other):
    import tidy3d as td
    wave = td.SpaceTimeModulation(
        time_modulation=td.ContinuousWaveTimeModulation(freq0=freq, amplitude=amp),
        space_modulation=td.SpaceModulation(amplitude=1.0))
    return td.Medium(permittivity=eps, modulation_spec=td.ModulationSpec(permittivity=wave), **other)


def test_the_structure_listed_last_has_the_modulation(scene_of):
    """A modulated background, a layer with a modulation of its own, a still block in it and a
    conductor: every edge has the modulation of the medium on top there."""
    import tidy3d as td
    def box(z, dz, medium):
        return td.Structure(geometry=td.Box(center=(0, 0, z), size=(td.inf, td.inf, dz)), medium=medium)
    base = _pair([])[1]
    sc = scene_of(base.updated_copy(
        medium=_wobbling(eps=1.5, freq=4e13, amp=0.1),
        structures=[box(0.0, 1.0, _wobbling()), box(0.1, 0.3, td.Medium(permittivity=3.0)),
                    box(-0.7, 0.2, td.PECMedium())]))
    m = sc.modulation
    assert sorted(m.freq) == [4e13, 5e13]
    z = sc.grid.axes[2].edges[:-1] * 1e6
    ex = m.comp == 0
    at = z[m.cell[ex] % sc.shape[2]]
    freq = np.asarray(m.freq)[m.which[ex]]
    layer = (np.abs(at) < 0.501)
    assert np.all(freq[layer] == 5e13) and np.all(m.amp[ex][layer] == pytest.approx(0.3))
    assert np.all(freq[~layer] == 4e13) and np.all(m.amp[ex][~layer] == pytest.approx(0.1))
    assert not np.any((at > -0.049) & (at < 0.249)), "the still block is modulated"
    assert not np.any(np.isin(m.cell[ex], sc.pec_ex)), "a conducting edge is modulated"
    assert layer.any() and (~layer).any()


def test_a_modulated_conductivity(scene_of):
    """A conductivity ``s0 + s1 cos(w t)`` in a uniform medium: the current of a uniform sheet of
    sources gone, a field uniform in space decays as ``exp(-(s0 t + s1 sin(w t) / w) / eps)``.
    Uniform in space means no curl, so this is the update of the cell and nothing else."""
    import tidy3d as td
    s0, s1, om = 2e-3, 1.5e-3, 2 * np.pi * 5e13                              # S/um
    wave = td.SpaceTimeModulation(
        time_modulation=td.ContinuousWaveTimeModulation(freq0=om / (2 * np.pi), amplitude=s1),
        space_modulation=td.SpaceModulation(amplitude=1.0))
    sim = _pair([])[1].updated_copy(
        structures=[], medium=td.Medium(permittivity=2.0, conductivity=s0,
                                        modulation_spec=td.ModulationSpec(conductivity=wave)),
        sources=[td.UniformCurrentSource(size=(td.inf,) * 3, polarization="Ex",
                                         source_time=td.GaussianPulse(freq0=1e14, fwidth=2e14))],
        monitors=[td.FieldTimeMonitor(size=(0, 0, 0), name="t", fields=["Ex"])], run_time=2e-13)
    sc = scene_of(sim)
    assert sc.modulation.sigma_amp.max() == pytest.approx(s1 * 1e6)
    res = cpu_solver.run(sc, use_shutoff=False, verbose=False)
    trace = res.time_samples["t"].reshape(res.time_slots["t"], -1)[:, 0].astype(float)
    t = np.arange(trace.size) * sc.dt
    level = np.exp(-(s0 * t + s1 * np.sin(om * t) / om) * 1e6 / (2.0 * cpml.EPSILON_0))
    after = t > 2.5e-14                                                  # the source has ended
    ratio = trace[after] / level[after]
    assert abs(ratio[0]) > 0 and np.ptp(ratio) < 2e-3 * abs(ratio[0])


def test_modulated_cells_beside_a_tensor_medium_are_refused(scene_of):
    sim = _pair([])[0]
    import tidy3d as td
    layer = td.Structure(geometry=td.Box(center=(0, 0, 0.8), size=(td.inf, td.inf, 0.4)),
                         medium=_wobbling())
    with pytest.raises(NotImplementedError, match="fully anisotropic"):
        scene_of(sim.updated_copy(structures=[*sim.structures, layer]))
    apart = layer.updated_copy(geometry=td.Box(center=(0, 0, -0.6), size=(td.inf, td.inf, 0.2)))
    sc = scene_of(sim.updated_copy(structures=[*sim.structures, apart]))
    assert sc.any_tensor and sc.any_modulation
