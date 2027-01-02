# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Nonlinear media against closed forms: the index of a wave grows with its intensity, a second and a
third harmonic grow along the way, two-photon absorption takes ``1 / (1 + beta I L)``, and the carriers
it leaves behind. All with plane waves in a column one cell wide."""

import dataclasses
import re

import numpy as np
import pytest

import openem
from openem import em
from openem.cpml import C_0, EPSILON_0
from openem.model import Nonlinearity
from openem.scene import from_simulation, nonlinear

F0 = 2e14
C_UM, EPS_UM = C_0 * 1e6, EPSILON_0 * 1e-6
N0 = 2.0


@pytest.fixture(autouse=True)
def _cpu(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))


def _column(spec, amplitude=0.2, length=3.0, dl=0.02):
    """A long pulse, nearly a continuous wave, through ``length`` of a nonlinear medium between
    two parts with the same linear index; a point monitor before and one after it. The cell is so
    narrow that an amplitude of 0.2 (0.04 W at the crest) makes about 200 V/um."""
    size_z = length + 1.0
    side = em.Boundary.periodic()
    length = length - dl          # the points of the grid on both ends of the box belong to it
    return em.Simulation(
        size=(0.02, 0.02, size_z), run_time=3.5e-13, shutoff=0,
        medium=em.Medium(permittivity=N0 ** 2),
        structures=[em.Structure(
            geometry=em.Box(center=(0, 0, 0), size=(1, 1, length)),
            medium=em.Medium(permittivity=N0 ** 2, nonlinear_spec=spec))],
        sources=[em.PlaneWave(
            center=(0, 0, -size_z / 2 + 0.2), size=(em.inf, em.inf, 0), direction="+",
            source_time=em.GaussianPulse(freq0=F0, fwidth=5e12, amplitude=amplitude))],
        grid_spec=em.GridSpec(grid_x=em.UniformGrid(dl=0.02), grid_y=em.UniformGrid(dl=0.02),
                              grid_z=em.UniformGrid(dl=dl)),
        boundary_spec=em.BoundarySpec(x=side, y=side, z=em.Boundary.pml()),
        monitors=[em.FieldTimeMonitor(name=name, center=(0, 0, z), size=(0, 0, 0), fields=["Ex"],
                                      interval=1)
                  for name, z in (("before", -size_z / 2 + 0.4), ("after", size_z / 2 - 0.4))])


def _spec(*models):
    return em.NonlinearSpec(models=models)


class _Wave:
    """What one monitor saw: the complex envelope of the pulse and its value at the crest."""

    def __init__(self, data, name, harmonic=1):
        self.field = ex = np.asarray(data[name].Ex).ravel()
        self.dt = data.simulation.dt
        self.t = np.arange(ex.size) * self.dt
        carrier = 2.0 * ex * np.exp(2j * np.pi * harmonic * F0 * self.t)
        width = int(round(3.0 / F0 / self.dt))                   # an average over 3 periods
        self.envelope = np.convolve(carrier, np.hanning(width) / np.hanning(width).sum(), "same")
        self.crest = int(np.argmax(np.abs(self.envelope)))
        self.top = self.envelope[self.crest]

    @property
    def intensity(self):
        return 0.5 * C_UM * EPS_UM * N0 * np.abs(self.envelope) ** 2


def _run(spec, harmonic=1, **kw):
    data = openem.run(_column(spec, **kw))
    return _Wave(data, "before"), _Wave(data, "after", harmonic)


@pytest.mark.parametrize("model", ["kerr", "chi3"])
def test_the_index_grows_with_the_intensity(model):
    n2 = 1e-4
    spec = _spec(em.KerrNonlinearity(n2=n2)) if model == "kerr" else _spec(
        em.NonlinearSusceptibility(chi3=4 / 3 * N0 ** 2 * EPS_UM * C_UM * n2))
    before, after = _run(spec)
    plain_before, plain_after = _run(None)
    want = 2 * np.pi * F0 / C_UM * n2 * before.intensity.max() * 3.0
    assert 0.05 < want < 0.2
    shift = np.angle(after.top / before.top / (plain_after.top / plain_before.top))
    assert shift == pytest.approx(want, rel=0.03)


def test_a_third_harmonic_grows_along_the_way():
    chi3 = 2e-7
    before, after = _run(_spec(em.NonlinearSusceptibility(chi3=chi3)), harmonic=3, dl=0.01)
    want = 3 * 2 * np.pi * F0 * chi3 * abs(before.top) ** 3 * 3.0 / (8 * N0 * C_UM)
    assert abs(after.top) == pytest.approx(want, rel=0.05)


@pytest.mark.parametrize("sign", [1, -1])
def test_a_second_harmonic_grows_along_the_way(sign):
    """With its phase, which tells the sign of chi2. Little of the first wave is used up. What the average
    over three periods leaves of the first wave at twice its frequency is taken off: it is there without the
    nonlinear medium as well."""
    chi2 = sign * 5e-5
    data, plain = (openem.run(_column(spec, dl=0.01))
                   for spec in (_spec(em.SecondOrderSusceptibility(chi2=chi2)), None))
    first, second, none = (_Wave(d, "after", n) for d, n in ((data, 1), (data, 2), (plain, 2)))
    want = 1j * 2 * np.pi * F0 * chi2 * first.top ** 2 * 3.0 / (2 * N0 * C_UM)
    assert 0.02 < abs(want / first.top) < 0.1
    assert second.envelope[first.crest] - none.envelope[first.crest] == pytest.approx(want, rel=0.02)


def test_two_photon_absorption():
    beta = 1e-3
    before, after = _run(_spec(em.TwoPhotonAbsorption(beta=beta)))
    absorbed = beta * before.intensity.max() * 3.0
    assert 0.1 < absorbed < 0.6
    assert after.intensity.max() == pytest.approx(before.intensity.max() / (1 + absorbed), rel=0.01)


@pytest.mark.parametrize("sigma, c_e, c_h", [(6e-6, 0.0, 0.0), (0.0, -6e-7, -4e-6)],
                         ids=["absorb", "change the index"])
def test_free_carriers(sigma, c_e, c_h):
    """One effect at a time: an index that changes during the pulse also moves some of its energy
    in time, which the slices below leave out."""
    beta, length = 1e-5, 3.0
    before, after = _run(_spec(em.TwoPhotonAbsorption(
        beta=beta, tau=1e-9, sigma=sigma, c_e=c_e, e_e=1.0, c_h=c_h, e_h=0.8)))
    plain_before, plain_after = _run(None)
    # Slice by slice in the time frame of the pulse: dN/dt = beta I^2 / (2 h f), of which none
    # decays during the pulse, and dI/dz = -beta I^2 - sigma N I. The mean of the fourth power of
    # the field over a period, 3/8 of that of its amplitude, gives I^2 without smoothing.
    k0, slices = 2 * np.pi * F0 / C_UM, 100
    dz, part, turn = length / slices, 1.0, 0.0
    squared = 8 / 3 * (0.5 * C_UM * EPS_UM * N0) ** 2 * before.field ** 4
    for _ in range(slices):
        n = np.cumsum(beta * squared * part ** 2) * before.dt / (4 * np.pi * nonlinear.HBAR * F0)
        turn = turn + k0 * (c_e * n + c_h * n ** 0.8) * dz
        part = part * np.exp(-(beta * before.intensity * part + sigma * n) * dz)
    at = before.crest
    loss = -np.log(part[at])
    assert 0.05 < loss + abs(turn[at]) < 0.5
    passed = (after.envelope[plain_after.crest] / before.envelope[plain_before.crest]
              / (plain_after.top / plain_before.top))
    if sigma:
        assert -2 * np.log(abs(passed)) == pytest.approx(loss, rel=0.02)
    else:
        assert np.angle(passed) == pytest.approx(turn[at], rel=0.02)


@pytest.mark.parametrize("engine", ["cpu", "gpu"])
def test_the_carriers_over_time(engine, monkeypatch, tmp_path):
    """A monitor of the carriers has the solution of dN/dt = beta I^2 / (2 h f) - N / tau with the
    field at its place, and nothing outside the medium. The scene file keeps it."""
    from openem import serialize
    if engine == "gpu":
        pytest.importorskip("cupy")
        monkeypatch.setenv("OPENEM_ENGINE", "gpu")
    beta, tau = 1e-3, 3e-14
    sim = _column(_spec(em.TwoPhotonAbsorption(beta=beta, tau=tau)), length=1.0)
    places = dict(inside=0.1, outside=0.7)
    sim = sim.updated_copy(monitors=[
        *(em.AuxFieldTimeMonitor(name=n, center=(0, 0, z), size=(0, 0, 0), fields=["Nfx", "Nfy"],
                                 start=5e-14, interval=2) for n, z in places.items()),
        em.FieldTimeMonitor(name="field", center=(0, 0, 0.1), size=(0, 0, 0), fields=["Ex"])])
    data = openem.run(sim)
    field, dt = data["field"].Ex.values.ravel(), sim.dt
    made = beta * 8 / 3 * (0.5 * C_UM * EPS_UM * N0) ** 2 * field ** 4 / (4 * np.pi * nonlinear.HBAR * F0)
    want = np.zeros(field.size)
    for i in range(1, field.size):
        want[i] = want[i - 1] * np.exp(-dt / tau) + 0.5 * dt * (made[i] + made[i - 1])
    seen = data["inside"].Nfx
    at = np.round(seen.coords["t"].values / dt).astype(int)
    assert at[1] - at[0] == 2 and at[0] == np.ceil(5e-14 / dt)
    np.testing.assert_allclose(seen.values.ravel(), want[at], atol=2e-3 * want.max())
    assert want.max() > 0 and not data["inside"].Nfy.values.any()
    assert not data["outside"].Nfx.values.any() and data["inside"].Nfz is None
    scene = from_simulation(sim)
    serialize.save(scene, tmp_path / "scene.npz")
    again = serialize.load(tmp_path / "scene.npz")
    assert again.carrier_time_monitors == scene.carrier_time_monitors
    assert np.array_equal(again.nonlinear.cell, scene.nonlinear.cell)
    assert np.array_equal(again.nonlinear.table, scene.nonlinear.table)


@pytest.mark.parametrize("sign", [1, -1])
def test_a_front_that_becomes_a_jump_is_told(sign, capsys):
    """The field E travels at ``c / sqrt(eps + 2 chi2 E)``, so a wave of the amplitude A breaks after
    ``c n / (w |chi2| A)``. Half that way says nothing, and twice the way does, while the crest of the pulse
    is in the medium: what runs ahead of it is weaker and breaks later."""
    amplitude, length = 0.2, 6.0
    _, plain = _run(None, length=length, dl=0.01)
    top = abs(plain.top)
    for ways in (0.5, 2.0):
        chi2 = sign * ways * C_UM * N0 / (2 * np.pi * F0 * top * length)
        capsys.readouterr()
        openem.run(_column(_spec(em.SecondOrderSusceptibility(chi2=chi2)), amplitude, length, 0.01))
        told = re.findall(r"after step (\d+) .* a front has become", capsys.readouterr().out)
        if ways < 1:
            assert not told
            continue
        leaves = plain.crest * plain.dt
        assert len(told) == 1
        assert leaves - length * N0 / C_UM < int(told[0]) * plain.dt < leaves


def test_a_smooth_wave_on_coarse_cells_is_not_told(capsys):
    """With 15 cells in a wavelength the field of any wave changes by 0.4 of its largest from cell to cell."""
    openem.run(_column(_spec(em.SecondOrderSusceptibility(chi2=5e-5)), dl=0.05))
    assert "a front has become" not in capsys.readouterr().out


def test_which_cells_are_nonlinear():
    """The structure listed last has a cell, conductors keep theirs, and a medium without a model
    or with models that do nothing has no entry."""
    box = [em.Box(center=(0, 0, z), size=(1, 1, 0.4)) for z in (-0.2, 0.0, 0.2)]
    kerr = em.Medium(permittivity=4.0, nonlinear_spec=_spec(em.NonlinearSusceptibility(chi3=1e-6)))

    def entries(*media):
        sim = em.Simulation(
            size=(0.4, 0.4, 1.2), run_time=1e-14, grid_spec=em.GridSpec.uniform(dl=0.1),
            structures=[em.Structure(geometry=g, medium=m) for g, m in zip(box, media)],
            sources=[em.PointDipole(center=(0, 0, 0.5), polarization="Ex",
                                    source_time=em.GaussianPulse(freq0=F0, fwidth=4e13))],
            boundary_spec=em.BoundarySpec.all_sides(em.Periodic()))
        table = from_simulation(sim).nonlinear
        return 0 if table is None else table.n_entry

    plain = em.Medium(permittivity=2.0)
    alone = entries(kerr)
    assert alone > 0
    assert 0 < entries(kerr, plain) < alone                     # the later box takes a part
    assert entries(plain, kerr) == entries(kerr)
    assert entries(kerr, em.PEC) == entries(kerr, plain)
    assert entries(plain) == 0
    assert entries(em.Medium(nonlinear_spec=_spec(em.NonlinearSusceptibility()))) == 0


def test_a_scene_saved_before_the_second_order_is_read(tmp_path):
    """Files up to version 15 have a table without the last column, which is that of the second order."""
    from openem import serialize

    scene = from_simulation(_column(_spec(em.NonlinearSusceptibility(chi3=1e-7))))
    with np.load(serialize.save(scene, tmp_path / "new.npz"), allow_pickle=False) as z:
        old = dict(z)
    assert old["nonlinear_table"].shape[1] == len(Nonlinearity.PARAMETERS) == 10
    old["nonlinear_table"], old["format_version"] = old["nonlinear_table"][:, :9], np.array(15)
    np.savez(tmp_path / "old.npz", **old)
    again = serialize.load(tmp_path / "old.npz").nonlinear
    assert np.array_equal(again.table, scene.nonlinear.table) and not again.table[:, 9].any()


def test_coefficients_of_the_carriers():
    """The step of N solves dN/dt = gen u^4 - N / tau to second order: the steady state is exact."""
    row = dict.fromkeys(Nonlinearity.PARAMETERS, 0.0) | {"gen": 3.0, "tau": 2e-12, "chi3": 1.0}
    table = Nonlinearity(comp=np.zeros(1, np.int32), cell=np.zeros(1, np.int32),
                         which=np.zeros(1, np.int32), table=np.array([list(row.values())]),
                         scale=1.0)
    _, _, _, keep, add, *_ = table.coefficients(1e-15)[0]
    assert add / (1 - keep) == pytest.approx(3.0 * 2e-12, rel=1e-12)
    assert keep == pytest.approx(np.exp(-1e-15 / 2e-12), rel=1e-9)


@pytest.mark.parametrize("complex_fields", [False, True])
def test_the_gpu_solver_gives_the_same_fields(complex_fields):
    """A plain, a dispersive and a carrier-generating medium side by side in strong fields. The
    numpy solver shares no code with the GPU solver in the time loop."""
    pytest.importorskip("cupy")
    from openem import cpu_solver, solver
    from openem.device import Kernels
    models = (em.NonlinearSusceptibility(chi3=1e-3),
              em.TwoPhotonAbsorption(beta=1e-2, tau=1e-12, sigma=1e-3, c_e=-1e-4, c_h=-1e-3,
                                     e_h=0.8), em.SecondOrderSusceptibility(chi2=-5e-3))
    media = [em.Medium(permittivity=3.0, conductivity=1e-3, nonlinear_spec=_spec(models[0])),
             em.Lorentz(eps_inf=2.0, coeffs=[(1.0, 5e14, 1e13)], nonlinear_spec=_spec(models[2])),
             em.Medium(permittivity=2.5, nonlinear_spec=_spec(*models))]
    sim = em.Simulation(
        size=(1.2, 0.8, 0.8), run_time=5e-14, subpixel=False,
        grid_spec=em.GridSpec.uniform(dl=0.05),
        structures=[em.Structure(geometry=em.Box(center=(x, 0, 0), size=(0.4, 0.5, 0.6)), medium=m)
                    for x, m in zip((-0.4, 0.0, 0.4), media)],
        sources=[em.PointDipole(center=(0.1, 0.1, 0.05), polarization=p,
                                source_time=em.GaussianPulse(freq0=F0, fwidth=4e13, amplitude=0.002))
                 for p in ("Ex", "Ez")],
        boundary_spec=em.BoundarySpec(x=em.Boundary.pml(num_layers=6), y=em.Boundary.periodic(),
                                      z=em.Boundary.periodic()))
    sc = from_simulation(sim)
    assert sc.nonlinear.carriers
    linear = dataclasses.replace(sc, nonlinear=None)
    how = dict(num_steps=300, use_shutoff=False, verbose=False, return_fields=True,
               force_complex=complex_fields)
    gpu = solver.run(sc, kernels=Kernels(), **how)
    cpu, plain = (cpu_solver.run(s, **how) for s in (sc, linear))
    for name, want in cpu.fields.items():
        size = np.linalg.norm(want)
        assert np.linalg.norm(plain.fields[name] - want) > 0.03 * size, name
        assert np.linalg.norm(gpu.fields[name] - want) < 1e-4 * size, name
