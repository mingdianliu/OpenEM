# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Lumped ports on the solver, against answers with no free parameters.

**An ideal two-plate line.** Two PEC plates (the z boundaries) with periodic x make a transmission
line along y of impedance ``Z0 = eta0 H / W`` that carries a pure TEM wave, so the 3D scheme
reduces to the 1D Yee scheme, for which everything is known in closed form: seen from its nodes,
the discrete line is a transmission line with the numerical wavenumber ``k`` of the scheme and the
impedance ``Z0 / cos(k dy / 2)``; and the voltage a port reports is the step average, a factor
``cos(pi f dt)``. A port across the line therefore has to reproduce

- two matched halves in parallel:          ``Y = 2 / Zd``
- one half replaced by a shorted stub:     ``Y = 1 / Zd + 1 / (j Zd tan(k L))``
- a second, terminated port a way along:   the textbook line formulas with ``Zd`` and ``k``

to the accuracy of the absorbing boundary, far below the difference between these expressions and
their continuum versions (about 1 % at 20 cells per wavelength). A port voltage sampled at the wrong
half step would be off by ``pi f dt``, some 5 %.

**Power balance.** In a lossless structure the power a port delivers, ``Re(V I*) / 2``, has to
leave through any closed surface around it. A dipole antenna in open space, fed across its gap and
enclosed in a box of flux monitors, ties the port quantities to the field solution for the port
shapes with no closed form (a wire, a sheet, a block), and it checks that frequency-domain monitor
data are normalized to a 1 V source.

**Both solvers.** Every test runs on the GPU solver where cupy is installed, and on the numpy
solver (``OPENEM_ENGINE=cpu``) everywhere, so these answers are also checked on a machine without
a GPU.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

from openem import ports, rf  # noqa: E402
from openem.nb import backend  # noqa: E402
from openem.ports import LumpedPort  # noqa: E402

EPS0 = 8.8541878128e-12
MU0 = 4e-7 * np.pi
C0 = 1.0 / np.sqrt(EPS0 * MU0)
ETA0 = np.sqrt(MU0 / EPS0)

DL = 250.0                       # um
NX = NZ = 4                      # one period wide, the gap high: W = H = 1 mm, Z0 = eta0
Z0 = ETA0 * NZ / NX
FREQS = np.linspace(20e9, 60e9, 9)          # 60 down to 20 cells per wavelength
FAR = 1.0e6                      # um, well outside every domain used here


@pytest.fixture(autouse=True, params=["gpu", "cpu"])
def engine(request, tmp_path, monkeypatch):
    """The solver a test runs on, and a working directory of its own."""
    if request.param == "gpu":
        pytest.importorskip("cupy")
    monkeypatch.setenv("OPENEM_ENGINE", request.param)
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    return request.param


def _line(ny=120, structures=(), run_time=2.0e-9):
    return td.Simulation(
        size=(NX * DL, ny * DL, NZ * DL),
        grid_spec=td.GridSpec.uniform(dl=DL),
        run_time=run_time, shutoff=0,
        structures=list(structures),
        boundary_spec=td.BoundarySpec(
            x=td.Boundary.periodic(), y=td.Boundary.pml(),
            z=td.Boundary(minus=td.PECBoundary(), plus=td.PECBoundary())),
        medium=td.Medium(permittivity=1.0), subpixel=False)


def _across(name, y_um, r):
    """A port over the whole cross-section of the line at ``y``."""
    return LumpedPort(name, (0.0, y_um, 0.0), (NX * DL, 0.0, NZ * DL), voltage_axis=2, impedance=r)


def _discrete_line(freqs, dt, dy):
    """``(k, Zd, avg)`` of the 1D Yee line: numerical wavenumber, impedance seen from the nodes,
    and the factor of the step average."""
    half_w = np.pi * freqs * dt
    half_k = np.arcsin(np.sin(half_w) * dy / (C0 * dt))
    return 2.0 * half_k / dy, Z0 / np.cos(half_k), np.cos(half_w)


def _report(tag, **vals):
    print(f"PORTCHK|{os.environ.get('OPENEM_ENGINE')}|{tag}|"
          + "|".join(f"{k}={v:.3e}" for k, v in vals.items()), flush=True)


def test_port_across_a_matched_line():
    for r in (50.0, 0.5 * Z0, 500.0):
        data = rf.solve(_line(), [_across("p", 0.0, r)], FREQS, verbose=False)
        dt = float(data.sim_data["p"].simulation.dt)
        _, zd, avg = _discrete_line(FREQS, dt, DL * 1e-6)
        z_exact = avg * zd / 2.0
        s_exact = (z_exact - r) / (z_exact + r)
        s_cont = (Z0 / 2 - r) / (Z0 / 2 + r)
        s11 = data.s[:, 0, 0]
        err = np.max(np.abs(s11 - s_exact))
        gap = np.max(np.abs(s_exact - s_cont))
        _report("matched", R=r, err_exact=err, exact_vs_continuum=gap, tail=data.tail["p"],
                z_err=np.max(np.abs(data.z_in("p") / z_exact - 1.0)))
        assert err < 5e-4, f"R = {r}: S11 off the exact discrete answer by {err:.2e}"
        assert data.tail["p"] < 1e-4
        if r != 0.5 * Z0:
            assert err < 0.2 * gap          # it is the discrete answer that is reproduced
        # port quantities are consistent: accepted power = available power (1 - |S11|^2)
        np.testing.assert_allclose(data.power_accepted("p"),
                                   data.power_available("p") * (1 - np.abs(s11) ** 2), rtol=1e-9)


def test_a_port_drawn_between_two_grid_planes_is_the_port_on_the_nearest_one():
    """A port without thickness is taken at the nearest grid plane, and its voltage is read
    there. Drawn 0.3 cells from the plane, it gives the numbers of the port drawn on it."""
    on = rf.solve(_line(), [_across("p", 0.0, 50.0)], FREQS, verbose=False, task_name="on")
    off = rf.solve(_line(), [_across("p", 0.3 * DL, 50.0)], FREQS, verbose=False,
                   task_name="off")
    np.testing.assert_allclose(off.s, on.s, rtol=0, atol=1e-12)
    np.testing.assert_allclose(off.z_in("p"), on.z_in("p"), rtol=1e-12)


def test_shorted_stub():
    length = 40 * DL                                   # 10 mm: resonant at 15, 30, 45, 60 GHz
    wall = td.Structure(
        geometry=td.Box.from_bounds((-FAR, length - 0.25 * DL, -FAR), (FAR, FAR, FAR)),
        medium=td.PECMedium())
    r = 50.0
    data = rf.solve(_line(structures=[wall], run_time=6.0e-9), [_across("p", 0.0, r)], FREQS,
                    verbose=False)
    dt = float(data.sim_data["p"].simulation.dt)
    k, zd, avg = _discrete_line(FREQS, dt, DL * 1e-6)
    with np.errstate(divide="ignore"):
        y = 1.0 / zd + 1.0 / (1j * zd * np.tan(k * length * 1e-6))
    gam = (avg - r * y) / (avg + r * y)                # (Z - R)/(Z + R) with Z = avg / y
    beta = 2 * np.pi * FREQS / C0
    with np.errstate(divide="ignore"):
        y_c = 1.0 / Z0 + 1.0 / (1j * Z0 * np.tan(beta * length * 1e-6))
    gam_c = (1 - r * y_c) / (1 + r * y_c)
    err = np.max(np.abs(data.s[:, 0, 0] - gam))
    _report("stub", err_exact=err, exact_vs_continuum=np.max(np.abs(gam - gam_c)),
            tail=data.tail["p"])
    assert err < 2e-3, f"S11 off the exact discrete answer by {err:.2e}"
    assert err < 0.2 * np.max(np.abs(gam - gam_c))
    # sign convention: a stub shorter than a quarter wave is an inductor, +j
    f_low = FREQS < C0 / (4 * length * 1e-6)
    assert not np.any(f_low) or np.all(np.imag(data.z_in("p")[f_low]) > 0)
    assert np.all(np.abs(data.s[:, 0, 0]) <= 1.0 + 1e-6)


def test_a_band_that_starts_low(monkeypatch, capsys):
    """From 6 MHz to 60 GHz between two shorts, 6 and 10 mm away: a coil at the lowest frequency, where the
    pulse has a ten-thousandth of its peak. What still rings when the run ends at the shutoff that a
    description has by default is as large there as the pulse. The fit of the end of the record gives it."""
    walls = [td.Structure(geometry=td.Box.from_bounds((-FAR, a, -FAR), (FAR, b, FAR)), medium=td.PECMedium())
             for a, b in ((-FAR, -23.75 * DL), (39.75 * DL, FAR))]
    sim = _line(structures=walls, run_time=2.0e-8).updated_copy(shutoff=1e-6)
    band, r = np.geomspace(6e6, 60e9, 41), 50.0

    def solved(freqs, **more):
        data = rf.solve(sim, [_across("p", 0.0, r)], freqs, **more)
        k, zd, avg = _discrete_line(freqs, float(data.sim_data["p"].simulation.dt), DL * 1e-6)
        y = sum(1.0 / (1j * zd * np.tan(k * n * DL * 1e-6)) for n in (24, 40))
        return data, np.abs(data.s[:, 0, 0] - (avg - r * y) / (avg + r * y))

    data, off = solved(band, verbose=False)
    with monkeypatch.context() as patch:
        patch.setattr(rf, "WEAK", 0.0)
        _, without = solved(band, verbose=False)
    _report("low", err=off.max(), err_without=without.max(), estimate=data.truncation["p"])
    assert off.max() < 1e-3 and without.max() > 0.1
    assert off.max() < data.truncation["p"] < rf.TRUNCATION_NOTE and data.sure["p"] == band[0]
    # at 600 Hz the rounding of the run counts, and the note says up to where
    data, off = solved(np.r_[6e2, band], verbose=True)
    _report("lower", err=off.max(), estimate=data.truncation["p"], sure=data.sure["p"])
    assert off[0] < data.truncation["p"] and data.truncation["p"] > rf.TRUNCATION_NOTE
    assert data.sure["p"] == band[0]
    assert "below 0.006 GHz the S-parameters are not reliable" in capsys.readouterr().out


def test_a_resonator_that_still_rings_is_said_to(capsys):
    """A line between two shorts with a port of 5 kohm, which rings for long, in a band where the pulse is
    strong: nothing is added to what was recorded, and the note is the one on the length of the run."""
    walls = [td.Structure(geometry=td.Box.from_bounds((-FAR, a, -FAR), (FAR, b, FAR)), medium=td.PECMedium())
             for a, b in ((-FAR, -23.75 * DL), (39.75 * DL, FAR))]
    band = np.linspace(20e9, 60e9, 41)
    data = rf.solve(_line(structures=walls, run_time=1.0e-9), [_across("p", 0.0, 5e3)], band)
    t, v, t_half, v_step, v_bar, t_source = rf._record(data.sim_data["p"], data.ports, band, "p")
    pulse = rf._source_transform(data.sim_data["p"].simulation, "p", t_source, band)
    np.testing.assert_array_equal(data.s[:, :, 0], ports.s_column(v_bar, pulse, np.array([5e3]), 0).T)
    said = ports.truncation_error(v_step, t_half, pulse, band, np.array([5e3]), 0,
                                  rf._over(data.sim_data["p"].simulation))
    assert data.truncation["p"] == said
    assert data.truncation["p"] > rf.TRUNCATION_NOTE and np.isnan(data.sure["p"]) and not data.decayed["p"]
    _report("rings", truncation=data.truncation["p"])
    assert "Increase run_time" in capsys.readouterr().out


def test_two_ports_on_a_line():
    d = 40 * DL
    r1, r2 = 50.0, 120.0
    p1, p2 = _across("a", -d / 2, r1), _across("b", d / 2, r2)
    data = rf.solve(_line(run_time=3.0e-9), [p1, p2], FREQS, verbose=False)
    dt = float(data.sim_data["a"].simulation.dt)
    k, zd, avg = _discrete_line(FREQS, dt, DL * 1e-6)
    ph = np.exp(-1j * k * d * 1e-6)

    def column(r_drive, r_load):
        """S_dd and S_ld with the driven port of resistance ``r_drive``."""
        y_load = 1.0 / zd + avg / r_load               # far half of the line plus the resistor
        g = (1.0 / zd - y_load) / (1.0 / zd + y_load)
        y_seen = 1.0 / zd + (1.0 / zd) * (1 - g * ph ** 2) / (1 + g * ph ** 2)
        z = avg / y_seen
        s_dd = (z - r_drive) / (z + r_drive)
        v_ratio = (1 + g) * ph / (1 + g * ph ** 2)     # node voltage at the load over the driven
        s_ld = (1 + s_dd) * v_ratio * np.sqrt(r_drive / r_load)
        return s_dd, s_ld

    s11, s21 = column(r1, r2)
    s22, s12 = column(r2, r1)
    want = np.empty_like(data.s)
    want[:, 0, 0], want[:, 1, 0], want[:, 1, 1], want[:, 0, 1] = s11, s21, s22, s12
    err = np.max(np.abs(data.s - want))
    recip = np.max(np.abs(data.s[:, 0, 1] - data.s[:, 1, 0]))
    _report("two_ports", err_exact=err, reciprocity=recip,
            tail=max(data.tail.values()))
    assert err < 1e-3, f"S-matrix off the exact discrete answer by {err:.2e}"
    assert recip < 1e-4, f"S12 and S21 differ by {recip:.2e}"
    # nothing is created: the columns of S have norm below 1 (the rest leaves along the line)
    assert np.all(np.sum(np.abs(data.s) ** 2, axis=1) < 1.0)
    z = data.z_matrix()
    np.testing.assert_allclose(z[:, 0, 1], z[:, 1, 0], rtol=2e-3)


def test_two_ports_driven_together():
    d = 40 * DL
    r = np.array([50.0, 120.0])
    p1, p2 = _across("a", -d / 2, r[0]), _across("b", d / 2, r[1])
    sim = _line(run_time=3.0e-9)
    one = rf.solve(sim, [p1, p2], FREQS, verbose=False)
    delay = 7.3e-12                                    # 0.15 to 0.44 of a period
    both = rf.solve_together(sim, [p1, p2], FREQS, delays={"b": delay}, verbose=False)
    assert both.driven == ["a", "b"]
    lag = np.exp(-2j * np.pi * FREQS * delay)          # a later start, in the exp(+j w t) convention
    err_source = np.max(np.abs(both.source - np.stack([np.ones_like(lag), lag])))
    # linearity: the waves that leave are S times the waves that enter, V_source / (2 sqrt(R))
    a = both.source.T / (2.0 * np.sqrt(r))[None, :]                       # (nf, nport)
    b = np.einsum("fij,fj->fi", one.s, a)
    err = np.max(np.abs(both.reflection.T - b / a))
    # power: what the two ports deliver is what was available minus what they send back
    back = np.sum(np.abs(a) ** 2 * np.abs(both.reflection.T) ** 2, axis=1) / 2.0
    err_power = np.max(np.abs(both.power_accepted() - (both.power_available() - back)))
    _report("together", err_reflection=err, err_source=err_source, err_power=err_power,
            largest=np.max(np.abs(both.reflection)), tail=both.tail)
    assert err_source < 2e-5, f"the source of the delayed port is off by {err_source:.2e}"
    assert err < 2e-5, f"active reflection off the sum of the S-matrix columns by {err:.2e}"
    assert err_power < 1e-9 * np.max(both.power_available())
    np.testing.assert_allclose(both.power_available(), np.sum(1.0 / (8.0 * r)), rtol=2e-5)
    np.testing.assert_allclose(both.active_impedance("b"), both.v[1] / both.i[1])
    # with one port driven it is that column of the S-matrix
    alone = rf.solve_together(sim, [p1, p2], FREQS, drive="b", verbose=False)
    assert alone.driven == ["b"] and np.all(np.isnan(alone.reflection[0]))
    np.testing.assert_allclose(alone.active_reflection("b"), one.s[:, 1, 1], atol=1e-12)


def test_feeds_with_an_amplitude_and_a_phase():
    """Two ports fed in one run with different voltages and phases: what comes back at each is the
    sum of the columns of the S-matrix with those weights, whatever the library of the simulation."""
    d, band = 40 * DL, FREQS[:5]                       # 20 to 40 GHz: a phase needs less than 1 to 2.5
    p1, p2 = _across("a", -d / 2, 50.0), _across("b", d / 2, 120.0)
    sim = _line(run_time=3.0e-9)
    one = rf.solve(sim, [p1, p2], band, verbose=False)
    feeds = {"a": 2.0, "b": 0.6 * np.exp(0.7j)}
    both = rf.solve_together(sim, [p1, p2], band, feeds=feeds, verbose=False)
    weight = np.array([1.0, feeds["b"] / feeds["a"]])
    err_source = np.max(np.abs(both.source - weight[:, None]))
    a = weight / (2.0 * np.sqrt([50.0, 120.0]))
    err = np.max(np.abs(both.reflection.T - np.einsum("fij,j->fi", one.s, a) / a))
    _report("feeds", err_reflection=err, err_source=err_source, tail=both.tail)
    assert err_source < 3e-3, f"the feed of the second port is off by {err_source:.2e}"
    assert err < 3e-3, f"active reflection off the sum of the S-matrix columns by {err:.2e}"
    for name in ("a", "b"):
        np.testing.assert_allclose(both.s_param(name, name), both.active_reflection(name), rtol=1e-9)
    assert both.truncation < 1e-3
    with pytest.raises(ValueError, match="so wide a band"):
        rf.solve_together(sim, [p1, p2], FREQS, feeds=feeds, verbose=False)


def test_a_record_too_long_to_store_is_sampled(monkeypatch):
    """A run whose port voltages cannot be stored at every step records them every few steps and
    gives the same S-matrix. Here the store is made small instead of the run long: the band is
    ten times lower than the mesh needs, as it is in a run of millions of steps."""
    from openem.scene import boundaries
    from openem.scene import monitors as scene_monitors

    freqs = np.linspace(2e9, 6e9, 9)                # 600 down to 200 cells per wavelength
    d = 40 * DL
    ports = [_across("a", -d / 2, 50.0), _across("b", d / 2, 120.0)]
    sim = _line(run_time=3.0e-9)
    attached = rf.attach(sim, ports, drive="a", source_time=rf.default_source_time(freqs))
    records = [m for m in attached.monitors if m.name.startswith("__openem_port_")]
    grid = boundaries.build_grid(attached)

    def room(step):
        """Bytes of the records of both ports, with one sample in ``step``."""
        return sum(scene_monitors.time_buffer_bytes(attached, m, grid, step) for m in records)

    def steps(data):
        return {int(m.interval) for run in data.sim_data.values() for m in run.simulation.monitors
                if m.name.startswith("__openem_port_")}

    full = rf.solve(sim, ports, freqs, verbose=False)
    assert steps(full) == {1}

    # room for one sample in eight
    monkeypatch.setattr(scene_monitors, "TIME_BUFFER_LIMIT_BYTES", room(8))
    sampled = rf.solve(sim, ports, freqs, verbose=False)
    assert steps(sampled) == {8}
    t_full, v_full = full.voltage_time["a"]
    t_some, v_some = sampled.voltage_time["a"]
    np.testing.assert_allclose(t_some, t_full[::8][:t_some.size], rtol=1e-12)
    # the same run: the samples are the voltages of every eighth step, to the rounding of the sum
    np.testing.assert_allclose(v_some, v_full[:, ::8][:, :t_some.size], rtol=1e-12, atol=0)
    err = np.max(np.abs(sampled.s - full.s))
    _report("sampled_record", err=err, truncation=max(sampled.truncation.values()),
            truncation_full=max(full.truncation.values()))
    # the two records end two steps apart; what is left of the ringing there is the difference
    assert err < 1e-5, f"the sampled record moves the S-matrix by {err:.2e}"
    for name in ("a", "b"):
        np.testing.assert_allclose(sampled.z_in(name), full.z_in(name), rtol=1e-5)
        assert sampled.decayed[name] == full.decayed[name]
        assert sampled.truncation[name] < 3 * full.truncation[name] + 1e-9

    # as far apart as the pulse allows, two and a half samples in a period of 15 GHz
    most = int(1.0 / (2.5 * 15e9 * float(attached.dt)))
    assert most > 40
    monkeypatch.setattr(scene_monitors, "TIME_BUFFER_LIMIT_BYTES", room(most))
    sampled = rf.solve(sim, ports, freqs, verbose=False)
    err = np.max(np.abs(sampled.s - full.s))
    _report("sampled_record", most=most, err=err)
    assert steps(sampled) == {most} and err < 1e-4
    # room for one sample in twice as many steps: the samples would not resolve the pulse, so every step is
    # asked for and the solver refuses the run
    monkeypatch.setattr(scene_monitors, "TIME_BUFFER_LIMIT_BYTES", room(2 * most))
    with pytest.raises(Exception, match="time-domain buffer"):
        rf.solve(sim, ports, freqs, verbose=False)


def test_only_a_pulse_of_known_spectrum_is_sampled(monkeypatch):
    """One that is not Gaussian, or starts late and so with a step, has more above the band than counted."""
    from openem.scene import boundaries
    from openem.scene import monitors as scene_monitors
    sim, port, name = _line(run_time=3.0e-10), _across("a", 0.0, 50.0), ports.monitor_name("a")
    usual = td.GaussianPulse(freq0=4e9, fwidth=2e9)
    for pulse, sampled in ((usual, True), (usual.updated_copy(offset=4.0), False),
                           (td.ContinuousWave(freq0=4e9, fwidth=2e9), False)):
        run = rf.attach(sim, [port], drive="a", source_time=pulse)
        record = next(m for m in run.monitors if m.name == name)
        size = scene_monitors.time_buffer_bytes(run, record, boundaries.build_grid(run), 1)
        with monkeypatch.context() as patch:
            patch.setattr(scene_monitors, "TIME_BUFFER_LIMIT_BYTES", size // 4)
            assert (rf.record_interval(run, [name], pulse) > 1) is sampled


@pytest.mark.parametrize("shape", ["wire", "sheet", "block"])
def test_power_leaves_through_a_box_around_a_dipole(shape, engine):
    """A dipole antenna in open space, fed across its gap: the power the port delivers is the power
    that crosses a closed box around the antenna. The arms are as wide as the port."""
    if engine == "cpu" and (shape != "wire" or os.environ.get("OPENEM_SLOW_TESTS") != "1"):
        pytest.skip("330,000 cells for 4,200 steps takes the numpy solver about half a minute: "
                    "the wire runs with OPENEM_SLOW_TESTS=1")
    gap, arm = 2, 11                                    # cells: 6 mm tip to tip, resonant near 24 GHz
    cross = {"wire": (0.0, 0.0), "sheet": (4 * DL, 0.0), "block": (2 * DL, 3 * DL)}[shape]
    # the block is 3 cells in y, so its centre sits mid-cell; the others sit on a grid line
    cy = 0.5 * DL if shape == "block" else 0.0
    freqs = np.linspace(18e9, 32e9, 5)                  # 67 down to 37 cells per wavelength
    arms = [td.Structure(
        geometry=td.Box(center=(0.0, cy, sgn * (gap / 2 + arm / 2) * DL),
                        size=(cross[0] + 0.4 * DL, cross[1] + 0.4 * DL, arm * DL)),
        medium=td.PECMedium()) for sgn in (-1, 1)]
    box = td.FluxMonitor(center=(0, 0, 0), size=(16 * DL, 16 * DL, 40 * DL), freqs=list(freqs),
                         name="box")
    sim = td.Simulation(
        size=(40 * DL, 40 * DL, 56 * DL),
        grid_spec=td.GridSpec.uniform(dl=DL),
        run_time=2.0e-9, shutoff=0, structures=arms, monitors=[box],
        boundary_spec=td.BoundarySpec.all_sides(td.PML()),
        medium=td.Medium(permittivity=1.0), subpixel=False)
    port = LumpedPort("p", (0.0, cy, 0.0), (cross[0], cross[1], gap * DL), voltage_axis=2,
                      impedance=50.0)
    data = rf.solve(sim, [port], freqs, verbose=False)
    out = np.asarray(data.sim_data["p"]["box"].flux.values, dtype=float)
    p_port = data.power_accepted("p")
    signed = out / p_port - 1.0
    _report("power_" + shape, s11_min=np.min(np.abs(data.s[:, 0, 0])),
            s11_max=np.max(np.abs(data.s[:, 0, 0])), tail=data.tail["p"],
            **{f"d{int(f / 1e9)}": d for f, d in zip(freqs, signed)})
    assert np.all(p_port > 0) and np.all(out > 0)
    assert np.max(np.abs(signed)) < 0.01, (
        f"{shape}: flux through the box differs from the port power by {np.max(np.abs(signed)):.1%}")
