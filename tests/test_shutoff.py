# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Early-termination criteria.

The focus is :class:`PhasorConvergence`, which stops a run whose fluxes have settled before the field has
decayed, and must not do so while a wave is still on its way to a monitor.
"""

import numpy as np
import pytest

from openem import shutoff


def test_field_decay_ratio_is_vs_running_peak():
    """The denominator is the maximum over **time**, not the current value. One of the four easy
    mistakes listed in docs/architecture.md.
    """
    fd = shutoff.FieldDecay(threshold=1e-6)
    assert not fd.update(400, 1.0)
    assert fd.ratio == 1.0
    assert not fd.update(800, 0.5)      # the peak is still 1.0
    assert fd.ratio == 0.5
    assert not fd.update(1200, 2.0)     # the peak rises to 2.0
    assert fd.ratio == 1.0
    assert fd.update(1600, 1e-7)        # 1e-7/2.0 < 1e-6
    assert fd.deepest == (1600, 5e-8)


def test_field_decay_phase_lottery_is_reproduced():
    """An instantaneous criterion can miss a deep trough inside an oscillation, which is exactly how
    the reference solver once stopped by luck.
    """
    fd = shutoff.FieldDecay(threshold=1e-6)
    # The envelope is 1e-3, but each sample lands at a different phase
    for i, m in enumerate([1.0, 1e-3, 8e-4, 1.2e-3, 5e-4, 9e-4]):
        assert not fd.update(400 * (i + 1), m)
    # Under the same envelope, hitting one deep trough fires it
    assert fd.update(2800, 1e-7)


def test_energy_decay_is_smooth():
    ed = shutoff.EnergyDecay(threshold=1e-6)
    assert not ed.update(400, 1.0)
    assert not ed.update(800, 1e-3)
    assert ed.update(1200, 1e-7)


def test_phasor_convergence_needs_patience():
    """One small change is not convergence; it takes patience consecutive ones, which prevents a
    false trigger at an inflection point.
    """
    pc = shutoff.PhasorConvergence(tol=1e-4, patience=3, window_steps=400)
    tau = 400.0  # tau equals the window length, so the extrapolation factor is 1 and only the
                 # patience logic is under test
    assert not pc.update(400, np.array([1.0, 2.0]), tau)          # the first call only records a baseline
    assert not pc.update(800, np.array([1.0, 2.0 + 1e-5]), tau)   # streak 1
    assert pc.streak == 1
    assert not pc.update(1200, np.array([1.0, 2.0 + 2e-5]), tau)  # streak 2
    assert not pc.update(1600, np.array([1.0, 2.1]), tau)         # a large change resets the count
    assert pc.streak == 0
    for _ in range(3):
        fired = pc.update(2000, np.array([1.0, 2.1]), tau)
    assert fired


def test_phasor_convergence_relative_not_absolute():
    """The relative change is scaled by the largest component, so an overall rescaling does not
    affect the verdict.
    """
    pc = shutoff.PhasorConvergence(tol=1e-4, patience=1, window_steps=400)
    pc.update(400, np.array([1e-12, 2e-12]), 400.0)
    pc.update(800, np.array([1e-12, 2e-12 * (1 + 1e-6)]), 400.0)
    assert pc.rel < 1e-4


def test_phasor_extrapolation_scales_with_tau():
    """The extrapolated change is the per-window change times tau over the window length. A large tau
    means a large remaining change and must not fire.

    This is the heart of the criterion: 1.2e-3 per window looks small, but at high Q it accumulates
    over hundreds of windows. Measured, going from step 68,400 to step 209,802 drifted T by about
    1e-2.
    """
    pc = shutoff.PhasorConvergence(tol=1e-3, patience=1, window_steps=400)
    pc.update(400, np.array([1.0]), None)
    # A per-window change of 1e-4, but tau is 100 window lengths, so the remainder is 1e-2, far above tol
    pc.update(800, np.array([1.0 + 1e-4]), 40000.0)
    # The relative change is scaled by the largest component: 1e-4 / 1.0001
    assert pc.per_window == pytest.approx(1e-4, rel=1e-3)
    assert pc.rel == pytest.approx(pc.per_window * 100, rel=1e-9)   # tau over window length = 100
    assert pc.streak == 0


def test_phasor_falls_back_without_tau():
    """Without a tau, i.e. when the decay is too slow to fit, it falls back to the per-window change."""
    pc = shutoff.PhasorConvergence(tol=1e-3, patience=1)
    pc.update(400, np.array([1.0]), None)
    pc.update(800, np.array([1.0 + 1e-4]), float("inf"))
    assert pc.rel == pc.per_window


def test_energy_decay_tau_fit():
    """Fitting tau: given a known exponential decay, it should recover the time constant."""
    ed = shutoff.EnergyDecay(threshold=0.0)
    tau_true = 5000.0
    for i in range(40):
        step = 400 * (i + 1)
        ed.update(step, np.exp(-step / tau_true))
    assert ed.tau == pytest.approx(tau_true, rel=1e-6)


def test_energy_decay_tau_inf_when_not_decaying():
    """With no decay, or with growth, it returns inf, meaning "far from converged" rather than
    "converged".
    """
    ed = shutoff.EnergyDecay(threshold=0.0)
    for i in range(40):
        ed.update(400 * (i + 1), 1.0)
    assert ed.tau == float("inf")


def test_policy_reports_which_fired():
    pol = shutoff.Policy(
        field_decay=shutoff.FieldDecay(threshold=1e-6),
        phasor=shutoff.PhasorConvergence(tol=1e-4, patience=1),
    )
    assert not pol.check(400, 1.0, 1.0, np.array([1.0]))
    assert pol.check(800, 1e-9, 1.0, np.array([1.0]))
    assert "field_decay" in pol.reason
    assert "phasor_converged" in pol.reason


def test_default_policy_has_all_three():
    pol = shutoff.default_policy(1e-6)
    assert pol.field_decay is not None
    assert pol.energy_decay is not None
    assert pol.phasor is not None
    assert pol.interval == 400
    assert pol.phasor.tol == pytest.approx(1e-3 * 0.1 ** 0.5)
    assert shutoff.default_policy(1e-5).phasor.tol == shutoff.default_policy(1e-3).phasor.tol == 1e-3
    assert pol.phasor.window_steps == 400


def test_a_shutoff_of_zero_never_stops_a_run():
    pol = shutoff.default_policy(0.0)
    assert pol.phasor is None
    # a field that has all but vanished and a flux that no longer moves
    assert not pol.check(400, 1.0, 1.0, np.array([1.0]))
    for step in range(800, 4000, 400):
        assert not pol.check(step, 1e-30, 1e-30, np.array([1.0]))
    assert pol.reason == ""


def test_nothing_has_settled_while_most_of_the_energy_is_in_the_domain():
    still = np.array([1.0, 0.0])                  # the wave has passed the first monitor only
    test = shutoff.PhasorConvergence(tol=1e-3, patience=2)
    assert not any(test.update(step, still, float("inf"), left=0.9) for step in range(10))
    assert not test.update(10, still, left=1e-4)
    assert test.update(11, still, left=1e-4)


def test_the_field_of_a_charge_left_behind_does_not_keep_a_run_going():
    """Its energy stays, but it is electric only; a wave has as much magnetic energy."""
    for magnetic, stops in ((1e-6, True), (0.4, False)):
        pol = shutoff.default_policy(1e-5)
        fired = [pol.check(400 * i, 1.0, 1.0, np.array([1.0]), magnetic) for i in range(8)]
        assert fired[-1] == stops


def test_how_much_of_the_energy_was_left():
    """Of a charge nothing is left, of a standing wave the most of its last checks; nothing is known of a
    pulse that went by between two checks."""
    for magnetic, left in ((lambda i: 1e-9, 2e-9), (lambda i: 0.5 * (i % 2), 1.0)):
        pol = shutoff.default_policy(1e-5)
        for i in range(1, 9):
            pol.check(400 * i, 1.0, 1.0, np.array([float(i)]), magnetic(i))
        assert pol.left(1600) == pytest.approx(left) and np.isnan(pol.left(1599))


def test_every_flux_is_measured_against_its_own_size():
    """A weak reading that still moves keeps the run going beside a strong one that is settled; one that
    is a millionth of the largest flux through a plane is rounding, and does not."""
    for weak, settled in ((1e-3, False), (1e-8, True)):
        test = shutoff.PhasorConvergence(tol=1e-3, patience=2)
        fired = [test.update(i, [np.array([1.0, 0.5]), weak * np.array([1.0 + 0.01 * i])]) for i in range(6)]
        assert fired[-1] == settled
    # the two sides of a box that cancel: their sum is what counts, but the floor is that of the sides
    test = shutoff.PhasorConvergence(tol=1e-3, patience=2)
    fired = [test.update(i, [np.array([1e-10 * i])], largest=1.0) for i in range(6)]
    assert fired == [False] * 2 + [True] * 4


def _cavity(em, shutoff_at, pairs, *more):
    """A wave meets a cavity between two stacks of layers, with flux planes before and behind them."""
    flat, whole = em.Boundary.periodic(), (em.inf, em.inf, 0)
    layers, z, last = [], 0.0, 4 * pairs
    for k in range(last + 1):
        index = 3.0 if k % 2 == 0 else 1.0
        thick = (2.0 if k == last // 2 else 1.0) * 0.25 / index
        if index > 1:
            slab = em.Box(center=(0, 0, z + thick / 2), size=(em.inf, em.inf, thick))
            layers.append(em.Structure(geometry=slab, medium=em.Medium(permittivity=index ** 2)))
        z += thick
    planes = [em.FluxMonitor(name=name, center=(0, 0, at), size=whole, freqs=[2.7e14, 2.8e14, 3.2e14])
              for name, at in (("back", -1.5), ("behind", z + 0.5))]
    return em.Simulation(
        size=(0, 0, z + 5), center=(0, 0, z / 2), run_time=4e-12, shutoff=shutoff_at,
        grid_spec=em.GridSpec.uniform(dl=0.25 / 24), structures=layers, monitors=[*planes, *more],
        boundary_spec=em.BoundarySpec(x=flat, y=flat, z=em.Boundary.pml()),
        sources=[em.PlaneWave(center=(0, 0, -1), size=whole, direction="+",
                              source_time=em.GaussianPulse(freq0=3e14, fwidth=3e13))])


@pytest.fixture
def em_cpu(monkeypatch, tmp_path):
    em = pytest.importorskip("openem.em")
    pytest.importorskip("xarray")
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))
    return em


def test_the_field_of_a_resonance_has_not_decayed_when_it_is_nothing_for_a_moment(em_cpu):
    """Twice in a period all the energy of a cavity is in the magnetic field. The run ends when the energy
    has gone, and a field that stays and is magnetic only holds it up for three checks."""
    from openem import cpu_solver
    from openem.scene import build

    res = cpu_solver.run(build.from_simulation(_cavity(em_cpu, 1e-5, 2)), verbose=False)
    energy = [value for _, value in res.energy_trace]
    assert res.shutoff_triggered and energy[-1] < shutoff.SWING * 1e-5 * max(energy)
    pol = shutoff.default_policy(1e-5)
    left = [1.0, 0.1, 1e-6, 1e-2, 1e-6, 1e-6, 1e-6, 1e-6]
    ended = [pol.check(400 * i, e2, 0.5 + e2, np.zeros(0)) for i, e2 in enumerate(left)]
    assert ended == [False] * 7 + [True]


def test_the_fluxes_are_those_that_the_user_gets(em_cpu):
    """A plane against its axis, and a box around a dipole whose sides count as one; but for a constant, which
    does not matter to how far they have settled."""
    import openem
    from openem import cpu_solver
    from openem.scene import build

    sim = em_cpu.Simulation(
        size=(1.2, 1.2, 1.2), run_time=3e-14, grid_spec=em_cpu.GridSpec.uniform(dl=0.05), shutoff=0,
        boundary_spec=em_cpu.BoundarySpec.all_sides(em_cpu.PML(num_layers=8)),
        sources=[em_cpu.PointDipole(center=(0, 0, 0.05), polarization="Ez",
                                    source_time=em_cpu.GaussianPulse(freq0=3e14, fwidth=6e13))],
        monitors=[em_cpu.FluxMonitor(name="plane", center=(0, 0.4, 0), size=(0.8, 0, 0.6), normal_dir="-",
                                     freqs=[2.8e14, 3.1e14]),
                  em_cpu.FluxMonitor(name="box", center=(0, 0, 0), size=(0.7, 0.7, 0.7), freqs=[3e14])])
    sc = build.from_simulation(sim)
    res = cpu_solver.run(sc, verbose=False)
    got, largest = shutoff.fluxes(sc, {name: one.data for name, one in res.phasors.items()})
    data = openem.run(sim, verbose=False)
    want = [np.asarray(data[name].flux.values) for name in ("plane", "box")]
    assert len(got) == 2 and largest >= np.abs(got[0]).max()
    unit = got[1][0] / want[1][0]
    assert unit > 0 and got[0] == pytest.approx(unit * want[0], rel=1e-3)
    assert (want[0] < 0).all() and want[1][0] > 2 * np.abs(want[0]).max()


def test_only_fluxes_end_a_run_by_their_own(em_cpu):
    """A field at a point does not follow the fluxes: with one in the run only the decay counts."""
    from openem.scene import build

    at = em_cpu.FieldMonitor(name="field", center=(0, 0, 0), size=(0, 0, 0), freqs=[3e14])
    assert shutoff.only_fluxes(build.from_simulation(_cavity(em_cpu, 1e-5, 1)))
    assert not shutoff.only_fluxes(build.from_simulation(_cavity(em_cpu, 1e-5, 1, at)))


def test_a_run_goes_on_until_the_last_window_has_what_it_waits_for():
    """A monitor that begins late records what is left by then, and that has to decay too; once there is
    nothing but rounding the run ends."""
    def steps(begin, rate):
        pol = shutoff.default_policy(1e-5, begin=begin)
        for i in range(1, 400):
            energy = float(np.exp(-rate * i)) + 1e-15
            if pol.check(400 * i, energy, energy, []):
                return i
        return None

    assert steps(0, 0.5) == 25                      # the peak is at 1, and e^-11.5 is 1e-5
    assert steps(400 * 40, 0.5) == 61               # from e^-19.5 on down to the rounding at 1e-13
    assert steps(400 * 10, 0.5) == 34
    assert steps(400 * 100, 0.5) == 100             # nothing was left when it began


def test_a_run_waits_for_the_wave_to_reach_the_far_monitor(monkeypatch, tmp_path):
    """Two flux monitors in empty space, one beside the source and one 150 wavelengths on."""
    em = pytest.importorskip("openem.em")
    pytest.importorskip("xarray")
    import openem

    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))
    f0, flat, whole = 3e14, em.Boundary.periodic(), (em.inf, em.inf, 0)
    sim = em.Simulation(
        size=(0, 0, 154), run_time=8e-13, grid_spec=em.GridSpec.uniform(dl=0.05),
        boundary_spec=em.BoundarySpec(x=flat, y=flat, z=em.Boundary.pml()),
        sources=[em.PlaneWave(center=(0, 0, -76), size=whole, direction="+",
                              source_time=em.GaussianPulse(freq0=f0, fwidth=1e14))],
        monitors=[em.FluxMonitor(name=name, center=(0, 0, z), size=whole, freqs=[f0])
                  for name, z in (("near", -75), ("far", 75))])
    data = openem.run(sim, verbose=False)
    near, far = (float(data[name].flux.values[0]) for name in ("near", "far"))
    assert near == pytest.approx(1.0, abs=0.01) and far == pytest.approx(near, rel=1e-3)


def test_the_peak_is_looked_for_while_a_short_source_injects():
    """Eight looks for a source that is over within eight checks, none where the checks come as often."""
    assert [n for n in range(1, 1200) if shutoff.looks(n, 243, 400)] == list(range(31, 244, 31))
    assert [n for n in range(1, 1200) if shutoff.looks(n, 1, 400)] == [1]
    assert not any(shutoff.looks(n, end, 400) for n in range(1, 9000) for end in (0, 3200, 8000))
    pol = shutoff.default_policy(1e-5)
    pol.look(100, 1.0, 2.0)
    assert pol.check(400, 1e-6, 1e-6, np.zeros(0))
    assert pol.energy_decay.abs_history == [(100, 2.0), (400, 1e-6)]
    assert pol.field_decay.history == [(400, 1e-6)]


@pytest.mark.parametrize("engine", ["cpu", "gpu"])
def test_a_pulse_over_before_the_first_check_does_not_keep_a_run_going(engine):
    """A dipole whose pulse has left the domain after some 200 steps: what it leaves behind does not pass for
    the peak of the energy, and the run ends at the first check."""
    import openem.em as em
    from openem.scene import from_simulation

    if engine == "gpu":
        pytest.importorskip("cupy")
        from openem import solver
        from openem.device import Kernels
        more = {"kernels": Kernels()}
    else:
        from openem import cpu_solver as solver
        more = {}
    sc = from_simulation(em.Simulation(
        size=(1.5, 1.5, 1.5), run_time=3e-13, grid_spec=em.GridSpec.uniform(dl=0.1),
        boundary_spec=em.BoundarySpec.all_sides(em.PML()), sources=[em.PointDipole(
            polarization="Ex", source_time=em.GaussianPulse(freq0=3e14, fwidth=1.5e14))]))
    end = shutoff.source_end_step(sc)
    res = solver.run(sc, verbose=False, **more)
    assert end < 100 and res.shutoff_triggered and res.steps_run == 400
    peak, last = max(v for _, v in res.energy_trace), res.energy_trace[-1]
    assert last[0] == 400 and last[1] < 1e-5 * peak


def test_a_run_that_diverged_ends_at_once():
    """Whatever the thresholds are: at an energy that is not a number, and at a thousand times the largest one
    that the sources gave. Nothing is known before they are off; a run without the energies has the first."""
    def after(*energies, end=900, policy=None):
        pol = policy or shutoff.default_policy(0.0)
        for i, energy in enumerate(energies):
            pol.check(400 * (i + 1), energy, energy, np.zeros(0))
            if pol.ran_away(energy, end):
                return 400 * (i + 1), pol.reason
        return None, ""

    assert after(1.0, 2.0, 1e-9, 1e-3, 1.0, 1999.0) == (None, "")
    step, why = after(1.0, 2.0, 1e-9, 1e-3, 1.0, 2001.0, 1e9)
    assert step == 2400 and why.startswith("diverged: 1.0e+03 times")
    assert after(1e-9, 1e-5, 1e-3, 1e4, 1e9, end=5000) == (None, "")
    assert after(1e-30, 1.0, 1.0, 1.0, 1.0, end=10) == (None, "")
    lost = (800, "diverged: the energy of the field is not finite")
    for bad in (np.nan, np.inf):
        assert after(1.0, bad, end=5000) == after(1.0, bad, policy=shutoff.Policy()) == lost


@pytest.mark.parametrize("engine", ["cpu", "gpu"])
def test_a_medium_that_amplifies_does_not_run_to_the_end(engine):
    """Whatever makes a field grow: here a medium with a negative conductivity in a closed box. The run ends
    at a thousand times the energy that the source gave, and without the gain it takes all of its time."""
    import openem.em as em
    from openem.scene import from_simulation

    if engine == "gpu":
        pytest.importorskip("cupy")
        from openem import solver
        from openem.device import Kernels
        more = {"kernels": Kernels()}
    else:
        from openem import cpu_solver as solver
        more = {}

    def after(conductivity):
        sc = from_simulation(em.Simulation(
            size=(1, 1, 1), run_time=2e-12, shutoff=0, grid_spec=em.GridSpec.uniform(dl=0.1),
            medium=em.Medium(permittivity=2.0, conductivity=conductivity, allow_gain=True),
            boundary_spec=em.BoundarySpec.all_sides(em.PECBoundary()), sources=[em.PointDipole(
                polarization="Ex", source_time=em.GaussianPulse(freq0=3e14, fwidth=1.5e14))]))
        return sc, solver.run(sc, verbose=False, **more)

    sc, res = after(-3e-4)              # the energy grows as exp(t sigma / epsilon): 2e7 times in a ps
    energy = np.array([v for _, v in res.energy_trace])
    assert res.stop_reason.startswith("diverged") and res.steps_run < 0.9 * sc.num_time_steps
    fed = max(v for step, v in res.energy_trace if step <= res.source_end)
    assert np.isfinite(energy).all() and energy[-1] >= shutoff.GROWTH * fed > energy[-2]
    sc, res = after(0.0)
    assert res.stop_reason == "" and res.steps_run == sc.num_time_steps
