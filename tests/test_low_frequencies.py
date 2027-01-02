# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Bands that start where the pulse has hardly anything: what still rings when a run ends is counted to its
end, and from which frequency on the S-parameters are good is said."""

import numpy as np
import pytest

from openem import em, rf


@pytest.fixture(autouse=True)
def a_solver(monkeypatch, tmp_path):
    """The solver on the processor where there is no CuPy, and the raw files of the runs out of the way."""
    from openem.nb import backend
    try:
        import cupy  # noqa: F401
    except ImportError:
        monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)


def _cable(end, shutoff=1e-6, lumped=False):
    """A cable of a square rod in a square tube, 1 and 3 mm wide, without loss: from a port to a short, to a
    capacitor of 1 pF, or to a second port. A lumped port of 50 ohm is a gap between the rod and a wall."""
    metal, d = em.PECMedium(), 250.0
    top = {"short": 12000, "capacitor": 11750, "through": 30000}[end]
    rod = (-500, -500, -8750 if lumped else -30000), (500, 500, top)
    solid = [em.Structure(geometry=em.Box.from_bounds(*x), medium=metal)
             for x in (rod, *([((-1500, -1500, -12000), (1500, 1500, -9000))] if lumped else []))]
    parts = [em.LinearLumpedElement(center=(0, 0, 11875), size=(1000, 0, d), voltage_axis=2, name="c",
                                    network=em.RLCNetwork(capacitance=1e-12))] if end == "capacitor" else []
    wall = em.Boundary(minus=em.PECBoundary(), plus=em.PECBoundary())
    along = em.Boundary(minus=em.PECBoundary() if lumped else em.PML(),
                        plus=em.PML() if end == "through" else em.PECBoundary())
    sim = em.Simulation(size=(3000, 3000, 24000), structures=solid, lumped_elements=parts, run_time=60e-9,
                        boundary_spec=em.BoundarySpec(x=wall, y=wall, z=along), shutoff=shutoff,
                        grid_spec=em.GridSpec.uniform(dl=d))
    if lumped:
        return sim, [rf.LumpedPort(name="1", center=(0, 0, -8875), size=(1000, 1000, d), voltage_axis=2,
                                   impedance=50.0)]
    ports = [rf.WavePort(name=n, center=(0, 0, z), size=(3000, 3000, 0), direction=s)
             for n, z, s in (("1", -9000, "+"), ("2", 9000, "-"))]
    return sim, ports[:2 if end == "through" else 1]


@pytest.mark.parametrize("end, lumped", [("capacitor", False), ("capacitor", True), ("short", False),
                                         ("through", False)])
def test_a_band_from_1_MHz_to_10_GHz(end, lumped, capsys):
    """Nothing is lost at any frequency, though the pulse has less than a ten-thousandth of its peak at the
    lowest. A capacitor still discharges when the run ends, without any power in the cable: that is counted
    to the end, or a part of it would be missing that is many times the pulse at 1 MHz. Nothing is said."""
    band = np.geomspace(1e6, 10e9, 25)
    sim, ports = _cable(end, lumped=lumped)
    data = rf.solve(sim, ports, band, drive="1")
    s = data.s[:, :, 0]
    assert np.max(np.abs(np.sum(np.abs(s) ** 2, axis=1) - 1)) < 2e-3
    if end == "through":
        assert np.max(np.abs(s[:, 0])) < 1e-2
    assert data.decayed["1"] and data.sure["1"] == band[0] and data.truncation["1"] < rf.TRUNCATION_NOTE
    assert "S-parameters" not in capsys.readouterr().out


def test_the_lowest_frequency_to_trust():
    """A pulse cut off five widths before its middle has a part at 0 Hz, which stays on the inner conductor
    as a charge: a third of what the pulse has at 0.1 MHz. Nothing is made of the sum of a record then, and
    the note says from where on S is good. The pulse that is chosen for the band has no such part."""
    band = np.geomspace(1e5, 10e9, 31)
    sim, ports = _cable("through")
    usual = rf.default_source_time(band, em, ports)
    for pulse, good in ((usual.updated_copy(offset=5.0), False), (usual, True)):
        data = rf.solve(sim, ports, band, drive="1", source_time=pulse, verbose=False)
        s, sure = np.abs(data.s[:, :, 0]), data.sure["1"]
        off = np.maximum(s[:, 0], np.abs(s[:, 1] - 1))
        assert rf._balanced(data.sim_data["1"].simulation, band) is good
        if good:
            assert off.max() < 2e-3
            continue
        # an estimate, not a bound: it may be below the error, but not by a factor of two
        assert data.truncation["1"] > max(0.5 * off.max(), rf.TRUNCATION_NOTE)
        assert band[0] < sure < 4e6 and np.all(off[band >= 2 * sure] < rf.TRUNCATION_NOTE)
        note = rf.truncation_note(data.truncation["1"], data.decayed["1"], sure)
        assert note.startswith(f"below {sure / 1e9:.3g} GHz the S-parameters are not reliable")


@pytest.mark.parametrize("load", [{"capacitance": 2e-9}, {"capacitance": 1e-8}, {"inductance": 1e-4}])
def test_a_load_slower_than_the_run(load, capsys):
    """A capacitor of 2 nF behind 50 ohm discharges over 100 ns, and the run takes 2. That lies below the
    rounding at the end of the record, but the sum of the record lacks it: it is said, and never less than the
    error is."""
    band = np.geomspace(1e6, 10e9, 25)
    sim, ports = _cable("capacitor", lumped=True)
    part = sim.lumped_elements[0].updated_copy(network=em.RLCNetwork(**load))
    data = rf.solve(sim.updated_copy(lumped_elements=[part]), ports, band)
    off = np.abs(np.abs(data.s[:, 0, 0]) - 1)
    assert data.truncation["1"] > off.max() > rf.TRUNCATION_NOTE
    assert np.all(off[band >= data.sure["1"]] < rf.TRUNCATION_NOTE)
    said = capsys.readouterr().out
    assert "the S-parameters are not reliable" in said
    assert f"solve 0.001 to {data.sure['1'] / 1e9:.3g} GHz as a band of its own, with a run_time" in said


def test_a_load_that_is_waited_for():
    """With 1 nF the energy in the capacitor is above the level at which the run ends while the cable still
    rings. Its electric field passes that level twice in a period, which must not end the run: S was off by
    .15 then. Here the run goes on for all of its time and S is good from the lowest frequency on. What is
    said of it is not looked at: the estimate depends on where in the swing the record ends and can be a
    hundred times the error, 0.03 for 2e-4 with the solver on the processor."""
    band = np.geomspace(1e6, 10e9, 25)
    sim, ports = _cable("capacitor", lumped=True)
    part = sim.lumped_elements[0].updated_copy(network=em.RLCNetwork(capacitance=1e-9))
    data = rf.solve(sim.updated_copy(lumped_elements=[part], run_time=8e-9), ports, band)
    off = np.abs(np.abs(data.s[:, 0, 0]) - 1)
    assert not data.decayed["1"]
    assert off.max() < rf.TRUNCATION_NOTE


def test_a_resonance_does_not_move_the_frequency_to_trust():
    """The fits differ from each other below 30 MHz, where the pulse is weak, and by more than is said in a
    resonance at 1.1 GHz. The frequency is that of the weak part whether or not one of those asked for meets
    the resonance, which the one note names as well. With the resonance alone it is the length of the run that
    is at fault."""
    sim, ports = _cable("capacitor", lumped=True)
    for points in (61, 241):
        band = np.geomspace(1e6, 10e9, points)
        run = rf.attach(sim, ports, drive="1", source_time=rf.default_source_time(band, em))
        low, high = np.where(band < 3e7, 0.05, 0.0), 0.02 * (np.abs(band - 1.1e9) < 3e7)
        error, sure, where = rf._judged(run, band, np.stack([low + high] * 2)[:, None])
        assert error == pytest.approx(0.1, rel=0.1) and sure == band[band >= 3e7].min()
        assert all(abs(f - 1.1e9) < 3e7 for f in where) and len(where) == 2 * high.any()
        note = rf.truncation_note(error, True, sure, where=where)
        assert note.startswith("below 0.03")
        assert ("still ring, as they do between 1.08" in note) == bool(where)
    assert high.any()
    error, sure, where = rf._judged(run, band, np.stack([high] * 2)[:, None])
    assert error == pytest.approx(0.04, rel=0.1) and np.isnan(sure)
    assert "0.04 between 1.08 and 1.122 GHz. Lower" in rf.truncation_note(error, True, sure, where=where)


@pytest.mark.parametrize("lumped", [False, True])
def test_metal_that_nothing_grounds(lumped):
    """A piece of metal beside the rod and a closed ring of it: no charge stays on the one and no current in
    the other, and all that goes in comes back at every frequency."""
    band = np.geomspace(1e6, 10e9, 25)
    sim, ports = _cable("capacitor", lumped=lumped)
    island = [((750, -500, -2000), (1000, 500, 2000))]
    ring = [((-1000, a, -2000), (-1000, a + 250, 2250)) for a in (-500, 250)]
    ring += [((-1000, -500, a), (-1000, 500, a + 250)) for a in (-2000, 2000)]
    metal = [em.Structure(geometry=em.Box.from_bounds(*x), medium=em.PECMedium()) for x in island + ring]
    data = rf.solve(sim.updated_copy(structures=[*sim.structures, *metal]), ports, band, verbose=False)
    assert np.max(np.abs(np.abs(data.s[:, 0, 0]) - 1)) < 1e-3 and data.sure["1"] == band[0]


def test_two_ports_at_once_one_of_them_late():
    """What comes back is what the two runs for one port each give, at every frequency."""
    band, late = np.geomspace(1e6, 10e9, 25), 2e-11
    sim, ports = _cable("through")
    s = rf.solve(sim, ports, band, verbose=False).s
    both = rf.solve_together(sim, ports, band, delays={"2": late}, verbose=False)
    turn = np.exp(-2j * np.pi * band * late)
    assert np.max(np.abs(both.reflection[0] - s[:, 0, 0] - s[:, 0, 1] * turn)) < 3e-3


def test_a_run_shorter_than_its_pulse():
    sim, ports = _cable("capacitor")
    data = rf.solve(sim.updated_copy(run_time=1.7e-10), ports, np.geomspace(1e6, 10e9, 25), verbose=False)
    assert data.truncation["1"] >= 1 and np.isnan(data.sure["1"])
    assert "Increase run_time" in rf.truncation_note(data.truncation["1"], data.decayed["1"], data.sure["1"])


def test_a_band_in_which_the_pulse_is_strong_is_left_alone():
    """The record of a port has as few samples there as its waves need, and nothing is added to S. Where the
    pulse is weak at one frequency it has every step."""
    sim, ports = _cable("through")
    for band, weak in ((np.linspace(6e9, 10e9, 5), False), (np.array([1e6, 10e9]), True)):
        pulse = rf.default_source_time(band, em, ports)
        there = rf.attach(sim, ports, drive="1", source_time=pulse, freqs=band)
        a, b = (m.interval for m in there.monitors if isinstance(m, em.ModeTimeMonitor))
        assert a == b and (a == 1 if weak else a > 10 and a * there.dt <= 1 / (12 * 10e9))


def test_what_is_said_of_a_run_hardly_longer_than_its_pulse():
    """From 1 GHz on the pulse is strong and S is off by 0.004 where the run stops at the usual shutoff. The
    waves fall fast until the pulse has passed and slowly afterwards: the slow fall is the one that counts."""
    sim, ports = _cable("capacitor")
    data = rf.solve(sim, ports, np.geomspace(1e9, 10e9, 9), verbose=False)
    off = np.max(np.abs(np.abs(data.s[:, 0, 0]) - 1))
    assert off < data.truncation["1"] < 10 * off
