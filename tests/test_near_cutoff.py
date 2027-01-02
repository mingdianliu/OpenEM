# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Wave ports near the cut-off of a guide. A straight guide sends nothing back and passes all the power, also
where it rings on for longer than the run, and the run says how far off it may be. What rings in the band
keeps the whole run."""
from dataclasses import replace

import numpy as np
import pytest

from openem import em, rf, spec, waveports
from openem.cpml import C_0
from openem.scene import guided

WIDE, TALL = 15.0, 7.5                                        # mm
CUTOFF = C_0 / (2e-3 * WIDE)


@pytest.fixture(autouse=True)
def _on_the_processor(monkeypatch):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")


def guide(freqs, ns: float, objects=(), length=40.0, shutoff=0.0, cells=14):
    """``(simulation, ports)``: a rectangular guide along z with a wave port at both ends of ``length`` mm,
    in equal cells along z."""
    built = spec.build({
        "unit": "mm",
        "frequency": {"min": freqs[0] / 1e9, "max": freqs[-1] / 1e9, "unit": "GHz", "points": 3},
        "objects": [{"name": "air", "shape": "box", "center": [0, 0, 0], "size": [WIDE, TALL, 4],
                     "material": "air"}, *objects],
        "ports": [{"name": name, "type": "wave", "center": [0, 0, z], "size": [WIDE, TALL, 0],
                   "direction": way}
                  for name, z, way in (("in", -length / 2, "+"), ("out", length / 2, "-"))],
        "domain": {"center": [0, 0, 0], "size": [WIDE, TALL, length + 24]},
        "boundaries": {"x": "pec", "y": "pec", "z": "pml"}, "run": {"time": ns * 1e-9, "shutoff": shutoff},
        "mesh": {"cells_per_wavelength": cells}})
    dl = np.max(np.diff(np.asarray(built.sim.grid.boundaries.z)))
    return built.sim.updated_copy(grid_spec=built.sim.grid_spec.updated_copy(
        grid_z=em.UniformGrid(dl=float(dl)))), built.ports


def test_a_straight_guide_sends_nothing_back():
    """The modes of a port are those of the grid in space and in time. With the cut-off of the continuous
    time the reflection read here is 0.028 at 1.02 times the cut-off and 0.005 at 1.05."""
    freqs = CUTOFF * np.array([1.02, 1.05, 1.1, 1.2, 1.4])
    sim, ports = guide(freqs, 40.0)
    data = rf.solve(sim, ports, freqs, verbose=False)
    back, passed = np.abs(data.s[:, 0, 0]), np.abs(data.s[:, 1, 0]) ** 2
    print("BACK", back, "PASSED - 1", passed - 1)
    assert np.max(back) < 2e-4 and np.max(np.abs(passed - 1)) < 1e-4


def test_many_frequencies_near_the_cutoff():
    """The modes of many frequencies are interpolated, and the index of a guide goes with the square root of
    the distance from its cut-off. With the modes of no more than 11 this guide sends back 2.2e-3."""
    freqs = CUTOFF * np.linspace(1.02, 1.5, 41)
    sim, ports = guide(freqs, 40.0)
    data = rf.solve(sim, ports, freqs, verbose=False)
    back, passed = np.abs(data.s[:, 0, 0]), np.abs(data.s[:, 1, 0]) ** 2
    print("BACK", back.max(), "PASSED - 1", np.abs(passed - 1).max())
    assert np.max(back) < 2e-4 and np.max(np.abs(passed - 1)) < 2e-4


def strip(freqs, ns: float):
    """``(simulation, ports)``: a strip over a ground on a board of 0.8 mm with a wave port."""
    built = spec.build({
        "unit": "mm",
        "frequency": {"min": freqs[0] / 1e9, "max": freqs[-1] / 1e9, "unit": "GHz", "points": 3},
        "materials": {"board": {"permittivity": 4.3}},
        "objects": [{"name": "board", "shape": "box", "center": [0, 0, 0.4], "size": [60, 60, 0.8],
                     "material": "board"},
                    {"name": "strip", "shape": "box", "center": [0, 0, 0.8], "size": [60, 1.5, 0],
                     "material": "pec"}],
        "ports": [{"name": "in", "type": "wave", "center": [-8, 0, 2], "size": [0, 9, 4], "direction": "+"}],
        "domain": {"center": [0, 0, 4], "size": [24, 16, 8]},
        "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]}, "run": {"time": ns * 1e-9},
        "mesh": {"cells_per_wavelength": 14}})
    return built.sim, built.ports


@pytest.mark.parametrize("line, low, high, times", [
    (strip, 0.1, 1.5, 14), (guide, 1.25, 1.9, 14), (guide, 1.02, 1.5, 24), (guide, 1.002, 1.5, 44)])
def test_the_modes_of_a_port_are_solved_as_often_as_it_takes(monkeypatch, line, low, high, times):
    """For 61 frequencies at 11, and at 3 in between to see whether the index there is the interpolated one.
    So it is on a line and far above a cut-off, and the modes are those of the 11. Closer to it 21 or 41 and
    the 3 are solved."""
    freqs = CUTOFF * np.linspace(low, high, 61)
    sim, ports = line(freqs, 2.0)
    asked = ports[0].mode_spec(em, interp_spec=em.ModeInterpSpec.cheb(waveports.SOLVED_AT))
    this = replace(waveports.modes_at(sim, ports[0], [], asked)[0], dt=float(sim.dt))
    asked_at, solve = [], guided.solve
    monkeypatch.setattr(guided, "solve", lambda *a: asked_at.append(a[2]) or solve(*a))
    found = guided.over_frequencies(this, asked, freqs)
    assert len(asked_at) == times
    off = [abs(modes.n_eff[0] / solve(this, asked, f).n_eff[0] - 1) for f, modes in zip(freqs, found)]
    assert max(off) < 1e-5
    monkeypatch.setattr(guided, "INDEX_RTOL", np.inf)
    plain = guided.over_frequencies(this, asked, freqs)
    same = max(np.max(np.abs(a.E - b.E)) / np.max(np.abs(b.E)) for a, b in zip(found, plain))
    print("OFF", max(off), "from the modes of 11", same)
    assert (same < 1e-13) == (times == 14)


def test_the_phase_is_that_of_the_grid():
    """The square of ``2 sin(pi f dt) / (c dt)`` is the sum of those of the wavenumbers, each of them
    ``2 sin(k d / 2) / d`` on cells of the size d: along z, and for the half wave across the guide."""
    freqs = CUTOFF * np.array([1.05, 1.2, 1.4])
    sim, ports = guide(freqs, 40.0)
    data = rf.solve(sim, ports, freqs, verbose=False)
    dx, dz = (1e-6 * np.diff(np.asarray(getattr(sim.grid.boundaries, a))) for a in "xz")
    assert np.ptp(dx) < 1e-9 * dx[0] and np.ptp(dz) < 1e-9 * dz[0]
    across = 2 / dx[0] * np.sin(np.pi * dx[0] / (2e-3 * WIDE))
    along = np.sqrt((2 * np.sin(np.pi * freqs * sim.dt) / (C_0 * sim.dt)) ** 2 - across ** 2)
    k = 2 / dz[0] * np.arcsin(along * dz[0] / 2)
    off = np.angle(data.s[:, 1, 0] * np.exp(1j * k * 40e-3))
    print("PHASE", off)
    assert np.max(np.abs(off)) < 2e-3


def by(data, which: int, stops=None) -> np.ndarray:
    """The S-matrix by one of the three sums of a run: to the end, or fading out late or early. With no
    ``stops`` nothing is added for what rings at the cut-off after the run."""
    run = next(iter(data.sim_data.values()))
    stops = waveports.cutoffs(run, data.ports) if stops is None else stops
    enter, leave = (np.stack([np.stack([waveports.sums(run, p, stops)[which, i] for p in data.ports])
                              for run in data.sim_data.values()]) for i in (0, 1))      # (runs, ports, nf)
    return np.linalg.solve(enter.transpose(2, 0, 1), leave.transpose(2, 0, 1)).swapaxes(1, 2)


def test_the_cutoff_of_a_guide():
    """That of the grid: of half a wave on its cells across the guide, and of the leapfrog. The two ports have
    the same one. A single frequency does not tell it, and far above it, it does not matter."""
    freqs = CUTOFF * np.array([1.05, 1.2, 1.4])
    sim, ports = guide(freqs, 2.0)
    run = rf.solve(sim, ports, freqs, verbose=False).sim_data["in"]
    dx = 1e-6 * np.diff(np.asarray(sim.grid.boundaries.x))[0]
    across = 2 / dx * np.sin(np.pi * dx / (2e-3 * WIDE))
    want = np.arcsin(across * C_0 * sim.dt / 2) / (np.pi * sim.dt)
    assert waveports.cutoffs(run, ports) == pytest.approx([want], rel=1e-7)
    for other in (freqs[:1], 2.2 * freqs):
        sim, ports = guide(other if other.size > 1 else freqs, 2.0)
        assert waveports.cutoffs(rf.solve(sim, ports, other, verbose=False).sim_data["in"], ports) == []


def test_a_straight_guide_passes_all_the_power_in_a_short_run():
    freqs = CUTOFF * np.array([1.01, 1.02, 1.05, 1.1, 1.2, 1.4])
    sim, ports = guide(freqs, 20.0, length=60.0)
    data = rf.solve(sim, ports, freqs, verbose=False)
    passed, usual, faded = (np.abs(s[:, 1, 0]) ** 2 - 1 for s in (data.s, by(data, 0, []), by(data, 2, [])))
    print("PASSED", passed.round(5), "to the end", usual.round(5), "faded", faded.round(5),
          "back", np.abs(data.s[:, 0, 0]).round(5), "said", data.truncation)
    assert np.max(np.abs(passed)) < 1e-3 and np.max(np.abs(data.s[:, 0, 0])) < 1e-3
    assert np.max(np.abs(usual)) > 4e-2 and np.max(np.abs(faded)) > 2e-3
    assert data.truncation["in"] < 2e-3 and data.where["in"] == ()
    assert rf.truncation_note(data.truncation["in"], data.decayed["in"]) is None


def test_it_rings_as_a_guide_without_an_end():
    """What rings at the cut-off is the guide's own and not of the layers behind its ports: the field is that
    of a guide with 0.9 m more at both ends, from where nothing is back within 6 ns."""
    freqs = CUTOFF * np.array([1.02, 1.1, 1.4])
    short, ports = guide(freqs, 6.0)
    dl, field = float(np.diff(np.asarray(short.grid.boundaries.z))[0]), []
    for more in (0, 600):
        sim = short.updated_copy(
            size=(*short.size[:2], short.size[2] + 2 * more * dl),
            grid_spec=short.grid_spec.updated_copy(grid_z=em.UniformGrid(dl=dl * (1 + 1e-9))),
            monitors=[em.FieldTimeMonitor(center=(2e3, 0, 5e3), size=(0, 0, 0), fields=["Ey"], name="at")])
        at = rf.solve(sim, ports, freqs, drive="in", verbose=False).sim_data["in"]["at"].Ey
        field.append(np.ravel(at.values).astype(float))
        assert abs(sim.dt / short.dt - 1) < 1e-8
        assert sim.grid.num_cells[2] == short.grid.num_cells[2] + 2 * more
    t = np.asarray(at.t)
    rest = np.abs(np.stack([v[t > 3e-9] for v in field])).max(axis=1) / np.abs(field[1]).max()
    off = np.abs(field[0] - field[1])[t > 3e-9].max() / np.abs(field[1]).max()
    print("RINGS", rest, "OFF", off)
    assert rest[1] > 1e-2 and off < 0.05 * rest[1]


def test_a_resonance_keeps_the_sum_to_the_end():
    """Two plates with a window in each make a resonator. Away from its peak the sums that fade out are
    better, on the peak mostly the one to the end; against a run ten times as long."""
    def plate(name, z, side):
        return {"name": f"{name}{side}", "shape": "box", "material": "pec", "center": [side * 5.25, 0, z],
                "size": [4.5, TALL, 1.5]}

    plates = [plate(name, z, side) for name, z in (("low", -9.0), ("high", 9.0)) for side in (-1, 1)]
    freqs = CUTOFF * np.linspace(1.05, 1.45, 41)
    sim, ports = guide(freqs, 12.0, plates)
    data = rf.solve(sim, ports, freqs, verbose=False)
    sim, ports = guide(freqs, 120.0, plates)
    true = rf.solve(sim, ports, freqs, verbose=False).s
    usual, early = by(data, 0), by(data, 2)
    off = [np.max(np.abs(s - true), axis=(1, 2)) for s in (data.s, usual, early)]
    print("OFF", *(o.round(4) for o in off), "S21", np.abs(true[:, 1, 0]).round(3), "said", data.truncation)
    peak = int(np.argmax(off[1]))
    low, high = data.where["in"]
    note = rf.truncation_note(data.truncation["in"], False, where=(low, high))
    print("NOTE", note, "peak", freqs[peak])
    assert freqs[0] < low <= freqs[peak] <= high < freqs[-1] and f"between {low / 1e9:.4g} and" in note
    assert np.max(np.abs(data.s[peak] - usual[peak])) < 0.5 * np.max(np.abs(early[peak] - usual[peak]))
    assert off[2][peak] > 1.1 * off[1][peak] and off[0][peak] < 1.01 * off[1][peak]
    assert np.all(off[0] < 1.5 * np.minimum(off[1], off[2]) + 2e-3)
    assert np.sum(off[0]) < 0.9 * min(np.sum(off[1]), np.sum(off[2]))


def test_the_value_does_not_jump_from_one_sum_to_the_other():
    """Over the frequency x the sum to the end is off by 0.01 x and the early one by 0.01 (1 - x), the one on
    the other side of the true value. They are equally good at one half, and there the best value goes from
    one to the other in many small steps; at the two ends it is the better one."""
    x = np.linspace(0, 1, 101)
    sums = np.stack([1 + 0.01 * x, np.ones(x.size), 1 - 0.01 * (1 - x)])
    early, error = waveports.settled(sums[..., None])
    best = waveports.mixed(sums[..., None], early)[:, 0]
    assert np.array_equal(best[[0, -1]], sums[[0, 2], [0, -1]]) and early[50] == pytest.approx(0.5)
    assert np.max(np.abs(np.diff(best))) < 6e-4                            # 0.01 with the better one alone
    assert np.all(np.abs(best - 1) <= 1.0001 * np.minimum(0.01 * x, 0.01 * (1 - x)))
    assert np.all(np.abs(best - 1) <= error + 1e-15) and error.max() == pytest.approx(0.005)


def test_a_run_that_ends_at_its_shutoff():
    """That is an end like any other."""
    freqs = CUTOFF * np.array([1.03, 1.05, 1.1, 1.2])
    sim, ports = guide(freqs, 60.0, length=60.0, shutoff=1e-6)
    data = rf.solve(sim, ports, freqs, verbose=False)
    assert data.decayed["in"]
    off, usual = (np.abs(np.abs(s[:, 1, 0]) - 1) for s in (data.s, by(data, 0, [])))
    print("OFF", off.round(5), "to the end", usual.round(5), "said", data.truncation)
    assert np.max(off) < 0.3 * np.max(usual) and np.max(off) < 1e-3


def test_ports_driven_together_near_the_cutoff():
    freqs = CUTOFF * np.array([1.05, 1.1, 1.2])
    sim, ports = guide(freqs, 20.0)
    data = rf.solve_together(sim, ports, freqs, verbose=False, feeds={"out": 1j})
    enter, leave = (np.stack([np.abs(data.waves[p.name][i]) for p in ports]) for i in (0, 1))
    assert np.max(np.abs(leave[::-1] / enter - 1)) < 1e-3
    assert data.truncation < 1e-2
