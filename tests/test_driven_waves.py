# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Wave ports that are driven in one run, alone and with lumped ports (openem.rf.solve_together).

* A hollow guide that a thin wall divides into two halves. Driven in phase the two waves do not notice where
  the wall ends; driven against each other they find nothing behind it that carries them and come back whole,
  with a phase that is known in closed form.
* By linearity one run with several sources is the sum of the runs with one each: port quantities, fields
  and far fields.
"""
import json

import numpy as np
import pytest

from openem import em, farfield, rf, spec
from openem.nb import backend
from openem.ui import studio

C0 = em.C_0
A, B = 22860.0, 10160.0                                                    # WR-90, um
FREQS = np.linspace(9e9, 11e9, 5)


@pytest.fixture(autouse=True, params=["cpu", "gpu"])
def engine(request, tmp_path, monkeypatch):
    """The solver a test runs on."""
    if request.param == "gpu":
        pytest.importorskip("cupy")
    monkeypatch.setenv("OPENEM_ENGINE", request.param)
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    return request.param


WALLS = em.Boundary(minus=em.PECBoundary(), plus=em.PECBoundary())
OPEN = em.Boundary(minus=em.PML(), plus=em.PML())


def _divided(high: int, back: float, structures=(), monitors=()):
    """A guide with a wall across its height for z < 0, and its three ports ``back`` from the end of it."""
    wall = em.Structure(geometry=em.Box.from_bounds((-A, 0, -1e6), (A, 0, 0)), medium=em.PEC)
    d = B / high
    sim = em.Simulation(
        size=(A, B, 2 * back + 20 * d), structures=[wall, *structures], monitors=list(monitors),
        run_time=10e-9, shutoff=1e-7, boundary_spec=em.BoundarySpec(x=WALLS, y=WALLS, z=OPEN), grid_spec=em.GridSpec(
            grid_x=em.UniformGrid(dl=A / 16), grid_y=em.UniformGrid(dl=d), grid_z=em.UniformGrid(dl=d)))
    return sim, [rf.WavePort(name="low", center=(0, -B / 4, -back), size=(A, B / 2, 0), direction="+"),
                 rf.WavePort(name="high", center=(0, B / 4, -back), size=(A, B / 2, 0), direction="+"),
                 rf.WavePort(name="whole", center=(0, 0, back), size=(A, B, 0), direction="-")]


def _turned_back(freq, back: float):
    """What comes back (``exp(+j w t)``) to ``back`` in front of the end of the wall when the two halves are
    driven against each other. The middle of the guide is then a magnetic wall behind the end, and no wave of
    a guide of the height h = B / 2 between an electric and a magnetic wall travels. From the residues of the
    fields on both sides the reflection at the end is ``exp(-2 j p)`` with

        p = sum_n [atan(b / g_n) - atan(b / a_n)],    a_n^2 = (n pi / h)^2 - b^2,
                                                      g_n^2 = ((n - 1/2) pi / h)^2 - b^2

    over n = 1, 2, ..., with the phase constant b of the guide (N. Marcuvitz, Waveguide Handbook, the
    bifurcation of a guide in the E plane). For a low guide p is 2 ln 2 b h / pi: an open end seems longer by
    0.44 of its height."""
    b = np.sqrt((2 * np.pi * freq / C0) ** 2 - (np.pi / A) ** 2)[:, None]
    n = np.arange(1, 20001)
    p = np.sum(np.arctan(b / np.sqrt(((n - 0.5) * 2 * np.pi / B) ** 2 - b ** 2))
               - np.arctan(b / np.sqrt((n * 2 * np.pi / B) ** 2 - b ** 2)), axis=1)
    return np.exp(-2j * (b[:, 0] * back + p))


def test_the_two_halves_of_a_divided_guide():
    """In phase the halves feed the whole guide without a reflection. Driven against each other they send
    everything back, and the phase it comes back with goes to the closed form with the cell: it is first
    order, for the field is singular at the edge of the wall, so the two meshes are continued to none."""
    off = []
    for high in (8, 16):
        back = 10 * B / 8
        sim, ports = _divided(high, back)
        data = rf.solve_together(sim, ports, FREQS, drive=["low", "high"], verbose=False)
        assert data.driven == ["low", "high"] and data.decayed and data.truncation < 1e-4
        assert np.max(np.abs(data.reflection[:2])) < 3e-3 and np.all(np.isnan(data.reflection[2]))
        # power is kept: sqrt(2) times the wave of one half goes into the whole guide
        assert np.allclose(np.abs(data.s_param("whole", "low")), np.sqrt(2), atol=1e-3)
        assert np.allclose(data.power_available(), 2.0, atol=0.02)
        assert np.allclose(data.power_accepted(), data.power_available(), rtol=1e-4)
        assert np.all(np.isnan(data.v)) and data.voltage_time == ()

        data = rf.solve_together(sim, ports, FREQS, drive=["low", "high"], feeds={"high": -1}, verbose=False)
        found = data.active_reflection("low")
        assert np.allclose(np.abs(found), 1.0, atol=1e-3)
        assert np.max(np.abs(found - data.active_reflection("high"))) < 1e-5
        assert np.max(np.abs(data.leaving("whole"))) < 1e-5
        assert np.max(np.abs(data.power_accepted())) < 2e-3
        off.append(np.angle(found / _turned_back(FREQS, back)))
    assert np.max(np.abs(off[1])) < 0.1 and np.max(np.abs(2 * off[1] - off[0])) < 0.01


@pytest.mark.parametrize("feed, first", [(-0.7, 0.0), (0.7j, 30e-12)])
def test_several_waves_are_the_sum_of_one_at_a_time(feed, first, tmp_path):
    """A block in the whole guide that lies to one side mixes all three ports."""
    block = em.Structure(geometry=em.Box(center=(4000, -2500, 6000), size=(6000, 5000, 5000)),
                         medium=em.Medium(permittivity=4.0))
    plane = em.FieldMonitor(name="cut", center=(0, 0, 3000), size=(em.inf, em.inf, 0), freqs=list(FREQS))
    sim, ports = _divided(8, 10 * B / 8, [block], [plane])
    alone = rf.solve(sim, ports, FREQS, verbose=False)
    late = 40e-12
    data = rf.solve_together(sim, ports, FREQS, drive=["high", "low"], feeds={"low": 1, "high": feed},
                             delays={"low": first, "high": first + late}, verbose=False)
    a, b = (np.array([of(name) for name in data.names]) for of in (data.entering, data.leaving))
    # a feed with an angle holds over the band to what the pulse leaves below no frequency
    near = 2e-4 if np.isreal(feed) else 5e-3
    assert np.max(np.abs(b - np.einsum("foi,if->of", alone.s, a))) < 2e-4
    there = feed * np.exp(-2j * np.pi * FREQS * late)
    assert np.max(np.abs(a[1] / a[0] - there)) < 3e-3                    # with what the absorbers return
    for name in ("Ex", "Ey", "Hx"):
        one, two, both = (getattr(d["cut"], name).values for d in
                          (alone.sim_data["low"], alone.sim_data["high"], data.sim_data))
        both = both * np.exp(-2j * np.pi * 10e9 * first)                     # as ActiveData.sim_data says
        assert np.max(np.abs(both - (one + np.conj(there) * two))) < near * np.max(np.abs(both))
    assert np.allclose(data.power_available(), np.sum(np.abs(a[:2]) ** 2, axis=0))
    assert np.allclose(data.power_accepted(), np.sum(np.abs(a[:2]) ** 2 - np.abs(b[:2]) ** 2, axis=0))

    back = rf.load(data.save(tmp_path / "ports.npz"))
    assert back.ports == data.ports and back.driven == ["low", "high"] and back.voltage_time == ()
    for name in back.names:
        assert np.array_equal(back.leaving(name), data.leaving(name))
        assert np.array_equal(back.entering(name), data.entering(name))
    assert np.array_equal(back.reflection, data.reflection, equal_nan=True)
    assert np.array_equal(back.power_accepted(), data.power_accepted())
    assert back.where == data.where


def _guide_and_dipole(**more) -> dict:
    """An open guide that radiates, and a dipole with a lumped port in front of it, in mm."""
    def arm(name, y):
        return {"name": name, "shape": "box", "material": "pec", "center": [0, y, 12], "size": [1, 6, 0]}
    return {"unit": "mm", "frequency": {"min": 9, "max": 11, "unit": "GHz", "points": 5}, "objects": [
                {"name": "walls", "shape": "box", "center": [0, 0, -10], "size": [26, 13, 20],
                 "material": "pec"},
                {"name": "hollow", "shape": "box", "center": [0, 0, -10], "size": [22.86, 10.16, 20],
                 "material": "air"}, arm("below", -3.5), arm("above", 3.5)],
            "ports": [{"name": "guide", "type": "wave", "center": [0, 0, -20], "size": [22.86, 10.16, 0],
                       "direction": "+"},
                      {"name": "dipole", "center": [0, 0, 12], "size": [1, 1, 0], "voltage_axis": "y",
                       "impedance": 73}],
            "monitors": [{"name": "pattern", "type": "far_field", "frequencies": [10]}],
            "domain": {"padding": 10}, "mesh": {"cells_per_wavelength": 16}, **more}


def test_a_wave_port_and_a_lumped_port_together(tmp_path):
    """Both kinds in one run: waves, powers and the far field are the sum of the single runs, without a loss
    all the accepted power is radiated, and the page is told both."""
    # the same power from both: a volt at 73 ohm can give 1 / (8 R)
    feed = np.sqrt(8 * 73.0)
    built = spec.build(_guide_and_dipole(drive={"together": [
        {"port": "guide"}, {"port": "dipole", "amplitude": feed, "delay": 20e-12}]}))
    assert any("both kinds" in note and "1.71 mW" in note for note in built.notes)
    studio.run_built(built, tmp_path)
    data = rf.load(tmp_path / "ports.npz")
    assert data.driven == ["guide", "dipole"] and np.all(np.isnan(data.source[0]))
    assert np.allclose(np.abs(data.entering("dipole")), 1.0, atol=1e-3)
    assert np.allclose(np.abs(data.entering("guide")), 1.0, atol=0.01)
    assert len(data.voltage_time[1]) == 1

    alone = rf.solve(built.sim, built.ports, built.freqs, verbose=False)
    a, b = (np.array([of(name) for name in data.names]) for of in (data.entering, data.leaving))
    assert np.max(np.abs(b - np.einsum("foi,if->of", alone.s, a))) < 1e-3
    assert np.allclose(data.power_accepted(), np.sum(np.abs(a) ** 2 - np.abs(b) ** 2, axis=0), rtol=1e-6)

    both = rf.solve_together(built.sim, built.ports, built.freqs, verbose=False, **built.feeds)
    assert np.allclose(both.reflection, data.reflection, atol=1e-6)
    one, two, sum_ = (farfield.from_data(d, built.far_fields[0])[0] for d in
                      (alone.sim_data["guide"], alone.sim_data["dipole"], both.sim_data))
    there = feed * np.exp(2j * np.pi * 10e9 * 20e-12)                      # fields go with exp(-i w t)
    for name in ("e_theta", "e_phi"):
        want = getattr(one, name) + there * getattr(two, name)
        assert np.max(np.abs(getattr(sum_, name) - want)) < 2e-3 * np.max(np.abs(sum_.e_theta))

    (tmp_path / "description.json").write_text(json.dumps(built.spec))
    res, told = studio.results(tmp_path), studio.overview(tmp_path)
    json.dumps(res, allow_nan=False), json.dumps(told, allow_nan=False)
    assert res["together"] and [c["out"] + "," + c["in"] for c in res["s"]] == ["guide,guide", "dipole,dipole"]
    summary, = res["far_fields"][0]["summary"]
    assert summary["radiation_efficiency"] == pytest.approx(1.0, abs=0.03)


def test_what_a_wave_port_takes_as_a_feed():
    sim, ports = _divided(8, 10 * B / 8)
    pulse = rf.default_source_time(FREQS)
    made = rf.attach(sim, ports, drive=["high", "low"], source_time=pulse, freqs=FREQS,
                     feeds={"low": 2, "high": -1})
    first, second = made.sources                                            # in the order of the ports
    assert [s.name.split("_")[-3] for s in made.sources] == ["low", "high"]
    assert first.source_time.amplitude == 1 and second.source_time.amplitude == 0.5
    with pytest.raises(ValueError, match="feed"):
        rf.attach(sim, ports, drive=["low", "high"], source_time=pulse, freqs=FREQS, feeds={"low": 0})
