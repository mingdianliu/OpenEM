# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""ModeTimeMonitor: the amplitudes of modes at every step."""

import numpy as np
import pytest

from openem import em

F0, WIDTH = 2.0e14, 4e13


@pytest.fixture(autouse=True)
def cpu(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")


def _guide(lib, way: str = "+", axis: int = 0, **more):
    """A silicon wire along ``axis``, with a mode sent one way and both monitors of its modes."""
    def turned(along, u, v):
        out = [None] * 3
        out[axis], out[(axis + 1) % 3], out[(axis + 2) % 3] = along, u, v
        return tuple(out)

    spec = lib.ModeSpec(num_modes=2, target_neff=3.4)
    plane = dict(size=turned(0, 1.6, 1.4), mode_spec=spec)
    sign = 1 if way == "+" else -1
    return lib.Simulation(
        size=turned(2.6, 1.8, 1.6), run_time=1.6e-13, grid_spec=lib.GridSpec.uniform(0.05),
        structures=[lib.Structure(geometry=lib.Box(size=turned(20.0, 0.5, 0.25)),
                                  medium=lib.Medium(permittivity=12.0))],
        sources=[lib.ModeSource(center=turned(-0.8 * sign, 0, 0), direction=way, mode_index=0,
                                source_time=lib.GaussianPulse(freq0=F0, fwidth=WIDTH), **plane)],
        monitors=[lib.ModeMonitor(center=turned(0.5 * sign, 0, 0), freqs=[F0], name="at", **plane),
                  lib.ModeTimeMonitor(center=turned(0.513 * sign, 0, 0), name="over", **plane),
                  lib.FluxTimeMonitor(center=turned(0.513 * sign, 0, 0), size=plane["size"],
                                      name="power")],
        boundary_spec=lib.BoundarySpec.all_sides(lib.PML(num_layers=8)), **more)


@pytest.mark.parametrize("own, way, axis", [
    (True, "+", 0), (True, "-", 1), (False, "+", 2), (False, "-", 0)])
def test_the_amplitudes_are_those_of_the_mode(own, way, axis):
    """What a source sends is found in its own mode and direction: the Fourier transform of the
    amplitude is that of the ModeMonitor, and its square the power through the plane. Here the
    power of a mode is the sum over the cells of the grid and there an integral over common points
    of E and H, which is 5 % less on a grid as coarse as this one."""
    import openem
    lib = em if own else pytest.importorskip("tidy3d")
    sim = _guide(lib, way, axis)
    data = openem.run(sim)
    over, back = data["over"], "-" if way == "+" else "+"
    a = np.asarray(over.amps.sel(direction=way).values)
    assert a.shape[1] == 2 and over.amps.sizes["t"] == data["power"].flux.sizes["t"]
    assert abs(over.n_complex.values[0, 0] / data["at"].n_complex.values[0, 0] - 1) < 1e-6
    peak = np.abs(a[:, 0]).max()
    assert np.abs(a[:, 1]).max() < 0.02 * peak
    assert np.abs(over.amps.sel(direction=back).values).max() < 0.03 * peak
    t = np.asarray(over.amps.coords["t"].values)
    pulse = sim.sources[0].source_time
    spectrum = np.asarray(pulse.spectrum(t, np.array([F0]), float(sim.dt)))[0]
    turning = np.exp(2j * np.pi * F0 * t)
    seen = np.sum(a[:, 0] * turning) * (t[1] - t[0]) / np.sqrt(2 * np.pi) / spectrum
    coarse = 1.0245
    assert abs(seen) == pytest.approx(coarse * np.abs(data["at"].amps.sel(
        direction=way).values[0, 0]), rel=0.002)
    flux = np.asarray(data["power"].flux.values) * (1 if way == "+" else -1)
    # the flux is E H, twice the mean power of one cycle at its crest
    assert flux.sum() / np.sum(2 * np.real(a[:, 0]) ** 2) * coarse ** 2 == pytest.approx(1.0, abs=0.01)


def test_window_frequency_and_file(tmp_path):
    from openem import serialize
    from openem.scene import from_simulation
    sim = _guide(em)
    late = sim.monitors[1].updated_copy(start=2e-14, interval=3, freq_spec=1.9e14)
    scene = from_simulation(sim.updated_copy(monitors=[late]))
    m, = scene.mode_time_monitors
    first, after = late.time_inds(np.asarray(sim.tmesh))
    assert (m.step_begin, m.interval, m.num_slots, m.freq) == (first, 3, -(-(after - first) // 3), 1.9e14)
    serialize.save(scene, tmp_path / "scene.npz")
    again, = serialize.load(tmp_path / "scene.npz").mode_time_monitors
    assert (again.comps, again.origins, again.num_slots) == (m.comps, m.origins, m.num_slots)
    for one, other in zip(again.weights, m.weights):
        np.testing.assert_array_equal(one, other)


def test_both_solvers_agree(monkeypatch):
    pytest.importorskip("cupy")
    import openem
    sim = _guide(em)
    ours = [openem.run(sim)["over"].amps.values]
    monkeypatch.setenv("OPENEM_ENGINE", "gpu")
    ours.append(openem.run(sim)["over"].amps.values)
    assert np.abs(ours[0] - ours[1]).max() < 1e-4 * np.abs(ours[0]).max()
