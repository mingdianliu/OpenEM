# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A plane wave with a short pulse carries one watt at every frequency, along every axis.

Real fields take the real part of the pulse, whose spectrum holds the image ``conj(S(-f))`` besides
``S(f)``: a tenth of it here. Along x and y the wave goes through the carrier of the mode sources,
along z through the line of its own; both have to give the same.
"""
import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

import openem  # noqa: E402

F0 = 460e12
FREQS = np.linspace(330e12, 750e12, 5)
GLASS = td.Lorentz(eps_inf=1.0, coeffs=[(1.5, 2600e12, 1e12)])


def _run(axis, direction="+", medium=td.Medium(permittivity=2.25), width=0.9, layers=12, f0=F0, freqs=FREQS, dl=0.0143):
    def turn(v):
        return tuple(np.roll(v, axis - 2))
    sign = 1.0 if direction == "+" else -1.0
    ends, sides = td.Boundary.pml(num_layers=layers), td.Boundary.periodic()
    sim = td.Simulation(
        size=turn((0, 0, 1.5)), medium=medium, run_time=1e-13, shutoff=1e-8,
        grid_spec=td.GridSpec.uniform(dl=dl),
        boundary_spec=td.BoundarySpec(**dict(zip("xyz", turn((sides, sides, ends))))),
        sources=[td.PlaneWave(center=turn((0, 0, -0.404 * sign)), size=turn((td.inf, td.inf, 0)),
                              direction=direction, source_time=td.GaussianPulse(freq0=f0, fwidth=width * f0))],
        monitors=[td.FluxMonitor(center=turn((0, 0, z * sign)), size=turn((td.inf, td.inf, 0)), freqs=freqs,
                                 name=name) for name, z in (("on", 0.4), ("back", -0.6))])
    data = openem.run(sim)
    return sign * data["on"].flux.values, np.abs(data["back"].flux.values)


@pytest.fixture(autouse=True, params=["cpu", "gpu"])
def _engine(request, monkeypatch, tmp_path):
    if request.param == "gpu":
        pytest.importorskip("cupy")
    else:
        monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))


@pytest.mark.parametrize("axis, direction", [(0, "+"), (0, "-"), (1, "+"), (2, "+")])
def test_one_watt_at_every_frequency_and_nothing_back(axis, direction):
    on, back = _run(axis, direction)
    print("one watt", axis, direction, np.abs(on - 1).max(), back.max())
    assert np.abs(on - 1).max() < 2e-4
    assert back.max() < 1e-6


def test_the_width_of_the_pulse_does_not_matter():
    assert _run(0, width=0.3)[0] == pytest.approx(_run(0, width=0.9)[0], abs=2e-4)


def test_in_a_dispersive_medium():
    index = np.sqrt(GLASS.eps_model(FREQS)).real
    assert index.max() / index.min() > 1.01
    for axis in (0, 2):
        on, back = _run(axis, medium=GLASS, layers=40)
        print("dispersive", axis, np.abs(on - 1).max(), back.max())
        assert np.abs(on - 1).max() < 0.01
        assert back.max() < 1e-4


@pytest.mark.parametrize("axis", [0, 2])
def test_in_silicon(axis):
    """The start of the pulse is cut, which leaves a little of it at the resonance of silicon in the
    ultraviolet, where half a cell multiplies the wave by many powers of ten."""
    f0 = td.C_0 / 1.5
    on, back = _run(axis, medium=td.material_library["cSi"]["Li1993_293K"], width=0.35, f0=f0,
                    freqs=td.C_0 / np.array([1.9, 1.55, 1.2]), dl=0.0114, layers=40)
    print("silicon", axis, np.abs(on - 1).max(), back.max())
    assert np.abs(on - 1).max() < 1e-3
    assert back.max() < 1e-6
