# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The monitors of Tidy3D that give the impedances of the modes they find."""

import numpy as np
import pytest

td = pytest.importorskip("tidy3d")
if not hasattr(td, "MicrowaveModeMonitor"):
    pytest.skip("this tidy3d has no microwave modes", allow_module_level=True)

F0 = 2e10


def _coaxial(monitors):
    """A square coaxial line filled with a dielectric, with a voltage gap across it."""
    inner = td.Structure(geometry=td.Box(size=(400, 400, td.inf)), medium=td.PEC)
    return td.Simulation(
        size=(1200, 1200, 3000), run_time=1.5e-10, grid_spec=td.GridSpec.uniform(100),
        structures=[inner],
        medium=td.Medium(permittivity=2.0), sources=[td.UniformCurrentSource(
            center=(400, 0, -900), size=(400, 0, 0), polarization="Ex",
            current_amplitude_definition="density",
            source_time=td.GaussianPulse(freq0=F0, fwidth=F0 / 3))],
        monitors=monitors, boundary_spec=td.BoundarySpec(
            x=td.Boundary.pec(), y=td.Boundary.pec(), z=td.Boundary.pml()))


def _spec(impedance):
    return td.MicrowaveModeSpec(num_modes=1, target_neff=2 ** 0.5, impedance_specs=impedance)


def _paths():
    return td.CustomImpedanceSpec(
        voltage_spec=td.AxisAlignedVoltageIntegralSpec(
            center=(400, 0, 0), size=(400, 0, 0), sign="-", snap_path_to_grid=True),
        current_spec=td.AxisAlignedCurrentIntegralSpec(
            center=(0, 0, 0), size=(600, 600, 0), sign="+", snap_contour_to_grid=True))


def test_the_impedance_of_a_square_coaxial_line(monkeypatch, tmp_path):
    """The capacitance per length over the permittivity of a square of side w in one of side b is
    8 w / (b - w) of the four plates and 0.559 of each corner; the four cells of the grid in the
    gap leave it 8 to 10 % below that."""
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("OPENEM_MODE_CACHE_DIR", str(tmp_path / "modes"))
    import openem
    plane = dict(center=(0, 0, 500), size=(1200, 1200, 0), freqs=[F0], mode_spec=_spec(_paths()))
    sim = _coaxial([td.MicrowaveModeMonitor(name="line", **plane),
                    td.MicrowaveModeSolverMonitor(name="modes", **plane),
                    td.ModeMonitor(name="plain", **plane | dict(
                        mode_spec=td.ModeSpec(num_modes=1, target_neff=2 ** 0.5)))])
    data = openem.run(sim)
    want = 376.73 / (8 * 400 / 800 + 4 * 0.559) / 2 ** 0.5
    for name in ("line", "modes"):
        z0 = complex(np.ravel(data[name].transmission_line_data.Z0.values)[0])
        assert z0 == pytest.approx(complex(np.ravel(
            data["modes"].transmission_line_data.Z0.values)[0]), rel=1e-6)
        assert z0.real == pytest.approx(want, rel=0.12) and abs(z0.imag) < 1e-3 * z0.real
    amps = [np.abs(data[name].amps.values).ravel() for name in ("line", "plain")]
    np.testing.assert_allclose(*amps, atol=1e-4 * amps[1].max())
    assert amps[1].max() > 0


def test_paths_have_to_be_given():
    from openem.scene import from_simulation
    mon = td.MicrowaveModeMonitor(name="line", size=(1200, 1200, 0), freqs=[F0],
                                  mode_spec=_spec(td.AutoImpedanceSpec()))
    with pytest.raises(NotImplementedError, match="CustomImpedanceSpec"):
        from_simulation(_coaxial([mon]))
