# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Gradients of a simulation made with :mod:`openem.em`, held against differences of whole runs.

The runs are small and go through the numpy solver.
"""

import numpy as np
import pytest

import openem.em as em
from openem import gradient

F0 = 2.0e14


@pytest.fixture(autouse=True)
def on_the_cpu(monkeypatch):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")


def _block(params, **changed):
    """A block between a dipole and a point where the field is read. The parameters are its
    extent along x, its place along y, and its permittivity."""
    width, place, eps = params
    fields = dict(
        size=(1.6, 1.4, 1.4), run_time=1.5e-13, shutoff=1e-9,
        grid_spec=em.GridSpec.uniform(dl=0.05), boundary_spec=em.BoundarySpec.all_sides(em.PML()),
        structures=[em.Structure(geometry=em.Box(center=(0.03, place, 0), size=(width, 0.42, 0.33)),
                                 medium=em.Medium(permittivity=eps))],
        sources=[em.PointDipole(center=(-0.6, 0.02, 0.01), polarization="Ez",
                                source_time=em.GaussianPulse(freq0=F0, fwidth=4e13))],
        monitors=[em.FieldMonitor(center=(0.55, 0.11, 0.07), size=(0, 0, 0), freqs=[F0, 2.1e14],
                                  fields=["Ez"], name="there")])
    return em.Simulation(**{**fields, **changed})


def _power(data):
    e = data["there"].Ez.values.reshape(-1)
    return float(abs(e[0]) ** 2 + 0.3 * abs(e[1]) ** 2) * 1e-6


def test_the_field_at_a_point():
    params = np.array([0.37, 0.04, 3.0])
    value, slope = gradient.value_and_gradient(_block, params, _power)
    assert value > 0 and slope.shape == (3,)
    want = []
    for i, step in enumerate((5e-4, 5e-4, 2e-2)):
        ends = [_power(gradient._run(_block(params + sign * step * np.eye(3)[i]))) for sign in (1, -1)]
        want.append((ends[0] - ends[1]) / (2 * step))
    print("value", value, "adjoint", slope, "difference", want)
    np.testing.assert_allclose(slope, want, rtol=1e-3)


def _taper(params):
    """A strip waveguide with a block over it. The parameters are the length of the block along
    the waveguide and the width of the strip beside it, away from the source and the monitor."""
    length, width = params
    strip = em.Medium(permittivity=6.0)
    plane = dict(size=(0, 1.7, 1.5), mode_spec=em.ModeSpec(num_modes=1))
    return em.Simulation(
        size=(2.4, 1.8, 1.6), run_time=3e-13, shutoff=1e-8,
        grid_spec=em.GridSpec.uniform(dl=0.05), boundary_spec=em.BoundarySpec.all_sides(em.PML()),
        structures=[
            em.Structure(geometry=em.Box(size=(em.inf, 0.5, 0.3)), medium=strip),
            em.Structure(geometry=em.Box(center=(0.1, 0, 0), size=(0.6, width, 0.3)), medium=strip),
            em.Structure(geometry=em.Box(center=(0.1, 0.05, 0.35), size=(length, 0.4, 0.2)),
                         medium=strip)],
        sources=[em.ModeSource(center=(-0.9, 0, 0), direction="+", mode_index=0, **plane,
                               source_time=em.GaussianPulse(freq0=F0, fwidth=2e13))],
        monitors=[em.ModeMonitor(center=(0.85, 0, 0), freqs=[F0, 1.03 * F0], name="out", **plane),
                  em.ModeMonitor(center=(-1.0, 0, 0), freqs=[F0], name="back", **plane)])


def _passed(data):
    a = data["out"].amps.sel(direction="+", mode_index=0).values
    return float((a[0] * np.exp(1.2j)).real + 0.5 * (a[1] * np.exp(0.4j)).imag)


def _returned(data):
    return float(abs(data["back"].amps.sel(direction="-", mode_index=0).values[0]) ** 2)


@pytest.mark.parametrize("objective, near", [(_passed, 3e-3), (_returned, 3e-3)])
def test_the_amplitude_of_a_mode(objective, near):
    params = np.array([0.52, 0.71])
    value, slope = gradient.value_and_gradient(_taper, params, objective)
    want = []
    for i in range(2):
        ends = [objective(gradient._run(_taper(params + sign * 4e-4 * np.eye(2)[i])))
                for sign in (1, -1)]
        want.append((ends[0] - ends[1]) / 8e-4)
    print("value", value, "adjoint", slope, "difference", want)
    np.testing.assert_allclose(slope, want, atol=near * np.abs(want).max())


def test_every_value_of_a_medium_that_varies_in_space():
    """The derivative with respect to the permittivity at each position of the data, held against
    runs with a random change of all of them."""
    rng = np.random.default_rng(5)
    x, y = np.linspace(-0.3, 0.3, 7), np.linspace(-0.25, 0.25, 6)
    start, change = 2.0 + 2.0 * rng.random((7, 6, 1)), rng.random((7, 6, 1))

    def design(eps, method):
        block = em.Structure(geometry=em.Box(size=(0.6, 0.5, 0.3)), medium=em.CustomMedium(
            permittivity=em.SpatialDataArray(eps, coords=dict(x=x, y=y, z=[0.0])),
            interp_method=method))
        return _block((0.4, 0.0, 2.0), structures=[block], subpixel=False)

    for method in ("linear", "nearest"):
        sim = design(start, method)
        found = gradient.sensitivity(sim, _power)
        got = float(np.sum(found.pixels(sim.structures[0]) * change))
        ends = [_power(gradient._run(design(start + sign * 1e-3 * change, method))) for sign in (1, -1)]
        want = (ends[0] - ends[1]) / 2e-3
        print("adjoint", got, "difference", want)
        assert got == pytest.approx(want, rel=2e-3)


def test_what_is_not_covered_is_refused():
    """An objective of a flux, a domain that changes, a conductor that moves, symmetry planes."""
    params = (0.37, 0.04, 3.0)
    through = em.FluxMonitor(center=(0.55, 0, 0), size=(0, 0.8, 0.8), freqs=[F0], name="through")

    def flux(data):
        return float(data["through"].flux.values[0])

    def metal(p):
        rod = em.Structure(geometry=em.Box(size=(p[0], 0.2, 0.2)), medium=em.PEC)
        return _block(params, structures=[rod])

    with pytest.raises(NotImplementedError, match="FluxMonitor"):
        gradient.value_and_gradient(lambda p: _block(p, monitors=[through], shutoff=1e-3), params, flux)
    with pytest.raises(NotImplementedError, match="size of the simulation changes"):
        gradient.value_and_gradient(lambda p: _block(params, size=(1.6 + p[0], 1.4, 1.4)), [0.1], _power)
    with pytest.raises(NotImplementedError, match="perfect conductor"):
        gradient.value_and_gradient(metal, [0.3], _power)
    with pytest.raises(NotImplementedError, match="symmetry"):
        gradient.sensitivity(_block(params, symmetry=(0, 0, 1)), _power)


def test_a_parameter_that_moves_nothing_has_no_slope():
    value, slope = gradient.value_and_gradient(lambda p: _block((0.37, 0.04, 3.0), shutoff=1e-3),
                                               [1.0, 2.0], _power)
    assert value > 0 and np.array_equal(slope, np.zeros(2))
