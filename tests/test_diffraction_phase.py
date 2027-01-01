# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The complex amplitudes of diffraction orders: phase, polarization and sign.

Their powers do not show where the phase is counted from, but an objective of an amplitude does, and
so does the gradient of a power: the currents backwards are made from the amplitudes.
"""
import numpy as np
import pytest

import openem
from openem import em

F0 = 2.0e14


@pytest.fixture(autouse=True)
def _on_the_cpu(monkeypatch):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")


def _amps(structures=(), direction="+", periods=(1.9, 1.3), angle=0.0, around=0.0, turn=0.0, height=0.7):
    source = em.PlaneWave(center=(0, 0, -0.5 if direction == "+" else 0.5), size=(em.inf, em.inf, 0),
                          direction=direction, angle_theta=angle, angle_phi=around, pol_angle=turn,
                          source_time=em.GaussianPulse(freq0=F0, fwidth=2e13))
    sides = {a: (em.Boundary.bloch_from_source(source, periods[d], d) if angle else em.Boundary.periodic())
             for d, a in enumerate("xy")}
    ends = em.Absorber(num_layers=40)
    up = direction == "+"
    sim = em.Simulation(
        size=(*periods, 1.9), run_time=1.2e-13, shutoff=1e-7, sources=[source], structures=list(structures),
        grid_spec=em.GridSpec.uniform(dl=0.1),
        boundary_spec=em.BoundarySpec(**sides, z=em.Boundary(minus=ends, plus=ends)),
        monitors=[em.DiffractionMonitor(center=(0, 0, height if up else -height), size=(em.inf, em.inf, 0),
                                        freqs=[F0], name="orders", normal_dir=direction)])
    return openem.run(sim)["orders"].amps.isel(f=0)


@pytest.mark.parametrize("turn", [0.0, np.pi / 2])
def test_opposite_orders_of_a_symmetric_cell(turn):
    """In a cell that is its own mirror image in x, light along the normal with E along x gives the
    orders +1 and -1 fields along the surface of the same size and sign, which is one amplitude P
    and its negative (P points away from the axis); with E along y both have the same S."""
    block = em.Structure(geometry=em.Box(size=(0.7, 0.5, 0.3)), medium=em.Medium(permittivity=4.0))
    amps = _amps([block], turn=turn)
    kind = "p" if turn == 0.0 else "s"
    one, other = (complex(amps.sel(orders_x=m, orders_y=0, polarization=kind).item()) for m in (1, -1))
    assert abs(one) > 0.02
    assert abs(abs(one) - abs(other)) < 1e-6 * abs(one)
    assert min(abs(one - other), abs(one + other)) < 1e-6 * abs(one)


@pytest.mark.parametrize("turn", [0.0, np.pi / 2, 0.7])
def test_the_polarization_of_an_order_across_both_axes(turn):
    """A plane wave in an empty cell whose wave vector has parts along both axes keeps the S and P
    it was given: the samples of the two field components lie half a cell apart."""
    amps = _amps(angle=0.5, around=0.35, turn=turn).sel(orders_x=0, orders_y=0)
    s, p = (complex(amps.sel(polarization=k).item()) for k in "sp")
    print("s", s, "p", p)
    given = np.array([np.sin(turn), np.cos(turn)])
    turned = np.array([s, p]) / np.exp(1j * np.angle(s * given[0] + p * given[1]))
    np.testing.assert_allclose(turned / np.linalg.norm(turned), given, atol=1e-2)


def test_the_sign_on_a_monitor_that_looks_down():
    """The same wave sent down instead of up: the amplitude counts with the other sign."""
    for turn, kind in ((0.0, "p"), (np.pi / 2, "s")):
        up, down = (complex(_amps(direction=d, turn=turn).sel(orders_x=0, orders_y=0, polarization=kind)
                            .item()) for d in "+-")
        assert abs(up) == pytest.approx(1.0, abs=1e-2)
        assert abs(up + down) < 1e-2


@pytest.mark.parametrize("periods", [(1.9, 1.3), (1.9, 2.0), (1.3, 1.9)])
def test_only_orders_that_travel_are_listed(periods):
    """Order ``m`` of a period ``L`` travels in vacuum when ``|m| wavelength < L``: each axis lists
    those, lowest first, and a period below the wavelength has the order 0 alone.

    The cell of 1.9 um by 2.0 um at a wavelength of 1.5 um fixes the rule along both axes at once: -1, 0
    and 1 on each. Tidy3D lists them in the same way: its archived output for the example
    Autograd26DiffractiveBeamSplitter has -5 to 5 along both axes."""
    amps = _amps(periods=periods)
    for axis, period in zip("xy", periods):
        most = int(period / (299.792458e12 / F0))
        assert list(amps[f"orders_{axis}"].values) == list(range(-most, most + 1))
    zero = amps.sel(polarization="p")[len(amps.orders_x) // 2, len(amps.orders_y) // 2]
    assert abs(zero.item()) == pytest.approx(1.0, abs=1e-2)
