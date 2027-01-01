# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Signals at ports (openem.transient), against the echoes on a line counted one by one."""
import numpy as np
import pytest

from openem import rf, transient

Z, Z0, DELAY = 75.0, 50.0, 2e-10
G = (Z - Z0) / (Z + Z0)
TIMES = np.linspace(0, 2e-9, 801)


def _line(freqs):
    """S-parameters of a line of 75 ohm between ports of 50 ohm."""
    p = np.exp(-2j * np.pi * freqs * DELAY)
    down = 1 - G * G * p * p
    return G * (1 - p * p) / down, (1 - G * G) * p / down


def _echoes(signal, t):
    """What comes back from the line and what gets through it."""
    back, on = G * signal(t), np.zeros_like(t)
    for k in range(12):
        on += (1 - G * G) * G ** (2 * k) * signal(t - (2 * k + 1) * DELAY)
        back -= (1 - G * G) * G ** (2 * k + 1) * signal(t - (2 * k + 2) * DELAY)
    return back, on


def _step(t):
    return transient.rise(t, 3e-11)


def _pulse(t):
    return transient.rise(t, 4e-11) - transient.rise(t - 1e-10, 6e-11)


@pytest.mark.parametrize("signal", [_step, _pulse])
@pytest.mark.parametrize("freqs", [
    np.arange(0, 241) * 0.5e9, np.arange(1, 1201) * 0.1e9, np.cumsum(np.tile([0.3e9, 0.5e9], 150))],
    ids=["from zero", "from the first step", "uneven"])
def test_a_line_between_two_ports(freqs, signal):
    for s, want in zip(_line(freqs), _echoes(signal, TIMES)):
        assert np.max(np.abs(transient.response(freqs, s, TIMES, signal) - want)) < 2e-3


def test_any_times_will_do():
    freqs = np.arange(0, 241) * 0.5e9
    at = np.array([1.13e-9, 2.4e-10, 0.0])
    got = transient.response(freqs, _line(freqs)[1], at, _step)
    assert np.allclose(got, _echoes(_step, at)[1], atol=2e-3)


def test_a_reflectometer_shows_the_impedance_of_the_line():
    freqs = np.arange(0, 241) * 0.5e9
    back, _ = _line(freqs)
    port = rf.LumpedPort(name="in", center=(0, 0, 0), size=(1, 0, 1), voltage_axis=2, impedance=Z0)
    data = rf.PortData(ports=[port], freqs=freqs, s=back[:, None, None])
    v, z = data.step_reflection("in", TIMES, 3e-11)
    before = (TIMES > 4e-11) & (TIMES < 3.8e-10)                 # the echo of the far end is under way
    assert np.allclose(z[before], Z, rtol=5e-3) and np.allclose(v[before], 1 + G, atol=2e-3)
    assert np.isnan(z[0])


def test_what_is_refused():
    freqs = np.linspace(8e9, 12e9, 41)
    with pytest.raises(ValueError, match="near zero"):
        transient.response(freqs, np.ones(41), TIMES, _step)
    with pytest.raises(ValueError, match="driven"):
        transient.response(freqs - 8e9, np.full(41, np.nan), TIMES, _step)
    with pytest.raises(ValueError, match="rising"):
        transient.response(freqs[::-1], np.ones(41), TIMES, _step)
    with pytest.raises(ValueError, match="0 or later"):
        transient.response(freqs - 8e9, np.ones(41), [-1e-10], _step)
