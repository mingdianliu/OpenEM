# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Signals at ports: what a step or a pulse that enters one port looks like when it leaves another one,
worked out from the S-parameters of a run. No run in time of its own is needed for any signal."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

__all__ = ["response", "rise"]


def rise(t, duration: float) -> np.ndarray:
    """A smooth step from 0 at ``t = 0`` to 1 at ``t = duration``, with two continuous derivatives."""
    x = np.clip(np.asarray(t, dtype=float) / duration, 0.0, 1.0)
    return x ** 3 * (10.0 - 15.0 * x + 6.0 * x * x)


def response(freqs, s, times, signal) -> np.ndarray:
    """The wave that leaves a port at ``times`` when ``signal(t)`` enters a port.

    Args:
        freqs: Frequencies in Hz in rising order. They have to begin near zero, and the last one decides
            how sharp an edge the answer can hold: what the signal has above it is left out.
        s: The S-parameter between the two ports at ``freqs``, with the time dependence ``exp(+j w t)``
            of :class:`openem.rf.PortData`. Echoes later than the inverse of the step between the
            frequencies cannot be told from earlier ones.
        times: Times in seconds, from 0 on.
        signal: Function of an array of times; nothing enters before ``t = 0``.
    """
    f, s, times = np.asarray(freqs, dtype=float), np.asarray(s, dtype=complex), np.asarray(times, dtype=float)
    if f.ndim != 1 or f.size < 4 or s.shape != f.shape or np.any(np.diff(f) <= 0) or f[0] < 0:
        raise ValueError("freqs must be four or more rising frequencies, with one S-parameter for each")
    if not np.all(np.isfinite(s)):
        raise ValueError("the S-parameter is not known at every frequency: was its port driven?")
    step = float(np.max(np.diff(f)))
    if f[0] > 2.0 * step:
        raise ValueError(f"the frequencies begin at {f[0]:g} Hz, and a signal in time needs them from near "
                         f"zero on: from {2.0 * step:g} Hz or lower with steps of {step:g} Hz")
    if times.size == 0 or np.min(times) < 0:
        raise ValueError("times must be 0 or later")
    # without the delay that all of it has, the curve turns slowly enough to be drawn through its points;
    # a real signal has s(-f) = conj(s(f)), which also carries the curve through zero
    turn = s[1:] * np.conj(s[:-1])
    weight = np.abs(turn) + 1e-300
    delay = -float(np.average(np.angle(turn) / np.diff(f), weights=weight)) / (2.0 * np.pi)
    still = s * np.exp(2j * np.pi * f * delay)
    low = int(f[0] == 0)
    both = np.concatenate([-f[::-1], f[low:]])
    curve = CubicSpline(both, np.concatenate([np.conj(still[::-1]), still[low:]]))

    end = float(np.max(times))
    period = end + 1.0 / step                                   # room for the last echo
    n = 2 * int(np.ceil(4.0 * f[-1] * period)) + 2
    t = np.arange(n) * period / n
    at = np.fft.rfftfreq(n, t[1])
    gain = np.where(at <= f[-1], curve(np.minimum(at, f[-1])), 0.0) * np.exp(-2j * np.pi * at * delay)
    # a step has no end but its changes have: they go through, and their sum is the signal again
    inside = t <= end + 2 * t[1]
    sent = np.zeros(n)
    sent[inside] = np.diff(np.asarray(signal(t[inside]), dtype=float), prepend=0.0)
    got = np.cumsum(np.fft.irfft(np.fft.rfft(sent) * gain, n))
    return CubicSpline(t[inside], got[inside])(times)
