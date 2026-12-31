# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The time dependence of a source.

``amp_time(t)`` is a complex amplitude whose real part drives the source; ``t`` is in seconds.
Frequencies are in Hz.
"""

from __future__ import annotations

import math

import numpy as np

from openem.em.base import (Component, component, entry, finite, flag, not_negative, positive)

#: A sample below this fraction of the largest one is not counted in a spectrum
SILENT = 1e-8
#: Time constants after its peak at which a Gaussian pulse is over
TAIL = 10.0


def _delay(value) -> float:
    out = finite(value)
    if out < 2.5:
        raise ValueError(f"must be at least 2.5, not {out!r}: the pulse would start abruptly")
    return out


@component
class SourceTime(Component):
    """What the pulses share: ``exp(-i w0 t)`` under an envelope of width ``1 / (2 pi fwidth)``
    whose middle lies ``offset`` such widths after the start."""

    amplitude: float = entry(lambda v: finite(not_negative(v)), 1.0)
    phase: float = entry(finite, 0.0)
    freq0: float = entry(positive)
    fwidth: float = entry(positive)
    offset: float = entry(_delay, 5.0)

    @property
    def twidth(self) -> float:
        """Width of the envelope in seconds."""
        return 1 / (2 * np.pi * self.fwidth)

    def _carrier(self, time: np.ndarray) -> np.ndarray:
        return np.exp(1j * self.phase) * np.exp(-1j * (2 * np.pi * self.freq0) * time)

    def _since_middle(self, time: np.ndarray) -> np.ndarray:
        return time - self.offset * self.twidth

    def amp_time(self, time) -> np.ndarray:
        raise NotImplementedError

    def end_time(self) -> float | None:
        """The time after which the source is silent; None when it goes on."""
        raise NotImplementedError

    def frequency_range(self, num_fwidth: float = 4.0) -> tuple[float, float]:
        """The band of ``num_fwidth`` widths on either side of the central frequency."""
        return (max(0.0, self.freq0 - num_fwidth * self.fwidth),
                self.freq0 + num_fwidth * self.fwidth)

    def frequency_range_sigma(self, sigma: float = 4.0) -> tuple[float, float]:
        """The band in which the spectrum is above ``exp(-sigma**2 / 2)`` of its peak."""
        return self.frequency_range(sigma)

    def spectrum(self, times, freqs, dt: float) -> np.ndarray:
        """Spectrum of the real part of the amplitude sampled at ``times``, a step ``dt`` apart:
        ``dt / sqrt(2 pi) sum_t Re(a(t)) exp(2 pi i f t)`` at each of ``freqs``."""
        times = np.atleast_1d(np.asarray(times, dtype=np.float64))
        freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
        signal = np.real(self.amp_time(times))
        loud = np.flatnonzero(np.abs(signal) > SILENT * np.max(np.abs(signal), initial=0.0))
        if not loud.size:
            return np.zeros(freqs.shape, dtype=np.complex128)
        part = slice(loud[0], loud[-1] + 1)
        return (np.exp(2j * np.pi * np.outer(freqs, times[part])) @ signal[part]
                * dt / np.sqrt(2 * np.pi))


@component
class GaussianPulse(SourceTime):
    """A Gaussian pulse.

    With ``remove_dc_component`` it is the time derivative of the Gaussian, divided by the
    frequency its spectrum peaks at: a source that leaves no static charge behind.
    """

    remove_dc_component: bool = entry(flag, True)

    @property
    def peak_frequency(self) -> float:
        """The frequency at which the spectrum is largest: that of ``f exp(-(f - f0)^2 / (2
        fwidth^2))`` with the static part removed, ``freq0`` otherwise."""
        if not self.remove_dc_component:
            return self.freq0
        return 0.5 * (self.freq0 + np.sqrt(self.freq0 ** 2 + 4 * self.fwidth ** 2))

    def amp_time(self, time) -> np.ndarray:
        time = np.atleast_1d(np.asarray(time, dtype=np.float64))
        twidth, omega0 = self.twidth, 2 * np.pi * self.freq0
        since = self._since_middle(time)
        pulse = self._carrier(time) * (self.amplitude * np.exp(-since ** 2 / 2 / twidth ** 2))
        if not self.remove_dc_component:
            return pulse * 1j
        return pulse * (1j * omega0 + since / twidth ** 2) / (2 * np.pi * self.peak_frequency)

    def end_time(self) -> float:
        return self.offset * self.twidth + TAIL * self.twidth

    def frequency_range_sigma(self, sigma: float = 4.0) -> tuple[float, float]:
        if not self.remove_dc_component:
            return self.frequency_range(sigma)
        peak = float(self.peak_frequency)

        def above(log_ratio: float) -> float:
            """Logarithm of the spectrum at ``peak * exp(log_ratio)`` over the wanted level."""
            f = peak * math.exp(log_ratio)
            return (log_ratio + ((peak - self.freq0) ** 2 - (f - self.freq0) ** 2)
                    / (2 * self.fwidth ** 2) + sigma ** 2 / 2)

        # the spectrum falls on both sides of its peak: one bound on each, found by bisection
        ends = []
        for step in (-1.0, 1.0):
            inner, outer = 0.0, step
            while above(outer) > 0:
                inner, outer = outer, 2 * outer
            for _ in range(80):
                middle = 0.5 * (inner + outer)
                inner, outer = (middle, outer) if above(middle) > 0 else (inner, middle)
            ends.append(peak * math.exp(0.5 * (inner + outer)))
        return tuple(ends)


@component
class ContinuousWave(SourceTime):
    """A wave that is switched on smoothly, ``1 / (1 + exp(-s / twidth))``, and goes on."""

    def amp_time(self, time) -> np.ndarray:
        time = np.atleast_1d(np.asarray(time, dtype=np.float64))
        rise = 1 / (1 + np.exp(-self._since_middle(time) / self.twidth))
        return self._carrier(time) * (rise * self.amplitude)

    def end_time(self) -> None:
        return None
