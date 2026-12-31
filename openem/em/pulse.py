# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The time dependence of a source.

``amp_time(t)`` is a complex amplitude whose real part drives the source; ``t`` is in seconds.
Frequencies are in Hz.
"""

from __future__ import annotations

import math
from functools import cached_property

import numpy as np

from openem.em.arrays import TimeDataArray, TimeDataset
from openem.em.base import (Component, component, entry, finite, flag, instance, not_negative,
                            one_of, positive, several)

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
    """Any dependence on time: ``amplitude`` scales it and ``phase`` (rad) shifts its carrier."""

    amplitude: float = entry(lambda v: finite(not_negative(v)), 1.0)
    phase: float = entry(finite, 0.0)

    def amp_time(self, time) -> np.ndarray:
        raise NotImplementedError

    def end_time(self) -> float | None:
        """The time after which the source is silent; None when it goes on."""
        raise NotImplementedError

    def frequency_range(self, num_fwidth: float = 4.0) -> tuple[float, float]:
        """The band of ``num_fwidth`` widths on either side of the central frequency."""
        raise NotImplementedError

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
class Pulse(SourceTime):
    """A carrier ``exp(-i w0 t)`` under an envelope of width ``1 / (2 pi fwidth)`` whose middle lies
    ``offset`` such widths after the start."""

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

    def frequency_range(self, num_fwidth: float = 4.0) -> tuple[float, float]:
        return (max(0.0, self.freq0 - num_fwidth * self.fwidth),
                self.freq0 + num_fwidth * self.fwidth)


@component
class GaussianPulse(Pulse):
    """A Gaussian pulse.

    With ``remove_dc_component`` it is the time derivative of the Gaussian, divided by the
    frequency its spectrum peaks at: a source that leaves no static charge behind.
    """

    remove_dc_component: bool = entry(flag, True)

    @classmethod
    def from_frequency_range(cls, fmin: float, fmax: float,
                             minimum_source_bandwidth: float | None = None, **fields
                             ) -> "GaussianPulse":
        """The pulse that is strongest where it is weakest between ``fmin`` and ``fmax`` (Hz), which
        is at these two. A band narrower than ``minimum_source_bandwidth`` times its middle is
        taken that wide.

        With ``c`` the middle, ``h`` half the width and ``L = ln(fmax / fmin)``, the spectrum of an
        envelope of unit height, ``g(f) = f exp(-(f - f0)^2 / (2 w^2)) / w``, has equal values at
        the ends for ``f0 = c - L w^2 / (2 h)``; the largest value there has ``w^2 = 2 h^2 / (1 +
        sqrt(1 + L^2))``. Without the factor ``f``, for ``remove_dc_component=False``, it is
        ``f0 = c`` and ``w = h``.
        """
        fmin, fmax = positive(fmin), positive(fmax)
        if fmax <= fmin:
            raise ValueError("fmax must be above fmin")
        middle, half = (fmin + fmax) / 2, (fmax - fmin) / 2
        if minimum_source_bandwidth is not None:
            half = max(half, positive(minimum_source_bandwidth) * middle / 2)
            if half >= middle:
                raise ValueError("minimum_source_bandwidth must be below 2")
        if not fields.get("remove_dc_component", True):
            return cls(freq0=middle, fwidth=half, **fields)
        tilt = math.log((middle + half) / (middle - half))
        share = 1 + math.sqrt(1 + tilt ** 2)
        return cls(freq0=middle - tilt * half / share, fwidth=half * math.sqrt(2 / share), **fields)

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
class ContinuousWave(Pulse):
    """A wave that is switched on smoothly, ``1 / (1 + exp(-s / twidth))``, and goes on."""

    def amp_time(self, time) -> np.ndarray:
        time = np.atleast_1d(np.asarray(time, dtype=np.float64))
        rise = 1 / (1 + np.exp(-self._since_middle(time) / self.twidth))
        return self._carrier(time) * (rise * self.amplitude)

    def end_time(self) -> None:
        return None


def _envelope(dataset: TimeDataset, time: np.ndarray) -> np.ndarray:
    """Straight lines between the given values, and the first or the last one outside of them."""
    return np.interp(time, dataset.values.coords["t"].values, dataset.values.values)


def _evenly(values, dt: float) -> TimeDataset:
    """Values that follow each other every ``dt`` seconds, from time 0."""
    values = np.asarray(values)
    return TimeDataset(values=TimeDataArray(values, coords={"t": positive(dt) * np.arange(len(values))}))


@component
class CustomSourceTime(Pulse):
    """A carrier under an envelope given over time, real or complex: ``amplitude exp(i phase - i w0
    t) envelope(t - offset / (2 pi fwidth))``. Between its times the envelope follows straight
    lines; before the first and after the last it keeps their values, so that it should begin and
    end at 0. ``fwidth`` says how wide the spectrum is: nothing is derived from the envelope."""

    offset: float = entry(finite, 0.0)
    source_time_dataset: TimeDataset = entry(instance("TimeDataset"))

    @classmethod
    def from_values(cls, freq0: float, fwidth: float, values, dt: float, **fields
                    ) -> "CustomSourceTime":
        """The envelope has the ``values`` at the times ``0, dt, 2 dt ...`` (s)."""
        return cls(freq0=freq0, fwidth=fwidth, source_time_dataset=_evenly(values, dt), **fields)

    def amp_time(self, time) -> np.ndarray:
        time = np.atleast_1d(np.asarray(time, dtype=np.float64))
        return self.amplitude * self._carrier(time) * _envelope(self.source_time_dataset,
                                                                self._since_middle(time))

    def end_time(self) -> float:
        """The last time of the envelope: it is silent afterwards when its last value is 0."""
        return self.offset * self.twidth + float(self.source_time_dataset.values.coords["t"][-1])


@component
class BroadbandPulse(SourceTime):
    """A pulse with a strong spectrum all over ``freq_range`` (Hz): nowhere in it below
    ``minimum_amplitude`` times the largest value.

    It is one Gaussian pulse, that of :meth:`GaussianPulse.from_frequency_range`, where this does,
    which it does for a band of up to about two octaves. A wider band is cut into parts of equal
    ratio with one pulse each, as few as will do. They have spectra of equal height and are in phase
    in their middle, which lies five widths of the longest of them after the start and ``offset /
    (2 pi (freq_range[1] - freq_range[0]))`` later.
    """

    freq_range: tuple = entry(several(positive, 2))
    minimum_amplitude: float = entry(positive, 0.3)
    offset: float = entry(finite, 0.0)

    def _check(self) -> None:
        if self.freq_range[1] <= self.freq_range[0]:
            raise ValueError("BroadbandPulse.freq_range must go from a frequency to a higher one")
        if self.minimum_amplitude >= 0.5:
            raise ValueError("BroadbandPulse.minimum_amplitude must be below 0.5, not "
                             f"{self.minimum_amplitude!r}")

    @cached_property
    def pulses(self) -> tuple:
        """The Gaussian pulses that it is the sum of."""
        low, high = self.freq_range
        f = np.geomspace(low, high, 2000)
        for count in range(1, 100):
            ends = low * (high / low) ** (np.arange(count + 1) / count)
            parts = [GaussianPulse.from_frequency_range(a, b) for a, b in zip(ends[:-1], ends[1:])]
            total = sum(_height(p, f) for p in parts)
            if total.min() >= self.minimum_amplitude * total.max():
                break
        middle = (5.0 * max(p.twidth for p in parts)
                  + self.offset / (2 * np.pi * (high - low)))
        # equal heights of the spectra; the sum of the envelopes stays below the amplitude
        weights = [p.fwidth * np.exp((p.peak_frequency - p.freq0) ** 2 / (2 * p.fwidth ** 2))
                   for p in parts]
        return tuple(p.updated_copy(
            amplitude=self.amplitude * float(w / sum(weights)), offset=middle / p.twidth,
            phase=self.phase + 2 * np.pi * (p.freq0 - parts[-1].freq0) * middle)
            for p, w in zip(parts, weights))

    @property
    def freq0(self) -> float:
        """The middle of the band in which the spectrum is above ``exp(-1 / 2)`` of its peak, Hz."""
        return 0.5 * sum(self.frequency_range_sigma(1.0))

    def amp_time(self, time) -> np.ndarray:
        return sum(p.amp_time(time) for p in self.pulses)

    def end_time(self) -> float:
        return max(p.end_time() for p in self.pulses)

    def frequency_range(self, num_fwidth: float = 4.0) -> tuple[float, float]:
        low, high = zip(*(p.frequency_range_sigma(num_fwidth) for p in self.pulses))
        return min(low), max(high)


def _height(pulse: GaussianPulse, f: np.ndarray) -> np.ndarray:
    """The spectrum of a pulse over that at its peak."""
    peak = pulse.peak_frequency
    return f / peak * np.exp(((peak - pulse.freq0) ** 2 - (f - pulse.freq0) ** 2)
                             / (2 * pulse.fwidth ** 2))


#: The time a smooth step takes from 10 % to 90 %, in widths of the Gaussian it is the integral of
RISE = 2.5631031310892007


@component
class BasebandSourceTime(SourceTime):
    """A signal without a carrier: real, with a spectrum that begins at 0 Hz."""

    phase: float = entry(one_of(0), 0)

    @property
    def freq0(self) -> float:
        """The middle of the band in which the spectrum is above ``exp(-1 / 2)`` of its peak, Hz."""
        return 0.5 * sum(self.frequency_range_sigma(1.0))

    @property
    def _width(self) -> float:
        """The width of the Gaussian in time that sets how wide the spectrum is, in seconds."""
        raise NotImplementedError

    def frequency_range(self, num_fwidth: float = 4.0) -> tuple[float, float]:
        return 0.0, num_fwidth / (2 * np.pi * self._width)


def _step(x: np.ndarray) -> np.ndarray:
    """The integral of a Gaussian of unit width and area up to ``x``."""
    return np.array([0.5 * math.erfc(-v / math.sqrt(2)) for v in x.ravel()]).reshape(x.shape)


@component
class BasebandGaussianPulse(BasebandSourceTime):
    """A Gaussian ``exp(-(t - offset twidth)^2 / (2 twidth^2))``, ``twidth`` in seconds."""

    twidth: float = entry(positive)
    offset: float = entry(_delay, 5.0)

    @property
    def _width(self) -> float:
        return self.twidth

    def amp_time(self, time) -> np.ndarray:
        time = np.atleast_1d(np.asarray(time, dtype=np.float64))
        return self.amplitude * np.exp(-(time / self.twidth - self.offset) ** 2 / 2)

    def end_time(self) -> float:
        return (self.offset + TAIL) * self.twidth


@component
class BasebandStep(BasebandSourceTime):
    """A smooth step from 0 to ``amplitude`` that takes ``rise_time`` (s) from 10 % to 90 % and
    has its middle ``offset`` such times after the start; it stays there."""

    rise_time: float = entry(positive)
    offset: float = entry(_delay, 5.0)

    @property
    def _width(self) -> float:
        return self.rise_time / RISE

    def amp_time(self, time) -> np.ndarray:
        time = np.atleast_1d(np.asarray(time, dtype=np.float64))
        return self.amplitude * _step((time - self.offset * self.rise_time) / self._width)

    def end_time(self) -> None:
        return None


@component
class BasebandRectangularPulse(BasebandStep):
    """A smooth step up and, ``twidth`` seconds later, down again."""

    twidth: float = entry(positive)

    def amp_time(self, time) -> np.ndarray:
        time = np.atleast_1d(np.asarray(time, dtype=np.float64))
        return super().amp_time(time) - super().amp_time(time - self.twidth)

    def end_time(self) -> float:
        return self.offset * self.rise_time + self.twidth + TAIL * self._width


@component
class BasebandCustomSourceTime(BasebandSourceTime):
    """A real signal given over time, with straight lines between its times; before the first and
    after the last it keeps their values."""

    source_time_dataset: TimeDataset = entry(instance("TimeDataset"))

    def _check(self) -> None:
        if np.iscomplexobj(self.source_time_dataset.values.values):
            raise ValueError("a baseband signal must be real: CustomSourceTime takes a complex "
                             "envelope")

    @classmethod
    def from_values(cls, values, dt: float, **fields) -> "BasebandCustomSourceTime":
        """The signal has the ``values`` at the times ``0, dt, 2 dt ...`` (s)."""
        return cls(source_time_dataset=_evenly(values, dt), **fields)

    def amp_time(self, time) -> np.ndarray:
        time = np.atleast_1d(np.asarray(time, dtype=np.float64))
        return self.amplitude * _envelope(self.source_time_dataset, time)

    def end_time(self) -> float:
        """The last time given: it is silent afterwards when its last value is 0."""
        return float(self.source_time_dataset.values.coords["t"][-1])

    def frequency_range(self, num_fwidth: float = 4.0) -> tuple[float, float]:
        """From 0 Hz to the highest frequency at which the spectrum is ``exp(-num_fwidth**2 / 2)``
        of its peak."""
        t = self.source_time_dataset.values.coords["t"].values
        even = np.linspace(t[0], t[-1], 4 * len(t))
        size = np.abs(np.fft.rfft(self.amp_time(even), 16 * len(even)))
        high = np.flatnonzero(size >= np.exp(-num_fwidth ** 2 / 2) * size.max())[-1]
        return 0.0, float((high + 1) / (16 * len(even) * (even[1] - even[0])))
