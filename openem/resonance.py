# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Resonances in signals that ring: their frequencies, quality factors and amplitudes.

After the source has ended the field at a point is a sum of decaying oscillations, one for each
resonance. A Fourier transform tells two of them apart only after a time of one over their distance, and
the width of its peak is that of the record. Fitting the sum itself has neither limit: here the band that
is looked at is shifted to zero, filtered and thinned out, and the shifts that take the record one sample
on are read from the space that it spans (R. Roy and T. Kailath, "ESPRIT", IEEE Trans. Acoust. Speech
Signal Process. 37, 984 (1989)).

Signals are real fields, or complex ones that go as ``exp(-i 2 pi f t)``, as the fields of a structure
with a phase between its periodic sides."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Largest number of samples of one fit. A longer record is looked at in narrower bands.
SAMPLES = 800
#: The low-pass filter: attenuation in dB outside the band that the thinned record holds.
ATTENUATION = 120.0


@dataclass(frozen=True)
class Resonances:
    """What :func:`find` returns, in the order of the frequencies.

    Attributes:
        freq: Frequencies in Hz.
        q: Quality factors, ``pi f`` over the decay rate of the field. Infinite without decay, and
            negative for a growing signal.
        amplitude: Complex amplitudes ``(signals, resonances)`` at the first of the times: a signal is
            the sum of ``amplitude * exp(-(2 pi i f + pi f / q) (t - times[0]))``, and of a real signal
            the real part of twice that.
        error: How far the frequency moves, over itself, when a shorter piece of the record is fitted.
            A resonance that is not there, or too weak to be told from the others, moves far.
    """

    freq: np.ndarray
    q: np.ndarray
    amplitude: np.ndarray
    error: np.ndarray

    def __len__(self) -> int:
        return self.freq.size

    def pick(self, which) -> "Resonances":
        """Some of them, by an index array or a mask."""
        return Resonances(self.freq[which], self.q[which], self.amplitude[:, which], self.error[which])


def _rates(samples: np.ndarray, rows: int, tolerance: float) -> np.ndarray:
    """The factors by which the parts of ``samples``, ``(signals, n)``, change from one to the next."""
    blocks = [np.lib.stride_tricks.sliding_window_view(s, rows).T for s in samples]
    u, size, _ = np.linalg.svd(np.concatenate(blocks, axis=1), full_matrices=False)
    rank = min(int(np.count_nonzero(size > tolerance * size[0])), rows - 1)
    u = u[:, :rank]
    return np.linalg.eigvals(np.linalg.lstsq(u[:-1], u[1:], rcond=None)[0])


def _in_band(step: float, signals: np.ndarray, low: float, high: float, tolerance: float) -> tuple:
    """Complex frequencies, amplitudes at the first time and errors of what rings from low to high."""
    middle, width = 0.5 * (low + high), high - low
    every = max(1, int(1.0 / (2.0 * width * step)))               # the thinned record holds twice the band
    half = int(np.ceil((ATTENUATION - 8.0) / (2.285 * 2 * np.pi * width * step) / 2))
    if signals.shape[1] < 2 * half + 8 * every:
        raise ValueError(
            f"the record of {signals.shape[1] * step:.3g} s is too short to look at a band of {width:.3g} "
            f"Hz: it has to be longer than {(2 * half + 8 * every) * step:.3g} s, or the band wider")
    at = np.arange(-half, half + 1)
    window = np.kaiser(at.size, 0.1102 * (ATTENUATION - 8.7))
    taps = window * np.sinc(2.0 * width * step * at) * np.exp(2j * np.pi * middle * step * at)
    taps /= window.sum()
    views = np.lib.stride_tricks.sliding_window_view(signals, at.size, axis=1)[:, ::every]
    samples = views @ taps
    time = (half + every * np.arange(samples.shape[1])) * step
    samples = samples * np.exp(2j * np.pi * middle * time)
    count = samples.shape[1]
    found = []
    for rows in (count // 2, count // 3):
        z = _rates(samples, rows, tolerance)
        z = z[np.abs(z) > 1e-12]
        found.append(middle + 1j * np.log(z) / (2 * np.pi * every * step))
    f, other = found
    f = f[np.argsort(f.real)]
    # the amplitudes: all parts of the thinned record fit it together, without what the filter did to them
    turn = np.exp(-2j * np.pi * (f - middle) * time[:, None])
    size = np.abs(turn).max(axis=0)
    amplitude = np.linalg.lstsq(turn / size, samples.T, rcond=None)[0].T / size
    through = np.array([np.sum(taps * np.exp(-2j * np.pi * one * step * at)) for one in f])
    near = np.array([np.abs(other - one).min() if other.size else np.inf for one in f])
    inside = (f.real >= low) & (f.real < high)
    return f[inside], (amplitude / through)[:, inside], (near / np.abs(f))[inside]


def find(times, signals, band, weakest: float = 1e-4, tolerance: float = 1e-7) -> Resonances:
    """The resonances that ring in ``signals`` with frequencies in ``band``.

    Args:
        times: Evenly spaced times in seconds, all after the source has ended.
        signals: One record ``(nt,)`` or several ``(ns, nt)`` of the same run, for example the field at
            a few points. A resonance that is missing in one of them is found in another, and two at
            almost the same frequency need two.
        band: Lowest and highest frequency in Hz. The record has to last a few times one over the width.
        weakest: Parts whose amplitude is smaller than this share of the largest, in every signal, are
            left out.
        tolerance: What is smaller than this share of the whole counts as noise in the fit, and a part
            smaller than ten times this share of the largest signal is not reported: a band without a
            resonance gives none. For single precision fields the default is about right; raise it for
            noisy records.
    """
    times, signals = np.asarray(times, dtype=float), np.atleast_2d(np.asarray(signals))
    low, high = (float(f) for f in band)
    if times.ndim != 1 or times.size < 8 or signals.shape[1] != times.size:
        raise ValueError("resonance.find needs at least 8 times, and a signal value at each of them, not "
                         f"times of the shape {times.shape} and signals of the shape {signals.shape}")
    step = (times[-1] - times[0]) / (times.size - 1)
    if np.any(np.abs(np.diff(times) - step) > 1e-3 * step):
        raise ValueError("the times have to be evenly spaced")
    if not 0 <= low < high or 2 * high * step > 1:
        raise ValueError(f"the band has to go up, from 0 at least to {0.5 / step:.4g} Hz at most, the "
                         f"highest frequency that samples {step:.3g} s apart hold; it is {band}")
    parts = int(np.ceil(2 * (high - low) * step * times.size / SAMPLES))
    edges = np.linspace(low, high, parts + 1)
    found = [_in_band(step, signals, a, b, tolerance) for a, b in zip(edges, edges[1:])]
    f, amplitude, error = (np.concatenate([part[i] for part in found], axis=-1) for i in range(3))
    strong = np.abs(amplitude).max(axis=0)
    keep = strong > max(weakest * strong.max(initial=0.0), 10 * tolerance * np.abs(signals).max())
    with np.errstate(divide="ignore"):
        q = -0.5 * f.real / f.imag
    return Resonances(f.real, q, amplitude, error).pick(keep)
