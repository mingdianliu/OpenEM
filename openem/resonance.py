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
with a phase between its periodic sides.

:func:`ring` puts dipoles and time monitors into a simulation that has none, and :func:`heard` finds what
rang in its results::

    sim = resonance.ring(sim, (1e9, 2e9))
    found = resonance.heard(openem.run(sim), (1e9, 2e9))
    found.freq, found.q"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Largest number of samples of one fit. A longer record is looked at in narrower bands.
SAMPLES = 800
#: The low-pass filter: attenuation in dB outside the band that the thinned record holds.
ATTENUATION = 120.0
#: Dipoles that :func:`ring` puts into a simulation, each with a monitor at the same place.
PLACES = 6
#: Shift of these places against the evenly spread sequence they come from, as shares of the box.
SHIFT = (0.1137, 0.2719, 0.4173)
#: By how much the phase of each differs from that of the one before it.
PHASE = 1.1
#: Their names begin with this.
RING = "ring "
#: The record of :func:`ring` lasts this many times one over the width of the band, and no less than this
#: many periods.
LONG = 100.0
#: A record that is fitted to a noise of ``tolerance`` tells quality factors apart up to about this many times
#: the quality factor of a resonance that loses a share 1/e of its field during the record.
Q_REACH = 1e5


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


def places(sim, number: int = PLACES, low=None, high=None) -> np.ndarray:
    """``(number, 3)`` places in um that lie in no conductor and a cell or more from one, without any
    symmetry among them: a resonance has a field at most of them.

    Args:
        sim: The simulation, with its grid.
        low, high: Corners of the box to look in. Without them, the box around the structures."""
    from openem.scene import media, meshing

    ends = [(x[0], x[-1]) for x in meshing.domain_lines(sim)]
    if low is None or high is None:
        boxes = [st.geometry.bounds for st in sim.structures]
        low = np.min([b[0] for b in boxes], axis=0) if boxes else np.full(3, -np.inf)
        high = np.max([b[1] for b in boxes], axis=0) if boxes else np.full(3, np.inf)
    low = np.maximum(low, [e[0] for e in ends])
    high = np.minimum(high, [e[1] for e in ends])
    lines = [np.asarray(x) for x in meshing.domain_lines(sim)]
    mask = media.pec_point_sample_sim(sim)
    good = np.zeros((0, 3))
    for block in range(40):
        # a sequence that fills the box evenly and repeats no coordinate (Halton), shifted away from the
        # halves and thirds of the box, in which the planes of symmetry lie
        n = np.arange(1, 501) + 500 * block
        p = low + (high - low) * ((np.stack([_reversed(n, base) for base in (2, 3, 5)], axis=1) + SHIFT) % 1)
        for d, x in enumerate(lines):          # between the first and the last point of every component
            p[:, d] = np.clip(p[:, d], 0.5 * (x[0] + x[1]), max(x[-2], 0.5 * (x[0] + x[1])))
        free = np.ones(len(p), dtype=bool)
        cell = np.stack([np.diff(x)[np.clip(np.searchsorted(x, p[:, d]) - 1, 0, x.size - 2)]
                         for d, x in enumerate(lines)], axis=1)
        for shift in np.vstack([np.zeros(3), np.eye(3), -np.eye(3)]):
            at = np.clip(p + shift * cell, [x[0] for x in lines], [x[-1] for x in lines])
            free &= ~media.in_conductor(mask, list(at.T))
        good = np.vstack([good, p[free]])
        if len(good) >= number:
            return good[:number]
    raise ValueError("no room was found in which a resonance could be excited: the box from "
                     f"{np.round(low, 6).tolist()} to {np.round(high, 6).tolist()} um is all conductor, or "
                     "the room in it is less than a thousandth of it. Give the places")


def _reversed(n: np.ndarray, base: int) -> np.ndarray:
    """The digits of ``n`` in a base, in reverse order behind the point."""
    out, share, n = np.zeros(n.size), 1.0, n.copy()
    while n.any():
        share /= base
        out += share * (n % base)
        n //= base
    return out


def strike(band) -> tuple[float, float, float]:
    """The middle and the width (Hz) of the spectrum of a pulse for a band, and the time after which it is
    over, in s."""
    low, high = (float(f) for f in band)
    if not 0 < low < high:
        raise ValueError(f"resonances are looked for in a band that goes up from above zero, not in {band}")
    fwidth = max(0.5 * (high - low), 0.05 * (low + high))
    return 0.5 * (low + high), fwidth, 10.0 / (2 * np.pi * fwidth)


def kicks(number: int) -> np.ndarray:
    """The directions and phases ``(number, 3)`` of the dipoles that strike a structure: no two are alike, so
    that no pair of them drives a symmetric resonance with zero."""
    return np.eye(3)[np.arange(number) % 3] * np.exp(1j * PHASE * np.arange(number))[:, None]


def ring(sim, band, at=None, time: float | None = None):
    """A copy of ``sim`` that is struck by a short pulse and listened to, for :func:`heard`.

    Args:
        sim: A simulation of :mod:`openem.em` with its grid, without sources.
        band: Lowest and highest frequency in Hz.
        at: Places ``(n, 3)`` in um with a dipole and a monitor each; :func:`places` by default. A resonance
            whose field is zero at all of them is not found.
        time: The time to listen, in s."""
    from openem import em

    f0, fwidth, after = strike(band)
    low, high = (float(f) for f in band)
    at = places(sim) if at is None else np.atleast_2d(np.asarray(at, dtype=float))
    time = max(LONG / (high - low), LONG / f0) if time is None else float(time)
    every = max(1, int(1.0 / (4.0 * (f0 + 8.0 * fwidth) * sim.dt)))
    sources, monitors = [], []
    for i, p in enumerate(at):
        pulse = em.GaussianPulse(freq0=f0, fwidth=fwidth, phase=PHASE * i)        # as in kicks
        p = tuple(float(x) for x in p)
        sources.append(em.PointDipole(center=p, polarization=("Ex", "Ey", "Ez")[i % 3], source_time=pulse))
        monitors.append(em.FieldTimeMonitor(name=f"{RING}{i}", center=p, size=(0, 0, 0), start=after,
                                            interval=every, fields=("Ex", "Ey", "Ez")))
    return sim.updated_copy(sources=sources, monitors=[*sim.monitors, *monitors], shutoff=0.0,
                            run_time=after + time)


def heard(data, band, weakest: float = 1e-4) -> Resonances:
    """What rang in the results of a simulation that :func:`ring` prepared. A quality factor too high for the
    length of the record, or one of a resonance without any loss, is infinite."""
    signals, times = [], None
    for name in sorted(m.name for m in data.simulation.monitors if str(m.name).startswith(RING)):
        for comp in ("Ex", "Ey", "Ez"):
            record = getattr(data[name], comp)
            times = np.asarray(record.t.values, dtype=float)
            signals.append(np.asarray(record.values).ravel())
    if times is None:
        raise ValueError("the simulation was not prepared by resonance.ring")
    found = find(times, signals, band, weakest=weakest)
    most = Q_REACH * np.pi * found.freq * (times[-1] - times[0])
    return Resonances(found.freq, np.where((found.q < 0) | (found.q > most), np.inf, found.q),
                      found.amplitude, found.error)
