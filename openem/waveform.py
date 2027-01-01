# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Source time waveform and spectrum, sampled from the pulse object of the simulation.

What a pulse is, its ``offset`` and ``remove_dc_component`` included, is written down in one
place, the class of the pulse: Tidy3D's for a Tidy3D simulation, :mod:`openem.em.pulse` for one
of OpenEM's own. Here ``source_time.amp_time(t)`` is called and sampled step by step into a
table, a few hundred thousand floats.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Waveform:
    """A pre-sampled source waveform.

    Attributes:
        amp_int: real amplitude at whole steps ``n*dt``, shape ``(num_steps+1,)``.
        amp_half: real amplitude at half steps ``(n+0.5)*dt``.
        amp_int_complex: the raw complex values at whole steps. A magnetic dipole injects these on
            the complex-field path (Bloch); the real path takes only the real part.
        amp_half_complex: the raw complex values at half steps, used by the complex path for an
            electric dipole. Reading an older npz back may leave this None, in which case the
            complex path refuses (fail closed) and the fix is to re-export.
    """

    amp_int: np.ndarray
    amp_half: np.ndarray
    amp_int_complex: np.ndarray
    dt: float
    amp_half_complex: np.ndarray | None = None

    @property
    def num_steps(self) -> int:
        return self.amp_int.size - 1

    @property
    def peak_index(self) -> int:
        """Index of the whole step with the largest absolute amplitude. Only the tests use it."""
        return int(np.argmax(np.abs(self.amp_int)))


def central_frequency(source_time) -> float:
    """``freq0`` of a pulse; for one without a carrier the middle of the band in which its spectrum
    is above ``exp(-1 / 2)`` of the peak, Hz."""
    freq0 = getattr(source_time, "freq0", None)
    return float(freq0 if freq0 is not None else 0.5 * sum(source_time.frequency_range_sigma(1.0)))


def share(source_time, freqs) -> np.ndarray:
    """``(nf,)`` the spectrum of a pulse at ``freqs`` (Hz) over its largest; ones for a source without end."""
    end = source_time.end_time()
    if end is None:
        return np.ones(np.size(freqs))
    middle = central_frequency(source_time)
    step = 0.05 / max(middle + 4.0 * float(getattr(source_time, "fwidth", 0.0)), float(np.max(freqs)))
    size = np.abs(source_time.spectrum(np.arange(0.0, float(end), step), np.append(freqs, middle), step))
    return size[:-1] / size.max()


def sample(source_time, dt: float, num_steps: int) -> Waveform:
    """Sample ``source_time`` into a table of ``num_steps+1`` points.

    It samples the **nominal** step count, not the actual one: when shutoff ends the run early,
    the waveform used for normalization must not be truncated with it.
    """
    n = np.arange(num_steps + 1, dtype=np.float64)
    t_int = n * dt
    t_half = (n + 0.5) * dt
    a_int = np.asarray(source_time.amp_time(t_int))
    a_half = np.asarray(source_time.amp_time(t_half))
    return Waveform(
        amp_int=np.real(a_int).astype(np.float64),
        amp_half=np.real(a_half).astype(np.float64),
        amp_int_complex=a_int.astype(np.complex128),
        dt=dt,
        amp_half_complex=a_half.astype(np.complex128),
    )


def spectrum(source_time, dt: float, num_steps: int, freqs: np.ndarray) -> np.ndarray:
    """Source spectrum, complex, shape ``(len(freqs),)``, used by the second flux-normalization path.

    Tidy3D defaults to ``normalize_index=0``, meaning monitor results are normalized by source 0's
    spectrum.
    """
    times = np.arange(num_steps + 1, dtype=np.float64) * dt
    return np.atleast_1d(np.asarray(source_time.spectrum(times, np.asarray(freqs), dt)))


def filtered(samples: np.ndarray, dt: float, gain) -> np.ndarray:
    """The complex ``samples`` of a pulse, one every ``dt``, with each of its frequencies ``f`` times
    ``gain(f)``. Of the real pulse, the real part of the result is what the filter makes.

    Left out are the frequencies whose gain is ten times that at the peak of the pulse: they are on a
    resonance of a medium, far out on the slope of the pulse, where half a cell of the way back
    towards the source multiplies the wave by many powers of ten."""
    room = 2 * samples.size
    spectrum = np.fft.fft(samples, room)
    turning = np.fft.fftfreq(room, dt)               # exp(-i w t) is at the negative ones
    f = np.abs(turning)
    there = (np.abs(spectrum) > 1e-9 * np.abs(spectrum).max()) & (f > 0)
    factor = np.zeros(room, dtype=np.complex128)
    gains = np.asarray(gain(f[there]))
    usual = np.abs(gains[np.argmax(np.abs(spectrum[there]))])
    factor[there] = np.where(np.abs(gains) > 10.0 * usual, 0.0, gains)
    factor = np.where(turning <= 0, factor, np.conj(factor))
    return np.fft.ifft(spectrum * factor)[:samples.size]
