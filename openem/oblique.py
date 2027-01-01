# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A plane wave at an angle in a periodic cell, over a band of frequencies.

Periodic boundaries with a phase shift fix the wave vector along the boundaries, not the angle:
with the shift taken from the angle ``theta0`` at the frequency ``f0``, every frequency ``f`` of
a pulse is the plane wave with that same wave vector along the boundaries, so that

    sin(theta(f)) = (f0 / f) sin(theta0)

The wave runs along the boundaries at the grazing frequency ``f0 sin(theta0)`` and does not
travel below it. Close above it the wave takes very long to cross the cell, so the spectrum of
the pulse has to have gone there (:func:`pulse_width`).

With the wave vector along the boundaries fixed, two things change with frequency in the fields
on the source plane: the ratio of the E to the H across the plane (the wave impedance,
``eta / cos(theta)`` for s polarization and ``eta cos(theta)`` for p), and the phase from the
plane of E to the plane of H half a cell upstream. Both are numbers per frequency, so the wave at
every frequency is the field profile at ``f0`` driven by two filtered copies of the pulse, one
for E and one for H (:func:`factors`, :func:`corrections`). The filtered pulses are scaled so
that the power through the plane, as a flux monitor finds it, is the same at every frequency of
the band; fluxes divided by the spectrum of the pulse are then fractions of the incident power.

Without this, a source that holds the profile of ``f0`` alone sends a wave backwards wherever
the impedance has changed: measured in an empty cell at 30 degrees, 5e-4 of the power at 10 %
from ``f0`` (2 % of the amplitude, which adds to a reflected wave in amplitude), against 5e-8 at
``f0``.

**The wave of the grid.** On the grid a plane wave has an impedance and a wavelength a little
off those of the formulas, by about ``(k d)^2 / 24`` for the cell size ``d``, and for a wave at
an angle by that over ``cos(theta)^2``: at 75 degrees and 20 cells per wavelength the impedance
is off by 3 %, and a source with the impedance of the formulas sends 3e-4 of its power
backwards at ``f0`` itself. In a uniform grid the plane wave is known exactly: it obeys the
formulas of the continuum with the frequency and the components of the wave vector replaced by

    W = (2 / dt) sin(w dt / 2),        K_i = (2 / d_i) sin(k_i d_i / 2)

so that ``K_z^2 = (n W / c)^2 - K_x^2 - K_y^2`` along the axis and the impedances are
``mu W / K_z`` (s) and ``K_z / (eps W)`` (p). :func:`factors` takes these when it is given the
time step and the cell sizes.

No Tidy3D and no solver here: frequencies in Hz, lengths in metres.
"""
from __future__ import annotations

import numpy as np

__all__ = ["BAND", "REACH", "EDGE", "SPECTRUM_LEFT", "grazing", "angle", "pulse_width",
           "factors", "corrections", "of_all"]

C0 = 299_792_458.0

#: Entry of ``sim.attrs["openem"]`` (:data:`openem.ports.ATTRS_KEY`) by which a simulation asks
#: for its plane waves at an angle to be plane waves over a band: ``(lowest, highest)`` in Hz.
BAND = "plane_wave_band"

#: The grazing frequency lies at least this many standard deviations of the spectrum of the
#: pulse below its centre; there the spectrum is down to exp(-8), 3e-4 of its peak.
REACH = 4.0
#: The band reaches at most this many standard deviations from the centre of the spectrum, where
#: it is down to exp(-2), 14 % of its peak. A run ends when the energy has fallen to a set part
#: of its peak, 1e-6 by default, and what is left then is the slowest of the pulse, its
#: frequencies nearest to grazing: with the band out to 3 standard deviations the power of the
#: wave at the low band edge came out 0.14 % off at 60 degrees, with 2 it is within 0.04 %.
EDGE = 2.0
#: Largest part of its peak that the spectrum of the pulse may still have at the grazing
#: frequency (:func:`corrections`).
SPECTRUM_LEFT = 1e-3

#: The sine of the largest angle, against the axis of the wave, that :func:`of_all` makes.
STEEPEST = 0.95


def grazing(f0: float, theta0: float) -> float:
    """The frequency at which the wave runs along the boundaries, for the angle ``theta0`` in
    radians at ``f0``."""
    return float(f0) * abs(float(np.sin(theta0)))


def angle(f, f0: float, theta0: float) -> np.ndarray:
    """The angle in radians at the frequencies ``f``; NaN where the wave does not travel."""
    f = np.asarray(f, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return np.arcsin(float(f0) * np.sin(float(theta0)) / f)


def pulse_width(f_lo: float, f_hi: float, theta0: float) -> float:
    """The standard deviation of the spectrum of a Gaussian pulse centred on the band, for a
    plane wave at ``theta0`` (radians, at the centre of the band).

    It is that of :func:`openem.rf.default_source_time`, with the band edges at one standard
    deviation and no less than a tenth of the centre, wherever that keeps the spectrum away from
    the grazing frequency (:data:`REACH`); otherwise as wide as that allows.

    Raises:
        ValueError: the band is too wide for the angle: with the pulse narrow enough for the
            grazing frequency, the band edges would lie beyond :data:`EDGE` standard deviations.
    """
    f0 = 0.5 * (float(f_lo) + float(f_hi))
    half = 0.5 * (float(f_hi) - float(f_lo))
    room = f0 - grazing(f0, theta0)
    # :func:`corrections` looks a tenth of the way from grazing to the band, where the spectrum of a
    # pulse without a constant part is down by the frequency as well; this counts for a narrow band
    below = 0.9 * room + 0.1 * half
    least = np.sqrt(2.0 * np.log((1.0 - below / f0) / SPECTRUM_LEFT))
    most = min(room / REACH, below / (1.005 * least))
    if half > EDGE * most:
        raise ValueError(
            f"the band is too wide for a plane wave at {np.degrees(abs(theta0)):.4g} degrees: "
            f"with the phase shift between cells fixed, the wave runs along the surface at "
            f"{grazing(f0, theta0) / f0:.3f} of the centre frequency, and the band may reach "
            f"{EDGE / REACH * (1 - abs(np.sin(theta0))):.3f} of the centre frequency to either "
            f"side of it at most; it reaches {half / f0:.3f}")
    return float(min(max(half, 0.1 * f0), most))


def factors(f, f0: float, sines, index: float, pol: str, dz_h: float, dz_e: float = 0.0,
            dt: float | None = None, cells=(None, None)) -> tuple[np.ndarray, np.ndarray]:
    """What the profiles of E and of H at ``f0`` are multiplied by to give those at ``f``.

    The profiles at ``f0`` are those of the formulas of the continuum, with E on the source
    plane and H on the plane half a cell upstream.

    Args:
        f: Frequencies above the grazing frequency (:func:`_limits`).
        f0: The frequency of the profile.
        sines: The two components along the boundaries of the unit vector along which the wave
            travels at ``f0``; their root sum of squares is ``sin(theta0)``.
        index: Refractive index around the source plane, real and the same at all frequencies.
        pol: ``"s"`` (E across the plane of incidence) or ``"p"`` (E in it).
        dz_h: Distance from the plane of E to the plane of H upstream of it, half a cell.
        dz_e: How far the plane of E lies beyond the centre of the source, along the way the
            wave travels; the phase of the wave is counted from that centre at every frequency.
        dt: The time step. With it the result is for the wave of the grid; without, for the
            wave of the continuum.
        cells: The cell sizes along the two boundaries, or None for an axis whose cells are not
            all the same; such an axis is taken as in the continuum.

    Returns:
        ``(g_e, g_h)``, complex, for the time dependence ``exp(-i w t)``. They are scaled so
        that the power a flux monitor finds (E on its plane times H half a cell away, as the
        profile at ``f0`` was normalized) is the same at ``f`` and at ``f0``.
    """
    if pol not in ("s", "p"):
        raise ValueError(f"pol must be 's' or 'p', got {pol!r}")
    f = np.asarray(f, dtype=np.float64)
    w0, w = 2.0 * np.pi * f0, 2.0 * np.pi * f
    kt = [w0 * index / C0 * float(v) for v in sines]       # along the boundaries, fixed
    kz0 = np.sqrt((w0 * index / C0) ** 2 - kt[0] ** 2 - kt[1] ** 2)
    if dt is None:
        big_w = w
        big_kz = kz_grid = np.sqrt((w * index / C0) ** 2 - kt[0] ** 2 - kt[1] ** 2)
    else:
        big_w = 2.0 / dt * np.sin(0.5 * w * dt)
        big_kt = [k if d is None else 2.0 / d * np.sin(0.5 * k * d) for k, d in zip(kt, cells)]
        big_kz = np.sqrt((big_w * index / C0) ** 2 - big_kt[0] ** 2 - big_kt[1] ** 2)
        kz_grid = np.arcsin(big_kz * dz_h) / dz_h
    # the wave impedance across the plane at f over that of the profile, without the constants
    ratio = (big_w / big_kz) / (w0 / kz0) if pol == "s" else (big_kz / big_w) / (kz0 / w0)
    level = np.sqrt(np.cos(kz0 * dz_h) / np.cos(kz_grid * dz_h))
    # The phase from the centre to the planes is that of the wave of the grid. (That of the
    # continuum does not exist between the two grazing frequencies, which differ a little.)
    g_e = np.sqrt(ratio) * level * np.exp(1j * (kz_grid - kz0) * dz_e)
    g_h = level / np.sqrt(ratio) * np.exp(1j * (kz_grid - kz0) * (dz_e - dz_h))
    return g_e, g_h


def _limits(f0: float, sines, index: float, dz_h: float, dt, cells) -> tuple[float, float]:
    """The frequencies between which :func:`factors` holds: the grazing frequency, where the
    wave vector along the axis vanishes, and the frequency at which the phase from the plane of
    E to the plane of H reaches one radian, where the grid has become too coarse."""
    w0 = 2.0 * np.pi * f0
    kt = [w0 * index / C0 * float(v) for v in sines]
    if dt is None:
        return (float(np.hypot(*kt)) * C0 / (2.0 * np.pi * index),
                C0 / (2.0 * np.pi * index * dz_h))
    big_kt = [k if d is None else 2.0 / d * np.sin(0.5 * k * d) for k, d in zip(kt, cells)]
    low = np.arcsin(float(np.hypot(*big_kt)) * C0 * dt / (2.0 * index)) / (np.pi * dt)
    high = np.arcsin(min(np.sin(1.0) * C0 * dt / (2.0 * index * dz_h), 1.0)) / (np.pi * dt)
    return float(low), float(high)


def corrections(whole: np.ndarray, half: np.ndarray, dt: float, band, f0: float, sines,
                index: float, pol: str, dz_h: float, dz_e: float = 0.0,
                cells=(None, None)) -> tuple[np.ndarray, np.ndarray]:
    """The pulses that, driving the profile of ``f0`` a second time, turn it into the plane wave
    of the grid at every frequency: ``a(t)`` with the spectrum ``S(f) (g(f) - 1)``.

    The factors are those of the plane wave wherever it travels well, beyond the band too.
    They cannot be kept up to the grazing frequency, where they grow without bound, nor up to
    frequencies the grid is too coarse for; there the correction fades out smoothly
    (:func:`_fade`) and the source falls back to the profile of ``f0``. The fades lie as far
    from the band as they can, where the spectrum of the pulse is small: the correction then
    lasts about as long as the pulse. One that ends at the band edges, where the spectrum is
    still large, spreads over many pulse lengths, starts before the run and is cut off at its
    start; measured, that left a ripple of 1.5e-4 in the power of the wave over the band.

    Args:
        whole, half: The pulse ``exp(-i w t)`` times its envelope at the whole steps ``n dt``
            and at the half steps ``(n + 1/2) dt``, the same number of samples.
        dt: The time step.
        band: ``(lowest, highest)`` frequency; the lowest lies above the grazing frequency.
        f0, sines, index, pol, dz_h, dz_e, cells: As in :func:`factors`.

    Returns:
        ``(a_e, a_h)``: for the profile of E at the whole steps and for that of H at the half
        steps.

    Raises:
        ValueError: the band reaches the grazing frequency or frequencies the grid is too
            coarse for, or the spectrum of the pulse has not gone at the grazing frequency.
    """
    whole = np.asarray(whole, dtype=np.complex128)
    half = np.asarray(half, dtype=np.complex128)
    lo, hi = float(band[0]), float(band[1])
    cut, coarse = _limits(f0, sines, index, dz_h, dt, cells)
    if not cut < lo <= hi:
        raise ValueError(f"the band ({lo:g}, {hi:g}) Hz has to lie above the grazing frequency "
                         f"{cut:g} Hz, where the wave runs along the boundaries")
    if not hi < coarse:
        raise ValueError(f"the grid is too coarse for the band: a cell of {2 * dz_h:g} m along "
                         f"the axis of the wave at {hi:g} Hz")
    fr = np.fft.fftfreq(whole.size, dt)
    f = np.abs(fr)
    spectrum = np.abs(np.fft.fft(whole))
    left = float(np.max(spectrum[f <= cut + 0.1 * (lo - cut)], initial=0.0) / spectrum.max())
    if left > SPECTRUM_LEFT:
        raise ValueError(
            f"the pulse is too short for the angle: at the grazing frequency {cut:g} Hz its "
            f"spectrum is still {left:.2g} of its peak (at most {SPECTRUM_LEFT:g}). A wave that "
            "runs along the boundaries never leaves the cell; take a pulse with a narrower "
            "spectrum (pulse_width)")
    low = (cut + 0.1 * (lo - cut), cut + 0.5 * (lo - cut))       # fades in between these two
    high = (0.5 * (hi + coarse), coarse)                          # and out between these
    g_e, g_h = factors(np.clip(f, low[0], high[1]), f0, sines, index, pol, dz_h, dz_e, dt, cells)
    weight = (_fade((low[1] - f) / (low[1] - low[0]))
              * _fade((f - high[0]) / (high[1] - high[0])))
    # numpy puts exp(-i w t) at the negative frequencies; the little there is at the positive
    # ones belongs to exp(+i w t), whose phases are the conjugates
    g_e, g_h = (np.where(fr <= 0.0, g, np.conj(g)) for g in (g_e, g_h))
    a_e = np.fft.ifft(np.fft.fft(whole) * weight * (g_e - 1.0))
    a_h = np.fft.ifft(np.fft.fft(half) * weight * (g_h - 1.0))
    if not (np.all(np.isfinite(a_e)) and np.all(np.isfinite(a_h))):
        raise ValueError("the pulses of a plane wave at an angle came out with values that are "
                         "not numbers; this is a defect of openem.oblique")
    return a_e, a_h


def of_all(whole: np.ndarray, half: np.ndarray, dt: float, f0: float, sines, index: float, pol: str,
           dz_h: float, dz_e: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """As :func:`corrections`, for a pulse and a band of any width: the wave of the continuum at every
    frequency from :data:`STEEPEST` on, and nothing changed at ``f0``. Slower frequencies, down to those
    that do not travel at all, keep the factors of that angle: what they carry is not a plane wave of unit
    power, but it does not grow without bound either."""
    fr = np.fft.fftfreq(np.size(whole), dt)
    lowest, highest = _limits(f0, sines, index, dz_h, None, (None, None))
    f = np.clip(np.abs(fr), min(lowest / STEEPEST, f0), max(highest, f0))
    g_e, g_h = (np.where(fr <= 0.0, g, np.conj(g)) for g in factors(f, f0, sines, index, pol, dz_h, dz_e))
    return (np.fft.ifft(np.fft.fft(whole) * (g_e - 1.0)), np.fft.ifft(np.fft.fft(half) * (g_h - 1.0)))


def _fade(x) -> np.ndarray:
    """One for ``x <= 0``, zero for ``x >= 1``, and in between a step with all derivatives
    continuous, ``1 / (1 + exp(1 / (1 - x) - 1 / x))``."""
    x = np.asarray(x, dtype=np.float64)
    out = np.where(x <= 0.0, 1.0, 0.0)
    mid = (x > 0.0) & (x < 1.0)
    xm = x[mid]
    with np.errstate(over="ignore"):
        out[mid] = 1.0 / (1.0 + np.exp(1.0 / (1.0 - xm) - 1.0 / xm))
    return out
