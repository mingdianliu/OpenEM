# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""What rings on at the cut-off of a guide after a record has ended.

Near its cut-off ``fc`` a mode has the propagation constant ``beta ~ sqrt(f - fc)``, and what a structure
with this guide at a port answers is a power series in it. Its even powers are smooth in the frequency. The
odd ones, ``(f - fc)^(k + 1/2)``, have a branch point at ``fc``, and that is what is left late in time:

    exp(-2 pi i fc t) (c0 t^(-3/2) + c1 t^(-5/2) + c2 t^(-7/2) + ...)

No run is long enough for a field that falls as a power of time. But ``fc`` is known from the modes of the
guide, so the numbers ``c`` follow from the last part of a record by least squares, and the sum over the
time after its end is an exponential integral, ``E_p(z) = int_1^inf exp(-z s) s^(-p) ds``.
"""

from __future__ import annotations

import numpy as np

from openem import apodization

#: How many powers of time the field at a cut-off is fitted with.
TERMS = 6
#: The part of a record from which on it is fitted, and the one from which on the fit is used at all.
FITTED, USED = 0.6, 0.3
#: Above this part of the end of a record, what the fit leaves there is something else that rings.
LEFT = 0.1
#: The sums over a record that fade out, the late and the early one: where, and with what width of a
#: Gaussian, as parts of the time that the run took.
FADES = (3 / 4, 1 / 14), (1 / 2, 1 / 7)


def exponential_integral(p: float, z: np.ndarray) -> np.ndarray:
    """``E_p(z)`` for ``p = 1/2, 3/2, ...`` and a complex ``z`` whose real part is not negative."""
    from scipy.special import erfc

    z = np.asarray(z, dtype=np.complex128)
    near = np.where(np.abs(z) < 8.0, z, 1.0) + 1e-30
    out = np.sqrt(np.pi / near) * erfc(np.sqrt(near))
    for q in np.arange(0.5, p):
        out = (np.exp(-near) - near * out) / q
    far = np.where(np.abs(z) < 8.0, 8.0, z)
    u, weight = np.polynomial.laguerre.laggauss(40)
    return np.where(np.abs(z) < 8.0, out, np.exp(-far) / far * ((1.0 + u / far[..., None]) ** -p @ weight))


def tail(v: np.ndarray, t: np.ndarray, end: float, stops, freqs, terms: int = TERMS) -> tuple:
    """The part of records that rings at cut-offs.

    Args:
        v: ``(n, nt)`` records over the times ``t``, in seconds from the start of the run.
        end: When the run ended, where the sum over a record ends.
        stops: The cut-offs in Hz; with a negative imaginary part in a guide with losses.
        freqs: ``(nf,)`` frequencies in Hz.
        terms: How many powers of time.

    Returns:
        ``(fit, rest)``: what rings at the cut-offs at the times ``t``, rising from nothing between
        :data:`USED` and :data:`FITTED` of the record, and ``(n, nf)`` its integral with
        ``exp(-2 pi i f t)`` from ``end`` on, in units of ``v`` times seconds. Both are zero for a record in
        which something else rings as well (:data:`LEFT`).
    """
    v, freqs = np.atleast_2d(v), np.asarray(freqs, dtype=np.float64)
    if not len(stops):
        return np.zeros_like(v), np.zeros((len(v), freqs.size), dtype=np.complex128)
    last = float(t[-1])
    x, powers = np.maximum(t / last, 0.5 * USED), 1.5 + np.arange(terms)
    fall = x[:, None] ** -powers
    waves = np.concatenate([fall * np.exp(-2j * np.pi * f * t)[:, None] for f in stops], axis=1)
    parts = np.concatenate([waves.real, waves.imag], axis=1)
    late, tenth = t >= FITTED * last, t >= 0.9 * last
    size = np.linalg.lstsq(parts[late], v[:, late].T, rcond=1e-8)[0].T
    fit = size @ parts.T
    good = (np.linalg.norm((v - fit)[:, tenth], axis=1) < LEFT * np.linalg.norm(v[:, tenth], axis=1))[:, None]
    rise = np.clip((t / last - USED) / (FITTED - USED), 0.0, 1.0)

    def beyond(f, p):
        return end * (end / last) ** -p * exponential_integral(p, 2j * np.pi * (freqs + f) * end)

    # of the waves and of their conjugates
    plus, minus = (np.stack([beyond(f, p) for f in way for p in powers]) for way in (stops, -np.conj(stops)))
    rest = size @ np.concatenate([(plus + minus) / 2, (plus - minus) / 2j])
    return good * fit * rise ** 2 * (3.0 - 2.0 * rise), good * rest


def sums(v: np.ndarray, t: np.ndarray, end: float, stops, freqs) -> list:
    """Three sums over the records ``v`` of :func:`tail`, one to the end and the two of :data:`FADES`, each as
    ``(out, rest)``: what it leaves out of the record over the times ``t``, and the integral over the time
    after the run that it adds. Neither takes out what rings at the cut-offs ``stops``. The late sum has that
    with one power of time less, so that it also tells how good the fit is."""
    out = []
    for terms, fade in zip((TERMS, TERMS - 1, TERMS), (None, *FADES)):
        fit, rest = tail(v, t, end, stops, freqs, terms)
        window = None if fade is None else (None, fade[0] * t[-1], fade[1] * t[-1])
        out.append(((v - fit) * (1.0 - apodization.window(t, window)), rest))
    return out


__all__ = ["FADES", "FITTED", "LEFT", "TERMS", "USED", "exponential_integral", "sums",
           "tail"]
