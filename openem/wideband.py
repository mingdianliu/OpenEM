# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Losses that follow the frequency over a band: two sums of relaxation terms.

A time-domain solver holds a loss as a conductivity, which is right at one frequency. Two losses
of a board or a package do not behave like that:

- **a dielectric with a loss tangent**: the imaginary part of its permittivity stays the same
  over decades of frequency, where a conductivity gives one that falls as ``1/f``;
- **a good conductor**: its surface impedance is ``sqrt(j w mu0 / sigma)``, a resistance that
  grows as ``sqrt(f)`` with a reactance of the same size.

Both are sums of first-order relaxation terms with positive weights, which a time-domain solver
steps with one more value per term and cell (``kernels/dispersion.cu``):

    constant imaginary part:   1  ~  sum_k d_k x_k / (1 + x_k^2),      x_k = w / p_k
    surface impedance:         (j w)^(-1/2)  ~  sum_k c_k / (j w + p_k)

The rates ``p_k`` are spaced evenly on a logarithmic scale from below the band to above it and
the weights come from a least-squares fit that keeps them positive, so every term is passive.
The fits depend on the band only: a material or a conductor scales them with one number.

Nothing here knows about grids or about Tidy3D; :mod:`openem.scene.wideband` applies the first
sum to the cells of a scene and :mod:`openem.scene.surface` the second.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import numpy as np

__all__ = ["Terms", "constant_loss", "real_part", "held_share", "permittivity", "inverse_root",
           "TOLERANCE", "BAND", "TANGENT"]

#: Entry of ``sim.attrs["openem"]`` (:data:`openem.ports.ATTRS_KEY`) by which a simulation asks
#: for losses that hold over a band: ``(lowest, highest)`` in Hz.
BAND = "loss_band"
#: Entry of ``medium.attrs["openem"]`` that marks a medium whose conductivity stands for a loss
#: tangent, the one it gives at the middle of the band. It holds that tangent.
TANGENT = "loss_tangent"

#: How far a sum may be from its target anywhere in the band, as a fraction of the target.
TOLERANCE = 0.01
#: The same for the surface impedance of a conductor. Its terms sit only on the cells at the
#: faces of the conductor, so a term more costs next to nothing: a decade takes six.
SURFACE_TOLERANCE = 0.002
#: The band is taken at least this wide (highest over lowest frequency), so that the rates of a
#: band of one frequency do not fall on top of each other.
MIN_RATIO = 1.2
#: How far the rates may reach beyond the band on either side, as factors on its two ends.
MARGINS = (1.0, 1.5, 2.0, 3.0, 5.0, 8.0)
#: Most terms a fit may take. A band of 1:1000 needs seven.
MAX_TERMS = 16
#: Frequencies per decade at which a fit is made and judged.
SAMPLES_PER_DECADE = 200


class Terms(NamedTuple):
    """A sum of relaxation terms.

    Attributes:
        rates: ``(n,)`` relaxation rates ``p_k`` in rad/s, increasing.
        weights: ``(n,)`` weights, all positive: ``d_k`` (no unit) of :func:`constant_loss`,
            ``c_k`` (rad/s to the power one half) of :func:`inverse_root`.
        error: Largest distance from the target over the band, as a fraction of the target.
    """

    rates: np.ndarray
    weights: np.ndarray
    error: float


def _band(f_lo: float, f_hi: float) -> tuple[float, float]:
    if not 0.0 < f_lo <= f_hi:
        raise ValueError(f"a band needs 0 < lowest <= highest frequency, got {f_lo:g} and {f_hi:g}")
    mid = np.sqrt(f_lo * f_hi)
    half = np.sqrt(MIN_RATIO)
    return min(f_lo, mid / half), max(f_hi, mid * half)


def _fit(rows, f_lo: float, f_hi: float, tolerance: float) -> Terms:
    """The fewest terms whose sum stays within ``tolerance`` of one over the band.

    ``rows(w, p)`` gives the matrix of the terms, one row per angular frequency of ``w`` (real,
    or complex for a target with two parts) and one column per rate of ``p``, scaled so that the
    target is one.
    """
    from scipy.optimize import nnls

    f_lo, f_hi = _band(f_lo, f_hi)
    points = max(16, int(np.ceil(SAMPLES_PER_DECADE * np.log10(f_hi / f_lo))) + 1)
    w = 2.0 * np.pi * np.geomspace(f_lo, f_hi, points)
    best = None
    for n in range(2, MAX_TERMS + 1):
        best = None
        for margin in MARGINS:
            p = 2.0 * np.pi * np.geomspace(f_lo / margin, f_hi * margin, n)
            a = rows(w, p)
            stacked = np.concatenate([a.real, a.imag]) if np.iscomplexobj(a) else a
            target = np.zeros(stacked.shape[0])
            target[:points] = 1.0
            weights, _ = nnls(stacked, target, maxiter=1000 * n)
            error = float(np.max(np.abs(a @ weights - 1.0)))
            if np.all(weights > 0.0) and (best is None or error < best.error):
                best = Terms(p, weights, error)
        if best is not None and best.error <= tolerance:
            return best
    raise ValueError(f"no sum of up to {MAX_TERMS} relaxation terms stays within {tolerance:g} "
                     f"over {f_lo:g} to {f_hi:g} Hz")


@functools.lru_cache(maxsize=64)
def constant_loss(f_lo: float, f_hi: float, tolerance: float = TOLERANCE) -> Terms:
    """Debye terms whose imaginary part is one from ``f_lo`` to ``f_hi`` (Hz).

    A permittivity ``eps_inf + s * sum_k d_k / (1 + j w / p_k)`` then has the imaginary part
    ``-s`` over the band, to within ``tolerance``. Its real part is not flat, and cannot be:
    causality asks it to fall with the frequency, by ``s * (2 / pi) * ln(10)``, 1.47 ``s``, per
    decade for a loss that stays the same over many decades. The terms of a band of one decade
    give 1.56 ``s`` between its two ends, those of three decades 1.49 ``s`` per decade.
    :func:`real_part` gives what the terms add to it at one frequency.
    """
    def rows(w, p):
        x = w[:, None] / p[None, :]
        return x / (1.0 + x * x)

    return _fit(rows, float(f_lo), float(f_hi), float(tolerance))


def real_part(terms: Terms, freq: float) -> float:
    """What the terms of :func:`constant_loss` add to the real part of the permittivity at the
    frequency ``freq`` (Hz), per unit of the imaginary part."""
    x = 2.0 * np.pi * freq / terms.rates
    return float(np.sum(terms.weights / (1.0 + x * x)))


def held_share(eps: float, tangent: float, f_lo: float, f_hi: float) -> float:
    """The share of a loss tangent that the terms of :func:`constant_loss` can hold in a material
    of the permittivity ``eps``, both taken at the middle of the band.

    The terms raise the real part of the permittivity below their rates, so the permittivity at
    infinite frequency lies below the one at the middle of the band, by ``real_part`` times the
    imaginary part. It may not fall below one, the permittivity of air, which is what the time
    step of the solver is made for. The rest of the loss stays a conductivity.
    """
    lift = real_part(constant_loss(f_lo, f_hi), 0.5 * (f_lo + f_hi)) * eps * tangent
    return 1.0 if lift <= eps - 1.0 else max(0.0, eps - 1.0) / lift


def permittivity(freq, eps: float, tangent: float, f_lo: float, f_hi: float) -> np.ndarray:
    """The complex relative permittivity ``eps' - j eps''`` at the frequencies ``freq`` (Hz) of
    a material whose loss tangent is held over the band ``f_lo`` to ``f_hi``: ``eps`` and
    ``tangent`` are its permittivity and loss tangent at the middle of the band. A complex
    frequency gives the permittivity that a decaying resonance sees."""
    freq = np.atleast_1d(np.asarray(freq))
    terms = constant_loss(f_lo, f_hi)
    f0 = 0.5 * (f_lo + f_hi)
    share = held_share(eps, tangent, f_lo, f_hi)
    x = 2.0 * np.pi * freq[:, None] / terms.rates[None, :]
    held = share * eps * tangent * (np.sum(terms.weights / (1.0 + 1j * x), axis=1)
                                    - real_part(terms, f0))
    # what the terms cannot hold is a conductivity, right at the middle of the band
    return eps + held - 1j * (1.0 - share) * eps * tangent * f0 / freq


@functools.lru_cache(maxsize=64)
def inverse_root(f_lo: float, f_hi: float, tolerance: float = TOLERANCE) -> Terms:
    """Relaxation terms whose sum is ``(j w)^(-1/2)`` from ``f_lo`` to ``f_hi`` (Hz), both parts
    to within ``tolerance`` of its size.

    The surface impedance of a good conductor is ``sqrt(mu0 / sigma) * (j w)^(1/2)``, and
    ``(j w)^(1/2) = j w * (j w)^(-1/2)``, so the same terms give it as well.
    """
    def rows(w, p):
        return np.sqrt(1j * w)[:, None] / (1j * w[:, None] + p[None, :])

    return _fit(rows, float(f_lo), float(f_hi), float(tolerance))
