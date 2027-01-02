# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A medium from a table of its permittivity over the frequency.

A solver in time needs the permittivity as a sum of poles. What is taken here is a sum of damped
resonances, with ``exp(-i w t)``:

    eps(f) = eps_inf + sum_k g_k / (b_k - f^2 - 2 i f d_k),     eps_inf >= 1,  g_k, b_k, d_k >= 0

Free charges are a term with ``b = 0``, and a relaxation is one that is damped far more strongly than it
swings. No term gives power back at any frequency, so a run stays bounded however far its pulse reaches
beyond the table, whatever the numbers are. Nothing is lost by that: the permittivity of every medium that
is not active is a sum of such terms, its absorption being a sum of lines of positive strength.
"""

from __future__ import annotations

import functools
import itertools

import numpy as np

from openem.em.dispersive import FREE, Drude, Lorentz, PoleResidue
from openem.em.medium import Medium

__all__ = ["TOLERANCE", "fit"]

#: How far the sum may be from the table: the real part as a share of the size of the permittivity, and the
#: imaginary part as a share of itself. More terms are taken until both hold.
TOLERANCE = (1e-3, 1e-2)
#: Below this share of the size of the permittivity an imaginary part is as good as none.
NO_LOSS = 1e-6
#: Most terms of a sum. Each takes two more numbers for every field component in the medium.
MOST_TERMS = 6
#: A resonance lies at most so many times above the highest frequency of the table: one farther away acts
#: like ``eps_inf``, and the time step would be too coarse for it.
FARTHEST = 8.0
#: Lines without damping keep this factor from the two ends of the table.
CLEAR = 1.5


def fit(freqs, permittivity, tolerance=TOLERANCE, most: int = MOST_TERMS) -> tuple:
    """``(medium, error)`` for a relative ``permittivity`` (complex, its imaginary part 0 or more) at the
    frequencies ``freqs`` (Hz, increasing): the medium with the fewest resonances that stays within
    ``tolerance`` of the table, or with ``most`` of them the closest one. ``error`` is its largest distance
    from the table, as a share of the size of the permittivity there."""
    f, eps = np.asarray(freqs, dtype=float), np.asarray(permittivity, dtype=complex)
    if f.ndim != 1 or f.shape != eps.shape or not f.size:
        raise ValueError("a table needs one permittivity for each frequency")
    if np.any(f <= 0) or np.any(np.diff(f) <= 0):
        raise ValueError("the frequencies of a table must be above 0 and increase")
    if np.any(eps.imag < 0) or np.any(eps == 0) or not np.all(np.isfinite(eps)):
        raise ValueError("a permittivity of a table must be finite and not 0, with an imaginary part of 0 or "
                         "more")
    terms, above, error = _fit(tuple(f / f[-1]), tuple(eps), tuple(tolerance), most)
    poles = []
    for g, b, d in terms:
        g, b, d = g * f[-1] ** 2, b * f[-1] ** 2, d * f[-1]
        if b == 0 and d > FREE * f[0]:
            part = Drude(coeffs=[(np.sqrt(g), 2 * d)])
        else:                                                # nearly without loss, as in medium_from_nk
            b = max(b, (FREE * f[0]) ** 2)
            own = np.sqrt(b)
            part = Lorentz(coeffs=[(g / b, own, d * (1 + 1e-6) if abs(d - own) < 1e-7 * own else d)])
        poles += part.pole_residue.poles
    return PoleResidue(eps_inf=above, poles=poles) if poles else Medium(permittivity=above), error


def _columns(x, b, d) -> np.ndarray:
    """A term of strength 1 at the frequencies ``x``, one column for each pair ``b``, ``d``."""
    return 1 / (b - x[:, None] ** 2 - 2j * x[:, None] * d)


@functools.lru_cache(maxsize=64)
def _fit(x: tuple, eps: tuple, tolerance: tuple, most: int) -> tuple:
    """``(terms (g, b, d), eps_inf, error)``, with the frequencies in units of the highest one. The strengths
    of a dense set of resonances, none below 0, say where the few lie that are needed. These are then moved
    together, and as many of them left out as the tolerance allows."""
    from scipy.optimize import least_squares, nnls

    x, eps = np.array(x), np.array(eps)
    size, lossless = np.abs(eps), not np.any(eps.imag > NO_LOSS * np.abs(eps))
    allowed = tolerance[0] * size
    if not lossless:
        allowed = np.concatenate([allowed, np.maximum(tolerance[1] * eps.imag, 0.01 * allowed)])

    def parts(v) -> np.ndarray:
        """Real and imaginary parts below each other, in units of what may be missing."""
        v = v.real if lossless else np.concatenate([v.real, v.imag])
        return (v.T / allowed).T

    def strengths(b, d) -> tuple:
        matrix = parts(np.concatenate([np.ones((x.size, 1)), _columns(x, b, d)], axis=1))
        norm = np.linalg.norm(matrix, axis=0)
        found, _ = nnls(matrix / norm, target, maxiter=100 * norm.size)
        return found / norm, matrix, matrix @ (found / norm) - target

    target = parts(eps - 1)
    # A line within the table is no sharper than the rows are apart, so that none hides between two of them.
    # One without damping has its place where a pulse does not make it ring: from CLEAR times the highest
    # frequency on, or as far below the lowest. Free charges belong to a permittivity below 1 only.
    lowest, low, high = 0.0 if eps.real.min() < 1 else x[0] / 4, x[0] / CLEAR, CLEAR
    apart = 0.5 * np.diff(x).max()
    own = np.unique(np.concatenate([[lowest], np.geomspace(x[0] / 4, FARTHEST, 48)]))
    if lossless:
        own = own[(own <= low) | (own >= high)]
    rates = np.zeros(1) if lossless else np.geomspace(1e-4, 4 * FARTHEST, 48)

    def damping(own, rate):
        """The damping of a term: what ``rate`` says, and the least that one within the table has."""
        return rate if lossless else rate + apart * np.interp(own, (low, x[0], 1, high), (0, 1, 1, 0))

    grid = np.stack(np.meshgrid(own, rates, indexing="ij"), axis=-1)
    dense = strengths(grid[..., 0].ravel() ** 2, damping(grid[..., 0], grid[..., 1]).ravel())
    weight = (dense[0][1:] * np.linalg.norm(dense[1][:, 1:], axis=0)).reshape(grid.shape[:2])
    starts = []
    while weight.max() > 0:                                  # one for each group of neighbours
        i, j = np.unravel_index(np.argmax(weight), weight.shape)
        near = slice(max(i - 1, 0), i + 2), slice(max(j - 1, 0), j + 2)
        total = weight[near].sum()
        starts.append((total, *np.einsum("ij,ijk->k", weight[near], grid[near]) / total))
        weight[near] = 0
    starts = np.array(sorted(starts, reverse=True)[:2 * most]).reshape(-1, 3)

    def moved(own, rate) -> tuple:
        """The terms after they were moved to where they fit best, with what is left."""
        n = own.size

        def both(p) -> tuple:
            return p[:n], damping(p[:n], np.zeros(n) if lossless else np.exp(p[n:]))

        def left(p):
            o, d = both(p)
            return strengths(o ** 2, d)[2]

        if n:
            above = lossless & (own > 1)
            floor, top = np.where(above, high, lowest), np.where(lossless & ~above, low, FARTHEST)
            if lossless:
                p, ends = own, (floor, top)
            else:
                p = np.concatenate([own, np.log(rate)])
                ends = (np.concatenate([floor, np.full(n, np.log(1e-6))]),
                        np.concatenate([top, np.full(n, np.log(1e3))]))
            p = np.clip(p, ends[0], ends[1])
            p = least_squares(left, p, bounds=ends, max_nfev=100).x
            own, d = both(p)
            rate = np.zeros(n) if lossless else np.exp(p[n:])
        else:
            d = np.zeros(0)
        found, matrix, rest = strengths(own ** 2, d)
        return own, rate, d, found, np.abs(rest).max(), matrix

    best, enough = moved(starts[:, 1], starts[:, 2]), None
    while best[0].size:                                      # without the term that is missed least
        if best[0].size <= most and enough is None:          # no such sum runs through a noisy table
            enough = max(1.0, 1.1 * best[4])
        weakest = np.argsort(best[3][1:] * np.linalg.norm(best[5][:, 1:], axis=0))
        fewer = (moved(np.delete(best[0], k), np.delete(best[1], k)) for k in weakest)
        if enough is None:
            best = min(itertools.islice(fewer, 3), key=lambda found: found[4])
        elif (found := next((one for one in fewer if one[4] <= enough), None)) is None:
            break
        else:
            best = found
    own, _, d, g = best[:4]
    own = np.where(own < 1e-3 * x[0], 0.0, own)
    used = g[1:] > 0
    terms = tuple(zip(g[1:][used], own[used] ** 2, d[used]))
    made = 1 + g[0] + _columns(x, own[used] ** 2, d[used]) @ g[1:][used]
    return terms, float(1 + g[0]), float(np.max(np.abs(made - eps) / size))
