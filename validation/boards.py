# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The loss of a board over a band: a resonator that is all board, and its closed form.

A strip of board between two conducting plates, with conducting walls at its two ends and
magnetic walls along its sides, resonates where its length is a whole number of half waves. The
field of every one of these modes is uniform across the strip and lies in the board alone, so
the modes measure the permittivity of the board at one frequency each, with nothing else in the
way: mode ``m`` of a strip of length ``a`` is the complex frequency ``f`` at which

    f * sqrt(eps(f)) = m * c / (2 a)

Its real part is the resonance and ``Re f / (2 Im f)`` the quality factor. For a small loss
that is ``(eps' + (f / 2) d eps' / d f) / eps''``: one over the loss tangent, less ``1 / pi``
where the loss is held over the band, because the permittivity then falls with the frequency.

The two models of the solver differ in ``eps(f)`` (:func:`permittivity`): a conductivity that
gives the loss tangent at the middle of the band, or relaxation terms that hold it over the
band (:mod:`openem.wideband`).
"""

from __future__ import annotations

import math

import numpy as np

from openem import wideband

C0 = 299_792_458.0
#: The run lasts until the slowest mode, the lowest one with the loss held over the band, has
#: fallen this far.
DECAY = 1e-5


def permittivity(freq, eps: float, tangent: float, f_lo: float, f_hi: float,
                 loss: str = "narrowband") -> np.ndarray:
    """The complex relative permittivity ``eps' - j eps''`` of a board in the model ``loss`` of
    a description, at the frequencies ``freq`` (Hz, may be complex). ``eps`` and ``tangent``
    are the two numbers of the description, which hold at the middle of the band."""
    freq = np.atleast_1d(np.asarray(freq))
    if loss == "wideband":
        return wideband.permittivity(freq, eps, tangent, f_lo, f_hi)
    return eps * (1.0 - 1j * tangent * 0.5 * (f_lo + f_hi) / freq)


def resonance(mode: int, length: float, eps: float, tangent: float, f_lo: float, f_hi: float,
              loss: str = "narrowband") -> tuple[float, float]:
    """Frequency (Hz) and quality factor of mode ``mode`` of a strip of board ``length`` metres
    long, in the model ``loss``."""
    f = complex(mode * C0 / (2.0 * length * math.sqrt(eps)))
    for _ in range(60):
        f = mode * C0 / (2.0 * length * np.sqrt(permittivity(f, eps, tangent, f_lo, f_hi,
                                                              loss)[0]))
    return float(f.real), float(f.real / (2.0 * abs(f.imag)))


def _pole(freq, response) -> tuple[complex, complex, float]:
    """One pole on a smooth background, ``A / (f - fc) + B0 + B1 f + B2 f^2``, by the linear fit
    of :func:`validation.conductors.fit_pole`: ``(fc, A, misfit)``."""
    f = np.asarray(freq, dtype=np.float64)
    e = np.asarray(response, dtype=np.complex128)
    mid, half = float(f.mean()), 0.5 * float(f.max() - f.min())
    u = ((f - mid) / half).astype(np.complex128)
    m = np.column_stack([e, np.ones_like(e), u, u * u])
    uc, c0, c1, c2 = np.linalg.lstsq(m, e * u, rcond=None)[0]
    fitted = (c0 + c1 * u + c2 * u * u) / (u - uc)
    residue = (c0 + c1 * uc + c2 * uc * uc) * half
    return mid + half * uc, residue, float(np.max(np.abs(fitted - e)) / np.max(np.abs(e)))


def fit_modes(windows, responses, rounds: int = 8) -> list[tuple[float, float, float]]:
    """Resonance frequency, quality factor and misfit of every mode, from the response around
    each of them (``windows[m]`` the frequencies, ``responses[m]`` the response there).

    The modes of a lossy resonator overlap: a tenth of the peak of a mode is still there five
    widths away, where the next one stands. So each mode is fitted with the poles of all the
    others taken out of its window, and that is repeated until the poles stay where they are.
    """
    poles = [_pole(w, r) for w, r in zip(windows, responses)]
    for _ in range(rounds):
        for m, (w, r) in enumerate(zip(windows, responses)):
            others = sum(a / (w - fc) for n, (fc, a, _) in enumerate(poles) if n != m)
            poles[m] = _pole(w, r - others)
    return [(float(fc.real), float(abs(fc.real / (2.0 * fc.imag))), miss)
            for fc, _, miss in poles]


#: Where the dipole and the probe sit, as a fraction of the length of the strip from its two
#: ends: no mode up to the fourteenth has a node there.
OFFSET = 0.07


def resonator(permittivity: float = 4.4, loss_tangent: float = 0.02, f_min: float = 1.0,
              f_max: float = 10.0, first: float = 1.1, width: float = 4.0, height: float = 1.6,
              loss: str | None = None) -> dict:
    """A strip of board between two conducting plates (the walls of z), with conducting walls
    at its two ends (x) and magnetic walls along its sides (y), as long as it takes for its
    lowest mode to lie at ``first`` GHz, and narrow enough for the modes across it to lie above
    the band. Its modes are then ``first`` GHz apart. The board is the background, so that the
    cells on the magnetic walls, which lie half outside the domain, are board as well. A dipole
    across the board near one end of the strip drives every mode along it. The run lasts until
    all of them have decayed and does not stop earlier: the width of a resonance is read from
    the whole decay."""
    length = 1e3 * C0 / (2.0 * first * 1e9 * math.sqrt(permittivity))
    if C0 / (2.0 * width * 1e-3 * math.sqrt(permittivity)) < 1.2 * f_max * 1e9:
        raise ValueError(f"a strip {width:g} mm wide has modes across it inside the band")
    time = math.log(1.0 / DECAY) / (math.pi * first * 1e9 * loss_tangent)
    out = {
        "title": f"Resonator of board, {length:.4g} x {width:g} x {height:g} mm",
        "unit": "mm",
        "frequency": {"min": f_min, "max": f_max, "unit": "GHz", "points": 3},
        "materials": {"board": {"permittivity": permittivity, "loss_tangent": loss_tangent}},
        "background": "board",
        "objects": [{"name": "board", "shape": "box", "center": [0, 0, 0],
                     "size": [length, width, height], "material": "board"}],
        "sources": [{"type": "dipole", "center": [(OFFSET - 0.5) * length, 0, 0],
                     "polarization": "z"}],
        "domain": {"center": [0, 0, 0], "size": [length, width, height]},
        "boundaries": {"x": "pec", "y": "pmc", "z": "pec"},
        "mesh": {"cells_per_wavelength": 20},
        "run": {"time": time, "shutoff": 0},
    }
    return out if loss is None else {**out, "loss": loss}
