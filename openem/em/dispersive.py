# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Media whose permittivity depends on the frequency. Every model comes down to pairs of poles,
:class:`PoleResidue`, which is what the solver runs (M. Han, R. W. Dutton, S. Fan, IEEE Microw.
Wireless Compon. Lett. 16, 119 (2006)). Frequencies are in Hz, with ``exp(-i w t)``.
"""

from __future__ import annotations

import math

import numpy as np

from openem.em.base import (complex_number, component, entry, finite, not_negative, positive,
                            several)
from openem.em.constants import C_0
from openem.em.medium import AbstractMedium


def _rows(*converts):
    """A sequence of rows, each with one number per name in the docs of the model."""
    def row(value) -> tuple:
        if np.ndim(value) == 0 or len(value) != len(converts):
            raise ValueError(f"must be made of groups of {len(converts)} numbers, not {value!r}")
        return tuple(convert(v) for convert, v in zip(converts, value))
    return several(row)


def _strength(value) -> float:
    return finite(not_negative(value))


@component
class DispersiveMedium(AbstractMedium):
    """Any medium that is a sum of resonances over ``eps_inf``, the permittivity at infinite
    frequency."""

    @property
    def n_cfl(self) -> float:
        return min(1.0, math.sqrt(self.eps_inf))

    @property
    def pole_residue(self) -> "PoleResidue":
        """The same medium as pairs of poles."""
        return PoleResidue(eps_inf=self.eps_inf, poles=self._poles(), name=self.name,
                           attrs=self.attrs)

    def _poles(self) -> list:
        raise NotImplementedError

    def _resonances(self, f: np.ndarray):
        """What the resonances add to ``eps_inf``."""
        raise NotImplementedError

    def eps_model(self, frequency):
        if frequency is None or np.ndim(frequency) == 0 and np.isinf(frequency):
            return complex(self.eps_inf)
        f = np.asarray(frequency, dtype=np.float64)
        out = np.asarray(self.eps_inf + self._resonances(f), dtype=np.complex128)
        out = np.broadcast_to(out, f.shape)
        return out if f.ndim else complex(out)


@component
class PoleResidue(DispersiveMedium):
    """``eps_inf - sum [c / (i w + a) + c* / (i w + a*)]`` over the ``poles`` ``(a, c)``, both in
    rad/s. The real part of ``a`` must not be positive."""

    eps_inf: float = entry(positive, 1.0)
    poles: tuple = entry(_rows(complex_number, complex_number), ())

    def _check(self) -> None:
        if any(a.real > 0 for a, _ in self.poles):
            raise ValueError("PoleResidue.poles: the real part of a pole must not be positive, or "
                             "its response grows without end")

    @property
    def pole_residue(self) -> "PoleResidue":
        return self

    def _resonances(self, f: np.ndarray):
        s = 1j * (2 * np.pi * f)
        return -sum(c / (s + a) + c.conjugate() / (s + a.conjugate()) for a, c in self.poles)


@component
class Lorentz(DispersiveMedium):
    """``eps_inf + sum de f0^2 / (f0^2 - 2 i f d - f^2)`` over ``coeffs`` ``(de, f0, d)``: strength,
    resonance frequency and damping (Hz)."""

    eps_inf: float = entry(positive, 1.0)
    coeffs: tuple = entry(_rows(_strength, positive, _strength))

    def _check(self) -> None:
        if any(f0 == d for _, f0, d in self.coeffs):
            raise ValueError("Lorentz.coeffs: the damping of a resonance must differ from its "
                             "frequency, change one of them slightly")

    def _resonances(self, f: np.ndarray):
        return sum(de * f0 ** 2 / (f0 ** 2 - 2j * f * d - f ** 2) for de, f0, d in self.coeffs)

    def _poles(self) -> list:
        out = []
        for de, f0, d in self.coeffs:
            w0, g = 2 * np.pi * f0, 2 * np.pi * d
            if f0 > d:
                r = math.sqrt(w0 ** 2 - g ** 2)
                out.append((complex(-g, -r), complex(0, de * w0 ** 2 / (2 * r))))
            else:                                # damped so strongly that it does not swing
                r = math.sqrt(g ** 2 - w0 ** 2)
                c = de * w0 ** 2 / (4 * r)
                out += [(-g + r, c), (-g - r, -c)]
        return out


@component
class Drude(DispersiveMedium):
    """``eps_inf - sum fp^2 / (f^2 + i f d)`` over ``coeffs`` ``(fp, d)``: plasma frequency and
    damping (Hz)."""

    eps_inf: float = entry(positive, 1.0)
    coeffs: tuple = entry(_rows(positive, positive))

    def _resonances(self, f: np.ndarray):
        return -sum(fp ** 2 / (f ** 2 + 1j * f * d) for fp, d in self.coeffs)

    def _poles(self) -> list:
        out = []
        for fp, d in self.coeffs:
            wp, g = 2 * np.pi * fp, 2 * np.pi * d
            c = wp ** 2 / (2 * g)
            out += [(0, c), (-g, -c)]
        return out


@component
class Debye(DispersiveMedium):
    """``eps_inf + sum de / (1 - i f t)`` over ``coeffs`` ``(de, t)``: strength and relaxation time
    (seconds). ``t`` goes with the frequency, not the angular frequency: it is ``2 pi`` times the
    time constant of the decay."""

    eps_inf: float = entry(positive, 1.0)
    coeffs: tuple = entry(_rows(_strength, positive))

    def _resonances(self, f: np.ndarray):
        return sum(de / (1 - 1j * f * t) for de, t in self.coeffs)

    def _poles(self) -> list:
        return [(-2 * np.pi / t, de * np.pi / t) for de, t in self.coeffs]


@component
class Sellmeier(DispersiveMedium):
    """``1 + sum B L^2 / (L^2 - C)`` with the wavelength ``L`` in um, over ``coeffs`` ``(B, C)``, C
    in um^2."""

    eps_inf = 1.0                                # part of the formula, not a field
    coeffs: tuple = entry(_rows(_strength, positive))

    def _resonances(self, f: np.ndarray):
        return sum(b / (1 - c * (f / C_0) ** 2) for b, c in self.coeffs)

    def _poles(self) -> list:
        w0 = [2 * np.pi * C_0 / math.sqrt(c) for _, c in self.coeffs]
        return [(complex(0, w), complex(0, -b * w / 2)) for w, (b, _) in zip(w0, self.coeffs)]

    @classmethod
    def from_dispersion(cls, n: float, freq: float, dn_dwvl: float, **fields) -> "Sellmeier":
        """One resonance that gives the refractive index ``n`` and its change with the wavelength
        ``dn_dwvl`` (1/um, negative) at the frequency ``freq`` (Hz)."""
        if not n > 1 or not dn_dwvl < 0:
            raise ValueError(f"Sellmeier.from_dispersion needs n above 1 and dn_dwvl below 0, not "
                             f"{n!r} and {dn_dwvl!r}: use a Medium when n does not change")
        # with n^2 - 1 = B L^2 / (L^2 - C) = a, the slope is n n' = -a C / (L (L^2 - C))
        wavelength, a = C_0 / freq, n ** 2 - 1
        slope = n * dn_dwvl * wavelength
        c = -slope * wavelength ** 2 / (a - slope)
        return cls(coeffs=[(a * (1 - c / wavelength ** 2), c)], **fields)
