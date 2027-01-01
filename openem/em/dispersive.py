# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Media whose permittivity depends on the frequency. Every model comes down to pairs of poles,
:class:`PoleResidue`, which is what the solver runs (M. Han, R. W. Dutton, S. Fan, IEEE Microw.
Wireless Compon. Lett. 16, 119 (2006)). Frequencies are in Hz, with ``exp(-i w t)``.
"""

from __future__ import annotations

import math

import numpy as np

from openem.em.base import (complex_number, component, entry, finite, instance, not_negative,
                            optional, positive, several)
from openem.em.constants import C_0
from openem.em.medium import AbstractMedium, Medium
from openem.em.modulation import ModulationSpec, lowest_index
from openem.em.nonlinear import NonlinearSpec


def _rows(*converts):
    """A sequence of rows, each with one number per name in the docs of the model."""
    def row(value) -> tuple:
        if np.ndim(value) == 0 or len(value) != len(converts):
            raise ValueError(f"must be made of groups of {len(converts)} numbers, not {value!r}")
        return tuple(convert(v) for convert, v in zip(converts, value))
    return several(row)


def _damping(value) -> float:
    return finite(not_negative(value))


@component
class DispersiveMedium(AbstractMedium):
    """Any medium that is a sum of resonances over ``eps_inf``, the permittivity at infinite
    frequency, with a ``nonlinear_spec`` when it responds to the strength of the field and a
    ``modulation_spec`` when that swings in time."""

    nonlinear_spec: NonlinearSpec | None = entry(optional(instance("NonlinearSpec")), None)
    modulation_spec: ModulationSpec | None = entry(optional(instance("ModulationSpec")), None)

    def _check(self) -> None:
        lowest_index(self, float(np.min(self.eps_inf)))

    @property
    def n_cfl(self) -> float:
        return lowest_index(self, float(np.min(self.eps_inf)))

    @property
    def pole_residue(self) -> "PoleResidue":
        """The same medium as pairs of poles."""
        return PoleResidue(eps_inf=self.eps_inf, poles=self._poles(), name=self.name,
                           frequency_range=self.frequency_range, allow_gain=self.allow_gain,
                           modulation_spec=self.modulation_spec,
                           nonlinear_spec=self.nonlinear_spec, attrs=self.attrs)

    @property
    def _table(self) -> tuple:
        """The rows of numbers that describe the resonances. The formulas below also take arrays
        in the place of the numbers (:mod:`openem.em.custom`)."""
        return self.coeffs

    def _poles(self) -> list:
        raise NotImplementedError

    def _resonances(self, f: np.ndarray):
        """What the resonances add to ``eps_inf``."""
        raise NotImplementedError

    def _check_strengths(self) -> None:
        """Refuse a resonance of negative strength in a medium that does not amplify."""
        self._refuse_gain("coeffs", min([np.min(row[0]) for row in self._table], default=0.0))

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
        super()._check()
        if any(np.any(np.real(a) > 0) for a, _ in self._table):
            raise ValueError("PoleResidue.poles: the real part of a pole must not be positive, or "
                             "its response grows without end")

    @property
    def _table(self) -> tuple:
        return self.poles

    @property
    def pole_residue(self) -> "PoleResidue":
        return self

    def _resonances(self, f: np.ndarray):
        s = 1j * (2 * np.pi * f)
        return -sum(c / (s + a) + c.conjugate() / (s + a.conjugate()) for a, c in self._table)


@component
class Lorentz(DispersiveMedium):
    """``eps_inf + sum de f0^2 / (f0^2 - 2 i f d - f^2)`` over ``coeffs`` ``(de, f0, d)``: strength,
    resonance frequency and damping (Hz)."""

    eps_inf: float = entry(positive, 1.0)
    coeffs: tuple = entry(_rows(finite, positive, _damping))

    def _check(self) -> None:
        super()._check()
        self._check_strengths()
        if any(np.any(f0 == d) for _, f0, d in self._table):
            raise ValueError("Lorentz.coeffs: the damping of a resonance must differ from its "
                             "frequency, change one of them slightly")

    def _resonances(self, f: np.ndarray):
        return sum(de * f0 ** 2 / (f0 ** 2 - 2j * f * d - f ** 2) for de, f0, d in self._table)

    def _poles(self) -> list:
        out = []
        for de, f0, d in self._table:
            w0, g = 2 * np.pi * f0, 2 * np.pi * d
            if np.all(f0 > d):
                r = np.sqrt(w0 ** 2 - g ** 2)
                out.append((-g - 1j * r, 1j * (de * w0 ** 2 / (2 * r))))
            elif np.any(f0 > d):
                raise NotImplementedError("a resonance that is damped below its frequency at one "
                                          "place and above it at another has no common poles")
            else:                                # damped so strongly that it does not swing
                r = np.sqrt(g ** 2 - w0 ** 2)
                c = de * w0 ** 2 / (4 * r)
                out += [(-g + r, c), (-g - r, -c)]
        return out

    @classmethod
    def from_nk(cls, n: float, k: float, freq: float, **fields) -> "Lorentz":
        """One resonance over a permittivity of 1 at infinite frequency that gives the refractive
        index ``n + i k`` at the frequency ``freq`` (Hz). Its strength is the imaginary part of the
        permittivity there, or 1 when that is 0; the resonance and the damping follow."""
        eps = complex(n, k) ** 2
        chi, strength = eps - 1, eps.imag or 1.0
        # chi (f0^2 - f^2 - 2 i f d) = strength f0^2, solved for f0 and d
        inverse = strength / chi
        if inverse.real >= 1:
            raise ValueError(f"no single resonance gives the index {n} + {k}i: use a Medium")
        f0_2 = freq ** 2 / (1 - inverse.real)
        return cls(coeffs=[(strength, math.sqrt(f0_2), -f0_2 * inverse.imag / (2 * freq) + 0.0)],
                   **fields)


@component
class Drude(DispersiveMedium):
    """``eps_inf - sum fp^2 / (f^2 + i f d)`` over ``coeffs`` ``(fp, d)``: plasma frequency and
    damping (Hz)."""

    eps_inf: float = entry(positive, 1.0)
    coeffs: tuple = entry(_rows(positive, positive))

    def _resonances(self, f: np.ndarray):
        return -sum(fp ** 2 / (f ** 2 + 1j * f * d) for fp, d in self._table)

    def _poles(self) -> list:
        out = []
        for fp, d in self._table:
            wp, g = 2 * np.pi * fp, 2 * np.pi * d
            c = wp ** 2 / (2 * g)
            out += [(0, c), (-g, -c)]
        return out

    @classmethod
    def from_nk(cls, n: float, k: float, freq: float, **fields) -> "Drude":
        """Free charges alone that give the refractive index ``n + i k`` at the frequency ``freq``
        (Hz). The real part of the permittivity must be below 1 there, and the imaginary part
        positive."""
        chi = complex(n, k) ** 2 - 1
        if not (chi.real < 0 < chi.imag):
            raise ValueError(f"free charges alone do not give the index {n} + {k}i: use medium_from_nk")
        damping = freq * chi.imag / -chi.real
        return cls(coeffs=[(math.sqrt(-chi.real * (freq ** 2 + damping ** 2)), damping)], **fields)


@component
class Debye(DispersiveMedium):
    """``eps_inf + sum de / (1 - i f t)`` over ``coeffs`` ``(de, t)``: strength and relaxation time
    (seconds). ``t`` goes with the frequency, not the angular frequency: it is ``2 pi`` times the
    time constant of the decay."""

    eps_inf: float = entry(positive, 1.0)
    coeffs: tuple = entry(_rows(finite, positive))

    def _check(self) -> None:
        super()._check()
        self._check_strengths()

    def _resonances(self, f: np.ndarray):
        return sum(de / (1 - 1j * f * t) for de, t in self._table)

    def _poles(self) -> list:
        return [(-2 * np.pi / t, de * np.pi / t) for de, t in self._table]


@component
class Sellmeier(DispersiveMedium):
    """``1 + sum B L^2 / (L^2 - C)`` with the wavelength ``L`` in um, over ``coeffs`` ``(B, C)``, C
    in um^2."""

    eps_inf = 1.0                                # part of the formula, not a field
    coeffs: tuple = entry(_rows(finite, positive))

    def _check(self) -> None:
        super()._check()
        self._check_strengths()

    def _resonances(self, f: np.ndarray):
        return sum(b / (1 - c * (f / C_0) ** 2) for b, c in self._table)

    def _poles(self) -> list:
        w0 = [2 * np.pi * C_0 / np.sqrt(c) for _, c in self._table]
        return [(1j * w, 1j * (-b * w / 2)) for w, (b, _) in zip(w0, self._table)]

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


#: Damping over frequency below which charges count as free of collisions in :func:`medium_from_nk`.
#: The two poles of :class:`Drude` then cancel too well for single precision.
FREE = 1e-3


def medium_from_nk(n: float, k: float, freq: float, **fields) -> Medium | Drude | Lorentz:
    """A medium with the refractive index ``n + i k`` at the frequency ``freq`` (Hz).

    It is a :class:`Medium` when the real part of its permittivity is at least 1, and a
    :class:`Drude` one below. Almost without loss that is a :class:`Lorentz` one whose resonance
    lies far below ``freq``, which is the same there. :meth:`Lorentz.from_nk` gives the index as
    well, but by a resonance close to ``freq`` that may be sharp and ring for long after a pulse: it
    is taken with gain only, which free charges do not have.
    """
    eps = complex(n, k) ** 2
    if eps.real >= 1:
        return Medium.from_nk(n=n, k=k, freq=freq, **fields)
    if eps.imag < 0:
        return Lorentz.from_nk(n=n, k=k, freq=freq, **fields)
    chi = eps - 1
    if chi.imag >= -FREE * chi.real:
        return Drude.from_nk(n=n, k=k, freq=freq, **fields)
    # chi (f0^2 - f^2 - 2 i f d) = strength f0^2, solved for the strength and d
    low = FREE * freq
    damping = chi.imag / chi.real * (low ** 2 - freq ** 2) / (2 * freq) + 0.0
    strength = (chi.real * (low ** 2 - freq ** 2) + 2 * freq * damping * chi.imag) / low ** 2
    return Lorentz(coeffs=[(strength, low, damping)], **fields)
