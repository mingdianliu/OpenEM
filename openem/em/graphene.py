# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Graphene as a sheet with a surface conductivity, from the Kubo formula without spatial
dispersion (L. A. Falkovsky, J. Phys.: Conf. Ser. 129, 012004 (2008); G. W. Hanson, IEEE Trans.
Antennas Propag. 56, 747 (2008)), with ``exp(-i w t)``:

    intraband:  i e^2 k T / (pi hbar^2 (w + 2 i G)) * (m + 2 ln(1 + exp(-m))),   m = mu / (k T)
    interband:  e^2 / (4 hbar) * [H(w / 2) + (4 i w / pi) int_0^inf (H(x) - H(w / 2)) / (w^2 - 4 x^2) dx]
                H(x) = sinh(hbar x / k T) / (cosh m + cosh(hbar x / k T))

The first is a Drude term as it stands. The second is not a sum of poles; the solver gets a fit.
"""

from __future__ import annotations

import math
from functools import cached_property

import numpy as np

from openem.em.base import Component, component, entry, finite, flag, not_negative, positive
from openem.em.constants import EPSILON_0
from openem.em.dispersive import Drude, PoleResidue
from openem.em.sheet import Medium2D

#: Elementary charge (C), Planck's constant over 2 pi (J s) and Boltzmann's constant (J/K)
Q_E, HBAR, K_B = 1.602176634e-19, 1.054571817e-34, 1.380649e-23

#: The interband term is fitted from 0 to this frequency (Hz), by this many pairs of poles.
FIT_LIMIT = 1e15
FIT_PAIRS = 4
FIT_ROUNDS = 40


@component
class Graphene(Component):
    """A sheet of graphene.

    ``mu_c`` is the chemical potential and ``gamma`` the scattering rate, both in eV, ``temp`` the
    temperature in K. ``scaling`` multiplies the conductivity: the number of layers, for one.
    Structures take :attr:`medium`.
    """

    mu_c: float = entry(finite, 0.0)
    temp: float = entry(positive, 300.0)
    gamma: float = entry(not_negative, 0.00041)
    scaling: float = entry(positive, 1.0)
    include_interband: bool = entry(flag, True)

    def _check(self) -> None:
        if self.gamma == 0:
            raise ValueError("Graphene.gamma must be larger than 0")

    @cached_property
    def medium(self) -> Medium2D:
        """The sheet as a medium: the poles of :attr:`intraband_drude` and
        :attr:`interband_pole_residue`."""
        poles = self.intraband_drude.pole_residue.poles
        if self.include_interband:
            poles += self.interband_pole_residue.poles
        sheet = PoleResidue(poles=poles)
        return Medium2D(ss=sheet, tt=sheet)

    @cached_property
    def _reduced(self) -> float:
        """``m``, the chemical potential over ``k T``; the sheet does not know its sign."""
        return abs(self.mu_c) * Q_E / (K_B * self.temp)

    @cached_property
    def intraband_drude(self) -> Drude:
        """The intraband term, as the permittivity of the sheet times um."""
        m = self._reduced
        weight = self.scaling * Q_E ** 2 * K_B * self.temp / (math.pi * HBAR ** 2) \
            * (m + 2 * math.log1p(math.exp(-m)))                                 # S rad/s
        return Drude(coeffs=[(math.sqrt(weight / EPSILON_0) / (2 * math.pi),
                              self.gamma * Q_E / (math.pi * HBAR))])

    def interband_conductivity(self, freqs) -> np.ndarray:
        """The interband term (S) at frequencies in Hz, from its integral."""
        return np.array([self._interband(f) for f in np.ravel(freqs)]).reshape(np.shape(freqs))

    def _interband(self, freq: float) -> complex:
        # in units of k T: v = hbar w / 2, x = hbar x
        m, v = self._reduced, math.pi * HBAR * freq / (K_B * self.temp)

        def h(x):
            # sinh x / (cosh m + cosh x), written so that nothing overflows
            return -np.expm1(-2 * x) / (1 + np.exp(-2 * x) + np.exp(m - x) + np.exp(-m - x))

        strength = self.scaling * Q_E ** 2 / (4 * HBAR)
        if v == 0:
            return 0j
        at_v = float(h(np.float64(v)))
        nodes, weights = np.polynomial.legendre.leggauss(40)
        far = max(m, v) + 40.0
        ends = np.unique(np.clip([0, v / 2, v, 2 * v, m - 40, m - 8, m, m + 8, m + 40, far], 0, far))
        half, middle = np.diff(ends) / 2, (ends[1:] + ends[:-1]) / 2
        x = (middle[:, None] + half[:, None] * nodes).ravel()
        slope = np.divide(h(x) - at_v, v ** 2 - x ** 2, out=np.zeros_like(x), where=x != v)
        inner = np.sum(slope * (half[:, None] * weights).ravel())
        # beyond `far` H is 1
        outer = (1 - at_v) * math.log((far - v) / (far + v)) / (2 * v)
        return strength * complex(at_v, 2 * v / math.pi * (inner + outer))

    def numerical_conductivity(self, freqs) -> np.ndarray:
        """The surface conductivity (S) at frequencies in Hz, before any fit."""
        f = np.asarray(freqs, dtype=np.float64)
        chi = self.intraband_drude.eps_model(f) - 1
        out = -2j * np.pi * f * EPSILON_0 * chi
        return out + self.interband_conductivity(f) if self.include_interband else out

    @cached_property
    def interband_pole_residue(self) -> PoleResidue:
        """The interband term, fitted from 0 to :data:`FIT_LIMIT`, as the permittivity of the
        sheet times um. The fit is that of B. Gustavsen and A. Semlyen, IEEE Trans. Power Del. 14,
        1052 (1999); a conductivity as small as the error of the fit keeps the sum from giving
        power back at any frequency."""
        kink = 2 * self._reduced * K_B * self.temp / (2 * math.pi * HBAR)
        f = np.unique(np.concatenate([np.geomspace(1e-4, 1, 60), np.linspace(0, 1, 401)[1:],
                                      np.clip(np.linspace(0.5, 1.5, 101) * kink / FIT_LIMIT,
                                              1e-4, 1)]))
        limit = 2 * math.pi * FIT_LIMIT
        unit = self.scaling * Q_E ** 2 / (4 * HBAR)
        sigma = self.interband_conductivity(f * FIT_LIMIT) / unit
        poles = vector_fit(-1j * f, sigma / (-1j * f), f, FIT_PAIRS, FIT_ROUNDS)
        def absorbed(w):
            s = -1j * w
            return (s * sum(c / (s - a) + np.conj(c) / (s - np.conj(a)) for a, c in poles)).real

        w = np.geomspace(1e-5, 1e3, 4000)
        values = absorbed(w)
        dips = np.flatnonzero((values[1:-1] <= values[:-2]) & (values[1:-1] <= values[2:])) + 1
        least = min([values.min(), *(absorbed(np.linspace(w[i - 1], w[i + 1], 200)).min()
                                     for i in dips)])
        if least < 0:
            poles.append((0.0, -least / 2))
        return PoleResidue(poles=[(a * limit, c * unit / EPSILON_0) for a, c in poles])


def vector_fit(s: np.ndarray, y: np.ndarray, weight: np.ndarray, pairs: int, rounds: int) -> list:
    """Poles and residues ``(a, c)`` with ``y(s) ~ sum c / (s - a) + c* / (s - a*)`` at points ``s``
    of the imaginary axis, by vector fitting: the poles are moved to the zeros of a second sum with
    the same poles until they stay. A real pole comes with half of its residue."""
    top = np.abs(s).max()
    w = np.geomspace(top / 30, top, pairs)
    poles = [complex(-0.3 * v, v) for v in w]                 # one of each pair, or a real one

    def terms(points) -> np.ndarray:
        columns = []
        for a in poles:
            if a.imag == 0:
                columns.append(1 / (points - a.real))
            else:
                one, other = 1 / (points - a), 1 / (points - a.conjugate())
                columns += [one + other, 1j * (one - other)]
        return np.stack(columns, axis=1)

    def solve(matrix, right) -> np.ndarray:
        matrix, right = matrix * weight[:, None], right * weight
        matrix = np.concatenate([matrix.real, matrix.imag])
        size = np.linalg.norm(matrix, axis=0)
        return np.linalg.lstsq(matrix / size, np.concatenate([right.real, right.imag]),
                               rcond=None)[0] / size

    for _ in range(rounds):
        phi = terms(s)
        second = solve(np.concatenate([phi, -y[:, None] * phi], axis=1), y)[phi.shape[1]:]
        state, enters, i = np.zeros((phi.shape[1],) * 2), np.zeros(phi.shape[1]), 0
        for a in poles:
            if a.imag == 0:
                state[i, i], enters[i] = a.real, 1
                i += 1
            else:
                state[i:i + 2, i:i + 2] = [[a.real, a.imag], [-a.imag, a.real]]
                enters[i] = 2
                i += 2
        moved = np.linalg.eigvals(state - np.outer(enters, second))
        # inside the left half plane, one of each pair
        poles = [complex(-abs(a.real), a.imag) for a in moved if a.imag >= 0]
    strength, out = list(solve(terms(s), y)), []
    for a in poles:
        out.append((a, strength.pop(0) / 2 + 0j) if a.imag == 0
                   else (a, complex(strength.pop(0), strength.pop(0))))
    return out
