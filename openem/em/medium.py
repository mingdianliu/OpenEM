# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Media: their relative permittivity as a function of frequency, with ``exp(-i w t)``.

``eps_model(f)`` is the permittivity, ``eps_diagonal(f)`` its three diagonal entries and
``eps_comp(row, col, f)`` one entry of the tensor. ``f`` is in Hz, a number or an array; None
stands for a frequency without end, where a conductivity no longer counts.
"""

from __future__ import annotations

import numpy as np

from openem.em.arrays import SPACE, data_over, interpolated
from openem.em.base import (Component, component, entry, finite, instance, not_negative, one_of,
                            optional, positive, several, text)
from openem.em.constants import C_0, EPSILON_0, ETA_0, PEC_VAL


@component
class AbstractMedium(Component):
    """Any medium."""

    name: str | None = entry(optional(text), None)

    @property
    def n_cfl(self) -> float:
        """The factor the medium puts on the time step: its lowest refractive index at infinite
        frequency when that is below 1."""
        return 1.0

    @property
    def is_spatially_uniform(self) -> bool:
        return True

    def eps_model(self, frequency):
        """Relative permittivity at a frequency."""
        raise NotImplementedError

    def eps_diagonal(self, frequency) -> tuple:
        return (self.eps_model(frequency),) * 3

    def eps_comp(self, row: int, col: int, frequency):
        return self.eps_diagonal(frequency)[row] if row == col else 0j


@component
class Medium(AbstractMedium):
    """An isotropic medium with a constant permittivity and conductivity (S/um)."""

    permittivity: float = entry(finite, 1.0)
    conductivity: float = entry(not_negative, 0.0)

    def _check(self) -> None:
        if self.permittivity < 1:
            raise ValueError(f"{type(self).__name__}.permittivity must be at least 1, not "
                             f"{self.permittivity!r}: a medium below 1 must be a dispersive one, "
                             "such as Drude or PoleResidue")

    @classmethod
    def from_nk(cls, n: float, k: float, freq: float, **fields) -> "Medium":
        """The medium with the refractive index ``n + i k`` at the frequency ``freq`` (Hz): its
        permittivity ``n^2 - k^2`` and conductivity ``2 n k w eps0`` hold at every other one."""
        return cls(permittivity=n ** 2 - k ** 2,
                   conductivity=2 * np.pi * freq * 2 * n * k * EPSILON_0, **fields)

    def eps_model(self, frequency):
        """``eps + i sigma / (w eps0)``."""
        if frequency is None:
            return complex(self.permittivity)
        omega = 2 * np.pi * np.asarray(frequency, dtype=np.float64)
        out = self.permittivity + 1j * self.conductivity / omega / EPSILON_0
        return out if np.ndim(frequency) else complex(out)


@component
class CustomMedium(AbstractMedium):
    """An isotropic medium whose permittivity and conductivity (S/um) vary in space.

    Both are given over ``x``, ``y`` and ``z``, see :func:`openem.em.SpatialDataArray`. Between the
    positions of the data ``interp_method`` takes the ``"nearest"`` value or draws straight lines
    (``"linear"``); outside the box they cover, the nearest value holds. Every point of the grid
    takes the value at its own position. The averaging at surfaces does not handle such a medium:
    the simulation needs ``subpixel=False``.
    """

    permittivity: object = entry(data_over(*SPACE))
    conductivity: object = entry(optional(data_over(*SPACE)), None)
    interp_method: str = entry(one_of("nearest", "linear"), "nearest")

    def _check(self) -> None:
        for name, least in (("permittivity", 1), ("conductivity", 0)):
            data = getattr(self, name)
            if data is None:
                continue
            if np.iscomplexobj(data.values) or np.min(data.values) < least:
                raise ValueError(f"CustomMedium.{name} must be real and at least {least} "
                                 "everywhere")
        if self.conductivity is not None and any(
                not np.array_equal(self.permittivity.coords[d], self.conductivity.coords[d])
                for d in SPACE):
            raise ValueError("CustomMedium needs its permittivity and its conductivity at the same "
                             "positions")

    @property
    def is_spatially_uniform(self) -> bool:
        return False

    def _eps(self, permittivity, conductivity, frequency) -> np.ndarray:
        if conductivity is None or frequency is None:
            return np.asarray(permittivity, dtype=np.complex128)
        return permittivity + 1j * conductivity / (2 * np.pi * float(frequency)) / EPSILON_0

    def eps_on_grid(self, x, y, z, frequency) -> np.ndarray:
        """Relative permittivity on the grid of three coordinate vectors (um), complex."""
        return self._eps(*(None if data is None else interpolated(data, x, y, z, self.interp_method)
                           for data in (self.permittivity, self.conductivity)), frequency)

    def eps_model(self, frequency):
        """The mean over the data."""
        eps, sigma = (0.0 if data is None else float(np.mean(data.values))
                      for data in (self.permittivity, self.conductivity))
        return Medium(permittivity=eps, conductivity=sigma).eps_model(frequency)

    def eps_diagonal(self, frequency) -> tuple:
        """The value of the data with the largest magnitude, which is what a grid has to resolve."""
        values = self._eps(self.permittivity.values, None if self.conductivity is None
                           else self.conductivity.values, frequency)
        return (complex(values.flat[np.argmax(np.abs(values))]),) * 3

    def eps_comp(self, row: int, col: int, frequency):
        return self.eps_model(frequency) if row == col else 0j


@component
class PECMedium(AbstractMedium):
    """A perfect electric conductor. Its permittivity is :data:`openem.em.PEC_VAL`, a mark and not
    a number to calculate with."""

    def eps_model(self, frequency):
        return (np.full(np.shape(frequency), complex(PEC_VAL)) if np.ndim(frequency)
                else complex(PEC_VAL))


#: The perfect conductor, ready made
PEC = PECMedium()


@component
class LossyMetalMedium(Medium):
    """A good conductor whose surface stands for its inside, through the impedance of the surface.

    ``conductivity`` is in S/um. ``frequency_range`` (Hz) is the band the impedance is needed in.
    ``thickness`` (um) is that of the foil which a sheet of the metal stands for; None for a
    conductor many skin depths thick.
    """

    conductivity: float = entry(positive)
    frequency_range: tuple = entry(several(positive, 2))
    thickness: float | None = entry(optional(positive), None)

    def _check(self) -> None:
        super()._check()
        low, high = self.frequency_range
        if low > high:
            raise ValueError("LossyMetalMedium.frequency_range must go from the lower to the "
                             f"higher frequency, not from {low} to {high}")

    def surface_impedance(self, frequency):
        """Ratio of the tangential electric to the magnetic field at the surface, in ohm:
        ``eta coth(-i k t)`` with the wave impedance ``eta`` and wave number ``k`` inside the metal,
        for a foil of thickness ``t`` with nothing behind it; ``eta`` for a thick conductor (S.
        Ramo, J. Whinnery, T. Van Duzer, Fields and Waves in Communication Electronics)."""
        index = np.sqrt(self.eps_model(frequency))
        eta = ETA_0 / index
        if self.thickness is None:
            return eta
        k = 2 * np.pi * np.asarray(frequency) / C_0 * index
        return eta / np.tanh(-1j * k * self.thickness)


@component
class AnisotropicMedium(AbstractMedium):
    """A medium whose principal axes are x, y and z, with one medium for each."""

    xx: AbstractMedium = entry(instance("Medium", "PECMedium", "DispersiveMedium"))
    yy: AbstractMedium = entry(instance("Medium", "PECMedium", "DispersiveMedium"))
    zz: AbstractMedium = entry(instance("Medium", "PECMedium", "DispersiveMedium"))

    def _check(self) -> None:
        if any(isinstance(m, LossyMetalMedium) for m in self.components.values()):
            raise NotImplementedError("a LossyMetalMedium cannot be a component of an "
                                      "AnisotropicMedium: use a Medium with its conductivity")

    @property
    def components(self) -> dict:
        return {"xx": self.xx, "yy": self.yy, "zz": self.zz}

    @property
    def n_cfl(self) -> float:
        return min(m.n_cfl for m in self.components.values())

    def eps_model(self, frequency):
        """Mean of the three diagonal entries."""
        return sum(self.eps_diagonal(frequency)) / 3

    def eps_diagonal(self, frequency) -> tuple:
        return tuple(m.eps_model(frequency) for m in self.components.values())
