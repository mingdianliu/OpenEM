# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Dispersive media that vary in space: the models of :mod:`openem.em.dispersive` with data over
``x``, ``y`` and ``z`` (:func:`openem.em.SpatialDataArray`) in the place of every number, all at the
same positions. The permittivity is worked out at the positions of the data and read between them
as in a :class:`openem.em.CustomMedium`.
"""

from __future__ import annotations

import numpy as np

from openem.em.arrays import SPACE, data_over, interpolated
from openem.em.base import component, entry, flag, one_of, several
from openem.em.dispersive import Debye, DispersiveMedium, Drude, Lorentz, PoleResidue, Sellmeier


def _data(least: float = -np.inf, above: float = -np.inf, kind=float):
    """Data over ``x``, ``y`` and ``z``, real ones at least ``least`` and larger than ``above``."""
    def convert(value):
        out = data_over(*SPACE)(value)
        if kind is complex:
            return out
        if np.iscomplexobj(out.values) or np.min(out.values) < least or np.min(out.values) <= above:
            raise ValueError("must be real" + (f" and at least {least}" if least > -np.inf else
                                               f" and larger than {above}" if above > -np.inf else "")
                             + " everywhere")
        return out
    return convert


def _rows(*converts):
    def row(value) -> tuple:
        if not isinstance(value, (tuple, list)) or len(value) != len(converts):
            raise ValueError(f"must be made of groups of {len(converts)} sets of data")
        return tuple(convert(v) for convert, v in zip(converts, value))
    return several(row)


@component
class CustomDispersiveMedium(DispersiveMedium):
    """Any dispersive medium that varies in space."""

    interp_method: str = entry(one_of("nearest", "linear"), "nearest")
    subpixel: bool = entry(flag, False)

    def _check(self) -> None:
        if self.modulation_spec is not None:
            raise NotImplementedError(f"a {type(self).__name__} cannot be modulated in time")
        first, *others = self._data
        if any(not np.array_equal(first.coords[d], other.coords[d])
               for other in others for d in SPACE):
            raise ValueError(f"{type(self).__name__} needs all of its data at the same positions")
        super()._check()

    @property
    def _data(self) -> list:
        """Every set of data."""
        rows = self.poles if isinstance(self, PoleResidue) else self.coeffs
        inf = [self.eps_inf] if hasattr(self.eps_inf, "values") else []
        return inf + [data for row in rows for data in row]

    @property
    def _table(self) -> tuple:
        rows = self.poles if isinstance(self, PoleResidue) else self.coeffs
        return tuple(tuple(data.values for data in row) for row in rows)

    @property
    def is_spatially_uniform(self) -> bool:
        return False

    @property
    def pole_residue(self) -> "CustomPoleResidue":
        """The same medium as pairs of poles."""
        like = self._data[0]

        def spread(value):
            return like.copy(data=np.broadcast_to(value, like.shape).copy())

        return CustomPoleResidue(
            eps_inf=spread(np.asarray(self.eps_inf)),
            poles=[(spread(a), spread(c)) for a, c in self._poles()],
            interp_method=self.interp_method, name=self.name, attrs=self.attrs,
            frequency_range=self.frequency_range, allow_gain=self.allow_gain)

    def _values(self, frequency) -> np.ndarray:
        """Relative permittivity at the positions of the data."""
        eps = np.asarray(self.eps_inf)
        if frequency is not None and not np.isinf(frequency):
            eps = eps + self._resonances(float(frequency))
        return np.broadcast_to(np.asarray(eps, dtype=np.complex128), self._data[0].shape)

    def eps_model(self, frequency):
        """The mean over the data."""
        if np.ndim(frequency):
            return np.array([np.mean(self._values(f)) for f in np.ravel(frequency)])
        return complex(np.mean(self._values(frequency)))

    def eps_diagonal(self, frequency) -> tuple:
        """The value of the data with the largest magnitude, which is what a grid has to resolve."""
        values = self._values(frequency)
        return (complex(values.flat[np.argmax(np.abs(values))]),) * 3

    def eps_comp(self, row: int, col: int, frequency):
        return self.eps_model(frequency) if row == col else 0j

    def eps_comp_on_grid(self, row: int, col: int, frequency, coords) -> np.ndarray:
        values = interpolated(self._data[0].copy(data=self._values(frequency)),
                              coords.x, coords.y, coords.z, self.interp_method)
        return values if row == col else np.zeros_like(values)


@component
class CustomPoleResidue(CustomDispersiveMedium, PoleResidue):
    """:class:`openem.em.PoleResidue` with data in the place of its numbers."""

    eps_inf: object = entry(_data(above=0))
    poles: tuple = entry(_rows(_data(kind=complex), _data(kind=complex)), ())

    @property
    def pole_residue(self) -> "CustomPoleResidue":
        return self


@component
class CustomLorentz(CustomDispersiveMedium, Lorentz):
    """:class:`openem.em.Lorentz` with data in the place of its numbers."""

    eps_inf: object = entry(_data(above=0))
    coeffs: tuple = entry(_rows(_data(), _data(above=0), _data(least=0)))


@component
class CustomDrude(CustomDispersiveMedium, Drude):
    """:class:`openem.em.Drude` with data in the place of its numbers."""

    eps_inf: object = entry(_data(above=0))
    coeffs: tuple = entry(_rows(_data(least=0), _data(above=0)))


@component
class CustomDebye(CustomDispersiveMedium, Debye):
    """:class:`openem.em.Debye` with data in the place of its numbers."""

    eps_inf: object = entry(_data(above=0))
    coeffs: tuple = entry(_rows(_data(), _data(above=0)))


@component
class CustomSellmeier(CustomDispersiveMedium, Sellmeier):
    """:class:`openem.em.Sellmeier` with data in the place of its numbers."""

    coeffs: tuple = entry(_rows(_data(), _data(above=0)))
