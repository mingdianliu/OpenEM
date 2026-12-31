# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Monitors: what a run records, where, and at which frequencies or times.

``interval_space`` keeps every n-th grid position along each axis. With ``colocate`` the fields are
brought to the grid lines before they are stored; without it each component stays at its own
position on the Yee grid.
"""

from __future__ import annotations

import numpy as np

from openem.em.base import (Component, component, entry, finite, flag, instance, integer,
                            not_negative, one_of, optional, positive, several, text)
from openem.em.constants import inf
from openem.em.geometry import Box, across, flat_axis
from openem.em.mode import ModeSpec

COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
FACES = ("x-", "x+", "y-", "y+", "z-", "z+")


def frequencies(value) -> tuple:
    return several(positive, least=1)([value] if np.ndim(value) == 0 else value)


@component
class ApodizationSpec(Component):
    """A window on the fields before their Fourier transform: they fade in before ``start`` and
    out after ``end`` (seconds) as Gaussians of the given ``width``."""

    start: float | None = entry(optional(not_negative), None)
    end: float | None = entry(optional(not_negative), None)
    width: float | None = entry(optional(positive), None)

    def _check(self) -> None:
        if self.width is None and (self.start is not None or self.end is not None):
            raise ValueError("ApodizationSpec needs a width beside its start or end")
        if self.start is not None and self.end is not None and self.end < self.start:
            raise ValueError("ApodizationSpec.end lies before its start")


@component
class Monitor(Box):
    """Any monitor."""

    name: str = entry(text)
    interval_space: tuple = entry(several(integer(1), 3), (1, 1, 1))
    colocate: bool = entry(flag, True)


@component
class FreqMonitor(Monitor):
    """A monitor of quantities at given frequencies (Hz)."""

    freqs: tuple = entry(frequencies)
    apodization: ApodizationSpec = entry(instance("ApodizationSpec"), ApodizationSpec())


@component
class TimeMonitor(Monitor):
    """A monitor of quantities in time: from ``start`` to ``stop`` (seconds; None for the end of
    the run), every ``interval`` steps (None for every one)."""

    start: float = entry(lambda v: finite(not_negative(v)), 0.0)
    stop: float | None = entry(optional(not_negative), None)
    interval: int | None = entry(optional(integer(1)), None)

    def _check(self) -> None:
        if self.stop is not None and self.stop < self.start:
            raise ValueError(f"{type(self).__name__}.stop lies before its start")

    def time_inds(self, tmesh) -> tuple[int, int]:
        """First time step recorded and the one after the last, on the time steps ``tmesh``. A
        span that falls between two steps records the one before it."""
        tmesh = np.asarray(tmesh)
        if not tmesh.size or self.start > tmesh[-1]:
            return tmesh.size, tmesh.size
        first = int(np.searchsorted(tmesh, self.start, side="left"))
        after = (tmesh.size if self.stop is None
                 else int(np.searchsorted(tmesh, self.stop, side="right")))
        return (max(first - 1, 0) if first == after else first), max(after, 1)

    def num_steps(self, tmesh) -> int:
        """Number of samples recorded on the time steps ``tmesh``."""
        first, after = self.time_inds(tmesh)
        return len(range(first, after, self.interval or 1))


@component
class _Fields(Monitor):
    fields: tuple = entry(several(one_of(*COMPONENTS), least=1), COMPONENTS)


@component
class FieldMonitor(FreqMonitor, _Fields):
    """Field components at given frequencies."""


@component
class FieldTimeMonitor(TimeMonitor, _Fields):
    """Field components in time."""


@component
class _Flux(Monitor):
    normal_dir: str | None = entry(optional(one_of("+", "-")), None)
    exclude_surfaces: tuple | None = entry(optional(several(one_of(*FACES))), None)

    def _check(self) -> None:
        super()._check()
        flat = len(self.zero_dims)
        if flat > 1:
            raise ValueError(f"{type(self).__name__} {self.name!r} must be a plane or a box, but "
                             f"has the size {self.size}")
        if flat and self.exclude_surfaces is not None:
            raise ValueError(f"{type(self).__name__} {self.name!r} is a plane: exclude_surfaces "
                             "is for a box")
        if flat and self.normal_dir is None:
            object.__setattr__(self, "normal_dir", "+")


@component
class FluxMonitor(_Flux, FreqMonitor):
    """Power through a plane towards ``normal_dir`` along its normal, or out of a box, at given
    frequencies. Faces of a box named in ``exclude_surfaces`` (``"x-"`` ...) do not count."""


@component
class FluxTimeMonitor(_Flux, TimeMonitor):
    """The same in time."""


@component
class DiffractionMonitor(FreqMonitor):
    """Plane waves leaving a periodic structure through a plane across the whole cell, towards
    ``normal_dir``."""

    normal_dir: str = entry(one_of("+", "-"), "+")
    colocate: bool = entry(one_of(False), False)

    def _check(self) -> None:
        super()._check()
        if [self.size[a] for a in across(flat_axis(self))] != [inf, inf]:
            raise ValueError(f"DiffractionMonitor {self.name!r} must have the size em.inf along "
                             f"both axes of its plane, but has the size {self.size}")

    @staticmethod
    def kspace_2_sph(ux, uy, axis: int) -> tuple:
        """Polar and azimuthal angle, about the z axis, of the direction with the components
        ``ux`` and ``uy`` along the two axes other than ``axis``, in ascending order; nan for a
        wave that does not travel."""
        ux, uy = np.broadcast_arrays(np.asarray(ux, np.float64), np.asarray(uy, np.float64))
        u = [None] * 3
        u[across(axis)[0]], u[across(axis)[1]] = ux, uy
        rest = 1.0 - ux ** 2 - uy ** 2
        with np.errstate(invalid="ignore"):
            u[axis] = np.sqrt(rest)
            theta = np.arcsin(np.sqrt(ux ** 2 + uy ** 2)) if axis == 2 else np.arccos(
                np.where(rest >= 0, u[2], np.nan))
        return theta, np.arctan2(u[1], u[0])

    @staticmethod
    def car_2_sph_field(f_x, f_y, f_z, theta, phi) -> tuple:
        """The components of a vector along r, theta and phi in the direction ``theta, phi``."""
        cos_t, sin_t, cos_p, sin_p = np.cos(theta), np.sin(theta), np.cos(phi), np.sin(phi)
        return (sin_t * cos_p * f_x + sin_t * sin_p * f_y + cos_t * f_z,
                cos_t * cos_p * f_x + cos_t * sin_p * f_y - sin_t * f_z,
                -sin_p * f_x + cos_p * f_y)


@component
class ModeMonitor(FreqMonitor):
    """How much of each guided mode passes a plane, both ways, at given frequencies."""

    mode_spec: ModeSpec = entry(instance("ModeSpec"), ModeSpec())

    def _check(self) -> None:
        super()._check()
        flat_axis(self)


@component
class ModeSolverMonitor(ModeMonitor, _Fields):
    """The guided modes of a plane themselves: their fields when they travel towards
    ``direction``, and their effective indices."""

    direction: str = entry(one_of("+", "-"), "+")


@component
class PermittivityMonitor(FreqMonitor):
    """The relative permittivity the solver uses."""

    colocate: bool = entry(one_of(False), False)
