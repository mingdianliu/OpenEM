# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Monitors: what a run records, where, and at which frequencies or times.

``interval_space`` keeps every n-th grid position along each axis. With ``colocate`` the fields are
brought to the grid lines before they are stored; without it each component stays at its own
position on the Yee grid.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence

import numpy as np

from openem.em.base import (Component, array, component, entry, extent, finite, flag, instance, integer,
                            not_negative, one_of, optional, point, positive, several, text)
from openem.em.constants import inf
from openem.em.geometry import Box, across, flat_axis
from openem.em.medium import AbstractMedium
from openem.em.mode import ModeSpec
from openem.em.source import AngledView, Lens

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


class Steps(Sequence):
    """The times of ``count`` steps of ``dt`` from 0. A run may have billions, so they are not listed."""

    def __init__(self, count: int, dt: float):
        self.count, self.dt = count, dt

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, i: int) -> float:
        if not -self.count <= i < self.count:
            raise IndexError(i)
        return (i % self.count) * self.dt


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
        """First time step recorded and the one after the last, on the time steps ``tmesh``, an array or
        :class:`Steps`. A span that falls between two steps records the one before it."""
        count = len(tmesh)
        if not count or self.start > tmesh[-1]:
            return count, count
        first = bisect_left(tmesh, self.start)
        after = count if self.stop is None else bisect_right(tmesh, self.stop)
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
class AuxFieldTimeMonitor(TimeMonitor):
    """The density of the free carriers (1/um^3) of the media with a ``TwoPhotonAbsorption`` in
    time: ``"Nfx"`` is that of the carriers which act on Ex, and so on."""

    fields: tuple = entry(several(one_of("Nfx", "Nfy", "Nfz"), least=1))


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
    frequencies. Faces of a box named in ``exclude_surfaces`` (``"x-"`` ...) do not count. A plane
    larger than the domain also counts the power in the absorbing layers that it runs through; one of
    the size of the domain ends at them."""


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
class AbstractModeMonitor(FreqMonitor):
    """A monitor of the guided modes of a plane."""

    mode_spec: ModeSpec = entry(instance("ModeSpec"), ModeSpec())

    def _check(self) -> None:
        super()._check()
        flat_axis(self)


@component
class ModeMonitor(AbstractModeMonitor):
    """How much of each guided mode passes a plane, both ways, at given frequencies.

    The amplitudes come from the products ``E_m* x H + E x H_m*`` of each mode with the fields; with
    ``conjugated_dot_product`` False from the same without the conjugates, for which modes with a
    loss are orthogonal. ``store_fields_direction`` keeps the fields of the modes too, travelling
    that way."""

    store_fields_direction: str | None = entry(optional(one_of("+", "-")), None)
    conjugated_dot_product: bool = entry(flag, True)


@component
class ModeSolverMonitor(AbstractModeMonitor, _Fields):
    """The guided modes of a plane themselves: their fields when they travel towards
    ``direction``, and their effective indices."""

    direction: str = entry(one_of("+", "-"), "+")


@component
class PermittivityMonitor(FreqMonitor):
    """The relative permittivity the solver uses."""

    colocate: bool = entry(one_of(False), False)


@component
class ModeTimeMonitor(TimeMonitor):
    """How much of each guided mode passes a plane, both ways, at every step. The modes are those
    at ``freq_spec`` (Hz; None for the central frequency of the first source)."""

    colocate: bool = entry(one_of(False), False)
    mode_spec: ModeSpec = entry(instance("ModeSpec"), ModeSpec())
    freq_spec: float | None = entry(optional(positive), None)

    def _check(self) -> None:
        super()._check()
        flat_axis(self)


@component
class AbstractOverlapMonitor(FreqMonitor, AngledView):
    """How much of the field on a plane travels as a given beam, ``"+"`` along the normal axis and
    ``"-"`` against it. ``store_fields_direction`` keeps the field of the beam sent that way.
    ``conjugated_dot_product`` asks for the product of the fields that gives the power, otherwise for the
    one without the complex conjugate."""

    store_fields_direction: str | None = entry(optional(one_of("+", "-")), None)
    conjugated_dot_product: bool = entry(flag, True)

    def _check(self) -> None:
        super()._check()
        flat_axis(self)

    @property
    def injection_axis(self) -> int:
        """The axis along the normal of the plane."""
        return flat_axis(self)


@component
class GaussianOverlapMonitor(AbstractOverlapMonitor):
    """The overlap with the beam of a :class:`openem.em.GaussianBeam`."""

    waist_radius: float = entry(positive, 1.0)
    waist_distance: float = entry(finite, 0.0)


@component
class AstigmaticGaussianOverlapMonitor(AbstractOverlapMonitor):
    """The overlap with the beam of an :class:`openem.em.AstigmaticGaussianBeam`."""

    waist_sizes: tuple = entry(several(positive, 2), (1.0, 1.0))
    waist_distances: tuple = entry(several(finite, 2), (0.0, 0.0))


@component
class ThinLensOverlapMonitor(Lens, AbstractOverlapMonitor):
    """The overlap with the beam of a :class:`openem.em.ThinLensBeam`."""


@component
class MediumMonitor(FreqMonitor):
    """The relative permittivity and permeability that the fields see at the places of their
    components."""

    colocate: bool = entry(flag, False)


@component
class _Cloud(FreqMonitor):
    """``points`` is an array ``(n, 3)`` of positions (um); the box is the one around them."""

    points: np.ndarray = entry(array(2))
    size: tuple = entry(extent, (0.0, 0.0, 0.0))
    colocate: bool = entry(flag, False)

    def _check(self) -> None:
        super()._check()
        if self.points.shape[1] != 3 or not len(self.points):
            raise ValueError(f"{type(self).__name__}.points must have the shape (n, 3)")
        low, high = self.points.min(axis=0), self.points.max(axis=0)
        object.__setattr__(self, "center", tuple(float(v) for v in 0.5 * (low + high)))
        object.__setattr__(self, "size", tuple(float(v) for v in high - low))


@component
class PointCloudFieldMonitor(_Cloud):
    """The fields at any points; ``"Dx"`` is the permittivity times Ex, and so on."""

    fields: tuple = entry(several(one_of(*COMPONENTS, "Dx", "Dy", "Dz"), least=1), COMPONENTS)


@component
class PointCloudPermittivityMonitor(_Cloud):
    """The relative permittivity at any points, each at the nearest place of the component."""


def _weights(value) -> np.ndarray:
    return array(max(1, min(np.ndim(value), 2)))(value)


@component
class DipoleEmissionMonitor(_Cloud):
    """What dipoles at the points send towards the side that the plane wave of a :class:`openem.em.TFSF`
    source comes from, by reciprocity, in the polarization of that wave.

    ``position_weights``, an array ``(n,)`` or ``(n, 3)`` for the three directions of a dipole, adds the
    power of the points up. ``store_position_indexes`` names those whose own power is kept."""

    position_weights: np.ndarray = entry(_weights)
    store_position_indexes: tuple = entry(several(integer(0)), ())

    def _check(self) -> None:
        super()._check()
        if self.position_weights.shape not in ((len(self.points),), (len(self.points), 3)):
            raise ValueError("DipoleEmissionMonitor.position_weights must have the shape (n,) or (n, 3) "
                             "for n points")
        if any(i >= len(self.points) for i in self.store_position_indexes):
            raise ValueError("DipoleEmissionMonitor.store_position_indexes names a point that is not "
                             "there")


def _angles(value) -> np.ndarray:
    return array(1)(np.atleast_1d(value))


def _shares(value) -> tuple:
    out = several(not_negative, 2)(value)
    if max(out) > 1:
        raise ValueError(f"must be numbers from 0 to 1, but is {out}")
    return out


#: The window of a projection falls as ``exp(-WINDOW x^2)`` from 1 to 5.5e-4 across its edge
WINDOW = 7.5


@component
class AbstractFieldProjectionMonitor(_Flux, FreqMonitor):
    """Records the fields on a plane or on the faces of a box and works out from them the field at
    other places, further away: that of the surface currents ``n x H`` and ``-n x E``
    (:mod:`openem.farfield`), radiating in a uniform medium.

    Positions and angles are counted from ``custom_origin`` (um), the centre of the monitor when it
    is None; angles are about the global z axis. With ``far_field_approx`` only the part that falls
    as ``1 / r`` is kept. ``medium`` is the one the fields travel in, that at the monitor when it is
    None. ``window_size`` fades the fields on a plane out towards its edges: along either of its
    axes, over that share of half its size. A box takes no window; its faces named in
    ``exclude_surfaces`` do not count.
    """

    custom_origin: tuple | None = entry(optional(point), None)
    far_field_approx: bool = entry(flag, True)
    window_size: tuple = entry(_shares, (0.0, 0.0))
    medium: AbstractMedium | None = entry(optional(instance("AbstractMedium")), None)
    proj_distance: float = entry(positive, 1e6)

    def _check(self) -> None:
        super()._check()
        if not self.zero_dims and any(self.window_size):
            raise ValueError(f"{type(self).__name__} {self.name!r} is a box: window_size is for a "
                             "plane")

    @property
    def local_origin(self) -> tuple:
        """The point that positions and angles are counted from."""
        return self.center if self.custom_origin is None else self.custom_origin

    @property
    def observation(self) -> tuple:
        """``(coordinates, r, theta, phi)``: the axes of the result in order, without the
        frequency, and the distance from the origin (um) and the angles of every point; nan for a
        direction in which nothing travels."""
        raise NotImplementedError


@component
class FieldProjectionAngleMonitor(AbstractFieldProjectionMonitor):
    """The field in the directions of every ``theta`` with every ``phi`` (rad), at the distance
    ``proj_distance`` (um)."""

    theta: np.ndarray = entry(_angles)
    phi: np.ndarray = entry(_angles)

    @property
    def observation(self) -> tuple:
        r = np.array([self.proj_distance])
        return ({"r": r, "theta": self.theta, "phi": self.phi},
                *np.meshgrid(r, self.theta, self.phi, indexing="ij"))


@component
class DirectivityMonitor(FieldProjectionAngleMonitor):
    """The same for an antenna: with the power that leaves through the monitor, which gives the
    directivity."""

    far_field_approx: bool = entry(one_of(True), True)


@component
class FieldProjectionCartesianMonitor(AbstractFieldProjectionMonitor):
    """The field on a plane across ``proj_axis`` at the signed distance ``proj_distance`` (um) from
    the origin, at every ``x`` with every ``y`` (um): the positions along the two other axes, in
    the order x, y, z."""

    proj_axis: int = entry(one_of(0, 1, 2))
    proj_distance: float = entry(finite, 1e6)
    x: np.ndarray = entry(_angles)
    y: np.ndarray = entry(_angles)

    @property
    def observation(self) -> tuple:
        at = [np.array([self.proj_distance])] * 3
        at[across(self.proj_axis)[0]], at[across(self.proj_axis)[1]] = self.x, self.y
        x, y, z = np.meshgrid(*at, indexing="ij")
        return (dict(zip("xyz", at)), np.sqrt(x ** 2 + y ** 2 + z ** 2),
                np.arctan2(np.hypot(x, y), z), np.arctan2(y, x))


@component
class FieldProjectionKSpaceMonitor(AbstractFieldProjectionMonitor):
    """The field in the directions whose components along the two axes other than ``proj_axis``, in
    the order x, y, z, are every ``ux`` with every ``uy`` (from -1 to 1), at the distance
    ``proj_distance`` (um): the plane waves that travel towards the positive ``proj_axis``."""

    proj_axis: int = entry(one_of(0, 1, 2))
    ux: np.ndarray = entry(_angles)
    uy: np.ndarray = entry(_angles)

    def _check(self) -> None:
        super()._check()
        if max(np.abs(self.ux).max(), np.abs(self.uy).max()) > 1:
            raise ValueError(f"{type(self).__name__} {self.name!r}: ux and uy must lie between -1 "
                             "and 1")

    @property
    def observation(self) -> tuple:
        r = np.array([self.proj_distance])
        ux, uy, distance = np.meshgrid(self.ux, self.uy, r, indexing="ij")
        return ({"ux": self.ux, "uy": self.uy, "r": r}, distance,
                *DiffractionMonitor.kspace_2_sph(ux, uy, self.proj_axis))


def window(x: np.ndarray, low: float, high: float, share: float) -> np.ndarray:
    """The factor at ``x`` that fades a field out towards the ends of the span from ``low`` to
    ``high``, over the ``share`` of half its length."""
    edge = share * (high - low) / 2
    if edge == 0:
        return np.ones(np.shape(x))
    beyond = np.maximum(np.maximum(low + edge - x, x - high + edge), 0.0) / edge
    return np.exp(-WINDOW * beyond ** 2)
