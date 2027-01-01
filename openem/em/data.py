# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""What a run returns: one data object per monitor, held together by :class:`SimulationData`.

Every quantity is an ``xarray.DataArray`` that names its axes: positions ``x``, ``y``, ``z`` in um,
frequencies ``f`` in Hz, times ``t`` in seconds, orders ``orders_x`` and ``orders_y`` along the two
axes across a diffraction monitor. Fields are in V/um and A/um, power in W; frequency-domain
quantities have the time dependence ``exp(-i w t)`` and are divided by the spectrum of the source.

    data = openem.run(sim)
    data["through"].flux.sel(f=3e14)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xarray as xr

from openem.cpml import ETA_0
from openem.em.radiation import (DirectivityData, FieldProjectionAngleData,
                                 FieldProjectionCartesianData, FieldProjectionKSpaceData)
from openem.units import C_UM

__all__ = ["AuxFieldTimeData", "DiffractionData", "DiffractionDataArray", "DipoleEmissionData",
           "DipoleEmissionDataArray", "DipoleEmissionPositionDataArray", "DirectivityData", "FieldData",
           "FieldOverlapData", "FieldProjectionAngleData", "FieldProjectionAngleDataArray",
           "FieldProjectionCartesianData", "FieldProjectionCartesianDataArray",
           "FieldProjectionKSpaceData", "FieldProjectionKSpaceDataArray", "FieldTimeData",
           "FluxData", "FluxDataArray", "FluxTimeData", "FluxTimeDataArray", "IndexedFreqDataArray", "MediumData",
           "ModeAmpsDataArray",
           "ModeAmpsTimeDataArray", "ModeData", "ModeIndexDataArray", "ModeSolverData", "ModeTimeData", "PermittivityData",
           "PointCloudFieldData", "PointCloudPermittivityData", "ScalarFieldDataArray",
           "ScalarFieldTimeDataArray", "ScalarModeFieldDataArray", "SimulationData"]


def _named(*dims):
    """The function that makes an array with these axes from its values and coordinates."""
    def make(values, coords) -> xr.DataArray:
        return xr.DataArray(values, coords={d: coords[d] for d in dims}, dims=dims)
    return make


ScalarFieldDataArray = _named("x", "y", "z", "f")
ScalarFieldTimeDataArray = _named("x", "y", "z", "t")
FieldProjectionAngleDataArray = _named("r", "theta", "phi", "f")
FieldProjectionCartesianDataArray = _named("x", "y", "z", "f")
FieldProjectionKSpaceDataArray = _named("ux", "uy", "r", "f")
DipoleEmissionDataArray = _named("dipole_axis", "f")
DipoleEmissionPositionDataArray = _named("index", "dipole_axis", "f")
IndexedFreqDataArray = _named("index", "f")
FluxDataArray = _named("f")
FluxTimeDataArray = _named("t")
DiffractionDataArray = _named("orders_x", "orders_y", "f")
ModeAmpsDataArray = _named("direction", "f", "mode_index")
ModeAmpsTimeDataArray = _named("direction", "t", "mode_index")
ModeIndexDataArray = _named("f", "mode_index")
ScalarModeFieldDataArray = _named("x", "y", "z", "f", "mode_index")


@dataclass(frozen=True, eq=False)
class FluxData:
    """Power through a monitor at each frequency, along its normal direction."""

    monitor: object
    flux: xr.DataArray


@dataclass(frozen=True, eq=False)
class FluxTimeData:
    """Power through a monitor at each recorded time."""

    monitor: object
    flux: xr.DataArray


@dataclass(frozen=True, eq=False)
class FieldData:
    """The field components a monitor recorded, over ``(x, y, z, f)``; None for the others."""

    monitor: object
    grid_expanded: object = None
    Ex: xr.DataArray | None = None
    Ey: xr.DataArray | None = None
    Ez: xr.DataArray | None = None
    Hx: xr.DataArray | None = None
    Hy: xr.DataArray | None = None
    Hz: xr.DataArray | None = None


@dataclass(frozen=True, eq=False)
class FieldTimeData(FieldData):
    """The same over ``(x, y, z, t)``."""


@dataclass(frozen=True, eq=False)
class AuxFieldTimeData:
    """The density of free carriers (1/um^3) over ``(x, y, z, t)``; None for the components that
    the monitor does not record."""

    monitor: object
    grid_expanded: object = None
    Nfx: xr.DataArray | None = None
    Nfy: xr.DataArray | None = None
    Nfz: xr.DataArray | None = None


@dataclass(frozen=True, eq=False)
class PermittivityData:
    """The relative permittivity at the positions of Ex, Ey and Ez, over ``(x, y, z, f)``."""

    monitor: object
    eps_xx: xr.DataArray
    eps_yy: xr.DataArray
    eps_zz: xr.DataArray
    grid_expanded: object = None


@dataclass(frozen=True, eq=False)
class MediumData(PermittivityData):
    """The same with the relative permeability at the positions of Hx, Hy and Hz."""

    mu_xx: xr.DataArray | None = None
    mu_yy: xr.DataArray | None = None
    mu_zz: xr.DataArray | None = None


@dataclass(frozen=True, eq=False)
class FieldOverlapData(FieldData):
    """``amps`` over ``(direction, f, mode_index)``: the part of the field that travels as the beam of
    the monitor; the absolute square is its power. The fields are those of the beam at unit power, where
    the monitor keeps them."""

    amps: xr.DataArray | None = None


@dataclass(frozen=True, eq=False)
class PointCloudFieldData:
    """The fields at the ``points`` of a monitor over ``(index, f)``; None for the others."""

    monitor: object
    points: np.ndarray
    Ex: xr.DataArray | None = None
    Ey: xr.DataArray | None = None
    Ez: xr.DataArray | None = None
    Hx: xr.DataArray | None = None
    Hy: xr.DataArray | None = None
    Hz: xr.DataArray | None = None
    Dx: xr.DataArray | None = None
    Dy: xr.DataArray | None = None
    Dz: xr.DataArray | None = None


@dataclass(frozen=True, eq=False)
class PointCloudPermittivityData:
    """The relative permittivity at the ``points`` of a monitor over ``(index, f)``."""

    monitor: object
    points: np.ndarray
    eps_xx: xr.DataArray
    eps_yy: xr.DataArray
    eps_zz: xr.DataArray


@dataclass(frozen=True, eq=False)
class DipoleEmissionData:
    """``radiation_intensity`` over ``(dipole_axis, f)``: the power per solid angle of dipoles along x, y
    and z over the square of their moment, W / sr / (C um)^2, summed over the points with their weights.
    ``radiation_intensity_at_positions`` over ``(index, dipole_axis, f)`` is that of single points."""

    monitor: object
    radiation_intensity: xr.DataArray
    radiation_intensity_at_positions: xr.DataArray | None = None


@dataclass(frozen=True, eq=False)
class ModeData:
    """The modes of a waveguide in the fields on a monitor.

    ``amps`` over ``(direction, f, mode_index)``: ``"+"`` for travelling along the normal axis and
    ``"-"`` against it; the absolute square is the power. ``n_complex`` and ``n_group`` (where the
    mode specification asks for it) over ``(f, mode_index)``. The fields of the modes themselves,
    as in :class:`ModeSolverData`, where the monitor has a ``store_fields_direction``.

    ``line_impedance`` over ``(f, mode_index)``, in ohm, on a plane with two conductors or more that
    do not touch: ``2 P / |I|^2`` with the power of the mode and the current that runs one way, which
    is the characteristic impedance of a line. A conductor that reaches the edge of the plane
    counts as its ground.

    ``attenuation`` over ``(f, mode_index)``, in 1/m (not 1/um): the field of the mode falls by
    ``exp(-attenuation * s)`` over a length ``s`` of the guide, which is 8.686 times as much in dB. It has
    the loss of the media, ``2 pi f / c`` times ``k_eff``, and that of walls of a
    :class:`openem.em.LossyMetalMedium`, which the index does not have: their surface resistance at each
    frequency with the currents that the mode would have in perfect conductors. None for such walls
    around a guide that bends or leans, or that changes one cell behind the plane.
    """

    monitor: object
    amps: xr.DataArray
    n_complex: xr.DataArray
    n_group: xr.DataArray | None = None
    Ex: xr.DataArray | None = None
    Ey: xr.DataArray | None = None
    Ez: xr.DataArray | None = None
    Hx: xr.DataArray | None = None
    Hy: xr.DataArray | None = None
    Hz: xr.DataArray | None = None
    line_impedance: xr.DataArray | None = None
    attenuation: xr.DataArray | None = None

    @property
    def n_eff(self) -> xr.DataArray:
        """Effective index, the real part of ``n_complex``."""
        return self.n_complex.real

    @property
    def k_eff(self) -> xr.DataArray:
        """Imaginary part of ``n_complex``, positive for a mode that decays."""
        return self.n_complex.imag


@dataclass(frozen=True, eq=False)
class ModeTimeData:
    """The modes of a waveguide in the fields on a monitor at each recorded time: ``amps`` over
    ``(direction, t, mode_index)``, whose Fourier transform is that of :class:`ModeData`, and
    ``n_complex`` at the frequency of the modes."""

    monitor: object
    amps: xr.DataArray
    n_complex: xr.DataArray


@dataclass(frozen=True, eq=False)
class ModeSolverData:
    """The modes on a plane: indices and profiles, without a run.

    ``n_complex``, ``n_group`` (where the mode specification asks for it), ``te_fraction`` (the
    share of the first of the two axes across the waveguide in the transverse electric field) and
    ``mode_area`` (um^2) over ``(f, mode_index)``; the fields over ``(x, y, z, f, mode_index)``,
    each mode with 1 W. ``line_impedance`` and ``attenuation`` as in :class:`ModeData`.
    """

    monitor: object
    n_complex: xr.DataArray
    te_fraction: xr.DataArray
    mode_area: xr.DataArray
    Ex: xr.DataArray
    Ey: xr.DataArray
    Ez: xr.DataArray
    Hx: xr.DataArray
    Hy: xr.DataArray
    Hz: xr.DataArray
    n_group: xr.DataArray | None = None
    line_impedance: xr.DataArray | None = None
    attenuation: xr.DataArray | None = None

    n_eff = ModeData.n_eff
    k_eff = ModeData.k_eff


@dataclass(frozen=True, eq=False)
class DiffractionData:
    """The plane waves that leave a periodic structure through a monitor, one per order.

    ``Etheta`` and ``Ephi`` are the field of each order in the plane that contains its direction
    and the normal, and across that plane. ``sim_size`` is the period along the two axes across
    the monitor (um), ``bloch_vecs`` the phase from one cell to the next along them in turns, and
    ``medium`` the medium the orders travel in.
    """

    monitor: object
    Er: xr.DataArray
    Etheta: xr.DataArray
    Ephi: xr.DataArray
    Hr: xr.DataArray
    Htheta: xr.DataArray
    Hphi: xr.DataArray
    sim_size: tuple
    bloch_vecs: tuple
    medium: object

    @property
    def index(self) -> np.ndarray:
        """Refractive index of the medium at each frequency."""
        return np.array([np.sqrt(complex(self.medium.eps_model(float(f)))).real
                         for f in self.Etheta.f.values])

    @property
    def angles(self) -> tuple[xr.DataArray, xr.DataArray]:
        """``(theta, phi)`` of every order in radians: the angle between its direction and the
        normal, and the angle about the normal counted from the first of the two other axes.
        NaN for an order that does not travel."""
        k = [(self.Etheta[f"orders_{a}"].values[:, None] + shift) * C_UM
             / (self.Etheta.f.values * self.index * period)
             for a, shift, period in zip("xy", self.bloch_vecs, self.sim_size)]
        first, second = np.broadcast_arrays(k[0][:, None, :], k[1][None, :, :])
        sine = np.hypot(first, second)
        travels = sine < 1.0
        theta = np.where(travels, np.arcsin(np.where(travels, sine, 0.0)), np.nan)
        phi = np.where(travels, np.arctan2(second, first), np.nan)
        return self.Etheta.copy(data=theta), self.Etheta.copy(data=phi)

    @property
    def amps(self) -> xr.DataArray:
        """Amplitude of every order over ``(orders_x, orders_y, f, polarization)``: ``"s"`` with
        the electric field across the plane of incidence, ``"p"`` with it in that plane. The
        absolute square is the power."""
        theta = np.nan_to_num(self.angles[0].values)
        scale = np.sqrt(self.index / (2.0 * ETA_0) / np.maximum(np.cos(theta), 1e-5))
        values = np.stack([self.Ephi.values * scale, self.Etheta.values * scale], axis=-1)
        coords = {**{d: self.Etheta[d].values for d in self.Etheta.dims},
                  "polarization": ["s", "p"]}
        return xr.DataArray(values, coords=coords, dims=(*self.Etheta.dims, "polarization"))

    @property
    def power(self) -> xr.DataArray:
        """Power in every order over ``(orders_x, orders_y, f)``."""
        return (np.abs(self.amps) ** 2).sum("polarization")


@dataclass(frozen=True, eq=False)
class SimulationData:
    """The data of all monitors of one run; ``data["name"]`` is that of the monitor ``name``."""

    simulation: object
    data: tuple
    log: str = ""
    #: The part of its largest energy that the field still had when the time of the run was up; None for a run
    #: that had decayed.
    left: float | None = None

    def __getitem__(self, name: str):
        for item in self.data:
            if item.monitor.name == name:
                return item
        raise KeyError(f"no data of a monitor named {name!r}; there is data of "
                       f"{[item.monitor.name for item in self.data]}")

    @property
    def monitor_data(self) -> dict:
        """``{monitor name: data}``."""
        return {item.monitor.name: item for item in self.data}
