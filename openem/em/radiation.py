# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The results of the monitors that work out the field at a distance.

The components are ``xarray.DataArray`` along the radius and the two angles about the z axis, in
V/um and A/um with the time dependence ``exp(-i w t)``, on the points of the monitor and its
frequencies.
"""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass, replace

import numpy as np
import xarray as xr

from openem.cpml import ETA_0
from openem.units import C_UM

COMPONENTS = ("Er", "Etheta", "Ephi", "Hr", "Htheta", "Hphi")


def wave(medium, freqs) -> tuple[np.ndarray, np.ndarray]:
    """Wavenumber (1/um) and impedance (ohm) of a medium at each frequency, complex."""
    if getattr(medium, "is_magnetic", False):
        raise NotImplementedError("the far field in a medium with a permeability is not supported yet")
    freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    n = np.sqrt(np.array([complex(medium.eps_model(float(f))) for f in freqs]))
    return 2 * np.pi * freqs * n / C_UM, ETA_0 / n


@dataclass(frozen=True, eq=False)
class AbstractFieldProjectionData:
    """What the projections share. ``medium`` is the one the fields travel in. ``flat`` says that the
    simulation has no size along one axis. Its waves are cylinders around that axis, whose fields fall as
    ``1 / sqrt(r)``, and every power is one per um along it."""

    monitor: object
    Er: xr.DataArray
    Etheta: xr.DataArray
    Ephi: xr.DataArray
    Hr: xr.DataArray
    Htheta: xr.DataArray
    Hphi: xr.DataArray
    medium: object
    _: KW_ONLY
    flat: bool = False

    @property
    def k(self) -> np.ndarray:
        """Wavenumber in the medium at each frequency, 1/um."""
        return wave(self.medium, self.Etheta.f.values)[0]

    @property
    def eta(self) -> np.ndarray:
        """Wave impedance of the medium at each frequency, ohm."""
        return wave(self.medium, self.Etheta.f.values)[1]

    @property
    def fields_spherical(self) -> xr.Dataset:
        """All six components along r, theta and phi."""
        return xr.Dataset({name: getattr(self, name) for name in COMPONENTS})

    @property
    def fields_cartesian(self) -> xr.Dataset:
        """``Ex``, ``Ey``, ``Ez``, ``Hx``, ``Hy`` and ``Hz``."""
        _, _, theta, phi = self.monitor.observation
        st, ct, sp, cp = (f(a)[..., None] for a in (theta, phi) for f in (np.sin, np.cos))
        out = {}
        for field in "EH":
            r, t, p = (getattr(self, field + a) for a in ("r", "theta", "phi"))
            out[f"{field}x"] = r * (st * cp) + t * (ct * cp) - p * sp
            out[f"{field}y"] = r * (st * sp) + t * (ct * sp) + p * cp
            out[f"{field}z"] = r * ct - t * st
        return xr.Dataset(out)

    @property
    def power(self) -> xr.DataArray:
        """Power per area that passes every point away from the origin, W/um^2."""
        return 0.5 * (self.Etheta * np.conj(self.Hphi) - self.Ephi * np.conj(self.Htheta)).real

    @property
    def _intensity(self) -> xr.DataArray:
        """``r^2 (|Etheta|^2 + |Ephi|^2) / (2 eta)``: the power per solid angle far away, W/sr. When
        ``flat`` it has ``r`` in place of ``r^2``: the power per angle, W/rad for every um."""
        square = np.abs(self.Etheta) ** 2 + np.abs(self.Ephi) ** 2
        r = self.monitor.observation[1][..., None]
        return square * ((r if self.flat else r ** 2) / (2 * self.eta)).real

    @property
    def _all_around(self) -> float:
        """All directions together: a solid angle, or the angle around the axis when ``flat``."""
        return 2 * np.pi if self.flat else 4 * np.pi

    @property
    def radar_cross_section(self) -> xr.DataArray:
        """``4 pi`` times the power per solid angle: divided by the power per area of the wave that
        a scatterer is lit with (W/um^2) it is its radar cross section in um^2.

        When ``flat`` it is ``2 pi`` times the power per angle, and divided by the same the scattering
        width ``2 pi r |Es|^2 / |Ei|^2`` in um, which is the radar cross section per length."""
        return self._all_around * self._intensity


class _AtADistance:
    """The projections whose points all have the same distance."""

    def renormalize_fields(self, proj_distance: float):
        """The same data at another distance (um), for fields that fall as ``1 / r``, or as
        ``1 / sqrt(r)`` when ``flat``."""
        if not self.monitor.far_field_approx:
            raise NotImplementedError("fields worked out without far_field_approx do not simply "
                                      "scale with the distance: set proj_distance in the monitor")
        old = float(self.Etheta.r.values[0])
        falls = (old / proj_distance) ** (0.5 if self.flat else 1)
        factor = falls * np.exp(1j * self.k * (proj_distance - old))
        return replace(self, **{name: (getattr(self, name) * factor).assign_coords(
            r=[float(proj_distance)]) for name in COMPONENTS})


@dataclass(frozen=True, eq=False)
class FieldProjectionAngleData(_AtADistance, AbstractFieldProjectionData):
    """The field over ``(r, theta, phi, f)``."""

    def flux_from_projected_fields(self) -> xr.DataArray:
        """The power through the sphere, integrated over the angles of the monitor with straight
        lines between them, W."""
        if self.flat:
            raise NotImplementedError("the simulation has no size along one axis, so its waves do not go "
                                      "through a sphere: take a FluxMonitor around the source")
        around = self.power.integrate("phi")
        return (around * np.sin(self.Etheta.theta) * self.Etheta.r ** 2).integrate(
            "theta").isel(r=0, drop=True)


@dataclass(frozen=True, eq=False)
class FieldProjectionKSpaceData(_AtADistance, AbstractFieldProjectionData):
    """The field over ``(ux, uy, r, f)``; nan in directions in which nothing travels."""


@dataclass(frozen=True, eq=False)
class FieldProjectionCartesianData(AbstractFieldProjectionData):
    """The field over ``(x, y, z, f)``, positions counted from the origin of the projection."""

    @property
    def flux(self) -> xr.DataArray:
        """The power through the plane towards the positive ``proj_axis``, integrated over the
        positions of the monitor with straight lines between them, W."""
        fields, axis = self.fields_cartesian, self.monitor.proj_axis
        a, b = "xyz"[(axis + 1) % 3], "xyz"[(axis + 2) % 3]
        along = 0.5 * (fields[f"E{a}"] * np.conj(fields[f"H{b}"])
                       - fields[f"E{b}"] * np.conj(fields[f"H{a}"])).real
        return along.isel({"xyz"[axis]: 0}, drop=True).integrate(a).integrate(b)


@dataclass(frozen=True, eq=False)
class DirectivityData(FieldProjectionAngleData):
    """The far field of an antenna over ``(r, theta, phi, f)`` and ``flux``, the power over ``f``
    that leaves through the monitor, W.

    Polarization: ``"linear"`` splits a field into its theta and phi parts, or with a ``tilt_angle``
    (rad) into the part turned by it from theta towards phi (``co``) and the one across
    (``cross``); ``"circular"`` into right-handed waves, whose field turns like the fingers of the
    right hand when the thumb points along the wave, and left-handed ones.
    """

    flux: xr.DataArray

    @property
    def radiated_power(self) -> xr.DataArray:
        """Power radiated in all directions, W."""
        return self.flux

    @property
    def radiation_intensity(self) -> xr.DataArray:
        """Power per solid angle, W/sr, or per angle and um, W/rad/um, when ``flat``."""
        return self._intensity

    @property
    def directivity(self) -> xr.DataArray:
        """Radiation intensity over its mean over all directions."""
        return self._all_around * self.radiation_intensity / self.flux

    def calc_radiation_efficiency(self, power_in: xr.DataArray) -> xr.DataArray:
        """Radiated power over the power ``power_in`` (W, over ``f``) that the antenna is fed."""
        return self.flux / power_in

    def calc_gain(self, power_in: xr.DataArray) -> xr.DataArray:
        """The directivity times the radiation efficiency."""
        return self._all_around * self.radiation_intensity / power_in

    def _split(self, field: str, basis: str, tilt_angle: float | None) -> dict:
        t, p = getattr(self, f"{field}theta"), getattr(self, f"{field}phi")
        if field == "H" and basis == "circular":
            t, p = p, -t                       # the part that goes with the same part of E
        if basis == "circular" and tilt_angle is None:
            return {"right": (t - 1j * p) / np.sqrt(2), "left": (t + 1j * p) / np.sqrt(2)}
        if basis != "linear":
            raise ValueError("the polarization must be 'linear' or 'circular', and a tilt_angle "
                             "goes with 'linear'")
        if tilt_angle is None:
            return {"theta": t, "phi": p}
        c, s = np.cos(tilt_angle), np.sin(tilt_angle)
        return {"co": c * t + s * p, "cross": c * p - s * t}

    @property
    def fields_circular_polarization(self) -> xr.Dataset:
        """``Eleft``, ``Eright`` and the magnetic fields that belong to them, ``Hleft`` and
        ``Hright``: over the impedance ``eta`` they are the same."""
        return xr.Dataset({field + name: v for field in "EH"
                           for name, v in self._split(field, "circular", None).items()})

    def fields_linear_polarization_tilted(self, tilt_angle: float) -> xr.Dataset:
        """``Eco``, ``Ecross``, ``Hco`` and ``Hcross``."""
        return xr.Dataset({field + name: v for field in "EH"
                           for name, v in self._split(field, "linear", tilt_angle).items()})

    @property
    def left_polarization(self) -> xr.DataArray:
        """The left-handed part of the electric field."""
        return self._split("E", "circular", None)["left"]

    @property
    def right_polarization(self) -> xr.DataArray:
        """The right-handed part of the electric field."""
        return self._split("E", "circular", None)["right"]

    def _partial(self, letter: str, basis: str, tilt_angle: float | None, scale) -> xr.Dataset:
        whole = self.radiation_intensity
        square = np.abs(self.Etheta) ** 2 + np.abs(self.Ephi) ** 2
        return xr.Dataset({letter + name: whole * (np.abs(v) ** 2 / square) * scale
                           for name, v in self._split("E", basis, tilt_angle).items()})

    def partial_radiation_intensity(self, pol_basis: str = "linear",
                                    tilt_angle: float | None = None) -> xr.Dataset:
        """The radiation intensity in either polarization, ``Utheta`` and so on."""
        return self._partial("U", pol_basis, tilt_angle, 1.0)

    def partial_directivity(self, pol_basis: str = "linear", tilt_angle: float | None = None
                            ) -> xr.Dataset:
        """The directivity in either polarization, ``Dtheta`` and so on."""
        return self._partial("D", pol_basis, tilt_angle, self._all_around / self.flux)

    def calc_partial_gain(self, power_in: xr.DataArray, pol_basis: str = "linear",
                          tilt_angle: float | None = None) -> xr.Dataset:
        """The gain in either polarization, ``Gtheta`` and so on."""
        return self._partial("G", pol_basis, tilt_angle, self._all_around / power_in)

    @property
    def axial_ratio(self) -> xr.DataArray:
        """The longer axis of the ellipse that the electric field runs through over the shorter,
        1 for circular polarization; at most 1e5, which stands for a linear one."""
        circular = self._split("E", "circular", None)
        right, left = np.abs(circular["right"]), np.abs(circular["left"])
        return (right + left) / np.maximum(np.abs(right - left), 1e-5 * (right + left))
