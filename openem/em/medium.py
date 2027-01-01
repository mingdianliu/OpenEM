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
from openem.em.base import (Component, array, component, entry, finite, flag, instance, one_of,
                            optional, positive, several, text)
from openem.em.constants import C_0, EPSILON_0, ETA_0, MU_0, PEC_VAL
from openem.em.modulation import ModulationSpec, lowest_index
from openem.em.nonlinear import NonlinearSpec
from openem.em.rotation import RotationAroundAxis
from openem.em.roughness import HammerstadSurfaceRoughness, HuraySurfaceRoughness


def band(value) -> tuple:
    """A range of frequencies (Hz), from the lower to the higher one."""
    low, high = several(finite, 2)(value)
    if not 0 <= low <= high:
        raise ValueError(f"must go from the lower to the higher frequency, not from {low} to "
                         f"{high}")
    return low, high


def per_axis(convert):
    """One value, or three of them for the axes x, y and z; three equal ones are one."""
    def convert_all(value):
        if not isinstance(value, (tuple, list, np.ndarray)):
            return convert(value)
        values = several(convert, 3)(value)
        return values[0] if values[0] == values[1] == values[2] else values
    return convert_all


def permeability_of(value):
    """What a medium takes for its permeability: a number, a dispersive medium, three of them for the axes x,
    y and z, or a :class:`openem.em.Ferrite`."""
    return value if type(value).__name__ == "Ferrite" else per_axis(number_or_resonances)(value)


def number_or_resonances(value):
    """A finite number, or a dispersive medium whose ``eps_model(f)`` stands for the quantity."""
    return instance("DispersiveMedium")(value) if isinstance(value, Component) else finite(value)


@component
class AbstractMedium(Component):
    """Any medium.

    ``frequency_range`` (Hz) is where its numbers hold: a simulation whose sources reach outside
    gives a warning. A medium that amplifies is refused unless ``allow_gain`` is set, because the
    fields in it may grow without end.

    ``permeability`` is the relative permeability and ``magnetic_conductivity`` (ohm/um) what takes
    power out of the magnetic field: ``curl E = -mu0 mu dH/dt - s H``, which at a frequency is the
    complex permeability ``mu + i s / (w mu0)``. Both are one number, or three for x, y and z. A
    permeability that depends on the frequency is given by a medium whose permittivity depends on it in
    the same way: ``permeability=Lorentz(eps_inf=1, coeffs=[(1.5, 2e9, 1e8)])`` is ``mu_inf`` and one
    resonance. That of a ferrite in a static field is a :class:`openem.em.Ferrite`.
    """

    name: str | None = entry(optional(text), None)
    frequency_range: tuple | None = entry(optional(band), None)
    allow_gain: bool = entry(flag, False)
    permeability: float | tuple = entry(permeability_of, 1.0)
    magnetic_conductivity: float | tuple = entry(per_axis(finite), 0.0)

    #: Whether the class takes a permeability at all
    takes_permeability = True

    def __post_init__(self):
        super().__post_init__()
        if not self.is_magnetic:
            return
        if not self.takes_permeability:
            raise ValueError(f"a {type(self).__name__} takes no permeability and no magnetic_conductivity")
        if self.is_gyrotropic and self.magnetic_conductivity:
            raise ValueError("a Ferrite takes no magnetic_conductivity: its loss is the line_width")
        for mu in self.axes_of("permeability"):
            if not isinstance(mu, Component) and mu <= 0:
                raise ValueError(f"{type(self).__name__}.permeability must be above 0, not {mu!r}: one below "
                                 "that depends on the frequency, such as Drude or Lorentz")
            if isinstance(mu, Component) and (mu.is_magnetic or not mu.is_spatially_uniform
                                              or mu.modulation_spec or mu.nonlinear_spec):
                raise ValueError(f"{type(self).__name__}.permeability takes a plain dispersive medium: "
                                 "uniform, linear, steady and without a permeability of its own")
        self._refuse_gain("magnetic_conductivity", min(self.axes_of("magnetic_conductivity")))

    def axes_of(self, name: str) -> tuple:
        """``permeability`` or ``magnetic_conductivity`` along x, y and z. That of a ferrite, a tensor, is
        1 here."""
        value = getattr(self, name)
        if name == "permeability" and self.is_gyrotropic:
            return (1.0,) * 3
        return value if isinstance(value, tuple) else (value,) * 3

    @property
    def is_magnetic(self) -> bool:
        """Whether its permeability differs from that of vacuum."""
        return self.permeability != 1.0 or self.magnetic_conductivity != 0.0

    @property
    def is_gyrotropic(self) -> bool:
        """Whether its permeability is the tensor of a :class:`openem.em.Ferrite`."""
        return type(self.permeability).__name__ == "Ferrite"

    @property
    def mu_inf(self) -> tuple:
        """Relative permeability along x, y and z at a frequency without end."""
        return tuple(float(getattr(mu, "eps_inf", mu)) for mu in self.axes_of("permeability"))

    def mu_diagonal(self, frequency) -> tuple:
        """Relative permeability along x, y and z at a frequency (Hz), complex; None for a frequency
        without end. Of a ferrite it is the diagonal of the tensor."""
        if self.is_gyrotropic:
            return tuple(complex(v) for v in np.diagonal(self.permeability.tensor(frequency)))
        loss = 0.0 if frequency is None else 1j / (2 * np.pi * np.asarray(frequency) * MU_0)
        out = ((mu.eps_model(frequency) if isinstance(mu, Component) else mu) + s * loss
               for mu, s in zip(self.axes_of("permeability"), self.axes_of("magnetic_conductivity")))
        return tuple(v if np.ndim(v) else complex(v) for v in out)

    def mu_largest(self, frequency: float) -> float:
        """The largest relative permeability, in size, that a wave can meet in it at a frequency (Hz)."""
        if self.is_gyrotropic:
            return float(np.max(np.abs(np.linalg.eigvals(self.permeability.tensor(frequency)))))
        return float(np.max(np.abs(self.mu_diagonal(frequency))))

    @property
    def mu_cfl(self) -> float:
        """The factor that the permeability puts on the time step, beside :attr:`n_cfl`."""
        return min(1.0, float(np.sqrt(min(self.mu_inf))))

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

    def eps_comp_on_grid(self, row: int, col: int, frequency, coords) -> np.ndarray:
        """One entry of the tensor at the points of a grid (``coords.x``, ``.y``, ``.z`` in um)."""
        return np.full([np.size(r) for r in (coords.x, coords.y, coords.z)],
                       self.eps_comp(row, col, frequency), dtype=np.complex128)

    def _refuse_gain(self, field: str, lowest: float) -> None:
        """Refuse a field that must not be negative in a medium that does not amplify."""
        if lowest < 0 and not self.allow_gain:
            raise ValueError(f"{type(self).__name__}.{field} must not be negative, but is "
                             f"{float(lowest)!r}: allow_gain=True is for a medium that amplifies")


@component
class Medium(AbstractMedium):
    """An isotropic medium with a constant permittivity and conductivity (S/um), and a
    ``nonlinear_spec`` when it responds to the strength of the field and a ``modulation_spec``
    when the permittivity swings in time."""

    permittivity: float = entry(finite, 1.0)
    conductivity: float = entry(finite, 0.0)
    nonlinear_spec: NonlinearSpec | None = entry(optional(instance("NonlinearSpec")), None)
    modulation_spec: ModulationSpec | None = entry(optional(instance("ModulationSpec")), None)

    def _check(self) -> None:
        if self.permittivity < 1:
            raise ValueError(f"{type(self).__name__}.permittivity must be at least 1, not "
                             f"{self.permittivity!r}: a medium below 1 must be a dispersive one, "
                             "such as Drude or PoleResidue")
        self._refuse_gain("conductivity", self.conductivity)
        lowest_index(self, self.permittivity)

    @property
    def n_cfl(self) -> float:
        return lowest_index(self, self.permittivity)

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
    takes the value at its own position. The surface of such a medium is staircased, unless
    ``subpixel`` is True: then the cells there are averaged with the value at their position.
    """

    permittivity: object = entry(data_over(*SPACE))
    conductivity: object = entry(optional(data_over(*SPACE)), None)
    interp_method: str = entry(one_of("nearest", "linear"), "nearest")
    subpixel: bool = entry(flag, False)

    def _check(self) -> None:
        for name, least in (("permittivity", 1),
                            ("conductivity", -np.inf if self.allow_gain else 0)):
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
        return Medium(permittivity=eps, conductivity=sigma,
                      allow_gain=self.allow_gain).eps_model(frequency)

    def eps_diagonal(self, frequency) -> tuple:
        """The value of the data with the largest magnitude, which is what a grid has to resolve."""
        values = self._eps(self.permittivity.values, None if self.conductivity is None
                           else self.conductivity.values, frequency)
        return (complex(values.flat[np.argmax(np.abs(values))]),) * 3

    def eps_comp(self, row: int, col: int, frequency):
        return self.eps_model(frequency) if row == col else 0j

    def eps_comp_on_grid(self, row: int, col: int, frequency, coords) -> np.ndarray:
        values = self.eps_on_grid(coords.x, coords.y, coords.z, frequency)
        return values if row == col else np.zeros_like(values)


@component
class PECMedium(AbstractMedium):
    """A perfect electric conductor. Its permittivity is :data:`openem.em.PEC_VAL`, a mark and not
    a number to calculate with."""

    takes_permeability = False

    def eps_model(self, frequency):
        return (np.full(np.shape(frequency), complex(PEC_VAL)) if np.ndim(frequency)
                else complex(PEC_VAL))


#: The perfect conductor, ready made
PEC = PECMedium()


@component
class PMCMedium(AbstractMedium):
    """A perfect magnetic conductor: the magnetic field inside it is zero, and none runs along its
    surface."""

    takes_permeability = False

    def eps_model(self, frequency):
        return np.ones(np.shape(frequency), dtype=complex) if np.ndim(frequency) else 1.0 + 0.0j


#: The perfect magnetic conductor, ready made
PMC = PMCMedium()


@component
class LossyMetalMedium(Medium):
    """A good conductor whose surface stands for its inside, through the impedance of the surface.

    ``conductivity`` is in S/um. ``frequency_range`` (Hz) is the band the impedance is needed in.
    ``thickness`` (um) is that of the foil which a sheet of the metal stands for; None for a
    conductor many skin depths thick. ``roughness`` raises the impedance of the surface. With
    ``penetrable`` the fields are solved inside the metal too, as in a :class:`Medium` with its
    conductivity, and neither of the two counts.
    """

    conductivity: float = entry(positive)
    frequency_range: tuple = entry(several(positive, 2))
    roughness: HammerstadSurfaceRoughness | HuraySurfaceRoughness | None = entry(
        optional(instance("HammerstadSurfaceRoughness", "HuraySurfaceRoughness")), None)
    thickness: float | None = entry(optional(positive), None)
    penetrable: bool = entry(flag, False)

    def _check(self) -> None:
        super()._check()
        if self.modulation_spec is not None:
            raise NotImplementedError("a LossyMetalMedium cannot be modulated in time")
        if not isinstance(self.permeability, float) or self.magnetic_conductivity:
            raise NotImplementedError("a LossyMetalMedium takes one number for its permeability and no "
                                      "magnetic_conductivity")
        low, high = self.frequency_range
        if low > high:
            raise ValueError("LossyMetalMedium.frequency_range must go from the lower to the "
                             f"higher frequency, not from {low} to {high}")

    def surface_impedance(self, frequency):
        """Ratio of the tangential electric to the magnetic field at the surface, in ohm:
        ``eta coth(-i k t)`` with the wave impedance ``eta`` and wave number ``k`` inside the metal,
        for a foil of thickness ``t`` with nothing behind it; ``eta`` for a thick conductor (S.
        Ramo, J. Whinnery, T. Van Duzer, Fields and Waves in Communication Electronics). A rough
        surface multiplies it."""
        mu = self.mu_diagonal(frequency)[0]
        index = np.sqrt(self.eps_model(frequency) * mu)
        eta = ETA_0 * mu / index
        k = 2 * np.pi * np.asarray(frequency) / C_0 * index
        if self.roughness is not None:
            skin = np.sqrt(1 / (np.pi * np.asarray(frequency) * MU_0 * np.real(mu) * self.conductivity))
            eta = eta * self.roughness.factor(skin)
        if self.thickness is None:
            return eta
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
        if any(m.is_magnetic for m in self.components.values()):
            raise ValueError("the permeability of an AnisotropicMedium is its own field, with a number for "
                             "each axis, and not one of its components")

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

    def eps_comp(self, row: int, col: int, frequency):
        """Of one of the three media only: another may be in its resonance at this frequency."""
        return list(self.components.values())[row].eps_diagonal(frequency)[0] if row == col else 0j


@component
class CustomAnisotropicMedium(AnisotropicMedium):
    """A medium whose principal axes are x, y and z, with one medium that varies in space for
    each. ``interp_method`` stands for that of all three where it is given."""

    xx: AbstractMedium = entry(instance("CustomMedium", "CustomDispersiveMedium"))
    yy: AbstractMedium = entry(instance("CustomMedium", "CustomDispersiveMedium"))
    zz: AbstractMedium = entry(instance("CustomMedium", "CustomDispersiveMedium"))
    interp_method: str | None = entry(optional(one_of("nearest", "linear")), None)
    subpixel: bool | None = entry(optional(flag), None)

    def _check(self) -> None:
        if self.interp_method is not None:
            for name, medium in self.components.items():
                object.__setattr__(self, name,
                                   medium.updated_copy(interp_method=self.interp_method))

    @property
    def is_spatially_uniform(self) -> bool:
        return False

    def eps_comp_on_grid(self, row: int, col: int, frequency, coords) -> np.ndarray:
        return list(self.components.values())[row].eps_comp_on_grid(row, col, frequency, coords)

    def eps_model(self, frequency):
        """Mean over the data and the three axes."""
        return sum(m.eps_model(frequency) for m in self.components.values()) / 3

    def eps_diagonal(self, frequency) -> tuple:
        """Per axis, the value of the data with the largest magnitude."""
        return tuple(m.eps_diagonal(frequency)[0] for m in self.components.values())


@component
class FullyAnisotropicMedium(AbstractMedium):
    """A medium with a full 3 x 3 tensor for its permittivity and its conductivity (S/um).

    The permittivity is symmetric, with principal values of at least 1. The symmetric part of the
    conductivity shares its principal axes; an antisymmetric part, which takes no power, describes
    a magneto-optic medium.
    """

    permittivity: np.ndarray = entry(array(2), tuple(map(tuple, np.eye(3).tolist())))
    conductivity: np.ndarray = entry(array(2), ((0.0,) * 3,) * 3)

    def _check(self) -> None:
        eps, sigma = self.permittivity, self.conductivity
        if eps.shape != (3, 3) or sigma.shape != (3, 3):
            raise ValueError("FullyAnisotropicMedium.permittivity and .conductivity must be 3 x 3")
        if np.abs(eps - eps.T).max() > 1e-12 * np.abs(eps).max():
            raise ValueError("FullyAnisotropicMedium.permittivity must be symmetric")
        if np.linalg.eigvalsh(eps)[0] < 1 - 1e-12:
            raise ValueError("FullyAnisotropicMedium.permittivity must have principal values of "
                             f"at least 1, but the lowest is {np.linalg.eigvalsh(eps)[0]!r}")
        even = (sigma + sigma.T) / 2
        if np.abs(eps @ even - even @ eps).max() > 1e-9 * np.abs(eps).max() * np.abs(even).max():
            raise ValueError("FullyAnisotropicMedium.conductivity must have the principal axes of "
                             "the permittivity")
        lowest = np.linalg.eigvalsh(even)[0]
        self._refuse_gain("conductivity", 0.0 if lowest > -1e-12 * np.abs(even).max() else lowest)

    @classmethod
    def from_diagonal(cls, xx: Medium, yy: Medium, zz: Medium, rotation: RotationAroundAxis,
                      **fields) -> "FullyAnisotropicMedium":
        """The medium with ``xx``, ``yy`` and ``zz`` along its principal axes, which are x, y and z
        turned by ``rotation``: ``R diag R^T`` with its matrix ``R``."""
        if any(type(m) is not Medium for m in (xx, yy, zz)):
            raise ValueError("FullyAnisotropicMedium.from_diagonal takes three objects of the "
                             "class Medium")
        return cls(permittivity=rotation.rotate_tensor(
                       np.diag([m.permittivity for m in (xx, yy, zz)])),
                   conductivity=rotation.rotate_tensor(
                       np.diag([m.conductivity for m in (xx, yy, zz)])), **fields)

    def _tensor(self, frequency: float | None) -> np.ndarray:
        if frequency is None:
            return self.permittivity.astype(np.complex128)
        return self.permittivity + 1j * self.conductivity / (2 * np.pi * frequency) / EPSILON_0

    def eps_model(self, frequency):
        """Mean of the three diagonal entries, which no rotation changes."""
        return Medium(permittivity=max(1.0, float(np.trace(self.permittivity)) / 3),
                      conductivity=float(np.trace(self.conductivity)) / 3,
                      allow_gain=True).eps_model(frequency)

    def eps_diagonal(self, frequency) -> tuple:
        """The principal values."""
        eps, axes = np.linalg.eigh(self.permittivity)
        sigma = np.einsum("im,ij,jm->m", axes, self.conductivity, axes)
        return tuple(Medium(permittivity=max(1.0, e), conductivity=s, allow_gain=True).eps_model(
            frequency) for e, s in zip(eps.tolist(), sigma.tolist()))

    def eps_comp(self, row: int, col: int, frequency):
        return complex(self._tensor(frequency)[row, col])
