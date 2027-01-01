# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Resistors, capacitors, inductors and networks of them, much smaller than the wavelength.

An element is a sheet between two conductors. The voltage ``V`` across its length ``l`` is a field
``V / l`` in the sheet, and the current ``Y V`` through its width ``w`` a surface current
``Y V / w``: a surface conductivity ``Y l / w``. An admittance ``Y`` that depends on the frequency
makes a sheet with poles (J. A. Pereda et al., IEEE Trans. Microw. Theory Tech. 47, 943 (1999)).
A ring between two circles has ``ln(outer / inner) / (2 pi)`` in the place of ``l / w``.

Resistances are in ohm, capacitances in farad, inductances in henry; admittances go with
``exp(-i w t)``.
"""

from __future__ import annotations

import math

import numpy as np

from openem.em.base import (Component, component, entry, finite, flag, instance, integer, not_negative,
                            one_of, optional, point, positive, several, text)
from openem.em.constants import EPSILON_0
from openem.em.dispersive import PoleResidue
from openem.em.geometry import Box, ClipOperation, Cylinder, GeometryGroup, across
from openem.em.medium import Medium
from openem.em.refinement import MeshOverrideStructure
from openem.em.sheet import PEC2D, Medium2D

#: An inductance alone would be a double pole at 0, which no sum of single poles stands for. It gets a
#: capacitance in series, so large that the two resonate at this part of its plasma frequency as a
#: sheet of 1 um, ``sqrt(l / (w L eps0))``: 2 kHz for 1 nH on a square.
SLOW = 1e-9


# --- networks --------------------------------------------------------------------------------

@component
class Network(Component):
    """What is connected between the two ends of an element, as a ratio of two polynomials in
    ``s = -i w``: the current for a voltage of 1 V."""

    def _ratio(self) -> tuple:
        """The coefficients of the two polynomials, those of the lowest order first."""
        raise NotImplementedError

    def _admittance(self, freqs) -> np.ndarray:
        s = -2j * np.pi * np.asarray(freqs, dtype=np.float64)
        over, under = (np.polynomial.polynomial.polyval(s, c) for c in self._ratio())
        return over / under

    def _sheet(self, squares: float) -> PoleResidue:
        """The sheet with this admittance times ``squares``, its length over its width."""
        over, under = _without_zeros(*self._ratio())
        under = np.concatenate([[0.0], under])     # eps - 1 is Y / (eps0 s)
        while over[0] == 0 and under[0] == 0:
            over, under = over[1:], under[1:]
        scale = squares / EPSILON_0
        if len(over) > len(under):
            raise ValueError("the admittance of a network may grow with the frequency as that of a "
                             "capacitor at most: the order of the polynomial a may be larger than "
                             "that of b by 1, not more")
        eps_inf = 1 + scale * over[-1] / under[-1] if len(over) == len(under) else 1.0
        poles = []
        if len(under) > 1 and under[0] == under[1] == 0:
            rest = under[2:]
            if rest[0] == 0:
                raise ValueError("the current of a network must not grow without end under a constant "
                                 "voltage: at least one of the first two coefficients b must differ "
                                 "from 0")
            # an inductor and the rest at low frequencies, strength / s^2 + steady / s
            strength = scale * over[0] / rest[0]
            first = [c[1] if len(c) > 1 else 0.0 for c in (over, rest)]
            steady = scale * (first[0] * rest[0] - over[0] * first[1]) / rest[0] ** 2
            slow = SLOW * math.sqrt(strength)
            poles.append((-1j * slow, (steady + 1j * strength / slow) / 2))
        roots = _roots(under)
        slope = np.polynomial.polynomial.polyder(under)
        for p in roots[roots != 0] if poles else roots:
            c = scale * complex(np.polynomial.polynomial.polyval(p, over)
                                / np.polynomial.polynomial.polyval(p, slope))
            if p.imag == 0:
                poles.append((p.real, c.real / 2))
            elif p.imag < 0:                       # its conjugate comes with it
                poles.append((complex(p), c))
        return PoleResidue(eps_inf=eps_inf, poles=poles)


def _without_zeros(*polynomials) -> list:
    """Polynomials without the leading terms that are 0."""
    out = [np.trim_zeros(np.asarray(c, dtype=np.float64), "b") for c in polynomials]
    if not all(len(c) for c in out):
        raise ValueError("a and b must each have a coefficient that is not 0")
    return out


def _roots(under: np.ndarray) -> np.ndarray:
    """The zeros of a polynomial; ValueError where a circuit with them would run away, or has two
    equal ones, which no sum of single poles stands for."""
    first = np.flatnonzero(under)[0]
    under, zeros = under[first:], np.zeros(first, dtype=complex)
    order = len(under) - 1
    if not order:
        return zeros
    unit = (under[0] / under[-1]) ** (1 / order)   # so that the coefficients are of one size
    roots = np.roots((under * unit ** np.arange(order + 1))[::-1]).astype(complex)
    for part in (roots.real, roots.imag):
        part[np.abs(part) < 1e-12 * np.abs(roots)] = 0
    if np.any(roots.real > 0):
        raise ValueError("the current of this network grows without end: a zero of the polynomial b "
                         "has a positive real part")
    apart = np.abs(roots[:, None] - roots[None])
    if np.any(apart[~np.eye(order, dtype=bool)] < 1e-3 * np.abs(roots).max()):
        raise ValueError("this network is damped critically (two of its poles are equal): change one of "
                         "its values slightly")
    return np.concatenate([zeros, unit * roots])


@component
class RLCNetwork(Network):
    """A resistor, a capacitor and an inductor, those that are given, one behind the other
    (``"series"``) or side by side (``"parallel"``)."""

    resistance: float | None = entry(optional(positive), None)
    capacitance: float | None = entry(optional(positive), None)
    inductance: float | None = entry(optional(positive), None)
    network_topology: str = entry(one_of("series", "parallel"), "series")

    def _check(self) -> None:
        if self.resistance is self.capacitance is self.inductance is None:
            raise ValueError("RLCNetwork needs a resistance, a capacitance or an inductance")

    def _ratio(self) -> tuple:
        r, c, i = self.resistance, self.capacitance, self.inductance
        if self.network_topology == "series":
            if c is None:
                return (1.0,), (r or 0.0, i or 0.0)
            return (0.0, c), (1.0, (r or 0.0) * c, (i or 0.0) * c)
        if i is None:
            return (1 / r if r else 0.0, c or 0.0), (1.0,)
        return (1.0, i / r if r else 0.0, i * (c or 0.0)), (0.0, i)


@component
class AdmittanceNetwork(Network):
    """A network with the admittance ``(a0 + a1 s + ...) / (b0 + b1 s + ...)``, ``s = -i w``. With
    more terms in ``a`` than in ``b`` the element has this admittance as well, which the sheet that
    Tidy3D 2.12 makes for it has not."""

    a: tuple = entry(several(not_negative, least=1))
    b: tuple = entry(several(not_negative, least=1))

    def _check(self) -> None:
        _without_zeros(self.a, self.b)

    def _ratio(self) -> tuple:
        return self.a, self.b


# --- elements --------------------------------------------------------------------------------

@component
class LumpedElement(Component):
    """An element between two conductors, one of :attr:`openem.em.Simulation.lumped_elements`. It
    lies over the structures.

    With an :class:`openem.em.AutoGrid`, ``num_grid_cells`` cells at least go along it (None: as
    many as there are without it), and with ``enable_snapping_points`` lines go through its plane and
    its two ends.
    """

    name: str = entry(text)
    num_grid_cells: int | None = entry(optional(integer(1)), 1)
    enable_snapping_points: bool = entry(flag, True)

    def to_structures(self, grid=None) -> list:
        """The sheets that stand for the element, on ``grid`` where one is given."""
        from openem.em.simulation import Structure
        return [Structure(geometry=g, medium=m) for g, m in self._sheets(grid)]

    def to_structure(self, grid=None):
        """The one with the voltage and current of the element."""
        return self.to_structures(grid)[-1]

    def to_geometry(self, grid=None):
        """Its shape."""
        return self.to_structure(grid).geometry

    def to_mesh_overrides(self) -> list:
        """The cells that the element asks for."""
        if self.num_grid_cells is None:
            return []
        geometry, dl = self._cells()
        return [MeshOverrideStructure(geometry=geometry, dl=dl, shadow=False, priority=-1)]

    def to_snapping_points(self) -> list:
        """The points that lines go through."""
        return self._points() if self.enable_snapping_points else []


@component
class RectangularLumpedElement(LumpedElement, Box):
    """An element on a rectangle, with the voltage along ``voltage_axis``. A rectangle without a
    width is one cell wide.

    With ``snap_perimeter_to_grid`` the ends of the rectangle are moved to the nearest grid lines and
    its sides outwards to the middle between two lines, where the current of the outermost lines
    ends: the grid then has the admittance of the element however few cells there are across it.
    """

    voltage_axis: int = entry(one_of(0, 1, 2))
    snap_perimeter_to_grid: bool = entry(flag, True)

    def _check(self) -> None:
        if self.size[self.voltage_axis] == 0 or 0 not in self.size:
            raise ValueError(f"{type(self).__name__} must be flat, and have a length along its "
                             f"voltage_axis, but its size is {self.size}")

    @property
    def normal_axis(self) -> int:
        """The axis across the sheet, the first one without a length."""
        return self.size.index(0)

    @property
    def lateral_axis(self) -> int:
        """The axis along which the current is spread."""
        return 3 - self.voltage_axis - self.normal_axis

    def _snapped(self, grid) -> Box:
        """The rectangle with its ends on grid lines and its sides between two of them."""
        low, high = (list(end) for end in self.bounds)
        lines, middles = grid.boundaries.to_list, grid.centers.to_list
        n, v, w = self.normal_axis, self.voltage_axis, self.lateral_axis
        low[n] = high[n] = _nearest(lines[n], self.center[n])
        for end, side in ((low, -1), (high, 1)):
            # halfway between two lines an end goes outwards, whichever way its last bit fell
            end[v] = _nearest(lines[v], end[v] + side * 1e-6 * np.diff(lines[v]).min())
        spare = 1e-6 * np.diff(middles[w]).min()
        low[w] = _around(middles[w], low[w] + spare)[0]
        high[w] = _around(middles[w], high[w] - spare)[1]
        if low[w] >= high[w]:
            low[w], high[w] = _around(middles[w], self.center[w])
        if low[v] == high[v]:
            raise ValueError(f"the lumped element {self.name!r} is shorter than a cell of the grid: "
                             "make the grid finer there, for example with num_grid_cells and an AutoGrid")
        return Box.from_bounds(low, high)

    def _squares(self, box: Box) -> float:
        return box.size[self.voltage_axis] / box.size[self.lateral_axis]

    def _sheet_of(self, box: Box, network: Network) -> tuple:
        flat = across(self.normal_axis)
        parts = [network._sheet(self._squares(box)) if d == self.voltage_axis else Medium() for d in flat]
        return box, Medium2D(ss=parts[0], tt=parts[1])

    def _cells(self) -> tuple:
        dl = self.size[self.voltage_axis] / self.num_grid_cells
        return Box(center=self.center, size=[v or 4 * dl for v in self.size]), (dl,) * 3

    def _points(self) -> list:
        out = [_on(self.normal_axis, self.center[self.normal_axis])]
        if self.size[self.lateral_axis] == 0:
            out.append(_on(self.lateral_axis, self.center[self.lateral_axis]))
        return out + [_on(self.voltage_axis, end[self.voltage_axis]) for end in self.bounds]


@component
class LumpedResistor(RectangularLumpedElement):
    """A resistor on a rectangle. Without ``snap_perimeter_to_grid`` it has the conductivity of the
    rectangle as it is drawn."""

    resistance: float = entry(positive)

    def _sheets(self, grid) -> list:
        box = Box(center=self.center, size=self.size)
        if grid is not None and (self.snap_perimeter_to_grid or not self.size[self.lateral_axis]):
            box = self._snapped(grid)
        return [self._sheet_of(box, RLCNetwork(resistance=self.resistance))]


@component
class LinearLumpedElement(RectangularLumpedElement):
    """A ``network`` on a rectangle: all over it (``dist_type="on"``), on one cell along the voltage
    and the whole width (``"laterally_only"``), or on a single cell (``"off"``), with perfect
    conductors from there to the two ends. The network itself always fills whole cells."""

    network: Network = entry(instance("Network"))
    dist_type: str = entry(one_of("on", "laterally_only", "off"), "on")

    def _check(self) -> None:
        super()._check()
        self.network._sheet(1.0)

    def admittance(self, freqs) -> np.ndarray:
        """Current over voltage (S) at some frequencies (Hz)."""
        return self.network._admittance(freqs)

    def impedance(self, freqs) -> np.ndarray:
        """Voltage over current (ohm) at some frequencies (Hz)."""
        return 1 / self.admittance(freqs)

    def _sheets(self, grid) -> list:
        if grid is None:
            raise ValueError("a LinearLumpedElement depends on the grid: give it")
        whole = self._snapped(grid)
        if self.dist_type == "on":
            return [self._sheet_of(whole, self.network)]
        v, w = self.voltage_axis, self.lateral_axis
        low, high = (list(end) for end in whole.bounds)
        low[v], high[v] = _around(grid.boundaries.to_list[v], self.center[v])
        if self.dist_type == "off":
            low[w], high[w] = _around(grid.centers.to_list[w], self.center[w])
        ends = (whole if self.snap_perimeter_to_grid else self).bounds
        wires = []
        for side in (0, 1):
            corners = [list(end) for end in ends]
            corners[1 - side][v] = (low, high)[side][v]
            if corners[0][v] < corners[1][v]:
                wires.append(Box.from_bounds(*corners))
        out = [(GeometryGroup(geometries=wires), PEC2D)] if wires else []
        return [*out, self._sheet_of(Box.from_bounds(low, high), self.network)]


@component
class CoaxialLumpedResistor(LumpedElement):
    """A resistor on the ring between two circles across ``normal_axis``, such as the end of a coaxial
    line."""

    resistance: float = entry(positive)
    center: tuple = entry(point, (0.0, 0.0, 0.0))
    outer_diameter: float = entry(positive)
    inner_diameter: float = entry(positive)
    normal_axis: int = entry(one_of(0, 1, 2))

    def _check(self) -> None:
        if self.inner_diameter >= self.outer_diameter:
            raise ValueError("CoaxialLumpedResistor.inner_diameter must be below outer_diameter")

    @property
    def geometry(self) -> ClipOperation:
        """The ring."""
        outer, inner = (Cylinder(center=self.center, radius=d / 2, length=0, axis=self.normal_axis)
                        for d in (self.outer_diameter, self.inner_diameter))
        return ClipOperation(operation="difference", geometry_a=outer, geometry_b=inner)

    @property
    def bounds(self) -> tuple:
        """Corners of the box around the ring."""
        return self.geometry.bounds

    def _sheets(self, grid) -> list:
        squares = math.log(self.outer_diameter / self.inner_diameter) / (2 * math.pi)
        medium = RLCNetwork(resistance=self.resistance)._sheet(squares)
        return [(self.geometry, Medium2D(ss=medium, tt=medium))]

    def _cells(self) -> tuple:
        wall = (self.outer_diameter - self.inner_diameter) / 2 / self.num_grid_cells
        size, dl = [self.outer_diameter] * 3, [wall] * 3
        size[self.normal_axis], dl[self.normal_axis] = 2 * wall, wall / 2
        return Box(center=self.center, size=size), tuple(dl)

    def _points(self) -> list:
        return [_on(self.normal_axis, self.center[self.normal_axis])]


def _on(axis: int, value: float) -> tuple:
    return tuple(finite(value) if d == axis else None for d in range(3))


def _nearest(places: np.ndarray, value: float) -> float:
    return float(places[np.argmin(np.abs(places - value))])


def _around(places: np.ndarray, value: float) -> tuple:
    """The two neighbours among ``places`` with ``value`` between them."""
    i = int(np.clip(np.searchsorted(places, value, side="right") - 1, 0, len(places) - 2))
    return float(places[i]), float(places[i + 1])
