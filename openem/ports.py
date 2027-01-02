# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Lumped ports: a resistive voltage source placed across the gap between two conductors.

A port is a line, a rectangle or a box that spans the gap along its ``voltage_axis``. On the grid
it becomes two terms in the update of the E component along that axis, on the port cells only:

- a resistor: a conductivity ``sigma = g H / (R A)``, where ``R`` is the port impedance, ``H`` the
  height of the gap, ``A`` the Yee dual area of the column the cell belongs to and ``g`` the
  fraction of the port conductance that column carries (the fractions add up to 1);
- on the driven port, the Norton equivalent of a voltage source ``Vs(t)`` in series with ``R``: an
  impressed current density ``J = g Vs / (R A)``.

The update on a port cell is then the lumped-element update of Piket-May, Taflove and Baron
(IEEE Trans. Microwave Theory Tech. 42, 1514, 1994), in the form the solver already has::

    eps dE/dt = curl H - sigma E - J

**Voltage and current.** With ``E_k`` the field in cell ``k`` of a column and ``dl_k`` its length,
the port voltage is ``V = -sum_c g_c sum_k E_k dl_k`` (upper conductor minus lower conductor along
the voltage axis). Summing the two terms above over the port cells gives the current the lumped
branch delivers to the structure, exactly and with no further measurement::

    I = (Vs - V) / R

In discrete time the solver averages the conduction term over a step, so at the half step
``n + 1/2`` this reads ``I = (Vs[n+1/2] - (V[n+1] + V[n]) / 2) / R``. Everything below follows
from these two lines; no magnetic-field loop integral is needed.

**Sign and frequency convention.** The transforms use ``exp(-j 2 pi f t)``, the engineering
convention of S-parameter files: an inductor is ``+j w L``. Tidy3D field data use the opposite
sign, so quantities here are the complex conjugate of what its RF tools report.

This module sees numpy only; the scene builder (``scene/build.py``) and the user-facing
``openem.rf`` call into it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openem.cpml import EPSILON_0
from openem.grid import Grid, nearest_edge_index, ravel_cells
from openem.units import UM

#: Key under ``sim.attrs`` that carries the OpenEM-specific part of a simulation.
ATTRS_KEY = "openem"

#: The key under ``attrs["openem"]`` by which a simulation asks for the conformal treatment of
#: perfect conductors whose surfaces do not follow the grid (:mod:`openem.scene.conformal`).
CONFORMAL = "conformal"

#: The key by which it asks as well for the field beside the edges of conductors with a volume
#: (:mod:`openem.scene.corners`).
CORNERS = "corners"

#: Name prefix of the Tidy3D source and monitors that ``openem.rf`` adds for a port.
NAME_PREFIX = "__openem_port_"

_E_KEYS = ("ex", "ey", "ez")


@dataclass(frozen=True)
class LumpedPort:
    """A resistive voltage source between two conductors.

    Attributes:
        name: Port name, unique within a simulation.
        center: Centre of the port, in the length unit of the simulation (um).
        size: Size of the port. The extent along ``voltage_axis`` is the gap between the two
            conductors and must be positive. Each of the other two may be zero: both zero is a
            wire, one zero is a sheet, none zero is a block.
        voltage_axis: 0, 1 or 2. The voltage is the potential of the conductor at the high end of
            this axis minus that of the conductor at the low end.
        impedance: Port resistance in ohms, also the reference impedance of the S-parameters.
        turn: Angle in degrees by which the port is turned about ``voltage_axis`` through its centre,
            from the next axis in the order x, y, z, x towards the one after it. ``size`` is that
            of the port before it is turned. For a line that runs across the axes.
    """

    name: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    voltage_axis: int
    impedance: float = 50.0
    turn: float = 0.0

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError("a port needs a non-empty name")
        if self.voltage_axis not in (0, 1, 2):
            raise ValueError(f"voltage_axis must be 0, 1 or 2, got {self.voltage_axis!r}")
        if len(self.center) != 3 or len(self.size) != 3:
            raise ValueError("center and size need three components each")
        if any(float(s) < 0 for s in self.size):
            raise ValueError(f"port '{self.name}': size must not be negative, got {self.size}")
        if not float(self.size[self.voltage_axis]) > 0:
            raise ValueError(
                f"port '{self.name}': the size along the voltage axis is the gap between the two "
                f"conductors and must be positive, got {self.size[self.voltage_axis]}")
        if not float(self.impedance) > 0 or not np.isfinite(float(self.impedance)):
            raise ValueError(
                f"port '{self.name}': impedance must be a positive number of ohms, got "
                f"{self.impedance!r}")
        if not np.isfinite(float(self.turn)):
            raise ValueError(f"port '{self.name}': turn must be a number of degrees, got {self.turn!r}")

    @property
    def across(self) -> tuple[int, int]:
        """The two axes across the voltage, in the order in which ``turn`` goes."""
        return (self.voltage_axis + 1) % 3, (self.voltage_axis + 2) % 3

    @property
    def is_turned(self) -> bool:
        """Whether the sides of the port lie across the axes: not after a right angle, nor those of a wire."""
        return float(self.turn) % 90.0 != 0.0 and any(float(self.size[d]) > 0 for d in self.across)

    @property
    def outline(self) -> np.ndarray:
        """The corners ``(4, 2)`` of the port over the axes ``across``."""
        u, v = self.across
        a, b = 0.5 * float(self.size[u]), 0.5 * float(self.size[v])
        quarters, rest = divmod(float(self.turn), 90.0)
        c, s = np.cos(np.radians(rest)), np.sin(np.radians(rest))
        turned = np.array([(-a, -b), (a, -b), (a, b), (-a, b)]) @ np.array([(c, s), (-s, c)])
        for _ in range(int(quarters) % 4):
            turned = np.stack([-turned[:, 1], turned[:, 0]], axis=1)
        return turned + [float(self.center[u]), float(self.center[v])]

    @property
    def extent(self) -> tuple[float, float, float]:
        """The size of the box along the axes that holds the port, turned as it is."""
        out = [float(s) for s in self.size]
        if self.turn:
            for d, size in zip(self.across, np.ptp(self.outline, axis=0)):
                out[d] = float(size)
        return tuple(out)

    def as_dict(self) -> dict:
        """Plain-data form, the one stored under ``sim.attrs``."""
        return {"name": self.name,
                "center": [float(v) for v in self.center],
                "size": [float(v) for v in self.size],
                "voltage_axis": int(self.voltage_axis),
                "impedance": float(self.impedance),
                **({"turn": float(self.turn)} if self.turn else {})}

    @classmethod
    def from_dict(cls, d: dict) -> "LumpedPort":
        return cls(name=str(d["name"]),
                   center=tuple(float(v) for v in d["center"]),
                   size=tuple(float(v) for v in d["size"]),
                   voltage_axis=int(d["voltage_axis"]),
                   impedance=float(d.get("impedance", 50.0)), turn=float(d.get("turn", 0.0)))


@dataclass(frozen=True)
class PortCells:
    """Where a port lands on the grid.

    The port occupies the E components along ``axis`` in the index box ``lo .. lo + n`` (exclusive),
    one column per pair of transverse indices.

    Attributes:
        axis: The voltage axis.
        lo: First index of the box on each axis.
        n: Number of entries of the box on each axis.
        frac: ``n``-shaped array with the fraction of the port conductance each cell's column
            carries. Constant along ``axis``; over one cross-section the fractions add up to 1. It
            is 0 for the columns in the corners of the box that a turned port leaves out.
        area: ``n``-shaped array with the Yee dual area of each cell's column, in m^2.
        dl: ``(n[axis],)`` cell lengths along the voltage axis, in m.
    """

    axis: int
    lo: tuple[int, int, int]
    n: tuple[int, int, int]
    frac: np.ndarray
    area: np.ndarray
    dl: np.ndarray

    @property
    def height(self) -> float:
        """Length of the gap after snapping to the grid, in m."""
        return float(self.dl.sum())

    @property
    def slices(self) -> tuple[slice, slice, slice]:
        return tuple(slice(a, a + b) for a, b in zip(self.lo, self.n))

    @property
    def taken(self) -> np.ndarray:
        """Which cells of the box belong to the port."""
        return self.frac > 0

    def indices(self) -> np.ndarray:
        """``(ncell, 3)`` indices of the cells of the port in C order of the box."""
        return (np.argwhere(self.taken) + self.lo).astype(np.int32)

    def voltage_weights(self) -> np.ndarray:
        """``n``-shaped weights ``w`` with ``V = sum(w * E)`` for E in V/m on the port cells."""
        shape = [1, 1, 1]
        shape[self.axis] = self.n[self.axis]
        return -self.frac * self.dl.reshape(shape)


def _transverse_columns(axis_obj, lo: float, hi: float, what: str) -> tuple[int, np.ndarray]:
    """Columns of one transverse axis: ``(first edge index, weights)``.

    The E component of the voltage axis sits on the primal edges of a transverse axis, and the
    dual cell of edge ``i`` reaches from the centre of cell ``i-1`` to the centre of cell ``i``.

    - Zero extent: the one nearest edge, with weight 1.
    - Finite extent: the two ends are snapped to the nearest edges, and every edge from the one to
      the other is a column, weighted by the part of its dual cell that lies inside the port (the
      whole dual cell for an inner column, the inner half for the two end columns). A port drawn
      from one grid line to another then carries the same conductance per unit width everywhere.

    On a periodic axis a port either stays clear of the upper end of the period or spans the whole
    period. It may reach up to a magnetic wall, as half of a port that a plane of symmetry cuts. It must
    stay clear of every other end of the domain, where there is no field to drive.
    """
    edges = np.asarray(axis_obj.edges, dtype=np.float64)
    n = axis_obj.n
    periodic = bool(axis_obj.is_periodic)
    below, above = axis_obj.boundary_lo == "PMCBoundary", axis_obj.boundary_hi == "PMCBoundary"
    outer = f"{what}: the port touches the outer boundary of the domain"
    if hi == lo:
        i = nearest_edge_index(edges, lo)
        if i == n and periodic:
            i = 0
        if i == n and above:
            i = n - 1                                    # the line beside the wall
        if i == n or (i == 0 and not (periodic or below)):
            raise ValueError(outer)
        return i, np.ones(1)
    i0, i1 = nearest_edge_index(edges, lo), nearest_edge_index(edges, hi)
    if i1 <= i0:
        raise ValueError(
            f"{what}: the port is narrower than one cell; give it zero size on this axis to make "
            "it a single column, or refine the grid")
    if periodic and i0 == 0 and i1 == n:
        return 0, np.asarray(axis_obj.dl_dual, dtype=np.float64).copy()
    if (i1 == n and not above) or (i0 == 0 and not (periodic or below)):
        raise ValueError(
            outer + (" (on a periodic axis it may span the whole period, or end below the last "
                     "grid line)" if periodic else ""))
    centers = np.asarray(axis_obj.centers, dtype=np.float64)
    a, b = float(edges[i0]), float(edges[i1])
    if i1 == n:
        i1, b = n - 1, float(centers[-1])                # the wall, in the middle of the last cell
    w = np.empty(i1 - i0 + 1)
    for m, i in enumerate(range(i0, i1 + 1)):
        d_lo = float(centers[i - 1]) if i > 0 else a
        w[m] = min(b, float(centers[i])) - max(a, d_lo)
    if not np.all(w > 0):
        raise ValueError(f"{what}: a port column got no width; the grid is degenerate here")
    return i0, w


def _part_inside(points: np.ndarray, lo, hi) -> float:
    """The area of the convex outline ``points`` ``(m, 2)`` inside the rectangle from ``lo`` to
    ``hi``; of two points, the length of the line between them."""
    for d in (0, 1):
        for sign, limit in ((1.0, lo[d]), (-1.0, hi[d])):
            kept = []
            inner = sign * (points[:, d] - limit)
            for k in range(len(points)):
                j = (k + 1) % len(points)
                if inner[k] >= 0:
                    kept.append(points[k])
                if (inner[k] < 0) != (inner[j] < 0):
                    t = inner[k] / (inner[k] - inner[j])
                    kept.append(points[k] + t * (points[j] - points[k]))
            if not kept:
                return 0.0
            points = np.array(kept)
    far = points[None, :] - points[:, None]
    x, y = points.T
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    length = float(np.sqrt((far ** 2).sum(axis=-1)).max())
    return area if area > 1e-9 * length ** 2 else length


def _turned_columns(grid: Grid, port: LumpedPort) -> tuple[list, np.ndarray]:
    """The columns of a port whose sides lie across the grid: the first edge index along the two
    axes ``port.across`` and the weight of every column in the box from there on.

    The weight is the part of the dual cell of a column inside the port. A block takes the columns
    with half of it or more inside, whose lines therefore lie within the port as the conductors
    it ends on do; a sheet the ones it passes through.
    """
    outline = port.outline * UM
    sides = [float(port.size[d]) for d in port.across]
    sheet = 0.0 in sides
    if sheet:
        outline = outline[[0, 2]]
    first, bounds = [], []
    for d, at in zip(port.across, outline.T):
        axis = grid.axes[d]
        centers = np.asarray(axis.centers, dtype=np.float64)
        i0, i1 = np.searchsorted(centers, [at.min(), at.max()])
        if i0 == 0 or i1 == axis.n:
            raise ValueError(f"port '{port.name}', {'xyz'[d]} axis: the port touches the outer boundary of "
                             "the domain")
        first.append(int(i0))
        bounds.append(np.stack([centers[i0 - 1:i1], centers[i0:i1 + 1]], axis=1))
    weights = np.array([[_part_inside(outline, (a[0], b[0]), (a[1], b[1])) for b in bounds[1]]
                        for a in bounds[0]])
    if sheet:
        enough = weights >= 0.1 * weights.max()
    else:
        enough = weights >= 0.5 * np.outer(*(np.diff(b, axis=1)[:, 0] for b in bounds))
    if not enough.any():
        raise ValueError(f"port '{port.name}': the port is narrower than one cell; give it zero size on that "
                         "axis to make it a sheet, or refine the grid")
    return first, np.where(enough, weights, 0.0)


def locate(grid: Grid, port: LumpedPort) -> PortCells:
    """Snap ``port`` to ``grid`` and return the cells it occupies.

    Raises:
        ValueError: the port does not fit the grid (outside the domain, less than one cell along
            the voltage axis, or more than half a cell away from a grid line where it has zero
            size).
    """
    ax = int(port.voltage_axis)
    lo_m = [(float(c) - 0.5 * float(s)) * UM for c, s in zip(port.center, port.extent)]
    hi_m = [(float(c) + 0.5 * float(s)) * UM for c, s in zip(port.center, port.extent)]
    first = [0, 0, 0]
    count = [0, 0, 0]
    weights: list[np.ndarray] = [np.ones(1)] * 3
    for d in range(3):
        axis_obj = grid.axes[d]
        what = f"port '{port.name}', {'xyz'[d]} axis"
        edges = np.asarray(axis_obj.edges, dtype=np.float64)
        if lo_m[d] < edges[0] - 1e-9 * abs(edges[-1] - edges[0]) or \
                hi_m[d] > edges[-1] + 1e-9 * abs(edges[-1] - edges[0]):
            raise ValueError(f"{what}: the port lies outside the simulation domain")
        try:
            if d == ax:
                k0, k1 = nearest_edge_index(edges, lo_m[d]), nearest_edge_index(edges, hi_m[d])
                if k1 <= k0:
                    raise ValueError(
                        f"{what}: the gap is thinner than one cell; put at least one cell "
                        "between the two conductors")
                first[d], count[d] = k0, k1 - k0
            elif not port.is_turned:
                first[d], weights[d] = _transverse_columns(axis_obj, lo_m[d], hi_m[d], what)
                count[d] = weights[d].size
        except ValueError as exc:
            if str(exc).startswith("port '"):
                raise
            raise ValueError(f"{what}: {exc}") from exc
    t1, t2 = [d for d in range(3) if d != ax]
    if port.is_turned:
        corner, w = _turned_columns(grid, port)
        for d, low, many in zip(port.across, corner, w.shape):
            first[d], count[d] = low, many
        w = np.expand_dims(w if port.across == (t1, t2) else w.T, ax)
    shape1 = [1, 1, 1]
    shape1[t1] = count[t1]
    shape2 = [1, 1, 1]
    shape2[t2] = count[t2]
    if not port.is_turned:
        w = weights[t1].reshape(shape1) * weights[t2].reshape(shape2)
    dual1, dual2 = (grid.axes[t].dl_inside[first[t]:first[t] + count[t]] for t in (t1, t2))
    area = dual1.reshape(shape1) * dual2.reshape(shape2)
    n = tuple(count)
    frac = np.broadcast_to(w / w.sum(), n).copy()
    area = np.broadcast_to(area, n).copy()
    dl = np.asarray(grid.axes[ax].dl, dtype=np.float64)[first[ax]:first[ax] + count[ax]].copy()
    return PortCells(axis=ax, lo=tuple(first), n=n, frac=frac, area=area, dl=dl)


def resistor_sigma(cells: PortCells, impedance: float) -> np.ndarray:
    """Conductivity [S/m] of each port cell for a port resistance of ``impedance`` ohms."""
    return cells.frac * cells.height / (float(impedance) * cells.area)


#: How much more than ``V^2 / R`` the resistor of a port takes, in parts of it, over ``x^2``, where ``x`` is
#: ``w R eps`` times the width of the port. The resistor is an even sheet, which an uneven field of the gap
#: drives unevenly. A coil whose two strips stand side by side, with 504 kohm at 173 MHz, read 483, 442, 358
#: and 252 kohm through ports of 300, 1000, 3000 and 10000 ohm in a gap of 15 mm and 5 mm wide: 0.12, 0.12,
#: 0.12 and 0.09 times x^2, and for a large x 0.42 in all. The fields of a resistor, without waves, give 0.13
#: there, 0.2 between two strips end to end, whatever the cells, 0.17 to 0.33 under the end of a strip over a
#: ground plane, and 0.12 between two rods. Between two plates, where the field is even, there is nothing.
UNEVEN, UNEVEN_MOST = 0.13, 0.42


def uneven_loss(width: float, eps_r: float, impedance: float, freqs) -> np.ndarray:
    """About what the resistor of a port takes beyond ``V^2 / R`` because the field of its gap is uneven, in
    parts of ``V^2 / R``, for a port that is ``width`` meters wide in the relative permittivity ``eps_r``."""
    x = 2 * np.pi * np.asarray(freqs, dtype=np.float64) * impedance * EPSILON_0 * eps_r * width
    return UNEVEN * x ** 2 / (1.0 + UNEVEN * x ** 2 / UNEVEN_MOST)


def source_coef(cells: PortCells, impedance: float) -> np.ndarray:
    """Impressed current density [A/m^2] per volt of source voltage, on each port cell."""
    return cells.frac / (float(impedance) * cells.area)


def driven_names(drive) -> tuple[str, ...]:
    """The port names behind a ``drive`` entry: none, one, or the ports driven in the same run."""
    if drive is None:
        return ()
    return (drive,) if isinstance(drive, str) else tuple(drive)


def parse_attrs(attrs: dict | None) -> tuple[list[LumpedPort], str | tuple[str, ...] | None]:
    """``(ports, drive)`` from ``sim.attrs``; ``drive`` is the name of the driven port, the names
    of the ports that are driven in the same run, or None.

    Raises:
        ValueError: duplicate port names, or a driven port that is not in the list.
    """
    spec = (attrs or {}).get(ATTRS_KEY) or {}
    raw = spec.get("ports") or []
    ports = [p if isinstance(p, LumpedPort) else LumpedPort.from_dict(p) for p in raw]
    names = [p.name for p in ports]
    if len(set(names)) != len(names):
        raise ValueError(f"port names must be unique, got {names}")
    drive = spec.get("drive")
    for name in driven_names(drive):
        if name not in names:
            raise ValueError(f"the driven port '{name}' is not among the ports {names}")
    return ports, (drive if drive is None or isinstance(drive, str) else tuple(drive))


def source_name(port_name: str) -> str:
    """Name of the Tidy3D source that stands for the excitation of a port."""
    return f"{NAME_PREFIX}{port_name}_source"


def monitor_name(port_name: str) -> str:
    """Name of the Tidy3D time monitor that records the field on the cells of a port."""
    return f"{NAME_PREFIX}{port_name}_voltage"


def check_cells(grid: Grid, port: LumpedPort, cells: PortCells, pec: dict | None,
                special: dict[str, np.ndarray]) -> None:
    """Fail closed when a port lands on cells that cannot take a lumped element.

    Args:
        pec: The PEC masks of the scene (flat cell indices per component), or None.
        special: ``{description: flat cell indices}`` of cells on the voltage component whose
            update does not go through the plain ``ca``/``cb`` coefficients (dispersive poles,
            tensor cells, modulated cells).
    """
    flat = ravel_cells(*cells.indices().T.astype(np.int64), grid.shape)
    key = _E_KEYS[cells.axis]
    if pec is not None and np.intersect1d(flat, pec[key]).size:
        hit = int(np.intersect1d(flat, pec[key]).size)
        raise ValueError(
            f"port '{port.name}': {hit} of its {flat.size} cells lie inside a perfect conductor. "
            "The port has to span the gap between two conductors, not overlap them")
    for what, idx in special.items():
        if idx is not None and np.intersect1d(flat, np.asarray(idx)).size:
            raise NotImplementedError(
                f"port '{port.name}' overlaps {what}; a lumped port is only supported in a "
                "non-dispersive, isotropic or diagonally anisotropic medium")


def terminal_report(grid: Grid, cells: PortCells, pec: dict | None) -> tuple[int, int]:
    """How many of the port columns end on a perfect conductor, at the low and at the high end.

    A column ends on a conductor when one of the four tangential E components that meet at its end
    point is masked as PEC, or when the end lies on a PEC wall of the domain. Only used for a
    warning: a port may also end on a good conductor that is not PEC.
    """
    ax = cells.axis
    walls = (grid.axes[ax].boundary_lo == "PECBoundary", grid.axes[ax].boundary_hi == "PECBoundary")
    if pec is None and not any(walls):
        return 0, 0
    if pec is None:
        pec = {key: np.empty(0, np.int64) for key in _E_KEYS}
    t1, t2 = [d for d in range(3) if d != ax]
    here = cells.indices()
    here = here[here[:, ax] == cells.lo[ax]].astype(np.int64)
    i1, i2 = here[:, t1], here[:, t2]
    counts = []
    for plane in (cells.lo[ax], cells.lo[ax] + cells.n[ax]):
        if (plane == 0 and walls[0]) or (plane == grid.shape[ax] and walls[1]):
            counts.append(int(i1.size))
            continue
        if plane >= grid.shape[ax]:
            if not grid.axes[ax].is_periodic:
                counts.append(0)
                continue
            plane = 0
        touched = np.zeros(i1.size, dtype=bool)
        for tang in (t1, t2):
            for off in (0, -1):
                idx = [None, None, None]
                idx[ax] = np.full(i1.size, plane, dtype=np.int64)
                idx[t1], idx[t2] = i1.copy(), i2.copy()
                idx[tang] = idx[tang] + off
                ok = (idx[tang] >= 0) & (idx[tang] < grid.shape[tang])
                flat = ravel_cells(idx[0][ok], idx[1][ok], idx[2][ok], grid.shape)
                touched[np.flatnonzero(ok)[np.isin(flat, pec[_E_KEYS[tang]])]] = True
        counts.append(int(touched.sum()))
    return counts[0], counts[1]


# ---------------------------------------------------------------------------------------------
# Post-processing: voltages in time -> S-parameters
# ---------------------------------------------------------------------------------------------

def _samples(x) -> np.ndarray:
    """Samples in time as double precision: real, or complex when the run held complex fields
    (a phase shift between the cells of a periodic axis)."""
    x = np.asarray(x)
    return x.astype(np.complex128) if np.iscomplexobj(x) else x.astype(np.float64)


def transform(samples: np.ndarray, times: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Discrete-time Fourier transform ``sum_n x[n] exp(-j 2 pi f t[n])`` along the last axis.

    No ``dt`` factor: only ratios of transforms taken with the same step are ever used.
    """
    x = _samples(samples)
    t = np.asarray(times, dtype=np.float64)
    f = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    out = np.empty(x.shape[:-1] + (f.size,), dtype=np.complex128)
    step = max(1, int(4_000_000 // max(t.size, 1)))
    for s in range(0, f.size, step):
        ph = np.exp(-2j * np.pi * np.outer(f[s:s + step], t))        # (nf, nt)
        out[..., s:s + step] = x @ ph.T
    return out


def half_step_average(v: np.ndarray) -> np.ndarray:
    """``(V[n+1] + V[n]) / 2`` along the last axis: the voltage the resistor sees over step ``n``,
    which is the one that belongs with the source sample at ``n + 1/2``."""
    v = _samples(v)
    return 0.5 * (v[..., 1:] + v[..., :-1])


def sampled_average_transform(v: np.ndarray, times: np.ndarray, dt: float,
                              freqs: np.ndarray) -> np.ndarray:
    """The transform of :func:`half_step_average` at the half steps, from a voltage that was
    recorded every ``m`` steps instead of every step.

    With ``V[n]`` at ``n dt``, ``n = 0 .. N-1``, and ``X = sum_n V[n] exp(-j w n dt)``, the
    transform of ``(V[n+1] + V[n]) / 2`` at the times ``(n + 1/2) dt`` is, exactly,

        cos(w dt / 2) X - exp(+j w dt / 2) V[0] / 2 - exp(-j w dt / 2) V[N-1] exp(-j w (N-1) dt) / 2

    ``X`` is the trapezoid rule for the Fourier integral of ``V`` plus half of the two end
    samples. From the samples ``W[k] = V[k m]`` the same rule with the step ``m dt`` gives

        X = m Y - (m - 1) (W[0] + W[K-1] exp(-j w (N-1) dt)) / 2,    Y = sum_k W[k] exp(-j w k m dt)

    which is exact for ``m = 1`` and, for larger ``m``, as good as the samples resolve the
    voltage: its spectrum has to end below half the sampling rate (:func:`openem.rf.attach`
    sees to that).

    Args:
        v: ``(..., K)`` samples of the voltage.
        times: ``(K,)`` their times, ``k m dt``.
        dt: The time step of the run.
        freqs: Frequencies in Hz.

    Returns:
        ``(..., nf)``, on the scale of :func:`transform` of the record of every step.
    """
    v = _samples(v)
    t = np.asarray(times, dtype=np.float64)
    w = 2.0 * np.pi * np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    m = int(round(float(t[1] - t[0]) / dt))
    last = v[..., -1:] * np.exp(-1j * w * t[-1])
    x = m * transform(v, t, freqs) - 0.5 * (m - 1) * (v[..., :1] + last)
    return (np.cos(0.5 * w * dt) * x - 0.5 * np.exp(0.5j * w * dt) * v[..., :1]
            - 0.5 * np.exp(-0.5j * w * dt) * last)


def s_column(v_bar: np.ndarray, vs_hat: np.ndarray, impedances: np.ndarray,
             driven: int) -> np.ndarray:
    """One column of the S-matrix: every port's outgoing wave over the driven port's incoming one.

    Args:
        v_bar: ``(nport, nf)`` transforms of the step-averaged port voltages
            (:func:`half_step_average`) with port ``driven`` excited and all other ports
            terminated in their own impedance.
        vs_hat: ``(nf,)`` transform of the source voltage of the driven port, at the half steps.
        impedances: ``(nport,)`` port impedances in ohms.

    Returns:
        ``(nport, nf)``: ``S[i, driven]``.
    """
    r = np.asarray(impedances, dtype=np.float64)
    num = 2.0 * np.asarray(v_bar, dtype=np.complex128)
    num[driven] = num[driven] - vs_hat
    return num * np.sqrt(r[driven] / r)[:, None] / vs_hat[None, :]


Q_CAP = 0.95


def truncation_error(v_step: np.ndarray, t_half: np.ndarray, vs_hat: np.ndarray,
                     freqs: np.ndarray, impedances: np.ndarray, driven: int, after: float,
                     part: float = 0.1, stretches: int = 5) -> float:
    """Estimate of the largest error, over ports and frequencies, in one column of the S-matrix
    that comes from ending the record before the structure has rung down.

    It is the transform of what follows the record, as :func:`ringing` foretells it: the middle one of three
    fits, of all that was recorded after the pulse, and of that without its last twentieth or its last
    eighth. Against 238 runs continued until nothing was left it is within a tenth of the error in 92 and
    within a factor of two in 148, and 0.4 to 38 times as large in all. It is too large on short lines that
    match their ports, where the signal has gone back and forth only once or twice when the run ends. Where
    it is more than 5 times the error, in 32, that is below 1.3e-3.

    A record that ends too soon after the pulse for a fit is cut into ``stretches`` pieces at its end, each
    ``part`` of the record long, and every piece is transformed on its own. In a ringing structure each piece
    is smaller than the one before by about the same factor ``q``, so the pieces that were never recorded
    add up to the last one times ``q / (1 - q)``.

    ``q`` is the slope of a straight line through the logarithms of the sizes of the pieces, where
    the size of a piece is the root sum of squares of its transform over all ports and
    frequencies. Taking it from the last two pieces at the one frequency where the last piece is
    largest, as an earlier version did, is not reliable: with several resonances ringing at once,
    what one piece adds at one frequency goes up and down as they beat, and the estimate came out
    ten times too large now and then (measured on the line-fed patch antenna, whose estimate
    jumped from 0.004 to 0.017 when the run was made longer). ``q`` is capped at :data:`Q_CAP`,
    which is also what a record that is not decaying at all gets.

    Args:
        v_step: ``(nport, nt)`` step-averaged port voltages in time (:func:`half_step_average`).
        t_half: ``(nt,)`` times of those samples.
        vs_hat: ``(nf,)`` transform of the source voltage of the driven port.
        freqs, impedances, driven: As in :func:`s_column`.
        after: When the pulse is over, in seconds.
    """
    r, t = np.asarray(impedances, dtype=np.float64), np.asarray(t_half, dtype=np.float64)
    scale = 2.0 * np.sqrt(r[driven] / r)[:, None] / np.abs(np.asarray(vs_hat))[None, :]
    v, free, found = np.atleast_2d(_samples(v_step)), _free(t, after, 1.0), []
    for cut in (t.size, t.size - free // 20, t.size - free // 8):
        try:
            rate, size = ringing(v[:, :cut], t[:cut], after, float(np.max(freqs)), part=2, share=1.0,
                                 slowest=-np.log(Q_CAP) / (part * float(t[cut - 1] - t[0])))
        except (ValueError, np.linalg.LinAlgError):
            return float(np.max(truncation_errors(v, t, freqs, scale, part, stretches)))
        missing = (later(rate, size, float(t[cut - 1]), float(t[1] - t[0]), freqs)
                   - transform(v[:, cut:], t[cut:], freqs))
        found.append(float(np.max(np.abs(missing) * scale)))
    return float(np.median(found))


def truncation_errors(v_step: np.ndarray, t_half: np.ndarray, freqs: np.ndarray, scale: np.ndarray,
                      part: float = 0.1, stretches: int = 5) -> np.ndarray:
    """``(nf,)``, :func:`truncation_error` at every frequency, for records of any kind: ``scale``, which goes
    with ``(n, nf)``, is what an error of 1 in a transform makes in an S-parameter. With one stretch the
    record is taken to decay as slowly as :data:`Q_CAP` says."""
    v_step = np.atleast_2d(_samples(v_step))
    t_half = np.asarray(t_half, dtype=np.float64)
    n = v_step.shape[-1]
    m = max(1, int(part * n))
    count = max(1, min(int(stretches), n // m))
    pieces = [np.abs(transform(v_step[:, n - (i + 1) * m:n - i * m],
                               t_half[n - (i + 1) * m:n - i * m], freqs)) * scale
              for i in range(count)][::-1]                                  # oldest first
    level = np.max(pieces[-1], axis=0)
    if not np.max(level) > 0.0:
        return np.zeros(level.shape)
    sizes = np.array([np.linalg.norm(a) for a in pieces])
    if count >= 2 and np.all(sizes > 0.0):
        q = min(float(np.exp(np.polyfit(np.arange(count), np.log(sizes), 1)[0])), Q_CAP)
    else:
        q = Q_CAP
    return level * q / (1.0 - q)


#: How many samples of the end of a record the fit of :func:`ringing` takes, and of how many ports at most.
FIT_SAMPLES, FIT_PORTS = 1200, 8


#: What is below this part of the largest value of a record is rounding in single precision, of which up to
#: 4e-7 was seen: nothing is fitted to it.
QUIET = 1e-6
#: With more than this part of the largest value left nothing is foretold either.
LOUD = 0.01
#: The most that the rounding of a run in single precision adds to the sum of a record, as a part of the
#: largest value of its spectrum. It comes from the update of the fields, step by step while the signal is
#: strong. On cables, a line between two shorts and six published models it was up to 3e-7 on the GPU, and
#: 1.5e-8 to 4e-7 on the CPU, which adds in another order.
ROUNDING = 4e-7


def ringing(v: np.ndarray, times: np.ndarray, after: float, top: float, part: int = 3,
            to_come: np.ndarray | None = None, share: float = 0.5,
            slowest: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The decaying exponentials with which the records of a run end.

    Once the pulse is over, whatever is read at a port is a sum of them, the same ones at all ports: the
    natural frequencies of the structure. The matrix pencil method (Hua and Sarkar, IEEE Trans. Acoust. Speech
    Signal Process. 38, 814, 1990) finds them in the second half of the record, or where that is long in its
    last :data:`FIT_SAMPLES` samples at five to a period of ``top``.

    Args:
        v: ``(n, K)`` records at the times ``times``, evenly spaced.
        after: When the pulse is over, in seconds.
        top: The highest frequency that rings, in Hz.
        part: The fit is for at most one exponential to this many samples.
        to_come: ``(n,)``, where it is known, what the integral of each record over all later times is, in
            volt seconds. The amplitudes then have it, with the least change to how they fit the samples.
        share: The fit looks at no more than this part of the record, 1 for all that follows the pulse.
        slowest: An exponential that does not decay is left out. With this one that grows by less than a tenth
            over the record is kept, and taken to decay at this rate, in 1/s.

    Returns:
        ``(rate, amplitude)``: after the last time ``T`` of the record it goes on as
        ``sum_q amplitude[q, :] exp(rate[q] (t - T))``, with ``rate`` in 1/s.

    Raises:
        ValueError: the record is too short to say how it goes on.
    """
    from openem.resonance import _rates

    v, t = np.atleast_2d(_samples(v)), np.asarray(times, dtype=np.float64)
    step = float(t[1] - t[0])
    free = _free(t, after, share)
    if free < 24:
        raise ValueError("the record ends too soon after the pulse")
    every = max(1, min(int(1.0 / (5.0 * top * step)), 4 * free // FIT_SAMPLES))
    count = min(free // every, FIT_SAMPLES)
    start = t.size - count * every
    thin = v[:, start:].reshape(len(v), count, every).mean(axis=2)
    if not thin.any():
        return np.zeros(0, dtype=np.complex128), np.zeros((0, len(v)), dtype=np.complex128)
    loud = np.argsort(-np.abs(thin).max(axis=1))[:FIT_PORTS]
    z = _rates(thin[loud], count // part, 1e-6)
    most = 1.0 if slowest is None else 1.1 ** (1.0 / count)
    rate = np.log(z[(np.abs(z) < most) & (np.abs(z) > 1e-9)]) / (every * step)
    # a sample is the mean over ``every`` of them; the amplitudes are those at the end of the record
    turn = np.exp(np.outer(step * every * np.arange(count), rate))
    turn = turn * np.exp(np.outer(step * np.arange(every), rate)).mean(axis=0)
    amplitude = np.linalg.lstsq(turn, thin.T.astype(np.complex128), rcond=None)[0]
    at_end = np.exp(rate * (t[-1] - t[start]))
    if to_come is not None and rate.size:
        each = at_end * 0.5 * step / np.tanh(-0.5 * step * rate)        # of each exponential from there on
        r = np.linalg.qr(turn, mode="r")
        change = np.linalg.lstsq(r, np.linalg.lstsq(r.conj().T, each.conj(), rcond=None)[0], rcond=None)[0]
        amplitude = amplitude + np.outer(change, to_come - each @ amplitude) / (each @ change)
    amplitude = amplitude * at_end[:, None]
    return np.where(rate.real < 0.0, rate, 1j * rate.imag - (slowest or 0.0)), amplitude


def _free(t: np.ndarray, after: float, share: float = 0.5) -> int:
    """How many samples at the end of a record :func:`ringing` looks at."""
    return min(t.size - int(np.searchsorted(t, after)), int(np.ceil(share * t.size)))


def later(rate: np.ndarray, amplitude: np.ndarray, last: float, dt: float, freqs: np.ndarray,
          first: int = 1) -> np.ndarray:
    """``(n, nf)`` sum of ``v(t) exp(-j w t)`` over the steps ``t = last + m dt`` from ``m = first`` on, where
    the record that ended at ``last`` goes on as :func:`ringing` says: a geometric series."""
    w = 2j * np.pi * np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    grow = (rate[:, None] - w) * dt
    return (amplitude.T @ (np.exp(first * grow) / -np.expm1(grow))) * np.exp(-w * last)


def rest(rate: np.ndarray, amplitude: np.ndarray, last: float, dt: float, freqs: np.ndarray) -> np.ndarray:
    """``(n, nf)``, what the transform of :func:`half_step_average` of a record lacks that ended at ``last``
    and goes on as :func:`ringing` says."""
    half = 1j * np.pi * np.atleast_1d(np.asarray(freqs, dtype=np.float64)) * dt
    return (np.cosh(half) * later(rate, amplitude, last, dt, freqs)
            + 0.5 * amplitude.sum(axis=0)[:, None] * np.exp(-half - 2.0 * half * last / dt))


def foretold(v: np.ndarray, times: np.ndarray, dt: float, freqs: np.ndarray, after: float,
             top: float, balanced: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """:func:`ringing` with how far it can be trusted: ``(rate, amplitude, offset, others)``.

    ``others``, ``(2, n, nf)``, is what two other fits make of :func:`rest`, less what this one makes of it:
    one with more exponentials, and one that has not seen the last twentieth of what follows the pulse. Their
    largest size is that of the largest error, at most 2.1 times too small in the 13 published
    models it was held against. At one frequency it can be far too small: 5e-6 for 9e-5 where a coplanar line
    still rings in a resonance narrower than 0.25 GHz, too weakly to be fitted. Where the record has
    fallen below :data:`QUIET` the ringing is over: no exponentials, and zeros.

    ``balanced`` says that the pulse has no part at 0 Hz. Then no record of a passive structure has one: with
    what follows, its sum is zero. What it is instead has two causes. The fit is wrong by so much, and its
    amplitudes are put right; or rounding added it while the signal was strong (:data:`ROUNDING`), and then
    ``offset``, ``(n, nf)``, takes it out of the transform, in the middle of the signal. It is divided between
    the two as the squares of how large each can be. Rounding also leaves a charge on metal that nothing
    grounds, such as the inner conductor of a line that ends in absorbers: a level that stays at the end of a
    record and has the sign of the sum is taken out from the middle of the signal on.

    Where the sum is more than both explain, something discharges so slowly that the record does not show it:
    a capacitor of 10 nF behind 50 ohm takes half a microsecond. Nothing is changed then, and ``others`` has
    the most that can be missing: the sum, or what a slow decay has that starts where the record ends. A
    slower one cannot be told from rounding, and ``offset`` is then wrong by as much as rounding can be.

    A field at the cut-off of a guide is no sum of exponentials, it falls as a power of time. The fit brings a
    straight guide of 100 mm nearer to the truth after 20 ns, and ``others`` says far too little of what is
    still wrong there, 3e-6 where the power is off by 0.018.

    Raises:
        ValueError: as :func:`ringing`, and where more than :data:`LOUD` is left."""
    v, t = np.atleast_2d(_samples(v)), np.asarray(times, dtype=np.float64)
    freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    free, last, size = _free(t, after), float(t[-1]), np.abs(v)
    left = size[:, -max(2, free // 10):].max() / size.max()
    if left > LOUD:
        raise ValueError("most of the signal is still to come")
    cut = t.size - max(1, free // 20)
    end = float(t[cut - 1])
    rows = np.append(freqs, 0.0)                                                   # the last one is the sum
    seen = sampled_average_transform(v, t, dt, rows)
    unseen = sampled_average_transform(v[:, cut - 1:], t[cut - 1:] - end, dt, rows) * np.exp(
        -2j * np.pi * rows * end)

    def fits(extra):
        """The three fits with what else has to follow, and what each makes of the rest of the record."""
        less, one, more = (None if extra is None else -dt * (x[:, -1] + extra) for x in (
            seen - unseen, seen, seen))
        found = [ringing(v, t, after, top, 3, one), ringing(v, t, after, top, 2, more),
                 ringing(v[:, :cut], t[:cut], after, top, 3, less)]
        what = [rest(*found[0], last, dt, rows), rest(*found[1], last, dt, rows),
                rest(*found[2], end, dt, rows) - unseen]
        return found[0], what[0], np.stack(what[1:]) - what[0]

    if free >= 24 and left < QUIET:
        rate, amplitude = np.zeros(0), np.zeros((0, len(v)))
        ahead, others = np.zeros(seen.shape), np.zeros((2, *seen.shape))
    else:
        (rate, amplitude), ahead, others = fits(None)
    offset = np.zeros(seen.shape, dtype=np.complex128)
    if balanced:
        wrong, unsure = (seen + ahead)[:, -1], np.abs(others[:, :, -1]).max(axis=0)
        rounded = ROUNDING * np.abs(seen).max()
        middle = float((size @ t).sum() / max(size.sum(), 1e-300))
        still = (rate.size == 0) * v[:, -max(2, free // 10):].mean(axis=1) * (last - middle) / dt
        still = np.where(np.abs(wrong - still) < np.abs(wrong), still, 0.0)
        wrong = wrong - still
        if np.all(np.abs(wrong) <= np.hypot(rounded, 4 * unsure)):
            extra = -wrong * rounded ** 2 / np.maximum(rounded ** 2 + unsure ** 2, 1e-300)
            if rate.size:
                (rate, amplitude), ahead, others = fits(extra)
            offset = extra[:, None] * np.exp(-2j * np.pi * rows * middle) - still[:, None] * np.sinc(
                rows * (last - middle)) * np.exp(-1j * np.pi * rows * (last + middle))
        else:
            level = size[:, -max(2, free // 10):].max(axis=1, keepdims=True)
            most = np.minimum(np.abs(wrong)[:, None], level / (2 * np.pi * np.maximum(rows, 1e-3) * dt))
            turned = (-1.0) ** np.arange(len(v))[:, None]        # whatever the sign of one to the next
            others = others + np.stack([most, most * turned])
    return rate, amplitude, offset[:, :-1], others[:, :, :-1]


def input_impedance(v_bar: np.ndarray, vs_hat: np.ndarray, impedance: float) -> np.ndarray:
    """Impedance the driven port sees looking into the structure, ``V / I`` with
    ``I = (Vs - V) / R``."""
    return float(impedance) * v_bar / (vs_hat - v_bar)


def z_from_s(s: np.ndarray, impedances: np.ndarray) -> np.ndarray:
    """Impedance matrix from the S-matrix, ``Z = sqrt(R) (1 + S) (1 - S)^-1 sqrt(R)``.

    ``s`` has shape ``(nf, nport, nport)``.
    """
    r = np.sqrt(np.asarray(impedances, dtype=np.float64))
    eye = np.eye(s.shape[-1])
    z = (eye + s) @ np.linalg.inv(eye - s)
    return r[None, :, None] * z * r[None, None, :]
