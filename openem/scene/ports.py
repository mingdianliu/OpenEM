# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Lumped ports on the scene side: read them from ``sim.attrs`` and put them on the grid.

The ports of a simulation travel in ``sim.attrs["openem"]`` (see :mod:`openem.rf`), next to one
ordinary Tidy3D source per driven port that only names the pulse and the normalization, and one
ordinary time monitor per port that records the field on the port cells. This module turns that
into what the solver needs: conductivity on the port cells of every port, and a current source on
the cells of every driven one. The grid arithmetic lives in :mod:`openem.ports`.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from openem import ports as ports_core
from openem import waveform
from openem.grid import Grid, ravel_cells
from openem.model import PointDipole
from openem.scene._util import E_KEYS
from openem.units import UM

if TYPE_CHECKING:
    import tidy3d as td


class PortPlan(NamedTuple):
    """The ports of one simulation.

    Attributes:
        ports: Every port; all of them load the structure with their resistance.
        drive: Name of the driven port, the names of the ports driven in the same run, or None
            when the ports are only terminations.
        skip_sources: Indices into ``sim.sources`` of the sources that stand for a port's
            excitation. The regular source builder must leave them out: the current is injected
            here, on exactly the cells that carry the resistance.
    """

    ports: list
    drive: str | tuple | None
    skip_sources: frozenset


#: How far a port may be moved to stand on its conductors, in diagonals of a cell, and in which steps.
REACH, STEPS = 1.0, 12


class _Ground:
    """What the ports of a simulation stand on: its grid, and the edges of the grid that conduct."""

    def __init__(self, sim: td.Simulation):
        from openem.scene import boundaries, conformal, media

        self.grid = boundaries.build_grid(sim)
        self.margins = media.surface_margins(sim)
        self.cuts = conformal.wanted(sim)
        self.parts = conformal.conductors(sim, self.margins)

    def kind(self, at: list) -> np.ndarray:
        """The kind of conductor at points of the grid, 0 for none, asked beside them as for the fields."""
        from openem.scene import conformal

        beside = ([x + s * m for x, s, m in zip(at, signs, self.margins)] for signs in conformal.BESIDE)
        return np.max([conformal._kind_at(self.parts, *points) for points in beside], axis=0)

    def columns(self, port) -> tuple[int, int]:
        """How many columns of cells ``port`` has, and how many of them end on a conductor at both ends: on
        one of the four edges of the grid that meet there, as in :func:`openem.ports.terminal_report`. With
        the conformal treatment an edge that leaves its conductor is cut, and no end for a port."""
        from openem.scene import conformal

        grid, on = self.grid, ports_core.locate(self.grid, port)
        ax, (u, v) = on.axis, port.across
        at = on.indices()
        at = at[at[:, ax] == on.lo[ax]]
        good = np.ones(len(at), dtype=bool)
        for plane, wall in ((on.lo[ax], grid.axes[ax].boundary_lo),
                            (on.lo[ax] + on.n[ax], grid.axes[ax].boundary_hi)):
            if plane in (0, grid.shape[ax]) and wall == "PECBoundary":
                continue
            found = np.zeros(len(at), dtype=bool)
            for along, other in ((u, v), (v, u)):
                for back in (0, 1):
                    i = at[:, along] - back
                    within = i >= 0
                    i = np.maximum(i, 0)
                    here = [None] * 3
                    here[ax] = np.full(len(at), grid.axes[ax].edges[plane] / UM)
                    here[other] = grid.axes[other].edges[at[:, other]] / UM
                    low, high = grid.axes[along].edges[i] / UM, grid.axes[along].edges[i + 1] / UM
                    here[along] = 0.5 * (low + high)
                    held = self.kind(here)
                    ok = held > 0
                    if self.cuts and np.any(solid := held == conformal.SOLID):
                        for end in (low, high):
                            here[along] = end
                            ok &= ~solid | (self.kind(here) > 0)
                    found |= ok & within
            good &= found
        return len(good), int(good.sum())


def standing(sim: td.Simulation, ports: list) -> list:
    """For every port of ``ports`` how many columns of cells it has and how many of them end on conductors."""
    ground = _Ground(sim) if ports else None
    return [ground.columns(port) for port in ports]


def seated(sim: td.Simulation, ports: list) -> list:
    """The ports, each where all of its columns of cells end on its conductors, if that is no more than a cell
    away.

    The edge of a conductor that lies across the axes runs in steps, and of a port on that edge some columns
    stand beyond them, in the air. They take no part in the current, but count in the voltage and in the
    resistance, which then takes more power than the voltage and the current of the port tell. So such a port
    moves by the least that brings all columns onto the conductors: along its normal, or along both its sides
    if it has a thickness. A port that stands already, or hangs in the air as a whole, or finds no such place,
    is returned as it is."""
    ground, out = None, []
    for port in ports:
        if isinstance(port, ports_core.LumpedPort):
            ground = ground or _Ground(sim)
            port = _moved(ground, port)
        out.append(port)
    return out


def _moved(ground: _Ground, port):
    """``port``, or its copy at the nearest place where all of its columns end on conductors."""
    grid, (u, v) = ground.grid, port.across
    many, good = ground.columns(port)
    if good in (0, many):
        return port
    near = [int(np.clip(np.searchsorted(grid.axes[d].centers, port.center[d] * UM), 0, grid.axes[d].n - 1))
            for d in (u, v)]
    cell = float(np.hypot(*(grid.axes[d].dl[i] for d, i in zip((u, v), near)))) / UM
    c, s = np.cos(np.radians(port.turn)), np.sin(np.radians(port.turn))
    ways = [way for way, side in (((c, s), port.size[v]), ((-s, c), port.size[u])) if float(side) > 0]
    for n in range(1, STEPS + 1):
        for shift in (REACH * cell * n / STEPS, -REACH * cell * n / STEPS):
            for way in ways:
                center = [float(x) for x in port.center]
                center[u], center[v] = center[u] + shift * way[0], center[v] + shift * way[1]
                there = dataclasses.replace(port, center=tuple(center))
                try:
                    many, good = ground.columns(there)
                except (ValueError, IndexError):             # beyond the domain
                    continue
                if good == many:
                    return there
    return port


def plan(sim: td.Simulation) -> PortPlan | None:
    """The :class:`PortPlan` of ``sim``, or None when it has no ports.

    Raises:
        ValueError: the port entries and the port sources of the simulation do not match.
        NotImplementedError: a port beside a symmetry plane.
    """
    ports, drive = ports_core.parse_attrs(getattr(sim, "attrs", None))
    skip = frozenset(i for i, s in enumerate(sim.sources)
                     if str(getattr(s, "name", None) or "").startswith(ports_core.NAME_PREFIX))
    if not ports:
        if skip:
            raise ValueError(
                "the simulation contains a port source but no ports under sim.attrs; build port "
                "simulations with openem.rf.attach")
        return None
    names = {str(getattr(sim.sources[i], "name", "")) for i in skip}
    want = {ports_core.source_name(name) for name in ports_core.driven_names(drive)}
    if names != want:
        raise ValueError(
            f"port sources {sorted(names)} do not match the driven port {drive!r}; build port "
            "simulations with openem.rf.attach")
    _check_symmetry(sim, ports)
    return PortPlan(ports, drive, skip)


def _check_symmetry(sim, ports) -> None:
    """Every port has to be its own mirror image at every symmetry plane, voltage included: the
    whole domain is solved, and a port on one side only would break the symmetry."""
    from openem.scene.sources import reflection_sign
    for d, sym in enumerate(sim.symmetry):
        if not int(sym):
            continue
        for port in ports:
            off = abs(float(port.center[d]) - float(sim.center[d]))
            if off > 1e-6 * max(float(port.size[d]), float(sim.size[d])):
                raise NotImplementedError(
                    f"port '{port.name}' lies beside the symmetry plane across {'xyz'[d]}: only "
                    "ports with their middle on the plane are supported. Run without the symmetry")
            if port.is_turned and d != int(port.voltage_axis):
                raise NotImplementedError(
                    f"port '{port.name}' is turned, and so not its own image in the symmetry plane across "
                    f"{'xyz'[d]}. Run without the symmetry")
            if reflection_sign(int(port.voltage_axis), d, int(sym)) < 0:
                raise ValueError(
                    f"port '{port.name}' has its voltage along {'xyz'[int(port.voltage_axis)]}, which the "
                    f"symmetry {int(sym)} across {'xyz'[d]} makes zero on its plane")


def cells(grid: Grid, the_plan: PortPlan) -> dict[int, np.ndarray]:
    """``{component index: flat cell indices}`` of the cells the ports of a plan stand on."""
    out: dict[int, list] = {}
    for port in the_plan.ports:
        on = ports_core.locate(grid, port)
        out.setdefault(on.axis, []).append(
            ravel_cells(*on.indices().T.astype(np.int64), grid.shape))
    return {ax: np.concatenate(parts) for ax, parts in out.items()}


def _special_cells(mats, comp: int) -> dict[str, np.ndarray]:
    """Flat indices of the cells on component ``comp`` whose E update is not the plain
    ``ca``/``cb`` form, keyed by a description for the error message. That of a dispersive medium is: its
    poles add a current to the curl, and the resistor of a port is a conductivity beside them."""
    out: dict[str, np.ndarray] = {}
    for what, table in (("an interface cell of a dispersive medium", mats.disp_mix),
                        ("a time-varying medium", mats.mod),
                        ("a fully anisotropic medium", mats.tensor)):
        if table is None:
            continue
        cell = np.asarray(table.cell)
        tcomp = np.asarray(table.comp)
        out[what] = cell[tcomp == comp] if tcomp.shape == cell.shape else cell
    return out


def apply(sim: td.Simulation, grid: Grid, mats, sigma: dict, the_plan: PortPlan,
          verbose: bool = True) -> tuple[dict, list[PointDipole]]:
    """Put the ports on the grid.

    Returns:
        ``(sigma, dipoles)``: the conductivity arrays with the port resistors added (allocated
        here when the scene was lossless), and the current source of every driven port, in the
        order of the ports.

    Raises:
        ValueError / NotImplementedError: a port that does not fit the grid or lands on cells
            that cannot take a lumped element (see :func:`openem.ports.check_cells`).
    """
    # a component without loss has no table: a medium may conduct along one axis only
    sigma = {k: np.zeros(grid.shape, dtype=np.float64) if sigma[k] is None
             else np.array(sigma[k], dtype=np.float64, copy=True) for k in E_KEYS}
    dipoles: list[PointDipole] = []
    taken: dict[int, np.ndarray] = {0: np.empty(0, np.int64), 1: np.empty(0, np.int64),
                                    2: np.empty(0, np.int64)}
    driven_ports = ports_core.driven_names(the_plan.drive)
    for port in the_plan.ports:
        cells = ports_core.locate(grid, port)
        ax = cells.axis
        ports_core.check_cells(grid, port, cells, mats.pec, _special_cells(mats, ax))
        flat = ravel_cells(*cells.indices().T.astype(np.int64), grid.shape)
        if np.intersect1d(flat, taken[ax]).size:
            raise ValueError(f"port '{port.name}' overlaps another port")
        taken[ax] = np.concatenate([taken[ax], flat])
        sigma[E_KEYS[ax]][cells.slices] += ports_core.resistor_sigma(cells, port.impedance)
        driven = port.name in driven_ports
        if driven:
            src = next(s for s in sim.sources
                       if getattr(s, "name", None) == ports_core.source_name(port.name))
            # The source voltage of a port is the real pulse (openem.rf takes its transform as
            # such). A run with complex fields (a phase shift between cells) injects the complex
            # samples of a waveform, so those are made the real pulse too.
            pulse = waveform.sample(src.source_time, sim.dt, sim.num_time_steps)
            pulse = dataclasses.replace(
                pulse, amp_int_complex=pulse.amp_int.astype(np.complex128),
                amp_half_complex=pulse.amp_half.astype(np.complex128))
            dipoles.append(PointDipole(
                component=ax,
                indices=cells.indices(),
                coef=ports_core.source_coef(cells, port.impedance)[cells.taken],
                waveform=pulse))
        if verbose:
            lo_hit, hi_hit = ports_core.terminal_report(grid, cells, mats.pec)
            ncol = len(cells.indices()) // cells.n[ax]
            want = float(port.size[ax])
            got = cells.height / 1e-6
            note = "" if abs(got - want) <= 1e-6 * max(abs(want), 1.0) else \
                f" (snapped from {want:g})"
            ends = ""
            if mats.pec is not None or lo_hit or hi_hit:
                ends = f", ends on PEC at {lo_hit}/{ncol} and {hi_hit}/{ncol} columns"
                if lo_hit == 0 or hi_hit == 0:
                    ends += " -- check that the port touches both conductors"
            print(f"[openem] port '{port.name}': E{'xyz'[ax]}, {cells.n[0]}x{cells.n[1]}x"
                  f"{cells.n[2]} cells, gap {got:g} um{note}, {float(port.impedance):g} ohm"
                  f"{', driven' if driven else ''}{ends}")
    return sigma, dipoles
