# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""ModeTimeMonitor: the amplitudes of the modes of a plane at every step.

With a mode ``(E0, H0)`` of unit power, at the central frequency, the amplitudes of the modes that
travel along the axis and against it are

    a+- = 1/4 int (E0* x H +- E x H0*) . dS

which is linear in the fields, so a run only needs the weights of each component on the cells of
the plane. ``E_1 H_2`` and ``E_2 H_1`` (1 and 2 the axes of the plane) each lie at the same places
of the grid, so nothing is interpolated along the plane; along the axis, both are taken linearly
between the two layers next to it."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from openem.colocate import sample_coords
from openem.cpml import C_0
from openem.flux import FLAT_AXIS_M
from openem.grid import YEE_ON_EDGE, cyclic_axes, normal_axis
from openem.model import COMPONENTS, ModeTimeMonitor
from openem.scene import guided, modes
from openem.scene.kinds import is_own, library
from openem.units import UM
from openem.waveform import central_frequency

if TYPE_CHECKING:
    import tidy3d as td


def frequency(sim: td.Simulation, mon) -> float:
    """That of the modes: the central one of the first source where the monitor names none."""
    if mon.freq_spec is not None:
        return float(mon.freq_spec)
    return central_frequency(sim.sources[0].source_time)


def _profiles(sim: td.Simulation, grid, mon, freq: float) -> tuple[dict, np.ndarray]:
    """``({component: (values (x, y, z, mode), coordinates (um))}, effective indices)`` at the
    places of the components."""
    if mon.mode_spec.angle_theta:
        raise NotImplementedError(
            f"{mon.name}: the amplitudes over time need a waveguide normal to the plane "
            "(mode_spec.angle_theta=0)")
    if is_own(sim):
        this = guided.cut(sim, grid, mon)
        found = guided.over_frequencies(this, mon.mode_spec, [freq])
        fields = guided.profiles(this, mon.mode_spec, found, [freq], "+", False)
        index = np.asarray(found[0].n_eff)
    else:
        from tidy3d.plugins.mode import ModeSolver
        found = modes.cached_solve(ModeSolver(
            simulation=sim, plane=library(sim).Box(center=mon.center, size=mon.size),
            mode_spec=mon.mode_spec, freqs=(freq,), direction="+", colocate=False))
        whole = found.symmetry_expanded_copy
        fields = {n: getattr(whole, n) for n in COMPONENTS}
        index = np.asarray(found.n_complex.isel(f=0).values)
    out = {}
    for name, a in fields.items():
        a = a.isel(f=0) if hasattr(a, "isel") else a
        out[name] = (np.asarray(a.transpose("x", "y", "z", "mode_index").values),
                     [np.asarray(a.coords[x].values, dtype=np.float64) for x in "xyz"])
    return out, index.astype(np.complex128)


def _widths(axis, on_edge: bool, low: float, high: float) -> np.ndarray:
    """The part of every cell of a component between ``low`` and ``high`` (m)."""
    if axis.is_flat:
        return np.full(axis.n, FLAT_AXIS_M)
    e = axis.edges
    if on_edge:
        ends = np.concatenate([[e[0]], axis.centers])
        starts, stops = ends[:-1], ends[1:]
    else:
        starts, stops = e[:-1], e[1:]
    return np.clip(np.minimum(stops, high) - np.maximum(starts, low), 0.0, None)


def _layers(places: np.ndarray, at: float, beta: float) -> tuple[int, np.ndarray]:
    """The two layers of a component around the plane and their weights, which bring a wave of the
    wave number ``beta`` to the plane at its full height."""
    if places.size == 1:
        return 0, np.ones(1)
    i = int(np.clip(np.searchsorted(places, at, side="right") - 1, 0, places.size - 2))
    part = float(np.clip((at - places[i]) / (places[i + 1] - places[i]), 0.0, 1.0))
    if part < 1e-9:
        return i, np.ones(1)
    share = np.array([1.0 - part, part])
    return i, share / float(np.sum(share * np.cos(beta * (places[i:i + 2] - at))))


def monitor(sim: td.Simulation, mon, grid, window: tuple[int, int, int, int]) -> ModeTimeMonitor:
    """``ModeTimeMonitor`` -> :class:`openem.model.ModeTimeMonitor`; ``window`` are the steps."""
    freq, axis = frequency(sim, mon), normal_axis(mon.size)
    t1, t2 = cyclic_axes(axis)
    found, index = _profiles(sim, grid, mon, freq)
    whole = [sample_coords(grid, (0, 0, 0), grid.shape, name) for name in COMPONENTS]
    beta = 2.0 * np.pi * freq / C_0 * index.real
    bounds = np.asarray(mon.bounds, dtype=np.float64) * UM

    # the mode at the cells of the scene, (cells of t1, cells of t2, mode)
    def on_cells(name: str) -> np.ndarray:
        values, coords = found[name]
        out = np.moveaxis(values, axis, 0)[0]              # (the lower axis, the other, mode)
        for k, a in enumerate(sorted((t1, t2))):
            at, x = whole[COMPONENTS.index(name)][a] / UM, coords[a]
            if x.size == 1:
                out = np.repeat(out, at.size, axis=k) if out.shape[k] == 1 else out
                continue
            i = np.clip(np.searchsorted(x, at, side="right") - 1, 0, x.size - 2)
            part = (at - x[i]) / (x[i + 1] - x[i])
            inside = (part > -1e-6) & (part < 1 + 1e-6)
            shape = [-1 if q == k else 1 for q in range(3)]
            part = np.clip(part, 0.0, 1.0).reshape(shape)
            out = ((1 - part) * np.take(out, i, axis=k) + part * np.take(out, i + 1, axis=k)) \
                * inside.reshape(shape)
        return out if t1 < t2 else out.swapaxes(0, 1)

    names = {"E1": f"E{'xyz'[t1]}", "E2": f"E{'xyz'[t2]}", "H1": f"H{'xyz'[t1]}", "H2": f"H{'xyz'[t2]}"}
    mode = {k: on_cells(n) for k, n in names.items()}
    area = {k: np.outer(*[_widths(grid.axes[t], YEE_ON_EDGE[names[k]][t], *bounds[:, t]) / UM
                          for t in (t1, t2)]) for k in ("E1", "E2")}
    power = 0.5 * np.real(np.sum(area["E1"][..., None] * mode["E1"] * mode["H2"].conj()
                                 - area["E2"][..., None] * mode["E2"] * mode["H1"].conj(), (0, 1)))
    unit = 1.0 / np.sqrt(np.abs(power))
    # each component with the one that it goes with in the product, and the sign of that product
    partner = {"E1": ("H2", "E1", 1.0), "E2": ("H1", "E2", -1.0),
               "H2": ("E1", "E1", 1.0), "H1": ("E2", "E2", -1.0)}
    slowed = np.cos(np.pi * freq * float(sim.dt))          # H is the mean of two half steps
    comps, origins, weights = [], [], []
    for key in ("E1", "E2", "H1", "H2"):
        other, cells, sign = partner[key]
        c = COMPONENTS.index(names[key])
        plane = 0.25 * sign * area[cells][..., None] * mode[other].conj() * unit
        if key[0] == "H":
            plane = plane / slowed
        at = float(mon.center[axis]) * UM
        layers = [_layers(whole[c][axis], at, float(b)) for b in beta]
        first, shares = layers[0][0], np.stack([w for _, w in layers])          # (mode, layers)
        used = [np.flatnonzero(np.any(area[cells] > 0, axis=1 - d)) for d in (0, 1)]
        low, high = [int(u[0]) for u in used], [int(u[-1]) + 1 for u in used]
        plane = plane[low[0]:high[0], low[1]:high[1]]
        block = np.einsum("uvm,ml->muvl", plane, shares)
        # the mode that travels against the axis has the other sign of H
        there = np.concatenate([block, -block if key[0] == "H" else block])
        order = np.argsort([t1, t2, axis]) + 1
        origin = [0, 0, 0]
        origin[t1], origin[t2], origin[axis] = low[0], low[1], first
        comps.append(c)
        origins.append(tuple(origin))
        weights.append(np.transpose(there, (0, *order)).astype(np.complex64))
    return ModeTimeMonitor(mon.name, *window, freq=freq, n_complex=index, comps=tuple(comps),
                           origins=tuple(origins), weights=tuple(weights))
