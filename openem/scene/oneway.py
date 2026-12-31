# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""ABCBoundary, ModeABCBoundary and InternalAbsorber: planes that let waves of one wave number out
(:mod:`openem.oneway`), and the conducting frames around absorbers and sources.

The wave number is that of a plane wave in the medium at the plane, or of a guided mode. It is
taken at the central frequency of the source, or over a band, as it is on the grid: with ``k`` the
one of the wave between two nodes ``dl`` apart, the scheme passes it without reflection when

    a = Re tan(k dl / 2) / tan(omega dt / 2),    b = Im tan(k dl / 2).

``a`` is ``n dl / (c dt)`` and ``b`` is ``alpha dl / 2`` for a fine grid. Over a band, ``a`` gets a
part that grows with the frequency as the response of an oscillator without loss does."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from openem.cpml import C_0, EPSILON_0
from openem.grid import Grid, normal_axis, transverse_axes
from openem.model import OneWay
from openem.scene import guided, media, modes
from openem.scene.kinds import is_own, library, name_of
from openem.units import UM
from openem.waveform import central_frequency

if TYPE_CHECKING:
    import tidy3d as td

KINDS = ("ABCBoundary", "ModeABCBoundary")
#: Frequencies of a band at which the modes are solved for
SAMPLES = 7


def build(sim: td.Simulation, grid: Grid) -> tuple[list[OneWay], dict]:
    """``(planes, conducting cells)``: the cells per component ("ex", "ey", "ez") as flat indices,
    those of the frames and of the plates behind the absorbers."""
    planes, closed = [], {c: [] for c in range(3)}
    for axis in range(3):
        side = getattr(sim.boundary_spec, "xyz"[axis])
        for edge, way, node in ((side.minus, -1, 0), (side.plus, 1, grid.axes[axis].n)):
            if name_of(edge) in KINDS:
                if grid.axes[axis].n < 3:
                    raise ValueError(f"an {name_of(edge)} needs three cells along {'xyz'[axis]}")
                spans = [(0, grid.axes[t].n, False, False) for t in transverse_axes(axis)]
                planes.append(_plane(sim, grid, edge, axis, node, way, spans))
    for part in getattr(sim, "internal_absorbers", None) or ():
        axis, way = normal_axis(part.size), 1 if part.direction == "+" else -1
        node = _nearest(grid.axes[axis].edges, part.center[axis] * UM) + int(part.grid_shift)
        if not 0 < node - way < grid.axes[axis].n or not 0 < node + way < grid.axes[axis].n:
            raise ValueError("an InternalAbsorber must lie at least two cells inside the domain")
        spans = _spans(grid, part, axis)
        planes.append(_plane(sim, grid, part.boundary_spec, axis, node, way, spans))
        _close(grid, closed, axis, node, node + way, spans, plate=node + way)
    for src in sim.sources:
        frame = getattr(src, "frame", None)
        if frame is not None:
            axis, way = normal_axis(src.size), 1 if src.direction == "+" else -1
            node = _nearest(grid.axes[axis].edges, src.center[axis] * UM)
            _close(grid, closed, axis, node, node + way * int(frame.length), _spans(grid, src, axis))
    return planes, {"e" + "xyz"[c]: np.unique(np.concatenate(v)) for c, v in closed.items() if v}


def _nearest(edges: np.ndarray, x: float) -> int:
    return int(np.argmin(np.abs(edges - x)))


def _spans(grid: Grid, box, axis: int) -> list[tuple]:
    """Per transverse axis the first and the last node of a planar box, and whether they are inside
    the domain, where a frame has a wall."""
    out = []
    for t in transverse_axes(axis):
        edges = grid.axes[t].edges
        ends = [float(b[t]) * UM for b in box.bounds]
        nodes = [_nearest(edges, float(np.clip(x, edges[0], edges[-1]))) for x in ends]
        if nodes[1] <= nodes[0]:
            raise ValueError(f"a {name_of(box)} is narrower than a cell along {'xyz'[t]}")
        out.append((*nodes, nodes[0] > 0, nodes[1] < grid.axes[t].n))
    return out


def _close(grid: Grid, closed: dict, axis: int, first: int, last: int, spans: list,
           plate: int | None = None) -> None:
    """Make the walls around ``spans`` between two nodes of ``axis`` conduct, and the ``plate``."""
    first, last = max(min(first, last), 0), min(max(first, last), grid.axes[axis].n)
    along = (first, last + 1), (first, last)          # nodes, cells

    def add(comp: int, where: dict) -> None:
        ranges = [np.arange(*where[a]) for a in range(3)]
        ranges = [r[r < grid.axes[a].n] for a, r in enumerate(ranges)]
        cells = np.ravel_multi_index(np.meshgrid(*ranges, indexing="ij"), grid.shape)
        closed[comp].append(cells.ravel().astype(np.int64))

    for d, t in enumerate(transverse_axes(axis)):
        u, (lo, hi, *_), (j0, j1, *walls) = transverse_axes(axis)[1 - d], spans[1 - d], spans[d]
        for node, wall in zip((j0, j1), walls):
            if wall:
                add(u, {t: (node, node + 1), u: (lo, hi), axis: along[0]})
                add(axis, {t: (node, node + 1), u: (lo, hi + 1), axis: along[1]})
        if plate is not None:
            add(t, {t: (j0, j1), u: (lo, hi + 1), axis: (plate, plate + 1)})


def _plane(sim, grid: Grid, spec, axis: int, node: int, way: int, spans: list) -> OneWay:
    dl = float(grid.axes[axis].dl[node - 1 if way > 0 else node])
    comps, ranges, a, b, pole = [], [], [], [], None
    indices = None
    if name_of(spec) == "ModeABCBoundary":
        freqs, indices = _of_mode(sim, grid, spec)
        one_a, one_b, pole = _over_band(freqs, *_coefficients(indices, freqs, dl, sim.dt), sim.dt)
    else:
        freqs = np.array([central_frequency(sim.sources[0].source_time)])
    for d, t in enumerate(transverse_axes(axis)):
        where = []
        for e, (lo, hi, *walls) in enumerate(spans):
            where.append((lo, hi) if e == d else (lo + walls[0], hi if walls[1] else min(
                hi + 1, grid.axes[transverse_axes(axis)[e]].n)))
        comps.append(t)
        ranges.append(tuple(where))
        if indices is None:
            here = _index_at(sim, grid, spec, t, axis, min(node, grid.axes[axis].n - 1), where, freqs[0])
            one_a, one_b = _coefficients(here, freqs[0], dl, sim.dt)
        a.append(np.asarray(one_a, dtype=np.float64))
        b.append(np.asarray(one_b, dtype=np.float64))
    return OneWay(axis=axis, node=node, way=way, comps=tuple(comps), ranges=tuple(ranges),
                  a=tuple(a), b=tuple(b), pole=pole)


def _coefficients(index, freq, dl: float, dt: float) -> tuple:
    """``(a, b)`` for waves of the complex refractive ``index`` at ``freq``. ``index`` is that of the
    equations of the grid, in which a wave number is ``2 sin(k dl / 2) / dl``."""
    half = np.pi * np.asarray(freq) * dt
    k = 2 * np.arcsin(np.asarray(index, dtype=np.complex128) * np.sin(half) * dl / (C_0 * dt)) / dl
    t = np.tan(k * dl / 2)
    return t.real / np.tan(half), np.maximum(t.imag, 0.0)


def _index_at(sim, grid, spec, comp: int, axis: int, node: int, where: list, freq: float):
    """The refractive index at the plane, over the cells of a component."""
    if spec.permittivity is not None or spec.conductivity is not None:
        eps = 1.0 if spec.permittivity is None else float(spec.permittivity)
        sigma = float(spec.conductivity or 0.0) * media.SIGMA_T3D_TO_SI
        return np.sqrt(eps + 1j * sigma / (2 * np.pi * freq * EPSILON_0))
    cells = [slice(*w) for w in where]
    cells.insert(axis, node)
    eps = np.asarray(media.epsilon_complex(sim, "E" + "xyz"[comp], freq))[tuple(cells)]
    # in a conductor the field is zero on both sides of the cell, whatever the index
    return np.sqrt(np.where(eps.real > 0, eps, 1.0))


def _of_mode(sim, grid, spec) -> tuple[np.ndarray, np.ndarray]:
    """Frequencies and the effective index of the mode at them."""
    if name_of(spec.mode_spec) != "ModeSpec":
        raise NotImplementedError(f"a ModeABCBoundary with a {name_of(spec.mode_spec)}")
    if spec.mode_spec.angle_theta:
        raise NotImplementedError("a ModeABCBoundary takes waveguides normal to it only "
                                  "(mode_spec.angle_theta=0)")
    band = getattr(spec.freq_spec, "frequency_range", None)
    if band is not None:
        freqs = np.linspace(*band, SAMPLES)
    else:
        freqs = np.array([float(spec.freq_spec) if spec.freq_spec is not None
                          else central_frequency(sim.sources[0].source_time)])
    count = max(spec.mode_spec.num_modes, spec.mode_index + 1)
    of = spec.mode_spec.updated_copy(num_modes=count)
    if is_own(sim):
        found = guided.over_frequencies(guided.cut(sim, grid, spec.plane), of, list(freqs))
        return freqs, np.array([m.n_eff[spec.mode_index] for m in found])
    from tidy3d.plugins.mode import ModeSolver
    data = modes.cached_solve(ModeSolver(
        simulation=sim, mode_spec=of, freqs=tuple(freqs), direction="+", colocate=False,
        plane=library(sim).Box(center=spec.plane.center, size=spec.plane.size)))
    return freqs, np.asarray(data.n_complex.transpose("f", "mode_index").values)[:, spec.mode_index]


def _over_band(freqs: np.ndarray, a: np.ndarray, b: np.ndarray, dt: float) -> tuple:
    """``(a, b, pole)``: ``a`` at the frequencies as ``a0 + g / (w - w(f))`` with ``w`` the square of
    ``2 sin(omega dt / 2)``, the form that an oscillator with the time step of the grid has. The
    resonance is looked for on both sides of the band. A mode whose index falls with the frequency
    keeps the mean, for an oscillator that would give it feeds the wave."""
    if a.size == 1:
        return a[0], b[0], None
    x = (2 * np.sin(np.pi * freqs * dt)) ** 2
    best = (np.sum((a - a.mean()) ** 2), a.mean(), 0.0, 0.0)
    for w in np.concatenate([x.max() * np.geomspace(1.05, 1e3, 60), x.min() * np.linspace(0.02, 0.9, 30)]):
        if w > 1.0:                                 # 4 is where the recursion stops being stable
            continue
        (a0, g), *_ = np.linalg.lstsq(np.stack([np.ones_like(x), 1 / (w - x)], axis=1), a, rcond=None)
        left = np.sum((a0 + g / (w - x) - a) ** 2)
        if g > 0 and a0 > 0 and left < best[0]:
            best = (left, a0, w, g)
    _, a0, w, g = best
    return a0, b.mean(), (w, g) if g > 0 else None
