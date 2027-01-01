# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""ABCBoundary, ModeABCBoundary and InternalAbsorber: planes that let waves of one wave number out
(:mod:`openem.oneway`), and the conducting frames around absorbers and sources.

The wave number is that of a plane wave in the medium at the plane, or of a guided mode. It is
taken at the central frequency of the source, or over a band, as it is on the grid: with ``k`` the
one of the wave between two nodes ``dl`` apart, the scheme passes it without reflection when

    a = Re tan(k dl / 2) / tan(omega dt / 2),    b = Im tan(k dl / 2).

``a`` is ``n dl / (c dt)`` and ``b`` is ``alpha dl / 2`` for a fine grid. Over a band, ``a`` gets a
part that grows with the frequency as the response of an oscillator without loss does.

**Guides whose walls are not the same all along.** The plane joins E on both sides of one layer of
cells. Where no E lies along the normal in that layer, the H between them makes this an impedance,

    (E + E in front) / 2 = Z H,    Z = mu0 dl / (a dt),

which only takes power, from any wave. An E along the normal adds the capacity of the layer, and the
plane gives power to waves below their cut-off that have one. In a guide that is the same all along
nothing comes of it. Where the conductors change along it, such waves come back from there and the
fields can grow, with any time step: fast where the walls next to the plane differ from layer to layer,
as round ones made of triangles do, more slowly the further away it is. There the plane is made one
that gives no power:

- this E is left out of the one layer, if the mode that leaves has none itself (:data:`ALONG`);
- over a band, ``a`` comes from oscillators with loss, chosen so that ``a + b / s + sum g P(s)``, the
  admittance of the plane, has no negative real part at any frequency (:func:`_passive`).

This is exact where the conductors cut the edges on both sides of the layer alike. Where they do not,
it rests on runs: 16 round tubes with uneven walls, 60,000 steps each, at one frequency and over a band.
None grew; 7 and 6 of them did before.

In a straight round tube of 20 cells across, whose plane needs no repair, TE11 comes back 53, 59, 74 and 68 dB
weaker at 1.05, 1.1, 1.2 and 1.5 times its cut-off, and 50, 54, 62 and 59 dB weaker with the repair. What the
repair adds is 62 dB below the wave at each of the four, 74 dB with cells of half the size: it does not grow
towards the cut-off.

**A plane that is wider than its guide.** The corners of a square around a round tube reach past a thin wall
into the open, where the plane would act on the field outside. So conductors may divide the plane of an
InternalAbsorber into parts, and it keeps those in which the mode has power: a share above :data:`POWER` of
its ``|E|^2``. The others are closed with metal, as the plate one cell behind is, if they reach the rim of the
plane (one that does not is a hollow in the walls and stays as it is). The repair above stays in the parts
that are kept as well. Two cables with a common mode keep both, and around a guide without walls there is one
part. A wall about one cell thick may not be seen as closed on the grid: the plane is then one part too."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage
from scipy.interpolate import CubicSpline
from scipy.optimize import nnls

from openem.cpml import C_0, EPSILON_0
from openem.grid import Grid, normal_axis, transverse_axes
from openem.model import OneWay
from openem.scene import guided, media, modes
from openem.scene.kinds import is_own, library, name_of
from openem.scene.unread import note
from openem.units import UM
from openem.waveform import central_frequency

if TYPE_CHECKING:
    import tidy3d as td

    from openem.model import Conformal

KINDS = ("ABCBoundary", "ModeABCBoundary")
#: Frequencies of a band at which the modes are solved for
SAMPLES = 7
#: The share of |E|^2 along the guide below which a mode counts as one without. About as much of the
#: amplitude comes back from a plane that leaves it out: measured on cables, microstrips and a strip of
#: silicon. Cells that conductors cut give a TE mode up to 4e-4 of it.
ALONG = 1e-2
#: The share of |E|^2 across the guide below which a part of the plane has no power of the mode
POWER = 1e-6
#: How far the parts of an edge or a face outside conductors may differ from layer to layer
SAME = 1e-3


def build(sim: td.Simulation, grid: Grid, pec: dict | None = None,
          cut: Conformal | None = None) -> tuple[list[OneWay], dict]:
    """``(planes, conducting cells)``: the cells per component ("ex", "ey", "ez") as flat indices,
    those of the frames and of the plates behind the absorbers. The conductors of the simulation are in
    ``pec``, cells of the same form, and in ``cut``."""
    planes, closed = [], {c: [] for c in range(3)}

    def add(spec, axis: int, node: int, way: int, spans: list, apart: np.ndarray) -> None:
        # what leaves through a whole side of the domain with one index need not be a guided wave
        guide = name_of(spec) == "ModeABCBoundary" or 0 < node < grid.axes[axis].n
        plane, passive = _plane(sim, grid, spec, axis, node, way, spans, guide and _uneven(
            grid, axis, node, way, spans, pec, cut))
        planes.append(plane)
        if passive:
            ahead = {axis: []}
            _conduct(grid, ahead, axis, {axis: (min(node, node - way), max(node, node - way)), **{
                t: (lo, hi + 1) for t, (lo, hi, *_) in zip(transverse_axes(axis), spans)}})
            closed[axis].append(np.setdiff1d(ahead[axis][0], apart))

    for axis in range(3):
        side = getattr(sim.boundary_spec, "xyz"[axis])
        for edge, way, node in ((side.minus, -1, 0), (side.plus, 1, grid.axes[axis].n)):
            if name_of(edge) in KINDS:
                if grid.axes[axis].n < 3:
                    raise ValueError(f"an {name_of(edge)} needs three cells along {'xyz'[axis]}")
                spans = [(0, grid.axes[t].n, False, False) for t in transverse_axes(axis)]
                add(edge, axis, node, way, spans, np.zeros(0, np.int64))
    for part in getattr(sim, "internal_absorbers", None) or ():
        axis, way = normal_axis(part.size), 1 if part.direction == "+" else -1
        node = _nearest(grid.axes[axis].edges, part.center[axis] * UM) + int(part.grid_shift)
        if not 0 < node - way < grid.axes[axis].n or not 0 < node + way < grid.axes[axis].n:
            raise ValueError("an InternalAbsorber must lie at least two cells inside the domain")
        spans = _spans(grid, part, axis)
        idle = {} if name_of(part.boundary_spec) != "ModeABCBoundary" else _without_power(
            sim, grid, part.boundary_spec, axis, node, way, spans, pec)
        add(part.boundary_spec, axis, node, way, spans, idle.pop(axis, np.zeros(0, np.int64)))
        _close(grid, closed, axis, node, node + way, spans, plate=node + way)
        for c, cells in idle.items():
            closed[c].append(cells)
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


def _conduct(grid: Grid, closed: dict, comp: int, where: dict) -> None:
    """Add the cells of a component within ``where``, first and end along each axis."""
    ranges = [np.arange(*where[a]) for a in range(3)]
    ranges = [r[r < grid.axes[a].n] for a, r in enumerate(ranges)]
    cells = np.ravel_multi_index(np.meshgrid(*ranges, indexing="ij"), grid.shape)
    closed[comp].append(cells.ravel().astype(np.int64))


def _close(grid: Grid, closed: dict, axis: int, first: int, last: int, spans: list,
           plate: int | None = None) -> None:
    """Make the walls around ``spans`` between two nodes of ``axis`` conduct, and the ``plate``."""
    first, last = max(min(first, last), 0), min(max(first, last), grid.axes[axis].n)
    along = (first, last + 1), (first, last)          # nodes, cells

    for d, t in enumerate(transverse_axes(axis)):
        u, (lo, hi, *_), (j0, j1, *walls) = transverse_axes(axis)[1 - d], spans[1 - d], spans[d]
        for node, wall in zip((j0, j1), walls):
            if wall:
                _conduct(grid, closed, u, {t: (node, node + 1), u: (lo, hi), axis: along[0]})
                _conduct(grid, closed, axis, {t: (node, node + 1), u: (lo, hi + 1), axis: along[1]})
        if plate is not None:
            _conduct(grid, closed, t, {t: (j0, j1), u: (lo, hi + 1), axis: (plate, plate + 1)})


def _without_power(sim, grid: Grid, spec, axis: int, node: int, way: int, spans: list, pec) -> dict:
    """The parts of a plane that reach its rim and have no power of the mode that leaves, as ``{component:
    cells}``: the edges in the plane that no conductor fills, and those along ``axis`` in front of them."""
    across = transverse_axes(axis)
    first, size = [lo for lo, *_ in spans], [hi - lo for lo, hi, *_ in spans]
    # faces of the grid at the odd places and the edges between them at an odd and an even one
    opened = np.zeros([2 * n + 1 for n in size], dtype=bool)
    opened[1::2, 1::2] = True
    places = {c: (slice(1 - d, None, 2), slice(d, None, 2)) for d, c in enumerate(across)}
    for c, place in places.items():
        free = np.ones(grid.shape, dtype=bool)
        free.ravel()[(pec or {}).get("e" + "xyz"[c], np.zeros(0, np.int64))] = False
        free = np.take(free, node, axis)[tuple(slice(lo, lo + n + 1) for lo, n in zip(first, size))]
        shape = opened[place].shape
        opened[place] = np.pad(free, [(0, max(n - m, 0)) for n, m in zip(shape, free.shape)])[
            :shape[0], :shape[1]]
    parts, count = ndimage.label(opened)
    rim = [line for side, (_, _, *walls) in zip((parts, parts.T), spans)
           for line, wall in zip((side[0], side[-1]), walls) if wall]
    at_the_rim = np.setdiff1d(np.concatenate([*rim, [0]]), [0])
    if count < 2 or not at_the_rim.size:
        return {}
    power = _power_of(sim, grid, spec, axis, first, {c: parts[p] for c, p in places.items()}, count)
    idle = [n for n in at_the_rim if power[n] < POWER]
    apart = np.isin(parts, idle)
    # a node is in a part if an edge that ends there is, and in none of these if it is in another part as well
    ends = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=bool)
    nodes = ndimage.binary_dilation(apart, ends) & ~ndimage.binary_dilation((parts > 0) & ~apart, ends)
    out = {}
    for c, here, layer in [(c, apart[p], node) for c, p in places.items()] + [
            (axis, nodes[::2, ::2], min(node, node - way))]:
        at = np.insert(np.argwhere(here) + first, axis, layer, axis=1)
        out[c] = np.ravel_multi_index(tuple(at[np.all(at < grid.shape, axis=1)].T), grid.shape)
    return out


def _power_of(sim, grid: Grid, spec, axis: int, first: list, parts: dict, count: int) -> np.ndarray:
    """The share of ``|E|^2`` across the guide that the mode which leaves has in every part, the largest in
    the band. ``parts``: by component, the number of the part of every edge from the node ``first`` on."""
    freqs, of = _asked(sim, spec)
    this = guided.cut(sim, grid, spec.plane)
    s = this.section
    from_node = dict(zip(s.axes, (lo for lo, _ in s.whole)))
    out = np.zeros((freqs.size, count + 1))
    for row, mode in zip(out, guided.over_frequencies(this, of, list(freqs))):
        cells = dict(zip(s.axes, (np.diff(x) for x in (mode.u, mode.v))))
        lines = {a: 0.5 * (d + np.concatenate([d[:1], d[:-1]])) for a, d in cells.items()}
        for d, c in enumerate(s.axes):
            field = np.abs(mode.E[d, ..., spec.mode_index]) ** 2 * np.outer(
                *(cells[a] if a == c else lines[a] for a in s.axes))
            field = field if s.axes[0] < s.axes[1] else field.T
            places = [np.arange(n) + from_node[a] - lo
                      for a, lo, n in zip(transverse_axes(axis), first, field.shape)]
            inside = [(at >= 0) & (at < n) for at, n in zip(places, parts[c].shape)]
            here = parts[c][np.ix_(*(at[k] for at, k in zip(places, inside)))]
            row += np.bincount(here.ravel(), field[np.ix_(*inside)].ravel(), count + 1)
        row /= max(row.sum(), np.finfo(float).tiny)
    return out.max(axis=0)


def _uneven(grid: Grid, axis: int, node: int, way: int, spans: list, pec, cut) -> bool:
    """Whether the conductors in front of a plane, as far as it reaches across, are anything else than the
    same in every layer of cells up to the end of the domain."""
    across, n = transverse_axes(axis), grid.axes[axis].n
    found = [(c, (pec or {}).get(key), 0.0) for c, key in enumerate(("ex", "ey", "ez"))]
    if cut is not None:
        for kind, comp, cell, part in ((0, cut.edge_comp, cut.edge_cell, cut.edge_part),
                                       (3, cut.face_comp, cut.face_cell, cut.face_part)):
            found += [(c + kind, cell[comp == c], part[comp == c]) for c in range(3)]
    for c, cells, parts in found:             # component, 0 to 5 for Ex to Hz, and the part outside
        if cells is None:
            continue
        # E across and H along the normal lie on nodes: those without the plane itself
        on_nodes = (c < 3) == (c % 3 != axis)
        layers = range(node + on_nodes, n) if way < 0 else range(node)
        at = np.unravel_index(cells, grid.shape)
        here = np.logical_and.reduce([(at[axis] >= layers.start) & (at[axis] < layers.stop), *(
            (at[t] >= lo) & (at[t] <= hi) for t, (lo, hi, *_) in zip(across, spans))])
        _, column = np.unique(at[across[0]][here] * grid.shape[across[1]] + at[across[1]][here],
                              return_inverse=True)
        least, most = np.full((2, column.size), [[np.inf], [-np.inf]])
        np.minimum.at(least, column, np.broadcast_to(parts, cells.shape)[here])
        np.maximum.at(most, column, np.broadcast_to(parts, cells.shape)[here])
        if np.any(np.bincount(column) != len(layers)) or np.any(most - least > SAME):
            return True
    return False


def _plane(sim, grid: Grid, spec, axis: int, node: int, way: int, spans: list,
           uneven: bool) -> tuple[OneWay, bool]:
    """The plane, and whether E along its normal has to be left out of the layer in front of it."""
    dl = float(grid.axes[axis].dl[node - 1 if way > 0 else node])
    comps, ranges, a, b, pole, terms = [], [], [], [], None, ()
    indices = None
    if name_of(spec) == "ModeABCBoundary":
        freqs, indices, share = _of_mode(sim, grid, spec, axis)
        if uneven and share > ALONG:
            name = "xyz"[axis]
            at = grid.axes[axis].edges[node] / UM
            note(f"the conductors in front of the absorbing plane at {name} = {at:.6g} um change along "
                 f"{name}, and the mode that leaves there has an electric field along {name}: the fields can "
                 "grow without end. Let the guide run straight over a few of its widths in front of the "
                 "plane, or let it go on into absorbing layers and leave the plane out")
            uneven = False
        both = _coefficients(indices, freqs, dl, sim.dt)
        if uneven and freqs.size > 1:
            one_a, one_b, terms = _passive(freqs, *both, sim.dt)
        else:
            one_a, one_b, pole = _over_band(freqs, *both, sim.dt)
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
                  a=tuple(a), b=tuple(b), pole=pole, terms=terms), uneven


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


def _asked(sim, spec) -> tuple:
    """The frequencies at which the modes of a ModeABCBoundary are solved for, and the ModeSpec."""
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
    return freqs, spec.mode_spec.updated_copy(num_modes=count)


def _of_mode(sim, grid, spec, axis: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Frequencies, the effective index of the mode at them and the largest share of ``|E|^2`` along
    ``axis``."""
    def share(along, *others) -> float:
        along, others = (sum(np.sum(np.abs(np.asarray(e)) ** 2) for e in of) for of in ([along], others))
        return float(along / (along + others))

    freqs, of = _asked(sim, spec)
    if is_own(sim):
        found = guided.over_frequencies(guided.cut(sim, grid, spec.plane), of, list(freqs))
        return (freqs, np.array([m.n_eff[spec.mode_index] for m in found]),
                max(share(*(m.E[c, ..., spec.mode_index] for c in (2, 0, 1))) for m in found))
    from tidy3d.plugins.mode import ModeSolver
    data = modes.cached_solve(ModeSolver(
        simulation=sim, mode_spec=of, freqs=tuple(freqs), direction="+", colocate=False,
        plane=library(sim).Box(center=spec.plane.center, size=spec.plane.size)))
    parts = [getattr(data, "E" + "xyz"[c]).isel(mode_index=spec.mode_index)
             for c in (axis, *transverse_axes(axis))]
    return (freqs, np.asarray(data.n_complex.transpose("f", "mode_index").values)[:, spec.mode_index],
            max(share(*(p.isel(f=i).values for p in parts)) for i in range(freqs.size)))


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


def _passive(freqs: np.ndarray, a: np.ndarray, b: np.ndarray, dt: float) -> tuple:
    """``(a, b, terms)`` of a plane that follows ``a`` at the frequencies and gives no power at any: a sum
    with positive factors of parts of which each alone is such a plane. An oscillator
    ``P(z) = 1 / (z - 2 + w + d + (1 - d) / z)``, ``z = exp(i omega dt)``, is one with as much of ``a`` beside
    it as lifts its real part above zero, and its negative as well. Their imaginary parts have to cancel
    over the band, which takes several of them, tuned to the frequencies around it."""
    if np.ptp(a) < 1e-4 * a.mean():                 # a cable: the same at all frequencies
        return a.mean(), b.mean(), ()
    fine = np.linspace(freqs[0], freqs[-1], 4 * freqs.size)
    a, b, freqs = CubicSpline(freqs, a)(fine), np.interp(fine, freqs, b), fine
    half = np.pi * freqs * dt
    z, middle = np.exp(2j * half), 2 * np.sin(half.mean())
    circle = np.exp(1j * np.concatenate([[0.0], middle * np.geomspace(1e-3, 0.5, 60), middle * np.linspace(
        0.5, 4.0, 700), np.geomspace(min(4.0 * middle, 3.0), np.pi, 100)]))
    parts, made_of = [np.ones_like(z), -1j / np.tan(half)], []
    for d in middle * np.geomspace(0.02, 2.0, 8):
        for w in middle ** 2 * np.geomspace(0.1, 10.0, 20):
            if d < 1.0 and w < 1.0:
                here, all_over = (1 / (x - 2 + w + d + (1 - d) / x) for x in (z, circle))
                for sign in (1.0, -1.0):
                    lift = -np.min(sign * all_over.real)
                    parts.append(sign * here + lift)
                    made_of.append((lift, w, d, sign))
    size = np.array([np.abs(p).max() for p in parts])
    table = np.array(parts).T / size
    factors, _ = nnls(np.concatenate([table.real, table.imag]), np.concatenate([a, -b / np.tan(half)]))
    a0, b0, *factors = factors / size
    used = [(f, *m) for f, m in zip(factors, made_of) if f > 0]
    return (a0 + sum(f * lift for f, lift, *_ in used), b0,
            tuple((w, d, sign * f) for f, _, w, d, sign in used))
