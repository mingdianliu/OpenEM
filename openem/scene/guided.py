# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The guided modes on a plane of a simulation, from OpenEM's own mode solver.

:mod:`openem.waveguide` solves a cross-section that is given as grid lines and permittivities.
This module cuts that cross-section out of a simulation, reads the mode specification and brings
the modes into the forms that the three users need:

- a mode source (:mod:`openem.scene.modes`): the four transverse components at their Yee positions
  over the whole transverse plane;
- a mode monitor: the amplitudes, in both directions, of the fields recorded on its plane;
- a mode solver monitor, or a mode solve on its own: indices and profiles.

The permittivity is the one the time stepping gets (:func:`openem.scene.media.epsilon_complex`)
and so are the conducting edges, so the modes belong to the same grid as the fields.

The transverse axes are ``(u, v) = (normal + 1, normal + 2)`` in cyclic order throughout; a mode
specification counts them in the order x, y, z, which is the other way round for a plane normal
to y.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from openem import waveguide
from openem.cpml import C_0
from openem.grid import YEE_ON_EDGE, cyclic_axes, normal_axis
from openem.scene import media
from openem.scene._util import COORD_KEYS, plane_index
from openem.units import UM

#: Relative step in frequency for the derivative of the permittivity (group index).
DEPS_STEP = 1e-4


class Section(NamedTuple):
    """The cells of a simulation that a plane covers: the normal axis and the transverse ones in
    cyclic order, the grid line the plane lies on, the first cell and one past the last cell along
    u and v, and the mirror planes that are used, as :func:`openem.waveguide.solve` takes them."""

    normal: int
    axes: tuple
    at: int
    cells: tuple
    mirror: tuple

    @property
    def index(self) -> tuple:
        """What cuts the plane out of an array of the simulation grid, before :meth:`turn`."""
        out = [None] * 3
        out[self.normal] = self.at
        for a, (lo, hi) in zip(self.axes, self.cells):
            out[a] = slice(lo, hi)
        return tuple(out)

    @property
    def whole(self) -> tuple:
        """The cells along u and v with those behind the mirror planes."""
        return tuple((2 * lo - hi if sign else lo, hi) for (lo, hi), sign in zip(self.cells, self.mirror))

    def turn(self, plane: np.ndarray) -> np.ndarray:
        """An array that ``index`` has cut out, with the axes in the order (u, v)."""
        return plane if self.axes[0] < self.axes[1] else plane.T


def section(sim, grid, box) -> Section:
    """The cells that the plane ``box`` covers. Where the simulation has a mirror plane through
    the middle of them, only the upper half is taken."""
    normal = normal_axis(box.size)
    axes = cyclic_axes(normal)
    cells, mirror = [], []
    for a in axes:
        edges = grid.axes[a].edges
        n = grid.axes[a].n
        tol = 1e-6 * float(np.min(grid.axes[a].dl))
        lo_x, hi_x = ((box.center[a] + side * box.size[a] / 2) * UM for side in (-1, 1))
        lo = int(np.clip(np.searchsorted(edges, lo_x + tol, side="right") - 1, 0, n - 1))
        hi = int(np.clip(np.searchsorted(edges, hi_x - tol, side="left"), lo + 1, n))
        half = 0
        if sim.symmetry[a] and n > 1:
            middle = int(np.argmin(np.abs(edges - sim.center[a] * UM)))
            if middle - lo == hi - middle and abs(edges[middle] - sim.center[a] * UM) < 1e3 * tol:
                lo, half = middle, int(sim.symmetry[a])
        cells.append((lo, hi))
        mirror.append(half)
    return Section(normal, axes, min(plane_index(grid, normal, box.center[normal]),
                                     grid.axes[normal].n - 1), tuple(cells), tuple(mirror))


@dataclass
class Cut:
    """A cross-section ready to be solved at any frequency: see :func:`cut`."""

    sim: object
    grid: object
    section: Section
    lines: tuple
    pec: tuple | None
    fixed: tuple | None          # the permittivities, where they do not depend on the frequency

    def eps(self, freq: float) -> tuple:
        """The permittivities at the positions of Eu, Ev and Ew."""
        if self.fixed is not None:
            return self.fixed
        s = self.section
        return tuple(s.turn(media.epsilon_complex(self.sim, COORD_KEYS[a], freq)[s.index])
                     for a in (*s.axes, s.normal))


def cut(sim, grid, box) -> Cut:
    """The cross-section of ``sim`` on the plane ``box``."""
    s = section(sim, grid, box)
    lines = tuple(np.asarray(grid.axes[a].edges[lo:hi + 1]) for a, (lo, hi) in zip(s.axes, s.cells))
    pec = None
    if media.has_pec(sim):
        copy = media.pec_point_sample_sim(sim)
        pec = tuple(s.turn(media.conducting(copy, COORD_KEYS[a])[s.index])
                    for a in (*s.axes, s.normal))
        sim = media.pec_free_sim(sim)
    out = Cut(sim, grid, s, lines, pec, None)
    if media.is_freq_independent(sim):
        out.fixed = out.eps(media.reference_freq(sim) or 1e14)
    return out


def source_profile(this: Cut, spec, index: int, freq: float) -> tuple[dict, complex]:
    """The mode ``index`` as a mode source needs it, with its effective index: the components
    along u and v at their Yee positions over the whole transverse plane, zero outside the cells
    of the section. The keys count u as y and v as z, as :class:`openem.model.ModeSource` does."""
    modes = solve(this, spec, freq)
    s = this.section
    out = {}
    for name, field in (("Ey", modes.E[0]), ("Ez", modes.E[1]), ("Hy", modes.H[0]), ("Hz", modes.H[1])):
        out[name] = np.zeros(tuple(this.grid.axes[a].n for a in s.axes), dtype=np.complex128)
        out[name][tuple(slice(*c) for c in s.whole)] = field[..., index]
    return out, complex(modes.n_eff[index])


def _natural(normal: int) -> tuple[int, int]:
    """For u and v, their place among the two transverse axes in the order x, y, z."""
    return (1, 0) if normal == 1 else (0, 1)


def _azimuth(phi: float, normal: int) -> float:
    """An azimuth counted from the first transverse axis in the order x, y, z, counted from u."""
    return np.pi / 2 - phi if normal == 1 else phi


def solve(this: Cut, spec, freq: float) -> waveguide.Modes:
    """The modes of a cross-section at one frequency (Hz), as ``spec`` (a ``ModeSpec``) orders
    them: over all its cells, also those behind a mirror plane, and with 1 W in the whole plane."""
    s = this.section
    place = _natural(s.normal)
    pml = tuple(int(spec.num_pml[i]) for i in place)
    bend = spec.bend_radius
    eps = this.eps(freq)
    group = bool(spec.group_index_step)
    slope = None
    if group and this.fixed is None:
        step = DEPS_STEP * freq
        slope = tuple((hi - lo) / (2 * step)
                      for hi, lo in zip(this.eps(freq + step), this.eps(freq - step)))
    modes = waveguide.solve(
        *this.lines, eps, freq, num_modes=int(spec.num_modes), target_index=spec.target_neff,
        symmetry=s.mirror, pml=pml, pec=this.pec,
        bend_radius=None if bend is None else float(bend) * UM,
        bend_axis=None if bend is None else place.index(int(spec.bend_axis)),
        angle_theta=float(spec.angle_theta), angle_phi=_azimuth(float(spec.angle_phi), s.normal),
        group_index=group, deps_dfreq=slope)
    modes = _whole(modes, s)
    # in V/um and A/um, and with the watt that a flux monitor on this plane would read
    scale = UM / np.sqrt(_flux(modes) * through_plane(this, modes, freq).real)
    return _sorted(replace(modes, E=modes.E * scale, H=modes.H * scale), spec, s.normal)


def _whole(modes: waveguide.Modes, s: Section) -> waveguide.Modes:
    """The modes with the part behind the mirror planes put back."""
    fields = [modes.E, modes.H]
    lines = [modes.u, modes.v]
    names = ["xyz"[a] for a in (*s.axes, s.normal)]
    for d, sign in enumerate(s.mirror):
        if not sign:
            continue
        for q, letter in enumerate("EH"):
            parts = []
            for c in range(3):
                here = np.moveaxis(fields[q][c], d, 0)
                # the tangential E and the normal H keep their sign at a magnetic wall
                parity = sign if (letter == "E") == (c != d) else -sign
                on_line = YEE_ON_EDGE[letter + names[c]][s.axes[d]]
                # behind the plane: lines n..1 (n is the outer wall, without a field), cells n-1..0
                back = (np.concatenate([np.zeros_like(here[:1]), here[:0:-1]]) if on_line
                        else here[::-1])
                parts.append(np.moveaxis(np.concatenate([parity * back, here]), 0, d))
            fields[q] = np.stack(parts) / np.sqrt(2.0)
        x = lines[d]
        lines[d] = np.concatenate([2 * x[0] - x[:0:-1], x])
    return replace(modes, E=fields[0], H=fields[1], u=lines[0], v=lines[1], symmetry=(0, 0))


def through_plane(this: Cut, modes: waveguide.Modes, freq: float) -> np.ndarray:
    """The factor by which H of each mode, travelling along the normal axis, changes when it is
    recorded: monitors take it half a cell to either side of the plane of E and interpolate."""
    s = this.section
    x = this.grid.axes[s.normal]
    if s.at == 0 or x.n == 1:
        return np.ones(modes.num_modes, dtype=np.complex128)
    k = 2 * np.pi * freq / C_0 * modes.n_eff.real
    behind, ahead = x.edges[s.at] - x.centers[s.at - 1], x.centers[s.at] - x.edges[s.at]
    return (ahead * np.exp(-1j * k * behind) + behind * np.exp(1j * k * ahead)) / (behind + ahead)


def _to_lines(field: np.ndarray, x: np.ndarray, axis: int) -> np.ndarray:
    """Samples at the middle of the cells along ``axis`` interpolated to all lines ``x``; the outer
    lines take the value of the cell beside them."""
    f = np.moveaxis(field, axis, 0)
    d = np.diff(x).reshape(-1, *[1] * (f.ndim - 1))
    inner = (f[:-1] * d[1:] + f[1:] * d[:-1]) / (d[1:] + d[:-1])
    return np.moveaxis(np.concatenate([f[:1], inner, f[-1:]]), 0, axis)


def _flux(modes: waveguide.Modes) -> np.ndarray:
    """The power of each mode (W) as a flux monitor takes it from E and H of one plane: the fields
    brought to the crossings of the grid lines, and their product summed with the trapezoidal
    rule. It is lower than the power on the Yee cells, which a mode has before, by a term of
    second order in the cell size. Along an axis with a single cell nothing is interpolated."""
    size = []
    for x in (modes.u, modes.v):
        d = np.diff(x)
        size.append(d if d.size == 1 else 0.5 * (np.append(d, 0.0) + np.insert(d, 0, 0.0)))
    e, h = at_crossings(modes)
    density = e[0] * h[1].conj() - e[1] * h[0].conj()
    return 0.5 * np.einsum("i,j,ijm->m", *size, density).real


#: For the components along u, v and w: whether E sits at the middle of the cells along u and v.
#: H is the other way round.
_E_MIDDLE = ((True, False), (False, True), (False, False))


def at_crossings(modes: waveguide.Modes) -> tuple[np.ndarray, np.ndarray]:
    """E and H of the modes, ``(3, nu + 1, nv + 1, num_modes)`` each, on the crossings of the grid
    lines; along an axis with a single cell they keep their one sample."""
    out = []
    for fields, flip in ((modes.E, False), (modes.H, True)):
        parts = []
        for field, middle in zip(fields, _E_MIDDLE):
            for axis, x in enumerate((modes.u, modes.v)):
                if x.size == 2:
                    continue
                if middle[axis] != flip:
                    field = _to_lines(field, x, axis)
                else:                                  # the last line is a wall without a sample
                    field = np.concatenate([field, np.zeros_like(field.take([0], axis))], axis)
            parts.append(field)
        out.append(np.stack(parts))
    return tuple(out)


def _sorted(modes: waveguide.Modes, spec, normal: int) -> waveguide.Modes:
    """The modes of the polarization that ``spec`` prefers first, each part in the order it had."""
    if spec.filter_pol is None:
        return modes
    te = te_fraction(modes, normal)
    first = te >= 0.5 if spec.filter_pol == "te" else te <= 0.5
    order = np.concatenate([np.flatnonzero(first), np.flatnonzero(~first)])
    return _picked(modes, order)


def te_fraction(modes: waveguide.Modes, normal: int) -> np.ndarray:
    """The share of the first transverse axis, in the order x, y, z, in the transverse electric
    field of each mode."""
    share = modes.te_fraction()
    return 1.0 - share if normal == 1 else share


def over_frequencies(this: Cut, spec, freqs) -> list:
    """The modes at every frequency, in the order that follows each mode through the band when
    ``spec.track_freq`` asks for it."""
    freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    out = [solve(this, spec, float(f)) for f in freqs]
    start = {"lowest": 0, "central": freqs.size // 2, "highest": freqs.size - 1}.get(spec.track_freq)
    if start is None or freqs.size == 1 or out[0].num_modes == 1:
        return out
    rank = np.argsort(freqs)
    for path in (range(start + 1, freqs.size), range(start - 1, -1, -1)):
        before = out[rank[start]]
        for i in path:
            out[rank[i]] = before = _aligned(before, out[rank[i]])
    return out


def _picked(modes: waveguide.Modes, order) -> waveguide.Modes:
    """Some of the modes, or all of them in another order."""
    group = modes.group_index
    return replace(modes, n_eff=modes.n_eff[order], E=modes.E[..., order], H=modes.H[..., order],
                   group_index=None if group is None else group[order])


def _aligned(before: waveguide.Modes, modes: waveguide.Modes) -> waveguide.Modes:
    """``modes`` in the order in which they overlap most with ``before``."""
    both = np.abs(waveguide.overlap(before, modes.E, modes.H))
    order = np.full(both.shape[0], -1)
    left = both.copy()
    for _ in range(both.shape[0]):
        i, j = np.unravel_index(np.argmax(left), left.shape)
        order[i] = j
        left[i], left[:, j] = -1.0, -1.0
    return _picked(modes, order)


# ------------------------------------------------------------------------------- amplitudes


def plane_fields(this: Cut, raw, sampled) -> tuple[np.ndarray, np.ndarray]:
    """The transverse E and H of a recorded plane on the cells of the modes, ``(2, nu, nv, nf)``
    each, along u and v at their Yee positions and both on the grid line of the plane.

    Args:
        raw: the phasors as the solver stores them, six arrays ``(nf, nx, ny, nz)``.
        sampled: for the name of a component, the positions of its samples along x, y and z (m).
    """
    from openem import colocate
    from openem.model import COMPONENTS

    s, grid = this.section, this.grid
    out = []
    for letter in "EH":
        for a in s.axes:
            name = letter + "xyz"[a]
            target = [None] * 3
            target[s.normal] = np.array([grid.axes[s.normal].edges[s.at]])
            for d, b in enumerate(s.axes):
                (lo, hi), x = s.whole[d], grid.axes[b]
                target[b] = (x.edges[:-1] if YEE_ON_EDGE[name][b] else x.centers)[lo:hi]
            source = sampled(name)
            target = [np.clip(t, x.min(), x.max()) for t, x in zip(target, source)]
            field = colocate.interp_to(raw[COMPONENTS.index(name)], source, target)
            field = np.moveaxis(np.asarray(field), 0, -1)              # (nx, ny, nz, nf)
            field = np.take(field, 0, axis=s.normal)
            out.append(field if s.axes[0] < s.axes[1] else field.swapaxes(0, 1))
    return np.stack(out[:2]), np.stack(out[2:])


def amplitudes(this: Cut, modes: list, freqs, e: np.ndarray, h: np.ndarray) -> dict:
    """The amplitudes of the modes in the fields on their plane: ``{"+": (num_modes, nf),
    "-": ...}`` for travelling along the normal axis and against it. Their squares are powers in
    W. ``modes`` holds the modes at every frequency, ``e`` and ``h`` come from
    :func:`plane_fields`."""
    out = {sign: np.zeros((modes[0].num_modes, len(modes)), dtype=np.complex128) for sign in "+-"}
    for f, (freq, here) in enumerate(zip(freqs, modes)):
        ends = np.zeros_like(e[:1, ..., :1])
        field_e = np.concatenate([e[..., f:f + 1], ends])
        parts = through_plane(this, here, float(freq))
        for m in range(here.num_modes):
            one = _picked(here, [m])
            power = waveguide.overlap(one, one.E, one.H)[0, 0]     # not 1: see _flux
            for sign, mode, part in (("+", one, parts[m]), ("-", one.reversed(), parts[m].conj())):
                field_h = np.concatenate([h[..., f:f + 1] / part, ends])
                out[sign][m, f] = waveguide.overlap(mode, field_e, field_h)[0, 0] / power
    return out


# ------------------------------------------------------------------------------- results


def _over(freqs, modes: list, what: str):
    """An array over (f, mode_index) of one number per mode; None when the modes do not have it."""
    from openem.em import data

    values = [getattr(m, what) for m in modes]
    if values[0] is None:
        return None
    return data.ModeIndexDataArray(np.stack(values), dict(
        f=np.asarray(freqs, dtype=float), mode_index=np.arange(modes[0].num_modes)))


def monitor_data(sim, grid, mon, raw, sampled):
    """What a mode monitor returns (:class:`openem.em.data.ModeData`): the amplitudes of its modes
    in the phasors ``raw`` of its plane (:func:`plane_fields`), and their indices."""
    from openem.em import data

    freqs = np.atleast_1d(np.asarray(mon.freqs, dtype=np.float64))
    this = cut(sim, grid, mon)
    modes = over_frequencies(this, mon.mode_spec, freqs)
    amps = amplitudes(this, modes, freqs, *plane_fields(this, raw, sampled))
    return data.ModeData(
        monitor=mon, n_complex=_over(freqs, modes, "n_eff"), n_group=_over(freqs, modes, "group_index"),
        amps=data.ModeAmpsDataArray(
            np.stack([amps[d].T for d in "+-"]),
            dict(direction=["+", "-"], f=freqs, mode_index=np.arange(modes[0].num_modes))))


def solver_data(sim, grid, mon):
    """The modes on the plane of ``mon`` (a ``ModeSolverMonitor``, or anything with its fields)
    with their profiles, as :class:`openem.em.data.ModeSolverData`."""
    from openem.em import data

    freqs = np.atleast_1d(np.asarray(mon.freqs, dtype=np.float64))
    this = cut(sim, grid, mon)
    s = this.section
    modes = over_frequencies(this, mon.mode_spec, freqs)
    te = np.stack([te_fraction(m, s.normal) for m in modes])
    area = np.stack([m.effective_area() for m in modes]) / UM ** 2
    if mon.direction == "-":
        modes = [m.reversed() for m in modes]
    first = modes[0]
    at = this.grid.axes[s.normal]
    places = {}
    for d, x in enumerate((first.u, first.v)):
        middle = 0.5 * (x[1:] + x[:-1])
        places[d] = {True: middle, False: middle if x.size == 2 else (x if mon.colocate else x[:-1])}
    stack = [np.stack(part, axis=-1) for part in zip(*(
        at_crossings(m) if mon.colocate else (m.E, m.H) for m in modes))]     # (3, u, v, mode, f)
    fields = {}
    for letter, field in zip("EH", stack):
        for c, a in enumerate((*s.axes, s.normal)):
            middle = [not mon.colocate and _E_MIDDLE[c][d] == (letter == "E") for d in (0, 1)]
            where = [None] * 3
            where[s.normal] = np.array([at.edges[s.at] if mon.colocate or YEE_ON_EDGE[
                letter + "xyz"[a]][s.normal] else at.centers[s.at]])
            for d, b in enumerate(s.axes):
                where[b] = places[d][middle[d]]
            values = field[c]
            values = values if s.axes[0] < s.axes[1] else values.swapaxes(0, 1)
            fields[letter + "xyz"[a]] = data.ScalarModeFieldDataArray(
                np.expand_dims(values, s.normal).swapaxes(-1, -2),
                dict(zip("xyz", (w / UM for w in where)), f=freqs, mode_index=np.arange(first.num_modes)))
    index = dict(f=freqs, mode_index=np.arange(first.num_modes))
    return data.ModeSolverData(
        monitor=mon, n_complex=_over(freqs, modes, "n_eff"), n_group=_over(freqs, modes, "group_index"),
        te_fraction=data.ModeIndexDataArray(te, index), mode_area=data.ModeIndexDataArray(area, index),
        **fields)
