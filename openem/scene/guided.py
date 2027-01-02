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
and so are the conducting edges and those that a round conductor cuts
(:mod:`openem.scene.conformal`), so the modes belong to the same grid as the fields.

The transverse axes are ``(u, v) = (normal + 1, normal + 2)`` in cyclic order throughout; a mode
specification counts them in the order x, y, z, which is the other way round for a plane normal
to y.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from scipy import linalg, ndimage

from openem import waveguide
from openem.cpml import C_0
from openem.flux import FLAT_AXIS_M
from openem.em.mode import SORT_KEYS
from openem.grid import YEE_ON_EDGE, cyclic_axes, normal_axis, ravel_cells, unravel_cells
from openem.scene import conformal, media, permeability, surface
from openem.scene._util import COORD_KEYS, E_KEYS, plane_index
from openem.scene.poles import is_pec_like
from openem.waveports import NAME_PREFIX
from openem.scene.kinds import name_of
from openem.units import UM

#: Relative step in frequency for the derivative of the permittivity (group index).
DEPS_STEP = 1e-4
#: Two modes whose indices differ by less than this part of them can be a pair (:func:`_turned`): the grid
#: splits the index of such a pair by far less.
PAIR_RTOL = 1e-2
#: The modes of a port are solved at more frequencies until the index between them is interpolated to this
#: part of itself. Half of it is what the port then sends back by mistake.
INDEX_RTOL = 1e-4
#: At so many frequencies in between it is looked at, those with the smallest index: near the cut-off of a
#: guide the index goes with the square root of the distance from it, which a polynomial does not follow.
LOOKED_AT = 3
#: Currents that reach the rim of a section are rounding below this part of the largest one.
ROUNDING = 1e-12


class Section(NamedTuple):
    """The cells of a simulation that a plane covers: the normal axis and the transverse ones in
    cyclic order, the grid line the plane lies on, the first cell and one past the last cell along
    u and v, the mirror planes that are used, and the magnetic walls of the domain that the plane
    reaches below and above, all as :func:`openem.waveguide.solve` takes them."""

    normal: int
    axes: tuple
    at: int
    cells: tuple
    mirror: tuple
    below: tuple = (0, 0)
    above: tuple = (0, 0)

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
    cells, mirror, below, above = [], [], [], []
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
        wide, ends = hi - lo > 1, (grid.axes[a].boundary_lo, grid.axes[a].boundary_hi)
        below.append(int(wide and not half and lo == 0 and ends[0] == "PMCBoundary"))
        above.append(int(wide and hi == n and ends[1] == "PMCBoundary"))
    return Section(normal, axes, min(plane_index(grid, normal, box.center[normal]),
                                     grid.axes[normal].n - 1), tuple(cells), tuple(mirror),
                   tuple(below), tuple(above))


@dataclass
class Cut:
    """A cross-section ready to be solved at any frequency: see :func:`cut`."""

    sim: object
    grid: object
    section: Section
    lines: tuple
    pec: tuple | None
    fixed: tuple | None          # the permittivities, where they do not depend on the frequency
    cut: tuple | None = None     # the parts of edges and faces outside round or slanted conductors
    magnets: object = None       # the simulation with its conductors, when magnetic media reach the plane
    walls: tuple | None = ()     # what :func:`_lossy_walls` gives
    dt: float | None = None      # the time step, for the modes of the solver in time (:func:`solve`)
    metal: np.ndarray | None = None   # whether Ew is in a conductor, over the plane of the whole grid

    def eps(self, freq: float) -> tuple:
        """The permittivities at the positions of Eu, Ev and Ew."""
        if self.fixed is not None:
            return self.fixed
        s = self.section
        return tuple(s.turn(media.epsilon_complex(self.sim, COORD_KEYS[a], freq)[s.index])
                     for a in (*s.axes, s.normal))

    def mu(self, freq: float) -> tuple | None:
        """The permeabilities at the positions of Hu, Hv and Hw; None for those of vacuum."""
        if self.magnets is None:
            return None
        s = self.section
        planes = permeability.on_plane(self.magnets, s.normal, s.at, freq)
        here = tuple(slice(*c) for _, c in sorted(zip(s.axes, s.cells)))
        return tuple(s.turn(plane[here]) for plane in (planes[a] for a in (*s.axes, s.normal)))


def _meets_tensor(sim, s: Section, lines, box) -> bool:
    """Whether a cell of the plane is of a fully anisotropic medium."""
    at = [None] * 3
    at[s.normal] = np.array([float(box.center[s.normal])])
    for a, line in zip(s.axes, lines):
        at[a] = 0.5 * (line[1:] + line[:-1]) / UM
    points = [p.ravel() for p in np.meshgrid(*at, indexing="ij")]
    left = np.ones(points[0].size, dtype=bool)
    for st in reversed(list(sim.scene.sorted_structures)):
        inside = left & np.asarray(st.geometry.inside(*points), dtype=bool)
        if inside.any() and name_of(st.medium) == "FullyAnisotropicMedium":
            return True
        left &= ~inside
    return bool(left.any()) and name_of(sim.medium) == "FullyAnisotropicMedium"


def cut(sim, grid, box) -> Cut:
    """The cross-section of ``sim`` on the plane ``box``."""
    s = section(sim, grid, box)
    lines = tuple(np.asarray(grid.axes[a].edges[lo:hi + 1]) for a, (lo, hi) in zip(s.axes, s.cells))
    # along an axis without a size powers are those per um (openem.flux.FLAT_AXIS_M)
    lines = tuple(line.mean() + np.array([-0.5, 0.5]) * FLAT_AXIS_M if grid.axes[a].is_flat else line
                  for a, line in zip(s.axes, lines))
    if media.has_tensor(sim) and _meets_tensor(sim, s, lines, box):
        raise NotImplementedError("the plane of a mode crosses a FullyAnisotropicMedium, whose modes "
                                  "OpenEM's mode solver does not work out: it takes media whose axes "
                                  "are those of the grid (AnisotropicMedium)")
    if is_pec_like(sim.medium):
        raise NotImplementedError("the background of the simulation is a conductor. Make the conductor a "
                                  "structure, a box around the waveguide, and list the openings in it "
                                  "after it")
    pec, parts, walls, metal = None, None, (), None
    magnets = sim if permeability.reaches(sim, s.normal, s.at) else None
    if media.has_pec(sim):
        copy, free = media.pec_point_sample_sim(sim), media.pec_free_sim(sim)
        pec, parts, walls, metal = _conductors(sim, copy, free, grid, s)
        sim = free
    out = Cut(sim, grid, s, lines, pec, None, parts, magnets, walls, metal=metal)
    if media.is_freq_independent(sim):
        out.fixed = out.eps(media.reference_freq(sim) or 1e14)
    return out


def _conductors(sim, copy, free, grid, s: Section) -> tuple:
    """Which E of the plane are in a conductor, and with the conformal treatment the parts of the
    edges and faces outside: as the scene has them, whose guide this is; the walls with a loss; and
    which Ew are in a conductor, beyond the cells of the section too.
    ``copy`` is the simulation for the staircase, ``free`` the one without conductors, for the
    permittivities."""
    near = [(0, n) for n in grid.shape]
    near[s.normal] = (max(s.at - 1, 0), min(s.at + 2, grid.shape[s.normal]))
    surfaces = None if media.has_tensor(sim) else conformal.cut(sim, near)
    if surfaces is None:
        masks = media.conducting_edges(copy)
        return (tuple(s.turn(masks[a][s.index]) for a in (*s.axes, s.normal)), None,
                _lossy_walls(sim, grid, s, masks), s.turn(np.take(masks[s.normal], s.at, s.normal)))
    masks = [surfaces.take(a, media.conducting(copy, COORD_KEYS[a])) for a in range(3)]
    freq = media.reference_freq(free) or 1e14
    table = surfaces.table(sim, {key: np.real(media.epsilon_complex(free, COORD_KEYS[a], freq))
                                 for a, key in enumerate(E_KEYS)})
    here = tuple(slice(*c) for _, c in sorted(zip(s.axes, s.cells)))
    return (tuple(s.turn(masks[a][s.index]) for a in (*s.axes, s.normal)),
            tuple(tuple(s.turn(part[a][here]) for a in (*s.axes, s.normal))
                  for part in conformal.on_plane(table, grid.shape, s.normal, s.at)),
            _lossy_walls(sim, grid, s, masks, surfaces), s.turn(np.take(masks[s.normal], s.at, s.normal)))


def _lossy_walls(sim, grid, s: Section, masks: list, surfaces=None) -> tuple | None:
    """What the walls of the plane take from a mode, as the scene has them (:mod:`openem.scene.surface`):
    for every lossy metal ``(metal, sigma, rim)`` with a surface resistance of 1 ohm, as
    :meth:`openem.waveguide.Modes.wall_loss` takes them, over the plane with the part behind its mirrors.
    None where the conductors are not the same one cell further along the guide, which has no loss per
    length there."""
    if not any(media.is_lossy_metal(st.medium) for st in sim.structures):
        return ()
    w = s.normal
    after = min(s.at + 1, grid.shape[w] - 1)
    if any(np.any(np.take(masks[a], s.at, w) != np.take(masks[a], after, w)) for a in s.axes):
        return None
    first, pec = max(s.at - 1, 0), {}
    for key, mask in zip(E_KEYS, masks):
        place = list(np.nonzero(np.take(mask, range(first, after + 1), w)))
        place[w] = place[w] + first
        pec[key] = np.sort(ravel_cells(*place, grid.shape))

    def on_plane(cell, value):
        """What the entries of a table are in the plane, over its cells along u and v; 0 elsewhere."""
        place = unravel_cells(cell, grid.shape)
        here = place[w] == s.at
        out = np.zeros(tuple(grid.shape[a] for a in s.axes))
        out[tuple(place[a][here] for a in s.axes)] = value[here]
        return out[tuple(slice(*c) for c in s.whole)]

    out = []
    for metal, loss in surface.per_ohm(sim, grid, pec, media.reference_freq(sim) or 1e14, surfaces):
        rim = on_plane(loss.edge_cell[loss.edge_comp == w], loss.edge_ohm[loss.edge_comp == w])
        sigma = [on_plane(loss.cell[loss.comp == a], loss.sigma[loss.comp == a]) for a in (*s.axes, w)]
        out.append((metal, np.stack(sigma), rim))
    return tuple(out)


def source_profile(this: Cut, spec, index: int, freq: float, direction: str = "+"
                   ) -> tuple[dict, complex]:
    """The mode ``index`` as a mode source needs it, with its effective index: the components
    along u and v at their Yee positions over the whole transverse plane, zero outside the cells
    of the section. The keys count u as y and v as z, as :class:`openem.model.ModeSource` does.
    H is that of a wave along the normal axis for both directions: the source turns its sign."""
    modes = over_frequencies(this, spec, [freq])
    turn = 1.0
    if direction == "-" and spec.angle_theta:
        modes, turn = backward(this, spec, [freq], modes), -1.0
    modes = modes[0]
    if index >= modes.num_modes:
        raise ValueError(f"mode_index is {index}, but sort_spec.keep_modes leaves {modes.num_modes} "
                         "modes")
    s = this.section
    out = {}
    for name, field in (("Ey", modes.E[0]), ("Ez", modes.E[1]), ("Hy", turn * modes.H[0]), ("Hz", turn * modes.H[1])):
        out[name] = np.zeros(tuple(this.grid.axes[a].n for a in s.axes), dtype=np.complex128)
        out[name][tuple(slice(*c) for c in s.whole)] = field[..., index]
    return out, complex(modes.n_eff[index])


def with_closed_rim(this: Cut, profile: dict) -> dict:
    """The ``profile`` of :func:`source_profile` with currents along the rim of the section that carry on
    what the source sends into it.

    A source that sends a mode one way is a sheet of currents, those of H across the plane. The walls that
    a mode has at the rim of its section take up what reaches them there. Where a line is open the structure
    has no such walls: the currents would end in charges, and their field, which does not travel, stands
    around the source and grows as 1/f. Here they run on along the rim to the conductors that cross it. Of
    all the currents that leave no charge on the rim they are those with the smallest sum of ``length * I^2``,
    as in a wire of the same resistance all along. Where no conductor crosses the rim and the currents of the
    section do not add up to zero, every crossing keeps the same share of the rest. In a closed guide nothing
    changes. Along an axis with a single cell nothing varies, and the mode has no walls at its ends: they are
    no rim. Along several cells it has walls at both ends, also where the section goes over the whole period
    of a periodic axis and the structure has none: there the two ends are one line of the rim. In a Bloch cell
    that line has a phase, which this leaves out: such a section stays as it is."""
    s, axes = this.section, [this.grid.axes[a] for a in this.section.axes]
    n = [x.n for x in axes]
    if any(x.boundary_hi == "BlochBoundary" and hi == x.n for x, (_, hi) in zip(axes, s.whole)):
        return profile
    width = [x.dl_inside for x in axes]
    flow = -profile["Hz"] * width[1], profile["Hy"] * width[0][:, None]          # the currents along u and v
    surplus = np.zeros([m + 1 for m in n], dtype=np.complex128)                  # what flows into a crossing
    surplus[1:, :-1] += flow[0]
    surplus[:-1, 1:] += flow[1]
    surplus[:-1, :-1] -= flow[0] + flow[1]
    # the crossings that take any current: conductors, and the ends of the domain
    metal = np.zeros(surplus.shape, dtype=bool)
    if this.metal is not None:
        metal[:-1, :-1] = this.metal
    for d, x in enumerate(axes):
        ends, sums = np.moveaxis(metal, d, 0), np.moveaxis(surplus, d, 0)
        if x.is_periodic:
            sums[0] += sums[-1]
            continue
        ends[0] |= x.boundary_lo != "PMCBoundary"
        ends[-1] = True
        if s.mirror[d]:                                                # the lower side may not be drawn
            middle, top = s.cells[d]
            ends[2 * middle - top:middle] = ends[top:middle:-1]

    def at(*crossing):
        return tuple(c % m if x.is_periodic else c for c, m, x in zip(crossing, n, axes))

    lines = {}                                                # (along, u, v) of an edge: its two crossings
    for d, (lo, hi) in enumerate(s.whole):
        if axes[1 - d].is_flat or axes[1 - d].n == 1:                  # nothing changes that way: no rim
            continue
        for end, magnetic in zip(s.whole[1 - d], (s.below[1 - d], s.above[1 - d])):
            # a magnetic wall at the far end runs through the last cell, and no current crosses it
            for i in range(lo, hi - s.above[d]) if not magnetic else ():
                edge = [at(*(c if d == 0 else c[::-1])) for c in ((i, end), (i + 1, end))]
                if not all(metal[c] for c in edge):
                    lines[(d, *edge[0])] = edge
    nodes = {c: k for k, c in enumerate(sorted({c for edge in lines.values() for c in edge if not metal[c]}))}
    into = np.array([surplus[c] for c in nodes])
    if not nodes or np.abs(into).max() < ROUNDING * np.abs(flow).max():
        return profile
    leaves = np.zeros((len(nodes), len(lines)))
    size = np.sqrt([axes[d].dl[(i, j)[d]] for d, i, j in lines])
    for k, edge in enumerate(lines.values()):
        for c, sign in zip(edge, (1.0, -1.0)):
            if c in nodes:
                leaves[nodes[c], k] += sign / size[k]
    parts = linalg.lstsq(leaves, np.stack([into.real, into.imag], axis=1), lapack_driver="gelsy")[0]
    current = (parts[:, 0] + 1j * parts[:, 1]) / size
    out = {name: field.copy() for name, field in profile.items()}
    for (d, i, j), value in zip(lines, current):
        if d == 0:
            out["Hz"][i, j] -= value / width[1][j]
        else:
            out["Hy"][i, j] += value / width[0][i]
    return out


def _natural(normal: int) -> tuple[int, int]:
    """For u and v, their place among the two transverse axes in the order x, y, z."""
    return (1, 0) if normal == 1 else (0, 1)


def _azimuth(phi: float, normal: int) -> float:
    """An azimuth counted from the first transverse axis in the order x, y, z, counted from u."""
    return np.pi / 2 - phi if normal == 1 else phi


def solve(this: Cut, spec, freq: float, direction: str = "+") -> waveguide.Modes:
    """The modes of a cross-section at one frequency (Hz), as ``spec`` (a ``ModeSpec``) orders
    them: over all its cells, also those behind a mirror plane, and with 1 W in the whole plane.
    ``direction`` says which way along the waveguide they travel.

    The leapfrog takes a wave of the frequency ``f`` for one of ``sin(pi f dt) / (pi dt)``, which puts
    the cut-off of a guide a little higher. With a time step ``this.dt`` the modes are those at that
    frequency, and ``n_eff`` still counts in ``2 pi f / c``."""
    if spec.angle_rotation:
        raise NotImplementedError("ModeSpec.angle_rotation is not available: leave it False, and the "
                                  "tilted waveguide is solved on the plane as it lies")
    s = this.section
    place = _natural(s.normal)
    pml = tuple(int(spec.num_pml[i]) for i in place)
    bend = spec.bend_radius
    eps = this.eps(freq)
    group = bool(spec.group_index_step)
    step = DEPS_STEP * freq
    slope, slope_mu = (
        tuple((hi - lo) / (2 * step) for hi, lo in zip(of(freq + step), of(freq - step))) if changes else None
        for of, changes in ((this.eps, group and this.fixed is None),
                            (this.mu, group and this.magnets is not None)))
    # a guide that leans the other way is one that leans by the same angle at the opposite azimuth
    theta, phi = float(spec.angle_theta), _azimuth(float(spec.angle_phi), s.normal)
    if theta < 0:
        theta, phi = -theta, phi + np.pi
    counted = freq if this.dt is None else float(np.sin(np.pi * freq * this.dt) / (np.pi * this.dt))
    modes = waveguide.solve(
        *this.lines, eps, counted, num_modes=int(spec.num_modes), target_index=spec.target_neff,
        symmetry=tuple(m or b for m, b in zip(s.mirror, s.below)), upper=s.above, pml=pml,
        pec=this.pec, cut=this.cut, mu=this.mu(freq),
        bend_radius=None if bend is None else float(bend) * UM,
        bend_axis=None if bend is None else place.index(int(spec.bend_axis)),
        angle_theta=theta, angle_phi=phi,
        direction=direction, group_index=group, deps_dfreq=slope, dmu_dfreq=slope_mu)
    if this.dt is not None:
        modes = replace(modes, freq=freq, n_eff=modes.n_eff * counted / freq)
    modes = _with_a_watt(this, _whole(modes, s), freq)
    modes = _picked(modes, _order(this, modes, spec)[0])
    pair = getattr(spec, "turned_pair", None)
    if pair is not None:
        modes = _with_a_watt(this, _turned(modes, int(pair[0]), pair[1], s.normal), freq)
    return modes


def _turned(modes: waveguide.Modes, first: int, angle: float, normal: int) -> waveguide.Modes:
    """The modes with ``first`` and the one after it replaced by the two mixtures of them whose electric
    field, averaged over the plane, points along ``angle`` and along ``angle + pi / 2``, counted from the
    first transverse axis in the order x, y, z towards the second.

    Raises:
        ValueError: the two have different indices, or no mixture of them has such a field: that of the
            modes TE21 of a round guide, say, is zero on average.
    """
    two = slice(first, first + 2)
    n = modes.n_eff[two]
    e = at_crossings(modes)[0][:2, ..., two]
    weights = [np.ones(1) if x.size == 2 else np.gradient(x) for x in (modes.u, modes.v)]
    mean = np.einsum("i,j,cijm->cm", *weights, e)[list(_natural(normal))]
    if abs(n[1] - n[0]) > PAIR_RTOL * abs(n[0]) or np.linalg.cond(mean) > 100.0:
        raise ValueError(
            f"modes {first} and {first + 1} of the guide, with the effective indices {n[0].real:.5g} and "
            f"{n[1].real:.5g}, are no pair that can be turned: it takes two modes with the same index "
            "whose electric fields point in two directions, as TE11 of a round guide has them")
    cos, sin = np.cos(angle), np.sin(angle)
    mix = np.linalg.solve(mean, np.array([[cos, -sin], [sin, cos]]))
    mix /= np.linalg.norm(mix, axis=0)
    fields = {"E": modes.E.copy(), "H": modes.H.copy()}
    for field in fields.values():
        field[..., two] = field[..., two] @ mix
    part = np.abs(mix) ** 2
    means = {"n_eff": modes.n_eff.copy()} | (
        {} if modes.group_index is None else {"group_index": modes.group_index.copy()})
    for values in means.values():
        values[two] = values[two] @ part
    return replace(modes, **fields, **means)


def _with_a_watt(this: Cut, modes: waveguide.Modes, freq: float) -> waveguide.Modes:
    """The modes in V/um and A/um, and with the watt that a flux monitor on their plane reads."""
    scale = UM / np.sqrt(np.abs(_flux(modes)) * through_plane(this, modes, freq).real)
    return replace(modes, E=modes.E * scale, H=modes.H * scale)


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
    return replace(modes, E=fields[0], H=fields[1], u=lines[0], v=lines[1], symmetry=s.below)


def through_plane(this: Cut, modes: waveguide.Modes, freq: float) -> np.ndarray:
    """The factor by which H of each mode, travelling along the normal axis, changes when it is
    recorded: monitors take it half a cell to either side of the plane of E and interpolate."""
    s = this.section
    x = this.grid.axes[s.normal]
    if s.at == 0 or x.n == 1:
        return np.ones(modes.num_modes, dtype=np.complex128)
    k = 2 * np.pi * freq / C_0 * modes.n_eff.real * np.cos(modes.angle_theta)
    behind, ahead = x.edges[s.at] - x.centers[s.at - 1], x.centers[s.at] - x.edges[s.at]
    return (ahead * np.exp(-1j * k * behind) + behind * np.exp(1j * k * ahead)) / (behind + ahead)


def _to_lines(field: np.ndarray, x: np.ndarray, axis: int, below: int = 0, above: int = 0) -> np.ndarray:
    """Samples at the middle of the cells along ``axis`` interpolated to all lines ``x``; the outer
    lines take the value of the cell beside them, or none at a magnetic wall ``below`` or ``above``."""
    f = np.moveaxis(field, axis, 0)
    d = np.diff(x).reshape(-1, *[1] * (f.ndim - 1))
    inner = (f[:-1] * d[1:] + f[1:] * d[:-1]) / (d[1:] + d[:-1])
    return np.moveaxis(np.concatenate([f[:1] * (1 - below), inner, f[-1:] * (1 - above)]), 0, axis)


def _flux(modes: waveguide.Modes) -> np.ndarray:
    """The power of each mode (W) as a flux monitor takes it from E and H of one plane: the fields
    brought to the crossings of the grid lines, and their product summed with the trapezoidal
    rule. It is lower than the power on the Yee cells, which a mode has before, by a term of
    second order in the cell size. Along an axis with a single cell nothing is interpolated."""
    size = []
    for x, above in zip((modes.u, modes.v), modes.upper):
        d = np.diff(x)
        size.append(d if d.size == 1 else 0.5 * (np.append(d, 0.0) + np.insert(d, 0, 0.0)))
        if above:
            size[-1][-1] = 0.0                         # the last line is behind the magnetic wall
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
                below, above = int(modes.symmetry[axis] == 1), modes.upper[axis]
                if middle[axis] != flip:
                    field = _to_lines(field, x, axis, below, above)
                else:            # the last line is a wall without a sample, or the image of the one before
                    field = np.concatenate([field, above * field.take([-1], axis)], axis)
            parts.append(field)
        out.append(np.stack(parts))
    return tuple(out)


def _order(this: Cut, modes: waveguide.Modes, spec) -> tuple[np.ndarray, np.ndarray]:
    """The numbers of the modes in the order that ``spec`` asks for, and for each number whether it
    belongs to the part that comes first."""
    rule = spec.sort_spec
    first = np.ones(modes.num_modes, dtype=bool)
    if spec.filter_pol is not None:
        te = te_fraction(modes, this.section.normal)
        first = te >= 0.5 if spec.filter_pol == "te" else te <= 0.5
    elif rule.filter_key is not None:
        value = measure(this, modes, rule.filter_key, rule.bounding_box)
        first = (value >= rule.filter_reference if rule.filter_order == "over"
                 else value <= rule.filter_reference)
    falling = (rule.sort_reference is None and SORT_KEYS[rule.sort_key] if rule.sort_order is None
               else rule.sort_order == "descending")
    order = np.arange(modes.num_modes)                  # the largest effective index first
    if rule.sort_key != "n_eff" or rule.sort_reference is not None or not falling:
        value = measure(this, modes, rule.sort_key, rule.bounding_box)
        if rule.sort_reference is not None:
            value = np.abs(value - rule.sort_reference)
        order = np.argsort(-value if falling else value, kind="stable")
    return np.concatenate([order[first[order]], order[~first[order]]]), first


def measure(this: Cut, modes: waveguide.Modes, key: str, box=None) -> np.ndarray:
    """One number per mode: what :class:`openem.em.ModeSortSpec` calls ``key``."""
    if key in ("n_eff", "k_eff"):
        return modes.n_eff.real if key == "n_eff" else modes.n_eff.imag
    if key in ("TE_fraction", "TM_fraction"):
        te = te_fraction(modes, this.section.normal)
        return te if key == "TE_fraction" else 1.0 - te
    if key == "mode_area":
        return modes.effective_area() / UM ** 2
    # integrals of the squared components, each at its own place on the grid
    lines, middles = zip(*((x, 0.5 * (x[1:] + x[:-1])) for x in (modes.u, modes.v)))
    field, flip = (modes.H, True) if key == "wg_TM_fraction" else (modes.E, False)
    whole, part = np.zeros((2, 3, modes.num_modes))
    for c in range(3):
        weights = []
        for d, a in enumerate(this.section.axes):
            if _E_MIDDLE[c][d] != flip or lines[d].size == 2:
                ends = lines[d]                                 # the cell around its middle
            else:                                               # around a line, up to the middles
                ends = np.concatenate([lines[d][:1], middles[d]])
            inside = ends
            if box is not None:
                low, high = (box.center[a] + side * box.size[a] / 2 for side in (-1, 1))
                inside = np.clip(ends, low * UM, high * UM)
            weights.append((np.diff(ends), np.diff(inside)))
        for total, k in ((whole, 0), (part, 1)):
            total[c] = np.einsum("i,j,ijm->m", weights[0][k], weights[1][k], np.abs(field[c]) ** 2)
    if key == "fill_fraction_box":
        return part.sum(axis=0) / whole.sum(axis=0)
    return 1.0 - whole[2] / whole.sum(axis=0)


def te_fraction(modes: waveguide.Modes, normal: int) -> np.ndarray:
    """The share of the first transverse axis, in the order x, y, z, in the transverse electric
    field of each mode."""
    share = modes.te_fraction()
    return 1.0 - share if normal == 1 else share


def backward(this: Cut, spec, freqs, modes: list) -> list:
    """The modes that travel against the normal axis, for the ``modes`` that travel along it. In a
    waveguide at an angle they have profiles of their own."""
    if spec.angle_theta:
        return over_frequencies(this, spec, freqs, "-")
    return [m.reversed() for m in modes]


def over_frequencies(this: Cut, spec, freqs, direction: str = "+") -> list:
    """The modes at every frequency, in the order that follows each mode through the band when
    ``spec.sort_spec.track_freq`` asks for it; solved at fewer frequencies and interpolated where
    ``spec.interp_spec`` does, for a port at no fewer than it takes (:data:`INDEX_RTOL`)."""
    freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    at, known = solved_at(spec, freqs), {}

    def solved(at) -> list:
        known.update({f: solve(this, spec, f, direction) for f in at.tolist() if f not in known})
        return [known[f] for f in at.tolist()]

    out = _in_order(this, solved(at), at, spec)
    if at is freqs:
        return out
    while this.dt is not None and name_of(spec.interp_spec.sampling_spec) == "ChebSampling":
        between, index = _between(at, out)
        look = np.argsort(np.abs(index).min(axis=1))[:LOOKED_AT]
        off = [np.abs(there.n_eff[:, None] - index[i]).min(axis=0) / np.abs(index[i])
               for i, there in zip(look, solved(between[look]))]
        if np.max(off) <= INDEX_RTOL:
            break
        at = np.sort(np.concatenate([at, between]))
        if at.size >= freqs.size:
            return _in_order(this, solved(freqs), freqs, spec)
        out = _in_order(this, solved(at), at, spec)
    return _interpolated(this, out, at, freqs, spec.interp_spec.method)


def _in_order(this: Cut, out: list, at: np.ndarray, spec) -> list:
    """The modes ``out`` at the frequencies ``at``, each followed from one to the next, and those that are
    kept."""
    start = {"lowest": 0, "central": at.size // 2, "highest": at.size - 1}.get(_tracked_from(spec))
    if start is not None and at.size > 1 and out[0].num_modes > 1:
        rank = np.argsort(at)
        for path in (range(start + 1, at.size), range(start - 1, -1, -1)):
            before = out[rank[start]]
            for i in path:
                out[rank[i]] = before = _aligned(before, out[rank[i]])
    return _those_kept(this, out, spec)


def _between(at: np.ndarray, modes: list) -> tuple[np.ndarray, np.ndarray]:
    """The Chebyshev points between the ``n`` of ``at``, those of ``2 n - 1`` that are not among them, and the
    indices of the modes there, interpolated: ``(n - 1,)`` and ``(n - 1, num_modes)``."""
    from scipy.interpolate import BarycentricInterpolator

    n = 2 * at.size - 2
    along, between = (np.cos(np.pi * np.arange(k, -1, -2) / n) for k in (n, n - 1))
    index = BarycentricInterpolator(along, np.stack([m.n_eff for m in modes]))(between)
    return 0.5 * (at[0] + at[-1]) + 0.5 * (at[-1] - at[0]) * between, index


def _tracked_from(spec) -> str | None:
    """The frequency from which the modes are followed: ``track_freq``, or that of ``sort_spec``."""
    return spec.track_freq or spec.sort_spec.track_freq


def solved_at(spec, freqs: np.ndarray) -> np.ndarray:
    """The frequencies the modes are solved at: ``freqs`` themselves, or the fewer ones of
    ``spec.interp_spec``."""
    interp = spec.interp_spec
    return freqs if interp is None or interp.num_points >= freqs.size else interp.sampling_points(freqs)


def _those_kept(this: Cut, modes: list, spec) -> list:
    """The modes that ``spec.sort_spec.keep_modes`` leaves, as many at every frequency."""
    keep = spec.sort_spec.keep_modes
    if keep == "all":
        return modes
    if keep == "filtered":
        passes = np.stack([_order(this, m, spec)[1] for m in modes])
        if _tracked_from(spec) is None:                   # each frequency has those that pass first
            left = np.arange(passes.sum(axis=1).min())
        else:
            left = np.flatnonzero(passes.all(axis=0))
        if not left.size:
            raise ValueError("no mode passes the filter of ModeSpec.sort_spec: raise num_modes or "
                             "change filter_reference")
    else:
        left = np.arange(min(keep, modes[0].num_modes))
    return [_picked(m, left) for m in modes]


def _interpolated(this: Cut, modes: list, at: np.ndarray, freqs: np.ndarray, method: str) -> list:
    """The modes at ``freqs`` from those at the frequencies ``at``."""
    from scipy.interpolate import BarycentricInterpolator, CubicSpline, make_interp_spline

    rank = np.argsort(at)
    known = [modes[i] for i in rank]
    for i in range(1, len(known)):                      # the phase of each mode follows on
        turn = np.array([waveguide.overlap(_picked(known[i - 1], [m]), known[i].E[..., m:m + 1],
                                           known[i].H[..., m:m + 1])[0, 0]
                         for m in range(known[i].num_modes)])
        turn = np.abs(turn) / turn
        known[i] = replace(known[i], E=known[i].E * turn, H=known[i].H * turn)
    fit = {"linear": lambda x, y: make_interp_spline(x, y, k=1), "cubic": CubicSpline,
           "poly": BarycentricInterpolator}[method]
    middle, span = at.mean(), np.ptp(at)

    def over(name):
        values = [getattr(m, name) for m in known]
        return None if values[0] is None else fit(
            (at[rank] - middle) / span, np.stack(values))((freqs - middle) / span)

    n_eff, group, e, h = (over(name) for name in ("n_eff", "group_index", "E", "H"))
    return [_with_a_watt(this, replace(
        known[0], freq=float(f), n_eff=n_eff[i], E=e[i], H=h[i],
        group_index=None if group is None else group[i]), float(f)) for i, f in enumerate(freqs)]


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


def amplitudes(this: Cut, modes: list, back: list, freqs, e: np.ndarray, h: np.ndarray,
               conjugate: bool = True) -> dict:
    """The amplitudes of the modes in the fields on their plane: ``{"+": (num_modes, nf),
    "-": ...}`` for travelling along the normal axis and against it. Their squares are powers in
    W. ``modes`` and ``back`` hold the modes of the two directions at every frequency, ``e`` and ``h`` come from
    :func:`plane_fields`, and ``conjugate`` is that of :func:`openem.waveguide.overlap`."""
    out = {sign: np.zeros((modes[0].num_modes, len(modes)), dtype=np.complex128) for sign in "+-"}
    for f, (freq, here, there) in enumerate(zip(freqs, modes, back)):
        ends = np.zeros_like(e[:1, ..., :1])
        field_e = np.concatenate([e[..., f:f + 1], ends])
        parts = through_plane(this, here, float(freq))
        for m in range(here.num_modes):
            for sign, all_of, part in (("+", here, parts[m]), ("-", there, parts[m].conj())):
                mode = _picked(all_of, [m])
                power = waveguide.overlap(mode, mode.E, mode.H, conjugate)[0, 0]    # not 1: see _flux
                field_h = np.concatenate([h[..., f:f + 1] / part, ends])
                out[sign][m, f] = waveguide.overlap(mode, field_e, field_h, conjugate)[0, 0] / power
    return out


def to_the_plane(this: Cut, modes: waveguide.Modes, freq: float, at: float) -> np.ndarray | None:
    """By how much the amplitude of each mode, travelling along the normal axis, turns from the grid
    line where the fields are compared to the plane itself, at ``at`` um; None where they are one."""
    x = this.grid.axes[this.section.normal]
    off = at * UM - x.edges[this.section.at]
    if x.n == 1 or abs(off) < 1e-6 * float(np.min(x.dl)):
        return None
    return np.exp(2j * np.pi * freq / C_0 * modes.n_eff * np.cos(modes.angle_theta) * off)


def _power_on_cells(this: Cut, modes: waveguide.Modes, freq: float) -> np.ndarray:
    """What each mode carries on the Yee cells, in W: the product of E and H where the solver has
    them, which is what it conserves. A flux monitor reads 1 W of these modes (:func:`_flux`);
    with the edges of a conductor in the plane the two differ by some percent."""
    alone = (_picked(modes, [m]) for m in range(modes.num_modes))
    power = np.array([waveguide.overlap(one, one.E, one.H)[0, 0].real for one in alone]) / UM ** 2
    return power * through_plane(this, modes, freq).real


def _whole_mask(mask: np.ndarray, s: Section, component: int) -> np.ndarray:
    """What ``mask`` says of the samples of E along (u, v, w)[component] with the part behind the
    mirror planes put back, in the order of :func:`_whole`."""
    names = ["xyz"[a] for a in (*s.axes, s.normal)]
    for d, sign in enumerate(s.mirror):
        if sign:
            here = np.moveaxis(mask, d, 0)
            back = (np.concatenate([np.zeros_like(here[:1]), here[:0:-1]])
                    if YEE_ON_EDGE["E" + names[component]][s.axes[d]] else here[::-1])
            mask = np.moveaxis(np.concatenate([back, here]), 0, d)
    return mask


def separate_conductors(this: Cut) -> np.ndarray | None:
    """The conductors of the plane that do not reach its edge, numbered from 1 on the crossings of
    the grid lines and 0 elsewhere; None where there are none. What reaches the edge is one
    conductor with the wall that the modes have there: the ground of a line."""
    if this.pec is None:
        return None
    eu, ev, ew = (_whole_mask(np.asarray(m, dtype=bool), this.section, c) for c, m in enumerate(this.pec))
    # crossings at the even places, the edges between them at the odd ones
    joined = np.zeros([2 * n for n in ew.shape], dtype=bool)
    joined[::2, ::2], joined[1::2, ::2], joined[::2, 1::2] = ew, eu, ev
    labels, count = ndimage.label(joined)
    s = this.section                                     # a magnetic wall is no conductor
    edges = [edge for edge, magnetic in ((labels[0], s.below[0]), (labels[-1], s.above[0]),
                                         (labels[:, 0], s.below[1]), (labels[:, -1], s.above[1]))
             if not magnetic]
    at_the_edge = np.unique(np.concatenate([*edges, [0]]))
    labels = np.where(np.isin(labels, at_the_edge), 0, labels)[::2, ::2]
    return labels if labels.any() else None


def line_impedance(this: Cut, modes: waveguide.Modes) -> np.ndarray:
    """The impedance of every mode as one of a line (:meth:`openem.waveguide.Modes.impedance`), NaN
    on a plane without two conductors that are apart."""
    labels = separate_conductors(this)
    if labels is None:
        return np.full(modes.num_modes, np.nan + 0j)
    return modes.impedance(labels)


def attenuation(this: Cut, modes: waveguide.Modes, freq: float) -> np.ndarray:
    """The attenuation constant of every mode in 1/m, from all its losses: the field falls by
    ``exp(-alpha s)`` over a length ``s`` of the guide, which is ``8.686 alpha`` dB. The media are in the
    effective index, ``k0 Im(n_eff)``, and the walls that are good conductors add
    :meth:`openem.waveguide.Modes.wall_loss` with their surface resistance at ``freq``. NaN where such
    walls change one cell behind the plane. For a guide normal to the plane that does not bend."""
    out = 2 * np.pi * freq / C_0 * modes.n_eff.imag
    if this.walls is None:
        return np.full(modes.num_modes, np.nan)
    for metal, sigma, rim in this.walls:
        out = out + surface.surface_resistance(metal, freq) * modes.wall_loss(sigma, rim)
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


def _impedances(this: Cut, modes: list, freqs):
    """:func:`line_impedance` over (f, mode_index); None on a plane without two conductors."""
    from openem.em import data

    values = np.stack([line_impedance(this, m) for m in modes])
    if not np.isfinite(values).any():
        return None
    return data.ModeIndexDataArray(values, dict(f=np.asarray(freqs, dtype=float),
                                                mode_index=np.arange(modes[0].num_modes)))


def _attenuations(this: Cut, modes: list, spec, freqs):
    """:func:`attenuation` over (f, mode_index); None where there is none."""
    from openem.em import data

    if this.walls is None or this.walls and (spec.angle_theta or spec.bend_radius):
        return None
    values = np.stack([attenuation(this, m, float(f)) for m, f in zip(modes, freqs)])
    return data.ModeIndexDataArray(values, dict(f=np.asarray(freqs, dtype=float),
                                                mode_index=np.arange(modes[0].num_modes)))


def monitor_data(sim, grid, mon, raw, sampled):
    """What a mode monitor returns (:class:`openem.em.data.ModeData`): the amplitudes of its modes
    in the phasors ``raw`` of its plane (:func:`plane_fields`), and their indices."""
    from openem.em import data

    freqs = np.atleast_1d(np.asarray(mon.freqs, dtype=np.float64))
    this = cut(sim, grid, mon)
    of_port = str(mon.name).startswith(NAME_PREFIX)
    if of_port:
        this = replace(this, dt=float(sim.dt))
    modes = over_frequencies(this, mon.mode_spec, freqs)
    amps = amplitudes(this, modes, backward(this, mon.mode_spec, freqs, modes), freqs, *plane_fields(this, raw, sampled), mon.conjugated_dot_product)
    for f, (freq, here) in enumerate(zip(freqs, modes)):
        turn = to_the_plane(this, here, float(freq), mon.center[this.section.normal])
        if turn is not None:
            amps["+"][:, f] *= turn
            amps["-"][:, f] /= turn
        if of_port:                                     # what goes in comes out
            for sign in "+-":
                amps[sign][:, f] *= np.sqrt(_power_on_cells(this, here, float(freq)))
    kept = mon.store_fields_direction
    return data.ModeData(
        monitor=mon, n_complex=_over(freqs, modes, "n_eff"), n_group=_over(freqs, modes, "group_index"),
        amps=data.ModeAmpsDataArray(
            np.stack([amps[d].T for d in "+-"]),
            dict(direction=["+", "-"], f=freqs, mode_index=np.arange(modes[0].num_modes))),
        line_impedance=_impedances(this, modes, freqs),
        attenuation=_attenuations(this, modes, mon.mode_spec, freqs),
        **({} if kept is None else profiles(this, mon.mode_spec, modes, freqs, kept, mon.colocate)))


def solver_data(sim, grid, mon):
    """The modes on the plane of ``mon`` (a ``ModeSolverMonitor``, or anything with its fields)
    with their profiles, as :class:`openem.em.data.ModeSolverData`."""
    from openem.em import data

    freqs = np.atleast_1d(np.asarray(mon.freqs, dtype=np.float64))
    if mon.mode_spec.interp_spec is not None and mon.mode_spec.interp_spec.reduce_data:
        freqs = solved_at(mon.mode_spec, freqs)
    this = cut(sim, grid, mon)
    modes = over_frequencies(this, mon.mode_spec, freqs)
    te = np.stack([te_fraction(m, this.section.normal) for m in modes])
    area = np.stack([m.effective_area() for m in modes]) / UM ** 2
    index = dict(f=freqs, mode_index=np.arange(modes[0].num_modes))
    return data.ModeSolverData(
        monitor=mon, n_complex=_over(freqs, modes, "n_eff"), n_group=_over(freqs, modes, "group_index"),
        te_fraction=data.ModeIndexDataArray(te, index), mode_area=data.ModeIndexDataArray(area, index),
        line_impedance=_impedances(this, modes, freqs),
        attenuation=_attenuations(this, modes, mon.mode_spec, freqs),
        **profiles(this, mon.mode_spec, modes, freqs, mon.direction, mon.colocate))


def profiles(this: Cut, spec, modes: list, freqs, direction: str, colocate: bool) -> dict:
    """The six components of the modes that travel towards ``direction``, over ``(x, y, z, f,
    mode_index)``. ``modes`` are those that travel along the normal axis."""
    from openem.em import data

    s = this.section
    if direction == "-":
        modes = backward(this, spec, freqs, modes)
    first = modes[0]
    at = this.grid.axes[s.normal]
    places = {}
    for d, x in enumerate((first.u, first.v)):
        middle = 0.5 * (x[1:] + x[:-1])
        places[d] = {True: middle, False: middle if x.size == 2 else (x if colocate else x[:-1])}
    stack = [np.stack(part, axis=-1) for part in zip(*(
        at_crossings(m) if colocate else (m.E, m.H) for m in modes))]         # (3, u, v, mode, f)
    fields = {}
    for letter, field in zip("EH", stack):
        for c, a in enumerate((*s.axes, s.normal)):
            middle = [not colocate and _E_MIDDLE[c][d] == (letter == "E") for d in (0, 1)]
            where = [None] * 3
            where[s.normal] = np.array([at.edges[s.at] if colocate or YEE_ON_EDGE[
                letter + "xyz"[a]][s.normal] else at.centers[s.at]])
            for d, b in enumerate(s.axes):
                where[b] = places[d][middle[d]]
            values = field[c]
            values = values if s.axes[0] < s.axes[1] else values.swapaxes(0, 1)
            fields[letter + "xyz"[a]] = data.ScalarModeFieldDataArray(
                np.expand_dims(values, s.normal).swapaxes(-1, -2),
                dict(zip("xyz", (w / UM for w in where)), f=freqs, mode_index=np.arange(first.num_modes)))
    return fields
