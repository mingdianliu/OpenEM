# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A plane wave that keeps its angle at every frequency, over a periodic structure.

At an angle, the fields in one cell of a periodic structure are those of the cell before it, a
little later: by ``s a / c`` over a period ``a``, where ``s = n sin(theta)`` along that axis. Bloch
boundaries turn the delay into a phase, which is right for one frequency only. Here the time runs
late along the surface instead (Veysoglu, Shin and Kong, J. Electromagn. Waves Appl. 7, 1595,
1993):

    t' = t - s.(r - r0) / c ,

and in ``t'`` the wave comes in at normal incidence and every field is periodic. The equations are

    d/dt' (eps E + eta0 s x H) + sigma E / eps0 = curl H / eps0
    d/dt' (H - s x E / eta0)                    = -curl E / mu0 ,

with ``s`` in the plane of the periodic axes: two more terms, which tie E and H to each other at
one time. The step below therefore has both fields at every half step (the two time levels of
Roden, Gedney, Kesler, Maloney and Harms, IEEE Trans. Microw. Theory Tech. 46, 420, 1998). With

    U = eps E + eta0 s x H (and the polarization of the poles) ,   Q = H - s x E / eta0 ,

``U`` and ``Q`` go one whole step ahead with the curls of the half step between, and E and H are
then taken from them, cell by cell. In the cyclic axes ``(u, v, w)``, ``w`` across the surface,
this falls into two groups that do not see each other, (E_u, E_v, H_w) and (H_u, H_v, E_w):

    H_w = [Q_w + (s_u <E*_v> - s_v <E*_u>) / eta0] / (1 - s_u^2 <1/eps_v> - s_v^2 <1/eps_u>)
    E_u = E*_u - eta0 s_v <H_w> / eps_u ,   E_v = E*_v + eta0 s_u <H_w> / eps_v
    E_w = [U_w - eta0 (s_u <Q_v> - s_v <Q_u>)] / (eps_w - s_u^2 - s_v^2)
    H_u = Q_u + s_v <E_w> / eta0 ,          H_v = Q_v - s_u <E_w> / eta0

where ``E* = U / eps`` and ``<>`` is the mean of the two neighbours along the axis in which the two
components are half a cell apart. From the grid lines to the middle of a cell it is the plain mean;
from the middles to a line it weighs the two cells by their widths, which on a grid of unequal
cells makes the averages of one group the transposes of each other for the sum over the volume. So
the energy ``U.E + Q.H`` of the step is a positive form as long as both denominators are positive,
that is ``s^2 < eps`` everywhere, and the step is then stable up to a time step that
:func:`stable_step` gives. A medium with ``eps < s^2`` would reflect the wave totally; the fields
in ``t'`` have no such limit and grow, so it is refused.

Conductivity and poles enter as in the ordinary step (they only change the ``eps`` above and what
is taken off ``U``), once for each of the two time levels. The absorbing layers stretch the
derivatives along ``w``, which the change of time leaves as they are.

:class:`Tables` is what both solvers need, :class:`NumpyStep` the step of openem/cpu_solver.py; the
GPU step is kernels/tilted.cu, launched by openem/tilted_gpu.py.
"""

from __future__ import annotations

import numpy as np

from openem import cpml
from openem.model import Scene

__all__ = ["NumpyStep", "Tables", "check", "phase", "refuse_unsupported", "stable_step", "to_space"]

F32 = np.float32


def refuse_unsupported(sc: Scene) -> None:
    """Raise ``NotImplementedError`` for what cannot be beside a wave of a fixed angle."""
    missing = [what for flag, what in (
        (bool(sc.dipoles or sc.sources or sc.tfsf_sources or len(sc.mode_sources) != 1),
         "other sources"),
        (sc.any_bloch, "Bloch boundaries (use periodic ones: the angle is in the time)"),
        (bool(sc.absorbers), "absorber boundaries or a PML with a loss (use a PML without)"),
        (sc.any_tensor, "fully anisotropic media"),
        (sc.any_modulation, "media that change in time"),
        (sc.any_nonlinear, "nonlinear media"),
        (sc.surface_loss is not None and (sc.surface_loss.n_entry or sc.surface_loss.n_edge),
         "conductors with a finite conductivity"),
        (sc.conformal is not None, "the conformal treatment of conductors"),
        (bool(sc.field_time_monitors or sc.flux_time_monitors or sc.mode_time_monitors
              or sc.carrier_time_monitors),
         "monitors in time"),
        (bool(sc.one_way), "one-way absorbing planes"),
    ) if flag]
    if missing:
        raise NotImplementedError(
            "a plane wave with a fixed angle (FixedAngleSpec) does not go with: "
            + ", ".join(missing))


def _coefficients(sc: Scene) -> tuple[list, list]:
    """Per component ``1 / (eps + sigma dt / 2 eps0 + G)`` and ``sigma dt / eps0 + G``, with the
    coupling ``G`` of the poles: what E is of ``U``, and what the E before the step takes off
    ``U``. Zero in perfect conductors. On slanted interfaces of a dispersive medium the first is
    the part of E that the present D makes (:class:`NumpyStep`), and the second is zero."""
    inv, back = [], []
    g = sc.dispersion.g_dense(sc.shape) if sc.any_dispersion else (0.0, 0.0, 0.0)
    for c, (eps, sigma) in enumerate(((sc.eps_ex, sc.sigma_ex), (sc.eps_ey, sc.sigma_ey),
                                      (sc.eps_ez, sc.sigma_ez))):
        eps = np.asarray(eps, dtype=np.float64)
        s = np.zeros_like(eps) if sigma is None else sigma * sc.dt / (2.0 * cpml.EPSILON_0)
        inv.append(1.0 / (eps + s + g[c]))
        back.append(2.0 * s + g[c])
    if sc.any_dispersion_mix:
        mix = sc.dispersion_mix
        _, k2, _, over = mix.coefficients()
        for c in range(3):
            here = mix.comp == c
            inv[c].reshape(-1)[mix.cell[here]] = (k2 * over)[here]
            back[c].reshape(-1)[mix.cell[here]] = 0.0
    for c, idx in enumerate((sc.pec_ex, sc.pec_ey, sc.pec_ez)):
        if idx is not None and idx.size:
            inv[c].reshape(-1)[idx] = 0.0
            back[c].reshape(-1)[idx] = 0.0
    return inv, back


def _ahead(f: np.ndarray, axis: int) -> np.ndarray:
    """The mean of every sample and the next one along a periodic axis."""
    return 0.5 * (f + np.roll(f, -1, axis))


def _behind(f: np.ndarray, axis: int, share: np.ndarray) -> np.ndarray:
    """The mean of every sample and the one before it along a periodic axis; ``share`` is the part
    of the one before (:func:`_share_before`)."""
    shape = [1, 1, 1]
    shape[axis] = -1
    share = share.reshape(shape)
    return (1 - share) * f + share * np.roll(f, 1, axis)


def _share_before(axis) -> np.ndarray:
    """At every grid line of a periodic axis, the width of the cell before it over that of both
    cells beside it."""
    dl = np.asarray(axis.dl, dtype=np.float64)
    return np.roll(dl, 1) / (dl + np.roll(dl, 1))


class Tables:
    """The coefficients of the step, and the wave that comes in.

    ``axes`` is ``(u, v, w)`` and ``s`` the pair ``(s_u, s_v)``. ``inv`` and ``back`` are those of
    :func:`_coefficients` per component x, y, z; ``inv_h`` is one over the denominator of H_w,
    ``inv_w`` that of E_w. ``before`` is :func:`_share_before` along ``u`` and ``v``. ``wave`` holds the four injections as ``(field, component, plane,
    factor, samples)``: what is added to ``U`` (field 0) or ``Q`` (field 1) of a time level whose
    curls are taken at half step ``m`` is ``factor * samples[m]``.
    """

    def __init__(self, sc: Scene, num_steps: int):
        refuse_unsupported(sc)
        tilt = sc.tilt
        if 2 * num_steps > len(tilt.amp_e):
            raise ValueError(f"asked to run {num_steps} steps, but the samples of the plane wave "
                             f"only cover {len(tilt.amp_e) // 2}")
        w = tilt.axis
        self.axes = u, v, w = (w + 1) % 3, (w + 2) % 3, w
        for ax in (u, v):
            if not sc.grid.axes[ax].is_periodic:
                raise NotImplementedError(
                    f"a plane wave with a fixed angle needs periodic boundaries along the "
                    f"surface; axis {'xyz'[ax]} is {sc.grid.axes[ax].boundary_lo}")
        self.s = su, sv = float(tilt.shift[u]), float(tilt.shift[v])
        self.before = [_share_before(sc.grid.axes[ax]) for ax in (u, v)]
        self.inv, self.back = _coefficients(sc)
        den_h = 1.0 - su ** 2 * _ahead(self.inv[v], u) - sv ** 2 * _ahead(self.inv[u], v)
        solid = self.inv[w] == 0.0
        den_w = np.where(solid, 1.0, 1.0 / np.where(solid, 1.0, self.inv[w]) - su ** 2 - sv ** 2)
        if den_h.min() <= 0.0 or den_w.min() <= 0.0:
            raise NotImplementedError(
                "a plane wave with a fixed angle: the simulation holds a medium in which this "
                f"wave cannot travel (a permittivity at or below n^2 sin^2(theta) = "
                f"{su ** 2 + sv ** 2:.4g}); it would be totally reflected there")
        self.inv_h = 1.0 / den_h
        self.inv_w = np.where(solid, 0.0, 1.0 / den_w)
        self.wave = self._wave(sc)

    def _wave(self, sc: Scene) -> list:
        src, tilt = sc.mode_sources[0], sc.tilt
        axis = sc.grid.axes[tilt.axis]
        u, v, _ = self.axes
        ks = int(src.plane_index)
        kh = ks - 1 if src.direction > 0 else ks
        way = float(src.direction)
        to_u = way * sc.dt / cpml.EPSILON_0 / float(axis.dl_dual[ks])
        to_q = way * sc.dt / cpml.MU_0 / float(axis.dl[kh])
        e_u, e_v, h_u, h_v = (float(np.real(p.reshape(-1)[0])) for p in
                              (src.ey_inc, src.ez_inc, src.hy_inc, src.hz_inc))
        # the profile of H is that of the wave towards +w, whatever the direction
        return [(0, u, ks, +to_u * h_v * way, tilt.amp_h), (0, v, ks, -to_u * h_u * way, tilt.amp_h),
                (1, u, kh, -to_q * e_v, tilt.amp_e), (1, v, kh, +to_q * e_u, tilt.amp_e)]


def stable_step(cells, shift, axis: int, index_sq: float) -> float:
    """The largest stable time step (s) of the step above in a uniform grid of the ``cells``
    ``(dx, dy, dz)`` in m, filled with the permittivity ``index_sq``, for the delay ``shift``.

    A wave of the grid with the phases ``2 a`` per cell has ``W (U, Q) = C (E, H)`` with
    ``W = (2 / c dt) sin(w dt / 2)``, so the step is stable while ``c dt`` is below two over the
    largest ``W``. That is sought over the phases; the largest one is in the body of the range,
    not at its end, since the averages vanish there."""
    u, v, w = (axis + 1) % 3, (axis + 2) % 3, axis
    su, sv = float(shift[u]), float(shift[v])
    s2 = su * su + sv * sv
    if s2 >= index_sq:
        return 0.0
    ends = np.linspace(0.0, 0.5 * np.pi, 25)
    signed = np.concatenate([-ends[:0:-1], ends])
    au, av, aw = (a.ravel() for a in np.meshgrid(signed, signed, ends, indexing="ij"))
    k = [2.0 / float(cells[ax]) * np.sin(a) for ax, a in ((u, au), (v, av), (w, aw))]
    n = au.size
    curl = np.zeros((n, 3, 3), complex)
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        curl[:, a, b], curl[:, b, a] = -1j * k[c], 1j * k[c]
    big = np.zeros((n, 6, 6), complex)
    big[:, :3, 3:], big[:, 3:, :3] = curl, -curl
    form = np.zeros((n, 6, 6))
    for i, value in enumerate((1 / index_sq, 1 / index_sq, 0.0, 1.0, 1.0, 0.0)):
        form[:, i, i] = value
    one, none = np.ones(n), np.zeros(n)
    pu, pv = np.cos(au), np.cos(av)
    for row, den in (((-sv / index_sq * pv, su / index_sq * pu, none, none, none, one),
                      1.0 - s2 / index_sq),
                     ((none, none, one, sv * pv, -su * pu, none), index_sq - s2)):
        r = np.stack(row, axis=1)
        form += r[:, :, None] * r[:, None, :] / den
    top = float(np.abs(np.linalg.eigvals(big @ form).imag).max())
    return 2.0 / (top * cpml.C_0)


def check(sc: Scene) -> None:
    """Refuse a scene whose time step is too long for :func:`stable_step` in its smallest cell and
    lowest permittivity, and one that holds what :class:`Tables` does not take."""
    t = Tables(sc, sc.num_time_steps)
    lowest = min(float(1.0 / a[a > 0.0].max()) for a in t.inv if np.any(a > 0.0))
    limit = stable_step([float(np.min(a.dl)) for a in sc.grid.axes], sc.tilt.shift, sc.tilt.axis,
                        lowest)
    if sc.dt > limit * (1.0 + 1e-9):
        raise NotImplementedError(
            f"a plane wave with a fixed angle: the time step {sc.dt:.4g} s is too long for this "
            f"angle, grid and materials (stable up to {limit:.4g} s); multiply Simulation.courant "
            f"by {0.99 * limit / sc.dt:.3f}")


def phase(sc: Scene, freqs, coords) -> np.ndarray:
    """``exp(2 pi i f s.(r - r0) / c)``, ``(nf, nx, ny, nz)``, on the points of three coordinate
    vectors (m): what turns a spectrum over ``t'`` into one over ``t``."""
    freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    late = 0.0
    for ax, x in enumerate(coords):
        shape = [1, 1, 1]
        shape[ax] = -1
        late = late + (sc.tilt.shift[ax] / cpml.C_0
                       * (np.asarray(x, dtype=np.float64) - sc.tilt.origin[ax])).reshape(shape)
    return np.exp(2j * np.pi * freqs[:, None, None, None] * late)


def to_space(sc: Scene, field_phasors: dict) -> dict:
    """The spectra ``{name: (6, nf, ni, nj, nk)}`` of the field monitors over the ordinary time."""
    return {m.name: _to_space(sc, field_phasors[m.name], m.freqs, m.origin)
            for m in sc.field_monitors}


def _to_space(sc: Scene, data: np.ndarray, freqs, first) -> np.ndarray:
    """The six components of a field monitor whose box begins at the cell ``first``, each with the
    phase of its own Yee point."""
    out = np.empty_like(data)
    size = data.shape[2:]
    for c in range(6):
        along = c % 3
        coords = []
        for ax, axis in enumerate(sc.grid.axes):
            centred = (ax == along) == (c < 3)       # E_a in the middle along a, H_a across it
            points = axis.centers if centred else axis.edges[:-1]
            coords.append(np.asarray(points)[first[ax]:first[ax] + size[ax]])
        out[c] = data[c] * phase(sc, freqs, coords)
    return out


class NumpyStep:
    """The step in numpy, for :func:`openem.cpu_solver.run`: ``half(n)`` brings the fields of the
    odd half steps to ``(n + 1/2) dt``, ``whole(n)`` those of the even ones to ``(n + 1) dt``.
    ``e`` is the E of the whole steps and ``h`` the H of the half steps, as in the ordinary step."""

    def __init__(self, sc: Scene, num_steps: int):
        from openem import cpu_solver as cs

        self.cs, self.t, self.dt = cs, Tables(sc, num_steps), sc.dt
        t = self.t
        self.inv, self.back = ([a.astype(F32) for a in v] for v in (t.inv, t.back))
        self.inv_h, self.inv_w = t.inv_h.astype(F32), t.inv_w.astype(F32)
        self.before = [a.astype(F32) for a in t.before]
        self.tabs = cs._axis_tables(sc)
        self.levels = []
        for _ in range(2):
            level = cs.SimpleNamespace(
                **{k: [np.zeros(sc.shape, F32) for _ in range(3)] for k in ("u", "q", "e", "h")},
                slabs_h=cs._pml_slabs(sc, "H"), slabs_e=cs._pml_slabs(sc, "E"),
                poles=cs._poles(sc), mixed=cs._mixed(sc))
            for m in level.mixed:
                m.total = m.total.astype(np.float64)
            self.levels.append(level)
        self.walls = np.flatnonzero(np.asarray(
            sc.grid.axes[t.axes[2]].index_tables()["pec"]) == 0.0)
        self.e, self.h = self.levels[0].e, self.levels[1].h
        self.work = [np.empty(sc.shape, F32) for _ in range(2)]

    def half(self, n: int) -> None:
        self._advance(self.levels[1], self.levels[0], 2 * n)

    def whole(self, n: int) -> None:
        self._advance(self.levels[0], self.levels[1], 2 * n + 1)

    def _curl(self, f: list, c: int, diff, slabs: list) -> np.ndarray:
        """Component ``c`` of the curl of ``f``, on the absorbing layers with their stretch."""
        a, b = (c + 1) % 3, (c + 2) % 3
        first, second = self.work
        diff(f[b], a, self.tabs[a], first)
        self.cs._stretch(first, slabs[a], 2 * c)
        diff(f[a], b, self.tabs[b], second)
        self.cs._stretch(second, slabs[b], 2 * c + 1)
        return np.subtract(first, second, out=first)

    def _advance(self, new, now, m: int) -> None:
        """The level ``new`` one whole step ahead, with the curls of the level ``now`` at the half
        step ``m``."""
        cs, t = self.cs, self.t
        to_u, to_q = F32(self.dt / cpml.EPSILON_0), F32(self.dt / cpml.MU_0)
        for p in new.poles:                              # P <- A P + B E, and what it takes
            dp = p.am1 * p.p + p.b * new.e[p.comp].reshape(-1)[p.cells][p.owner]
            p.p += dp
            new.u[p.comp].reshape(-1)[p.cells] -= np.add.reduceat(2.0 * dp.real, p.first)
        for x in new.mixed:
            old = new.e[x.comp].reshape(-1)[x.cells][None, :]
            x.sums = cs._half(x.arith, old), cs._half(x.harm, x.d)
            new.u[x.comp].reshape(-1)[x.cells] = 0.0     # collects the curl of this step
        for c in range(3):
            new.u[c] -= self.back[c] * new.e[c]
            new.u[c] += to_u * self._curl(now.h, c, cs._backward, new.slabs_e)
            new.q[c] -= to_q * self._curl(now.e, c, cs._forward, new.slabs_h)
        for field, c, plane, factor, samples in t.wave:
            (new.u, new.q)[field][c][cs._take(t.axes[2], plane)] += F32(factor * samples[m])
        extra = []
        for x in new.mixed:
            # E = k2 d + sq with d = (D - k1 sq - rest sp) inv; the part without D goes into U
            u = new.u[x.comp].reshape(-1)
            x.total += u[x.cells]
            sp, sq = x.sums
            u[x.cells] = (x.total + sq / (x.k2 * x.inv) - x.k1 * sq - x.rest * sp)[0]
            extra.append((x, sq))
        self._solve(new)
        for p in new.poles:
            p.p += p.b * new.e[p.comp].reshape(-1)[p.cells][p.owner]
        for x, sq in extra:
            e = new.e[x.comp].reshape(-1)[x.cells][None, :]
            x.d = (e - sq) / x.k2
            x.arith.p += x.arith.b * e[:, x.arith.owner]
            x.harm.p += x.harm.b * x.d[:, x.harm.owner]

    def _solve(self, f) -> None:
        """E and H of a level from its ``U`` and ``Q``."""
        (u, v, w), (su, sv), eta = self.t.axes, self.t.s, cpml.ETA_0
        before_u, before_v = self.before
        half = [self.inv[c] * f.u[c] for c in (u, v)]
        for a in half:
            a[self.cs._take(w, self.walls)] = 0.0
        np.multiply(self.inv_h, f.q[w] + F32(su / eta) * _ahead(half[1], u)
                    - F32(sv / eta) * _ahead(half[0], v), out=f.h[w])
        np.subtract(half[0], F32(eta * sv) * self.inv[u] * _behind(f.h[w], v, before_v), out=f.e[u])
        np.add(half[1], F32(eta * su) * self.inv[v] * _behind(f.h[w], u, before_u), out=f.e[v])
        for c in (u, v):
            f.e[c][self.cs._take(w, self.walls)] = 0.0
        np.multiply(self.inv_w, f.u[w] - F32(eta * su) * _behind(f.q[v], u, before_u)
                    + F32(eta * sv) * _behind(f.q[u], v, before_v), out=f.e[w])
        np.add(f.q[u], F32(sv / eta) * _ahead(f.e[w], v), out=f.h[u])
        np.subtract(f.q[v], F32(su / eta) * _ahead(f.e[w], u), out=f.h[v])
