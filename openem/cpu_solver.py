# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The time loop in plain numpy, for a machine without a GPU.

:func:`run` takes the same :class:`openem.model.Scene` as :func:`openem.solver.run` and returns the
same :class:`openem.results.Result`, so everything before the solve (scene building) and after it
(normalization, read-out, ports) is shared. It is selected with ``OPENEM_ENGINE=cpu``; the GPU
solver stays the default and is not touched by this module.

The step follows the GPU kernels term by term (kernels/yee.cu, kernels/source_dft.cu and the order
of ``solver._step_body``):

- single-precision fields on the same Yee layout, the same update coefficients ``ca`` / ``cb`` and
  the same boundary tables (:meth:`openem.grid.Axis.index_tables`);
- the same CPML recursion, kept only on the absorber layers (outside them it is the identity);
- sources and monitors at the same instants: E at ``(n+1) dt``, H at ``(n+1/2) dt``;
- the same early-termination criteria on the same quantities, checked every 400 steps.

What is left to differ is rounding: numpy has no fused multiply-add, and the frequency-domain sums
are accumulated in batches by a matrix product instead of one step at a time. Results agree with
the GPU to single-precision rounding accumulated over the run, not bit for bit.

It covers:

- isotropic media with conductivity, perfect conductors, and conductors with a finite
  conductivity (a loss on their faces, at one frequency or following it over a band,
  :mod:`openem.scene.surface`);
- dispersive media (:class:`openem.model.Dispersion`), which is also how a loss tangent is held
  over a band (:mod:`openem.scene.wideband`), with their slanted interfaces
  (:class:`openem.model.DispersionMix`);
- fully anisotropic media (:class:`openem.model.TensorEps`) and media that change in time
  (:class:`openem.model.TimeModulation`);
- nonlinear media (:class:`openem.model.Nonlinearity`);
- absorbing boundaries (PML and layers of growing loss), conducting, magnetic-wall and periodic
  boundaries, periodic boundaries with a phase shift from one cell to the next (Bloch boundaries),
  and planes that absorb one wave or one mode (:mod:`openem.oneway`);
- point dipoles (electric and magnetic, which is also how a lumped port drives), plane waves
  along z, and sources injected as a field profile on one plane (mode sources, beams, and plane
  waves at an angle or along x or y);
- boxes of an incident wave (total and scattered field), and the fixed-angle plane wave of
  :mod:`openem.tilted`;
- frequency-domain field monitors and flux monitors with apodization, and monitors in time of
  fields, fluxes, mode amplitudes and free carriers.

With a phase shift between cells the fields are complex (:data:`C64`): the same step runs on
complex arrays, the phase enters only where a difference wraps round the period, and everything
else has real coefficients and so acts on the real and the imaginary part alike. It follows
``solver._run_bloch`` and kernels/bloch.cu in what is injected and sampled when.

Everything else raises ``NotImplementedError`` before the first step (:func:`refuse_unsupported`).
Run those scenes on the GPU solver.

Speed: about fifty whole-array passes per step, so of the order of ten million cell updates per
second on one core. A structure of a few hundred thousand cells takes a few minutes.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

from openem import apodization as apod_mod
from openem import cpml, knobs, oneway, plane_time, tfsf1d, tfsf_column, tfsf_oblique
from openem import shutoff as shutoff_mod
from openem.flux import cells_beside
from openem.fronts import Front
from openem.grid import transverse_axes
from openem.model import COMPONENTS, Scene
from openem.results import Phasors, Result

__all__ = ["refuse_unsupported", "run"]

#: Steps between two early-termination checks; the same number as ``solver.SHUTOFF_INTERVAL``
#: (tests/test_cpu_solver.py compares the two without importing the GPU module).
SHUTOFF_INTERVAL = 400
#: Derivative axis of each of the six psi slots (hx_y hx_z hy_z hy_x hz_x hz_y, the same order on
#: the E side), as in coeffs._PSI_AX.
PSI_AXIS = (1, 2, 2, 0, 0, 1)
#: Memory a frequency-domain monitor may use for the steps it holds back between two batches.
DFT_RING_BYTES = 32e6
F32 = np.float32
#: The fields of a run with a phase shift between cells
C64 = np.complex64


def refuse_unsupported(sc: Scene) -> None:
    """Raise ``NotImplementedError`` when the scene needs something this solver does not have."""
    missing = [what for flag, what in (
        (any(not sl.magnetic for sl in sc.absorbers), "absorber slabs in which E decays too"),
    ) if flag]
    if missing:
        raise NotImplementedError(
            "the CPU solver (OPENEM_ENGINE=cpu) does not cover: " + ", ".join(missing)
            + ". Run this simulation on the GPU solver")
    if sc.any_bloch and sc.sources:
        # the same wave in every cell cannot go with a phase shift from one cell to the next
        raise NotImplementedError(
            "a plane wave at normal incidence together with a phase shift between the cells of a "
            "periodic axis: the wave has the same phase in every cell. Give the plane wave the "
            "angle that goes with the phase shift, or take the phase shift away")
    if sc.any_bloch and any(m.real_fields_only for m in sc.mode_sources):
        # those terms were only ever checked on real fields (model.ModeSource.bb_complex)
        raise NotImplementedError(
            "a mode source with a profile that changes over the band together with a phase shift "
            "between the cells of a periodic axis")


# ---------------------------------------------------------------------------------------------
# Setup: coefficients, boundary tables, absorber layers
# ---------------------------------------------------------------------------------------------

def _along(v, axis: int) -> np.ndarray:
    """A 1D array as single precision, shaped to broadcast along ``axis`` of a field array."""
    shape = [1, 1, 1]
    shape[axis] = -1
    return np.asarray(v, dtype=np.float64).astype(F32).reshape(shape)


def _take(axis: int, index) -> tuple:
    """Index tuple that selects ``index`` (an int or a slice) along ``axis``."""
    out = [slice(None)] * 3
    out[axis] = index
    return tuple(out)


def _e_coeffs(sc: Scene) -> tuple[list, list]:
    """``ca`` and ``cb`` of the three E components (the formula at the top of kernels/yee.cu, in
    double precision and then rounded): 0 and 1 where another part of the step makes E from the
    curl (:func:`_mixed`, :func:`_tensor`), both zero on perfectly conducting cells;
    the conducting edges on the rim of a foil keep a small ``cb``, or pass the curl of H
    straight out when their loss follows the frequency (:class:`openem.model.SurfaceLoss`)."""
    ca, cb = [], []
    coupling = sc.dispersion.g_dense(sc.shape) if sc.any_dispersion else (0.0, 0.0, 0.0)
    for eps, sigma, g in ((sc.eps_ex, sc.sigma_ex, coupling[0]),
                          (sc.eps_ey, sc.sigma_ey, coupling[1]),
                          (sc.eps_ez, sc.sigma_ez, coupling[2])):
        eps = np.asarray(eps, dtype=np.float64)
        s = np.zeros_like(eps) if sigma is None else sigma * sc.dt / (2.0 * cpml.EPSILON_0)
        den = eps + s + g
        ca.append(((eps - s) / den).astype(F32))
        cb.append(((sc.dt / cpml.EPSILON_0) / den).astype(F32))
    for table in (sc.dispersion_mix, sc.tensor):
        if table is not None:
            for c in range(3):
                here = table.cell[table.comp == c]
                ca[c].reshape(-1)[here] = 0.0
                cb[c].reshape(-1)[here] = 1.0
    cells = int(np.prod(sc.shape))
    for c, idx in enumerate((sc.pec_ex, sc.pec_ey, sc.pec_ez)):
        if idx is None or idx.size == 0:
            continue
        idx = np.ascontiguousarray(idx, dtype=np.int64)
        if idx.min() < 0 or idx.max() >= cells:
            raise ValueError(f"pec_e{'xyz'[c]} flat index out of range ({idx.min()}..{idx.max()}, "
                             f"cell count {cells})")
        ca[c].reshape(-1)[idx] = 0.0
        cb[c].reshape(-1)[idx] = 0.0
    loss = sc.surface_loss
    if loss is not None and loss.n_edge:
        # the conducting edges on the rim of a foil: E = (resistance per length) x current
        ones = np.ones(loss.n_edge)
        rim = (0.0 * ones, ones) if loss.wide else loss.edge_coeffs(sc.dt, sc.rim_eps())
        for c in range(3):
            pick = loss.edge_comp == c
            idx = np.ascontiguousarray(loss.edge_cell[pick], dtype=np.int64)
            if np.any(ca[c].reshape(-1)[idx] != 0.0) or np.any(cb[c].reshape(-1)[idx] != 0.0):
                raise ValueError(f"an edge on a rim (E{'xyz'[c]}) is not a perfectly conducting "
                                 "cell")
            # with relaxation terms the E of the edge is made from the curl after the update
            ca[c].reshape(-1)[idx] = rim[0][pick].astype(F32)
            cb[c].reshape(-1)[idx] = rim[1][pick].astype(F32)
    conf = sc.conformal
    if conf is not None and conf.n_edge:
        # edges partly in a perfect conductor: the curl of H times their part outside
        for c in range(3):
            pick = conf.edge_comp == c
            idx = np.ascontiguousarray(conf.edge_cell[pick], dtype=np.int64)
            cb[c].reshape(-1)[idx] *= conf.edge_part[pick].astype(F32)
    return ca, cb


def _poles(sc: Scene, parts: int = 1) -> list:
    """Per E component that has dispersive cells: their flat indices, the first pole of every
    cell, the cell of every pole, and the coefficients and the state of the poles
    (:class:`openem.model.Dispersion`, stepped as in kernels/dispersion.cu).

    The polarization of a cell is twice the real part of its poles, which is linear over the
    reals only. A complex field therefore keeps two states (``parts=2``): one driven by its real
    part and one by its imaginary part.
    """
    if not sc.any_dispersion:
        return []
    d = sc.dispersion
    d.validate(sc.shape)
    count = np.diff(d.pole_ofs)
    if np.any(count <= 0):
        raise ValueError("a dispersive cell without a pole")
    out = []
    for c in range(3):
        mine = np.flatnonzero(d.comp == c)
        if mine.size == 0:
            continue
        n = count[mine]
        first = np.concatenate([[0], np.cumsum(n)[:-1]]).astype(np.int64)
        # the poles of entry e are pole_ofs[e] .. pole_ofs[e + 1] - 1
        poles = np.repeat(d.pole_ofs[mine] - first, n) + np.arange(int(n.sum()))
        out.append(SimpleNamespace(
            comp=c, cells=np.ascontiguousarray(d.cell[mine], dtype=np.int64),
            first=first, owner=np.repeat(np.arange(mine.size), n),
            am1=d.am1[poles].astype(np.complex64), b=d.b[poles].astype(np.complex64),
            p=np.zeros(poles.size if parts == 1 else (parts, poles.size), np.complex64)))
    return out


def _mixed(sc: Scene, parts: int = 1) -> list:
    """Per E component with cells on a slanted interface of a dispersive medium
    (:class:`openem.model.DispersionMix`, stepped as in kernels/dispersion_mix.cu): their
    indices, the four coefficients, and both sets of poles with their state. ``parts`` as in
    :func:`_poles`."""
    if not sc.any_dispersion_mix:
        return []
    d = sc.dispersion_mix
    d.validate(sc.shape)
    k = d.coefficients()

    def chosen(mine, ofs, am1, b, twice):
        """The poles of the cells ``mine``; their sum counts ``twice`` the real part."""
        n = np.diff(ofs)[mine]
        first = np.concatenate([[0], np.cumsum(n)[:-1]]).astype(np.int64)
        at = np.repeat(ofs[mine] - first, n) + np.arange(int(n.sum()))
        return SimpleNamespace(owner=np.repeat(np.arange(mine.size), n), twice=twice,
                               am1=am1[at].astype(np.complex64), b=b[at].astype(np.complex64),
                               p=np.zeros((parts, at.size), np.complex64))

    out = []
    for c in range(3):
        mine = np.flatnonzero(d.comp == c)
        if mine.size:
            out.append(SimpleNamespace(
                comp=c, cells=np.ascontiguousarray(d.cell[mine], dtype=np.int64),
                k1=k[0][mine].astype(F32), k2=k[1][mine].astype(F32), rest=k[2][mine].astype(F32),
                inv=k[3][mine].astype(F32), arith=chosen(mine, d.p_ofs, d.pa, d.pb, 2.0),
                harm=chosen(mine, d.q_ofs, d.qa, d.qb, 1.0), sums=None,
                total=np.zeros((parts, mine.size), F32), d=np.zeros((parts, mine.size), F32)))
    return out


def _half(poles, drive: np.ndarray) -> np.ndarray:
    """``P <- A P + B drive`` on the poles of :func:`_mixed`; their sum per cell comes back."""
    poles.p += poles.am1 * poles.p + poles.b * drive[:, poles.owner]
    return np.stack([np.bincount(poles.owner, weights=poles.twice * p.real,
                                 minlength=drive.shape[1]) for p in poles.p]).astype(F32)


def _tensor(sc: Scene) -> SimpleNamespace | None:
    """Fully anisotropic cells (:class:`openem.model.TensorEps`, stepped as in
    kernels/tensor.cu): their components and cells, the two rows of coefficients, and for each
    pair of components the four cells that the average of the other component reads, with their
    weights."""
    if not sc.any_tensor:
        return None
    t = sc.tensor
    m1, m2 = t.rows(sc.dt)
    tables = [axis.index_tables(bloch_k=float(k)) if k else axis.index_tables()
              for axis, k in zip(sc.grid.axes, sc.bloch_k)]
    at = np.unravel_index(t.cell.astype(np.int64), sc.shape)
    reads = []                                     # (entries, other component, cells, weights)
    for a in range(3):
        mine = np.flatnonzero(t.comp == a)
        for b in range(3):
            if mine.size == 0:
                continue
            if a == b:
                reads.append((mine, b, [t.cell[mine]], [np.ones(mine.size, F32)]))
                continue
            cells, weights = [], []
            for ahead in (False, True):            # from the edge to the middle along a
                for back in (False, True):         # from the middle to the edge along b
                    pos = [v[mine] for v in at]
                    w = np.full(mine.size, 0.25)
                    if ahead:
                        w = w * tables[a]["mnx"][pos[a]]
                        pos[a] = tables[a]["nxt"][pos[a]]
                    if back:
                        w = w * tables[b]["mpv"][pos[b]]
                        pos[b] = tables[b]["prv"][pos[b]]
                    cells.append(np.ravel_multi_index(tuple(pos), sc.shape))
                    weights.append(w.astype(C64 if np.iscomplexobj(w) else F32))
            reads.append((mine, b, cells, weights))
    near = None if t.near is None else (t.near * (sc.dt / cpml.EPSILON_0)).astype(F32)
    return SimpleNamespace(comp=t.comp, cell=t.cell.astype(np.int64), reads=reads, near=near,
                           m1=m1.astype(F32), m2=m2.astype(F32), n=t.n_entry)


def _dot(t, m: np.ndarray, f: list, own: bool = True) -> np.ndarray:
    """The rows ``m`` times the three components ``f`` averaged onto each entry of a
    :func:`_tensor`; without the entry's ``own`` component when that is False."""
    out = np.zeros(t.n, f[0].dtype)
    for mine, b, cells, weights in t.reads:
        if own or len(cells) > 1:
            flat = f[b].reshape(-1)
            out[mine] += m[mine, b] * sum(w * flat[at] for w, at in zip(weights, cells))
    return out


def _near(t, f: list) -> np.ndarray:
    """What the eight edges around each entry of a :func:`_tensor` add to it (``TensorEps.near``)."""
    out = np.zeros(t.n, f[0].dtype)
    for mine, b, cells, weights in t.reads:
        if len(cells) > 1:
            flat, first = f[b].reshape(-1), 4 * (b - (b > t.comp[mine[0]]))
            for j, (w, at) in enumerate(zip(weights, cells)):
                out[mine] += t.near[mine, first + j] * (4 * w) * flat[at]
    return out


def _modulated(sc: Scene) -> SimpleNamespace | None:
    """Time-varying cells (:class:`openem.model.TimeModulation`): what :func:`_modulate` makes
    ``ca`` and ``cb`` of a step from."""
    if not sc.any_modulation:
        return None
    m = sc.modulation
    m.validate(sc.shape)

    def at(maps):
        out = np.zeros(m.n_entry)
        for c in range(3):
            if maps[c] is not None:
                out[m.comp == c] = np.asarray(maps[c]).reshape(-1)[m.cell[m.comp == c]]
        return out

    none = np.zeros(m.n_entry)
    first = np.zeros(m.n_entry, dtype=np.int64)
    to_s = sc.dt / (2.0 * cpml.EPSILON_0)
    freq = np.atleast_1d(m.freq)
    lossy = m.sigma_amp is not None
    return SimpleNamespace(
        eps=at((sc.eps_ex, sc.eps_ey, sc.eps_ez)),
        s=at((sc.sigma_ex, sc.sigma_ey, sc.sigma_ez)) * to_s,
        g=at(sc.dispersion.g_dense(sc.shape)) if sc.any_dispersion else none,
        amp=m.amp, phase=m.phase, om=2 * np.pi * freq[first if m.which is None else m.which],
        s_amp=m.sigma_amp * to_s if lossy else none, s_phase=m.sigma_phase if lossy else none,
        s_om=2 * np.pi * freq[m.sigma_which if lossy else first],
        rows=[(np.flatnonzero(m.comp == c), m.cell[m.comp == c].astype(np.int64))
              for c in range(3)])


def _modulate(t, step: int, dt: float, ca: list, cb: list) -> None:
    """``ca`` and ``cb`` of the time-varying cells for the step from ``step * dt`` on (the
    formula in :class:`openem.model.TimeModulation`)."""
    old = t.eps + t.amp * np.cos(t.om * step * dt - t.phase)
    new = t.eps + t.amp * np.cos(t.om * (step + 1) * dt - t.phase)
    s = t.s + t.s_amp * np.cos(t.s_om * (step + 0.5) * dt - t.s_phase)
    for c, (mine, cells) in enumerate(t.rows):
        den = new[mine] + s[mine] + t.g[mine]
        ca[c].reshape(-1)[cells] = (old[mine] - s[mine]) / den
        cb[c].reshape(-1)[cells] = (dt / cpml.EPSILON_0) / den


def _nonlinear(sc: Scene, parts: int = 1) -> SimpleNamespace | None:
    """The nonlinear cells (:class:`openem.model.Nonlinearity`), with a state for each part of the
    field: ``before``, the field before the step in V/um, and the free ``carriers``."""
    if not sc.any_nonlinear:
        return None
    t = sc.nonlinear
    t.validate(sc.shape)
    return SimpleNamespace(
        rows=[(np.flatnonzero(t.comp == c), t.cell[t.comp == c].astype(np.int64))
              for c in range(3)],
        a0=t.linear_factor(sc), scale=t.scale, coef=t.coefficients(sc.dt)[t.which].T,
        before=np.zeros((parts, t.n_entry)), carriers=np.zeros((parts, t.n_entry)))


def _solve_nonlinear(t, lin: np.ndarray) -> np.ndarray:
    """What the nonlinear terms add to the linearly updated field ``lin`` (V/um); the equation is
    in kernels/nonlinear.cu."""
    a3, b3, fca, keep, add, shift_e, shift_h, exp_e, exp_h, _, a2 = t.coef

    def shift(n):
        return shift_e * n ** exp_e + shift_h * n ** exp_h

    now = keep * t.carriers + add * t.before ** 4
    s = fca * now
    plus, known = shift(now) + s, b3 * t.before ** 3 + (shift(t.carriers) - s) * t.before
    known += a2 * t.before ** 2
    t.carriers[:] = now
    d = np.zeros_like(lin)
    for _ in range(5):
        u = lin + d
        d -= ((t.a0 * d + plus * u + a3 * u ** 3 + a2 * u ** 2 - known)
              / (t.a0 + plus + 3.0 * a3 * u ** 2 + 2.0 * a2 * u))
    return d


def _surface_loss(sc: Scene) -> list:
    """Per H component that has any: ``(component, flat indices, g)`` of the cells next to a
    lossy conducting face, for ``H -= g H`` at the start of the H step
    (:class:`openem.model.SurfaceLoss`, a table of one frequency)."""
    loss = sc.surface_loss
    if loss is None or loss.n_entry == 0 or loss.after_curl(sc.dt):
        return []
    g = loss.factors(sc.dt).astype(F32)
    return [(c, np.ascontiguousarray(loss.cell[loss.comp == c], dtype=np.int64),
             g[loss.comp == c]) for c in range(3) if np.any(loss.comp == c)]


def _conformal(sc: Scene, dtype=F32) -> list:
    """Per H component with faces that are partly in a perfect conductor
    (:class:`openem.model.Conformal`; as in kernels/conformal.cu): the cells, what is added on
    top of the plain update as a multiple of it, and the H of the step before."""
    conf = sc.conformal
    if conf is None or not conf.n_face:
        return []
    conf = conf.without(sc.surface_loss)
    gain, left = conf.gains().astype(F32), _left_of_h(sc, conf.face_comp, conf.face_cell)
    return [SimpleNamespace(comp=c, cells=np.ascontiguousarray(conf.face_cell[conf.face_comp == c],
                                                               dtype=np.int64),
                            gain=gain[conf.face_comp == c], left=left[conf.face_comp == c],
                            prev=np.zeros(int(np.count_nonzero(conf.face_comp == c)), dtype))
            for c in range(3) if np.any(conf.face_comp == c)]


def _left_of_h(sc: Scene, comp: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """:meth:`openem.model.Scene.left_of_h`, with ones where there are no absorbers."""
    left = sc.left_of_h(comp, cell)
    return np.ones(comp.size, F32) if left is None else left.astype(F32)


def _permeability(sc: Scene, dtype=F32) -> list:
    """Per H component with cells in media with a permeability (:class:`openem.model.Permeability`;
    as in kernels/permeability.cu): the cells, the two factors of a step, the H of the step before,
    and ``mu - 1``, for the energy; the cells with poles on their own, with the poles and their state.

    The magnetization of a cell is the sum of its poles and their conjugates: for real fields twice
    the real part, for complex ones two states (the rows of ``p``)."""
    if not sc.any_permeability:
        return []
    out, t, two = [], sc.permeability, np.issubdtype(dtype, np.complexfloating)
    t.validate(sc.shape)
    for c in range(3):
        for with_poles in (False, True):
            part = t.taken((t.comp == c) & ((t.n_poles > 0) == with_poles))
            if not part.n_entry:
                continue
            keep, gain = (v.astype(F32) for v in part.steps(sc.dt))
            made = SimpleNamespace(
                comp=c, cells=np.ascontiguousarray(part.cell, dtype=np.int64), keep=keep, gain=gain,
                extra=(part.mu - 1.0).astype(F32), prev=np.zeros(part.n_entry, dtype), p=None)
            if with_poles:
                am1, b = (np.stack([v, v.conj()] if two else [v]).astype(np.complex64)
                          for v in (part.am1, part.b))
                made.am1, made.b, made.p = am1, b, np.zeros(am1.shape, np.complex64)
                made.first, made.owner = part.pole_ofs[:-1], np.repeat(np.arange(part.n_entry), part.n_poles)
            out.append(made)
    return out


def _magnetize(t: SimpleNamespace, added: np.ndarray) -> np.ndarray:
    """The new H of cells with a permeability, from what the step added in vacuum."""
    if t.p is None:
        return t.keep * t.prev + t.gain * added
    change = t.am1 * t.p + t.b * t.prev[t.owner]
    t.p += change
    gained = np.add.reduceat(change.sum(axis=0) if len(change) == 2 else 2 * change[0].real, t.first)
    new = t.keep * t.prev + t.gain * (added - gained)
    t.p += t.b * new[t.owner]
    return new


def _gyrotropy(sc: Scene) -> SimpleNamespace | None:
    """The ferrites (:class:`openem.model.Gyrotropy`, as in kernels/gyrotropy.cu) with their state."""
    if sc.gyrotropy is None:
        return None
    t = sc.gyrotropy
    t.validate(sc.shape)
    turn, drive, q = (v.astype(F32) for v in t.steps(sc.dt))
    return SimpleNamespace(
        turn=turn, drive=drive, q=q, over=1 / (1 + q[:, 0] * q[:, 1]), mag=np.zeros((t.w0.size, 2), F32),
        faces=np.where(t.faces < 0, t.comp.size, t.faces),                 # those without a field come last
        places=[np.flatnonzero(t.comp == c) for c in range(3)], cell=t.cell, first=t.ofs[:-1],
        slot=t.slot, weight=t.weight.astype(F32),
        prev=np.zeros(t.comp.size, F32), s=np.zeros(t.comp.size, F32))


def _precess(t: SimpleNamespace, h: list) -> None:
    """One step of the magnetization of the ferrites, and the H that it leaves of B."""
    now = np.empty(t.prev.size, F32)
    for c, mine in enumerate(t.places):
        now[mine] = h[c].reshape(-1)[t.cell[mine]]
    both = np.append(now + t.prev + 2 * t.s, F32(0))[t.faces]
    bu, bv = 0.5 * (both[:, 0] + both[:, 1]), 0.5 * (both[:, 2] + both[:, 3])
    cu = t.drive * bv - t.turn[:, 1] * t.mag[:, 1]
    cv = t.turn[:, 0] * t.mag[:, 0] - t.drive * bu
    t.mag[:, 0] += (cu - t.q[:, 1] * cv) * t.over
    t.mag[:, 1] += (cv + t.q[:, 0] * cu) * t.over
    s = np.add.reduceat(t.weight * t.mag.reshape(-1)[t.slot], t.first)
    t.prev[:] = now + (t.s - s)
    t.s[:] = s
    for c, mine in enumerate(t.places):
        h[c].reshape(-1)[t.cell[mine]] = t.prev[mine]


def _surface_wide(sc: Scene, dtype=F32) -> tuple[list, list]:
    """The loss of conductors that is stepped after the curl (:class:`openem.model.SurfaceLoss`
    with relaxation terms, or of one frequency with stiff faces; as in kernels/surface.cu):
    per H component next to a lossy face, and per E component with edges on a rim over a
    band, the cells, the coefficients and the state of the terms (of the type of the fields)."""
    loss = sc.surface_loss
    if loss is None or not loss.after_curl(sc.dt):
        return [], []
    am1, b, scale, total = loss.h_terms(sc.dt)
    gain, left = loss.gains().astype(F32), _left_of_h(sc, loss.comp, loss.cell)
    faces = []
    for c in range(3):
        pick = loss.comp == c
        if not np.any(pick):
            continue
        kb = (scale[pick][:, None] * b[None, :]).astype(F32)
        faces.append(SimpleNamespace(
            comp=c, cells=np.ascontiguousarray(loss.cell[pick], dtype=np.int64), kb=kb,
            g=(scale[pick] * total).astype(F32), am1=am1.astype(F32), gain=gain[pick], left=left[pick],
            m=np.zeros(kb.shape, dtype), prev=np.zeros(kb.shape[0], dtype)))
    edges = []
    if not loss.wide:                              # edges of one frequency are in ca and cb
        return faces, edges
    am1, d, now, scale, q = loss.edge_terms(sc.dt, sc.rim_eps())
    for c in range(3):
        pick = loss.edge_comp == c
        if not np.any(pick):
            continue
        n = int(pick.sum())
        edges.append(SimpleNamespace(
            comp=c, cells=np.ascontiguousarray(loss.edge_cell[pick], dtype=np.int64),
            scale=scale[pick].astype(F32), q=q[pick].astype(F32), am1=am1.astype(F32),
            d=d.astype(F32), now=F32(now), psi=np.zeros((n, d.size), dtype),
            prev=np.zeros(n, dtype), e=np.zeros(n, dtype)))
    return faces, edges


def _axis_tables(sc: Scene, complex_fields: bool = False) -> list:
    """Per axis: the inverse spacings and what the two ends of the axis do to a difference.

    Inside the axis the neighbour of cell ``i`` is ``i+1`` (``i-1``) with weight one for every
    kind of boundary; only the last forward difference and the first backward difference read the
    tables. That is checked here, so a change of the tables cannot go unnoticed.

    With ``complex_fields`` the tables carry the phase shift between cells of the axis
    (``sc.bloch_k``), which sits in exactly those two weights.
    """
    out = []
    for ax, axis in enumerate(sc.grid.axes):
        shift = float(sc.bloch_k[ax]) if complex_fields else 0.0
        t = axis.index_tables(bloch_k=shift) if shift else axis.index_tables()
        n = axis.n
        i = np.arange(n)
        inner_ok = (np.array_equal(t["nxt"][:-1], i[1:]) and np.all(t["mnx"][:-1] == 1.0)
                    and np.array_equal(t["prv"][1:], i[:-1]) and np.all(t["mpv"][1:] == 1.0))
        if not inner_ok or (np.iscomplexobj(t["mnx"]) and not complex_fields):
            raise NotImplementedError(
                f"axis {'xyz'[ax]}: the boundary tables are not of the form this solver knows")
        weight = C64 if complex_fields else F32
        out.append(SimpleNamespace(
            n=n,
            idl_p=_along(1.0 / axis.dl, ax),
            idl_d=_along(1.0 / axis.dl_dual, ax),
            nxt_last=int(t["nxt"][n - 1]), mnx_last=weight(t["mnx"][n - 1]),
            prv_first=int(t["prv"][0]), mpv_first=weight(t["mpv"][0]),
            pec_zero=np.flatnonzero(np.asarray(t["pec"]) == 0.0),
        ))
    return out


def _pml_slabs(sc: Scene, at: str, dtype=F32) -> list:
    """Per axis, the absorber layers at its two ends for the ``at`` ("E" or "H") update: where
    they are, their three coefficient arrays, and one psi array (of the type of the fields) per
    psi slot that differentiates along this axis."""
    nx, ny, nz = sc.shape
    out = []
    for ax in range(3):
        n = sc.grid.axes[ax].n
        slabs = []
        layers = sum(c.num_layers for c in (sc.pml.get((ax, "lo")), sc.pml.get((ax, "hi"))) if c)
        if layers > n:
            raise ValueError(f"the absorber layers at the two ends of axis {'xyz'[ax]} overlap "
                             f"({layers} layers on {n} cells)")
        for side in ("lo", "hi"):
            c = sc.pml.get((ax, side))
            if c is None:
                continue
            m = c.num_layers
            shape = [nx, ny, nz]
            shape[ax] = m
            slabs.append(SimpleNamespace(
                index=_take(ax, slice(0, m) if side == "lo" else slice(n - m, n)),
                a=_along(getattr(c, f"a_{at}"), ax),
                b=_along(getattr(c, f"b_{at}"), ax),
                invk=_along(getattr(c, f"inv_kappa_{at}"), ax),
                psi={q: np.zeros(shape, dtype) for q in range(6) if PSI_AXIS[q] == ax},
            ))
        out.append(slabs)
    return out


def _stretch(d: np.ndarray, slabs: list, slot: int) -> None:
    """The CPML recursion on the derivative ``d``, in place: on an absorber layer
    ``psi = b psi + a d`` and ``d = d / kappa + psi``; elsewhere ``d`` stays as it is."""
    for s in slabs:
        view = d[s.index]
        psi = s.psi[slot]
        np.multiply(psi, s.b, out=psi)
        psi += s.a * view
        np.multiply(view, s.invk, out=view)
        view += psi


def _forward(f: np.ndarray, ax: int, t, out: np.ndarray) -> None:
    """``(f[next] * mask - f) / spacing`` along ``ax``: the difference of the H update."""
    n = t.n
    if n > 1:
        np.subtract(f[_take(ax, slice(1, n))], f[_take(ax, slice(0, n - 1))],
                    out=out[_take(ax, slice(0, n - 1))])
    last = _take(ax, n - 1)
    out[last] = f[_take(ax, t.nxt_last)] * t.mnx_last - f[last]
    out *= t.idl_p


def _backward(f: np.ndarray, ax: int, t, out: np.ndarray) -> None:
    """``(f - f[previous] * mask) / dual spacing`` along ``ax``: the difference of the E update."""
    n = t.n
    if n > 1:
        np.subtract(f[_take(ax, slice(1, n))], f[_take(ax, slice(0, n - 1))],
                    out=out[_take(ax, slice(1, n))])
    first = _take(ax, 0)
    out[first] = f[first] - f[_take(ax, t.prv_first)] * t.mpv_first
    out *= t.idl_d


# ---------------------------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------------------------

def _dipole_table(dipoles: list, n_total: int, num_time_steps: int, half: bool,
                  complex_fields: bool = False) -> list:
    """Point dipoles as ``(component, flat indices, coefficients, amplitude table)`` groups. With
    complex fields the table is the complex amplitude of the source (as inject_dipole_c takes
    it), otherwise its real part."""
    out = []
    for d in dipoles:
        if complex_fields:
            amp = d.waveform.amp_half_complex if half else d.waveform.amp_int_complex
            if amp is None:
                raise ValueError("the waveform of a dipole has no complex samples at the half "
                                 "steps (an old scene file): build the scene again")
            amp = np.asarray(amp, dtype=np.complex128)
        else:
            amp = np.asarray(d.waveform.amp_half if half else d.waveform.amp_int,
                             dtype=np.float64)
        # The waveform is sampled out to the nominal step count only; running longer would need
        # more samples, and padding with zeros would quietly switch a continuous wave off.
        if n_total > amp.size - 1:
            raise ValueError(
                f"asked to run {n_total} steps, but the dipole waveform only sampled {amp.size} "
                f"points (nominal step count {num_time_steps}). Raise run_time or lower num_steps.")
        if not 0 <= int(d.component) <= 2:
            raise ValueError(f"dipole component {d.component}: expected 0, 1 or 2 (x, y, z)")
        out.append((int(d.component), np.asarray(d.indices, dtype=np.int64),
                    np.asarray(d.coef, dtype=np.float64).astype(F32),
                    amp.astype(C64 if complex_fields else F32)))
    return out


def _plane_waves(sc: Scene, n_total: int) -> list:
    """Plane-wave sources as in sources_setup._plane_source: grouped by polarization, with the
    plane indices, the two coefficients and the two incident-field tables of each group."""
    if not sc.sources:
        return []
    for s in sc.sources:
        if s.axis != 2 or s.pol_axis not in (0, 1):
            raise NotImplementedError(
                "plane waves currently only support propagation along z with Ex/Ey polarization")
    keys = {(int(s.plane_index), int(s.direction)) for s in sc.sources}
    if len(keys) != 1:
        raise NotImplementedError(
            "multiple plane-wave sources must share one injection plane and one direction, got "
            f"{sorted(keys)}")
    az = sc.grid.axes[2]
    groups: dict[int, list] = {}
    for s in sc.sources:
        groups.setdefault(int(s.pol_axis), []).append(s)
    out = []
    for pol, grp in sorted(groups.items()):
        src = grp[0]
        ks = int(src.plane_index)
        kh = ks - 1 if src.direction > 0 else ks
        sh, se = tfsf1d.SIGNS[src.direction]
        sp = -1.0 if pol == 1 else 1.0
        ex_inc = np.ascontiguousarray(sum(x.ex_inc for x in grp), dtype=np.float64)
        hy_inc = np.ascontiguousarray(sum(x.hy_inc for x in grp), dtype=np.float64)
        if n_total > min(ex_inc.size, hy_inc.size):
            raise ValueError(f"asked to run {n_total} steps, but the plane-wave tables only hold "
                             f"{min(ex_inc.size, hy_inc.size)} samples")
        out.append(SimpleNamespace(
            pol=pol, kh=kh, ks=ks,
            coef_h=F32(sp * sh * sc.dt / cpml.MU_0 * float(1.0 / az.dl[kh])),
            coef_e=F32(se * float(1.0 / az.dl_dual[ks])),
            ex_inc=ex_inc.astype(F32), hy_inc=hy_inc.astype(F32)))
    return out


def _tfsf_faces(sc: Scene, n_total: int, complex_fields: bool) -> tuple[list, list]:
    """The faces of the TFSF boxes, ``(for H, for E)``: ``(component, flat indices, coefficient,
    value)`` with ``value(n)`` the incident field on them in step ``n``. The boxes with a column of
    cells (:mod:`openem.tfsf_column`) as in tfsf_face_e and tfsf_face_h, those with a 1D line as in
    tfsf_corr_e and tfsf_corr_h."""
    strides = (sc.shape[1] * sc.shape[2], sc.shape[2], 1)
    ch = sc.dt / cpml.MU_0
    out: tuple[list, list] = ([], [])

    def cells(start, steps, shape):
        return start + steps[0] * np.arange(shape[0])[:, None] + steps[1] * np.arange(shape[1])

    for t in sc.tfsf_sources:
        if t.column is not None:
            e_tab, h_tab = tfsf_column.tables(t, sc.dt, n_total)
            for side, table, faces in zip((1, 0), (h_tab, e_tab),
                                          tfsf_column.faces(t, sc.grid, ch)):
                for f in faces:
                    at = cells(f["column"], f["follow"], f["shape"])
                    phase = np.outer(*f["phases"]).astype(C64)

                    def value(n, row=table[..., f["inc"]], at=at, phase=phase):
                        return _times(phase, row[n][at], complex_fields)
                    start = sum(i * s for i, s in zip(f["start"], strides))
                    out[side].append((f["comp"], cells(start, [strides[q] for q in f["over"]],
                                                       f["shape"]), F32(f["coef"]), value))
            continue
        if complex_fields:
            raise NotImplementedError("a TFSF source at normal incidence or with a fixed angle "
                                      "whose box has sides, together with a phase shift between "
                                      "the cells of a periodic axis")
        columns = (t.n_col_e if t.k_hat is not None
                   else t.box_hi[t.axis] - t.box_lo[t.axis] + 1)
        ex_tab, hy_tab = tfsf1d.tables(
            t.dl1, t.eps1, sc.dt, t.inj, t.direction, t.ex_inc * t.amp_scale,
            t.hy_inc * t.amp_scale, n_total, t.col0, columns, sigma1=t.sigma1)
        faces = (tfsf_oblique.descriptors(t, sc.grid, strides, ch) if t.k_hat is not None
                 else tfsf_oblique.normal_descriptors(t, sc.grid, strides, columns, ch))
        for side, table, corr in zip((1, 0), (hy_tab, ex_tab), faces):
            for d in corr:
                shape = int(d["np"]), int(d["nq"])
                at = cells(float(d["c0"]), (float(d["cp"]), float(d["cq"])), shape)
                low = np.clip(np.floor(at).astype(int), 0, table.shape[1] - 1)
                part, high = at - low, np.minimum(low + 1, table.shape[1] - 1)

                def value(n, row=table, low=low, high=high, part=part):
                    return (row[n][low] + part * (row[n][high] - row[n][low])).astype(F32)
                out[side].append((int(d["comp"]),
                                  cells(int(d["base"]), (int(d["sp"]), int(d["sq"])), shape),
                                  d["coef"], value))
    return out


def _on_plane(f: np.ndarray, axis: int, k: int) -> np.ndarray:
    """The plane ``k`` of a field array along ``axis`` as a view whose two dimensions are the
    tangential axes in cyclic order, ``((axis + 1) % 3, (axis + 2) % 3)``: the layout of the
    profiles of a :class:`openem.model.ModeSource`."""
    plane = f[_take(axis, k)]
    return plane.T if axis == 1 else plane          # (x, z) of a y normal becomes (z, x)


def _profile_sources(sc: Scene, n_total: int) -> list:
    """Sources injected as a field profile on one plane (:class:`openem.model.ModeSource`: modes,
    beams and plane waves at an angle), one entry per source and per broadband term: the planes,
    the four profiles, the two pairs of coefficients (sources_setup._mode_source_entry) and the
    two amplitude tables. Injection adds up, so the entries need no merging."""
    out = []
    for m in sc.mode_sources:
        axis = sc.grid.axes[m.axis]
        ks = int(m.plane_index)
        kh = ks - 1 if m.direction > 0 else ks
        # (H of t1, H of t2, E of t1, E of t2): solver's _MODE_SIGNS, one table for all normals
        s1h, s2h, s1e, s2e = {+1: (-1.0, +1.0, +1.0, -1.0),
                              -1: (+1.0, -1.0, +1.0, -1.0)}[int(m.direction)]
        ch = sc.dt / cpml.MU_0 * float(1.0 / axis.dl[kh])
        ce = float(1.0 / axis.dl_dual[ks])
        terms = [(m.ey_inc, m.ez_inc, m.hy_inc, m.hz_inc, m.amp_e, m.amp_h)]
        if m.bb_ey is not None:
            terms += [(m.bb_ey[k], m.bb_ez[k], m.bb_hy[k], m.bb_hz[k], m.bb_amp_e[k],
                       m.bb_amp_h[k]) for k in range(len(m.bb_ey))]
        for e1, e2, h1, h2, amp_e, amp_h in terms:
            if n_total > min(len(amp_e), len(amp_h)):
                raise ValueError(f"asked to run {n_total} steps, but the amplitude tables of a "
                                 f"source only hold {min(len(amp_e), len(amp_h))} samples")
            out.append(SimpleNamespace(
                axis=int(m.axis), t=((m.axis + 1) % 3, (m.axis + 2) % 3), ks=ks, kh=kh,
                e1=np.asarray(e1).astype(C64), e2=np.asarray(e2).astype(C64),
                h1=np.asarray(h1).astype(C64), h2=np.asarray(h2).astype(C64),
                coef_h=(F32(s1h * ch), F32(s2h * ch)), coef_e=(F32(s1e * ce), F32(s2e * ce)),
                amp_e=np.asarray(amp_e).astype(C64), amp_h=np.asarray(amp_h).astype(C64)))
    return out


def _times(profile: np.ndarray, amp, complex_fields: bool) -> np.ndarray:
    """Profile times amplitude as the fields take it: the product itself when they are complex,
    its real part otherwise (inject_mode_h_c and inject_mode_h)."""
    if complex_fields:
        return profile * amp
    return profile.real * amp.real - profile.imag * amp.imag


# ---------------------------------------------------------------------------------------------
# Monitors
# ---------------------------------------------------------------------------------------------

class _Dft:
    """Running Fourier sums of one frequency-domain monitor.

    Each step hands in the E values (taken at ``(n+1) dt``) and the H values (at ``(n+1/2) dt``)
    as two ``(components, points)`` arrays. They are held back for ``T`` steps and then added to
    the sums in one matrix product with the phase factors, which is the sum the GPU kernels
    accumulate one step at a time (accumulate_dft and accumulate_dft_box): the cosine goes to the
    real part and the sine to the imaginary part, each times the apodization window.

    With ``complex_fields`` the values are complex and the sum is that of accumulate_dft_c: of
    ``u (cos + i sin)``, so the imaginary part of ``u`` adds ``-sin`` to the real part of the sum
    and ``cos`` to its imaginary part.
    """

    def __init__(self, freqs, apodization, n_e: int, n_h: int, points: int, dt: float,
                 n_total: int, complex_fields: bool = False):
        self.freqs = np.asarray(freqs, dtype=np.float64)
        nf = self.freqs.size
        self.n_e, self.n_h, self.points = n_e, n_h, points
        self.T = int(max(1, min(64, DFT_RING_BYTES // (8 * max((n_e + n_h) * points, 1)))))
        self.held = 0
        self.first = 0                                     # step of the first one held back
        kind = np.complex128 if complex_fields else np.float64
        self.complex_fields = complex_fields
        self.snap_e = np.zeros((self.T, n_e * points), kind)
        self.snap_h = np.zeros((self.T, n_h * points), kind)
        self.re = np.zeros((n_e + n_h, nf, points))
        self.im = np.zeros((n_e + n_h, nf, points))
        self.dt = dt
        self.apodization = apodization
        self.n_total = n_total

    def add(self, step: int, e_vals: np.ndarray, h_vals: np.ndarray) -> None:
        if self.held == 0:
            self.first = step
        self.snap_e[self.held] = e_vals.reshape(-1)
        self.snap_h[self.held] = h_vals.reshape(-1)
        self.held += 1
        if self.held == self.T:
            self.flush()

    def flush(self) -> None:
        if not self.held:
            return
        n = self.first + np.arange(self.held, dtype=np.float64)
        nf = self.freqs.size
        for snap, t, c0, nc in ((self.snap_e, (n + 1.0) * self.dt, 0, self.n_e),
                                (self.snap_h, (n + 0.5) * self.dt, self.n_e, self.n_h)):
            if nc == 0:
                continue
            win = apod_mod.window(t, self.apodization)
            arg = 2.0 * np.pi * np.outer(t, self.freqs)             # (held, nf)
            cos = np.cos(arg) * win[:, None]
            sin = np.sin(arg) * win[:, None]
            part = snap[: self.held]
            shape = (nf, nc, self.points)
            if self.complex_fields:
                re = cos.T @ part.real - sin.T @ part.imag
                im = sin.T @ part.real + cos.T @ part.imag
            else:
                re, im = cos.T @ part, sin.T @ part
            self.re[c0:c0 + nc] += re.reshape(shape).transpose(1, 0, 2)
            self.im[c0:c0 + nc] += im.reshape(shape).transpose(1, 0, 2)
        self.held = 0

    def phasors(self) -> np.ndarray:
        self.flush()
        return self.re + 1j * self.im


def _plane_monitor(m, sc: Scene, n_total: int, complex_fields: bool = False) -> SimpleNamespace:
    """A flux monitor: the four tangential components on the whole plane, H averaged onto the
    plane of E along the normal (kernels/source_dft.cu, accumulate_dft)."""
    t1, t2 = transverse_axes(m.axis)
    n1, n2 = sc.shape[t1], sc.shape[t2]
    cells = cells_beside(sc, m)
    at, below, factor, turn = cells or (0, 0, 0.0, 0.0)
    return SimpleNamespace(
        name=m.name, axis=int(m.axis), t=(t1, t2), shape=(n1, n2), sampled=cells is not None,
        here=_take(m.axis, at), below=_take(m.axis, below), factor=factor, turn=turn,
        dft=_Dft(m.freqs, m.apodization, 2, 2, n1 * n2, sc.dt, n_total, complex_fields))


def _box_monitor(m, sc: Scene, n_total: int, complex_fields: bool = False) -> SimpleNamespace:
    """A field monitor: all six components on an index box, at their own Yee positions."""
    i0, j0, k0 = (int(v) for v in m.origin)
    ni, nj, nk = (int(v) for v in m.box)
    return SimpleNamespace(
        name=m.name, box=(ni, nj, nk),
        index=(slice(i0, i0 + ni), slice(j0, j0 + nj), slice(k0, k0 + nk)),
        dft=_Dft(m.freqs, m.apodization, 3, 3, ni * nj * nk, sc.dt, n_total, complex_fields))


def _time_monitor(m, dtype=F32) -> SimpleNamespace:
    """A field time monitor: the buffer and the two weights of each component. E is taken whole
    at the step; H is the average of the two half steps around it, so half of it comes from the
    step itself and half from the next one (kernels/source_dft.cu, sample_time_box)."""
    i0, j0, k0 = (int(v) for v in m.origin)
    ni, nj, nk = (int(v) for v in m.box)
    comps = [int(c) for c in m.comps]
    return SimpleNamespace(
        name=m.name, comps=comps, beg=int(m.step_begin), end=int(m.step_end),
        iv=int(m.interval), slots=int(m.num_slots),
        index=(slice(i0, i0 + ni), slice(j0, j0 + nj), slice(k0, k0 + nk)),
        first=[F32(1.0 if c < 3 else 0.5) for c in comps],
        second=[F32(0.0 if c < 3 else 0.5) for c in comps],
        buf=np.zeros((len(comps), int(m.num_slots), ni, nj, nk), dtype))


def _sample_time(tm, m_step: int, fields: list) -> None:
    """Both shots of a time monitor after the step that brought E to ``m_step * dt``."""
    for shot, weights in ((0, tm.first), (1, tm.second)):
        m_ref = m_step - shot
        soff = m_ref - tm.beg
        if soff < 0 or m_ref >= tm.end or soff % tm.iv:
            continue
        slot = soff // tm.iv
        if slot >= tm.slots:
            continue
        for c, comp in enumerate(tm.comps):
            w = weights[c]
            if w == 0.0:
                continue
            v = w * fields[comp][tm.index]
            if shot:
                tm.buf[c, slot] += v
            else:
                tm.buf[c, slot] = v


def _time_mon_guard(sc: Scene) -> int:
    """First step at which early termination may fire without leaving a time monitor empty (the
    same rule as solver._time_mon_guard)."""
    tms = [*sc.field_time_monitors, *sc.flux_time_monitors, *sc.mode_time_monitors,
           *sc.carrier_time_monitors]
    if knobs.env("TMON_GUARD") == "full":
        return max([int(m.step_end) for m in tms] + [0])
    return max([int(m.step_begin) + 1 for m in tms] + [0])


# ---------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------

def _sum2(w: np.ndarray, a: np.ndarray) -> float:
    """Volume-weighted sum of squares: the products in single precision, the sum in double, as
    solver._sum2 does it (of a complex field, the squares of both parts)."""
    if np.iscomplexobj(a):
        return float(np.sum(w * (a.real * a.real + a.imag * a.imag), dtype=np.float64))
    return float(np.sum(w * a * a, dtype=np.float64))


def run(sc: Scene, num_steps: int | None = None, use_shutoff: bool = True, verbose: bool = True,
        return_fields: bool = False, policy: shutoff_mod.Policy | None = None,
        progress=None, force_complex: bool = False) -> Result:
    """Run one simulation on the CPU.

    Args:
        sc: The scene.
        num_steps: Upper bound on the number of steps; by default the nominal step count.
        use_shutoff: Whether the run may end early once the fields have decayed.
        return_fields: Whether the final E and H come back as well.
        policy: The early-termination criteria; :func:`openem.shutoff.default_policy` by default.
        progress: Called as ``progress(step, n_total)`` at every early-termination check (every
            400 steps), whether or not the run may end early.
        force_complex: Hold complex fields although no axis has a phase shift between its cells
            (for tests: the real part then has to be what the real run gives).

    Raises:
        NotImplementedError: the scene needs a feature this solver does not have.
    """
    refuse_unsupported(sc)
    cplx = bool(sc.any_bloch or force_complex)
    if cplx and sc.gyrotropy is not None:
        raise NotImplementedError("ferrites together with a phase shift between the cells of a periodic axis")
    kind = C64 if cplx else F32
    n_total = int(num_steps if num_steps is not None else sc.num_time_steps)
    nx, ny, nz = sc.shape
    ex, ey, ez, hx, hy, hz = (np.zeros((nx, ny, nz), kind) for _ in range(6))
    e, h = [ex, ey, ez], [hx, hy, hz]
    fields = [ex, ey, ez, hx, hy, hz]
    tabs = _axis_tables(sc, cplx)
    ca, cb = _e_coeffs(sc)
    changing, tensor = _modulated(sc), _tensor(sc)
    one_way = oneway.NumpyPlanes(sc, kind) if sc.one_way else None
    nonlinear = _nonlinear(sc, 2 if cplx else 1)
    # ca of one everywhere: nothing to multiply
    plain = [changing is None and bool(np.all(a == 1.0)) for a in ca]
    ch = F32(sc.dt / cpml.MU_0)
    slabs_h, slabs_e = _pml_slabs(sc, "H", kind), _pml_slabs(sc, "E", kind)
    # tangential E is zero on the planes the boundary tables mark: Ex on y and z walls, and so on
    walls = [[(ax, tabs[ax].pec_zero) for ax in range(3) if ax != c and tabs[ax].pec_zero.size]
             for c in range(3)]

    dip_e = _dipole_table([sc.off_the_walls(d) for d in sc.dipoles if not d.magnetic], n_total,
                          sc.num_time_steps, half=True, complex_fields=cplx)
    dip_h = _dipole_table([d for d in sc.dipoles if d.magnetic], n_total,
                          sc.num_time_steps, half=False, complex_fields=cplx)
    dip_h = [(c, idx, -ch * coef, amp) for c, idx, coef, amp in dip_h]
    waves = _plane_waves(sc, n_total)
    profiles = [] if sc.tilt is not None else _profile_sources(sc, n_total)
    for m in profiles:
        want = (sc.shape[m.t[0]], sc.shape[m.t[1]])
        if any(a.shape != want for a in (m.e1, m.e2, m.h1, m.h2)):
            raise ValueError(f"the profiles of a source on a plane normal to {'xyz'[m.axis]} are "
                             f"{m.e1.shape}, the plane has {want} cells")
    boxes_h, boxes_e = _tfsf_faces(sc, n_total, cplx)
    surface = [(h[c].reshape(-1), idx, g) for c, idx, g in _surface_loss(sc)]
    wide_faces, wide_edges = _surface_wide(sc, kind)
    cut_faces = _conformal(sc, kind)
    magnets, ferrites = _permeability(sc, kind), _gyrotropy(sc)
    ferrite_holds = sc.gyrotropy.holds(sc.grid) if ferrites is not None else None
    poles = {t.comp: t for t in _poles(sc, 2 if cplx else 1)}
    mixed = _mixed(sc, 2 if cplx else 1)
    # what a dispersive cell takes off its curl, for the averages of the tensor cells beside it
    lost_at = [np.zeros(sc.shape, kind) for _ in range(3)] if tensor and poles else None
    eps0_dt = F32(cpml.EPSILON_0 / sc.dt)

    def parts(v: np.ndarray) -> np.ndarray:
        """What drives the poles: the field, or the real and the imaginary part of a complex
        field in turn (see :func:`_poles`)."""
        return np.stack([v.real, v.imag]) if cplx else v

    def whole(v: np.ndarray) -> np.ndarray:
        """The field that :func:`parts` with a leading axis was made from."""
        return v[0] + 1j * v[1] if cplx else v[0]

    planes = [_plane_monitor(m, sc, n_total, cplx) for m in sc.flux_monitors]
    boxes = [_box_monitor(m, sc, n_total, cplx) for m in sc.field_monitors]
    tmons = [_time_monitor(m, kind) for m in sc.field_time_monitors]
    ftmons = plane_time.buffers(sc) + plane_time.carrier_buffers(
        sc, None if nonlinear is None else nonlinear.carriers[0])
    wide = np.complex128 if cplx else np.float64

    pol = policy or shutoff_mod.default_policy(sc.shutoff, interval=SHUTOFF_INTERVAL,
                                               begin=shutoff_mod.begin_of_records(sc))
    settles = bool(planes) and not cplx and shutoff_mod.only_fluxes(sc)
    source_end = shutoff_mod.source_end_step(sc)
    guard = _time_mon_guard(sc)
    vols = [np.asarray(v, dtype=np.float64).astype(F32) for v in sc.grid.yee_dual_volumes()]
    eps32 = [np.asarray(a, dtype=np.float64).astype(F32)
             for a in (sc.eps_ex, sc.eps_ey, sc.eps_ez)]
    held = [(t, shutoff_mod.pole_weights(t.am1, t.b, vols[c].reshape(-1)[t.cells][t.owner], n_total))
            for c, t in poles.items()] if sc.stores else []
    trace: list = []

    w1 = np.empty((nx, ny, nz), kind)
    w2 = np.empty((nx, ny, nz), kind)

    def curl(f_a, ax_a, f_b, ax_b, diff, slabs, slot):
        """``stretched d f_a / d ax_a  -  stretched d f_b / d ax_b`` into ``w1``; the two psi
        slots are ``slot`` and ``slot + 1``."""
        diff(f_a, ax_a, tabs[ax_a], w1)
        _stretch(w1, slabs[ax_a], slot)
        diff(f_b, ax_b, tabs[ax_b], w2)
        _stretch(w2, slabs[ax_b], slot + 1)
        np.subtract(w1, w2, out=w1)

    decays = []                            # (component of H, its cells, factor) per slab
    for sl in sc.absorbers:
        cells = [slice(None)] * 3
        cells[sl.axis] = slice(sl.g0, sl.g0 + sl.decay_int.size)
        along = [1, 1, 1]
        along[sl.axis] = -1
        for c in range(3):                 # the normal component of H lies on the whole cells
            factor = sl.decay_int if c == sl.axis else sl.decay_half
            decays.append((c, tuple(cells), np.asarray(factor, F32).reshape(along)))

    def step_h(n: int) -> None:
        for flat, idx, g in surface:           # the loss on conducting faces, before the curl
            flat[idx] -= g * flat[idx]
        # Hx: dEz/dy - dEy/dz;  Hy: dEx/dz - dEz/dx;  Hz: dEy/dx - dEx/dy
        for c, (f_a, ax_a, f_b, ax_b) in enumerate(((ez, 1, ey, 2), (ex, 2, ez, 0),
                                                    (ey, 0, ex, 1))):
            curl(f_a, ax_a, f_b, ax_b, _forward, slabs_h, 2 * c)
            np.multiply(w1, ch, out=w1)
            np.subtract(h[c], w1, out=h[c])
        if one_way is not None:
            one_way.half(h)
        for c, idx, weight, amp in dip_h:
            np.add.at(h[c], tuple(idx.T), weight * amp[n])
        for w in waves:
            target = hy if w.pol == 0 else hx
            target[:, :, w.kh] += w.coef_h * w.ex_inc[n]
        for m in profiles:                 # the profile of E, with the amplitude at the whole step
            for comp, coef, profile in ((m.t[0], m.coef_h[0], m.e2), (m.t[1], m.coef_h[1], m.e1)):
                view = _on_plane(h[comp], m.axis, m.kh)
                view += coef * _times(profile, m.amp_e[n], cplx)
        for c, idx, coef, value in boxes_h:            # with E at the whole step
            h[c].reshape(-1)[idx] += coef * value(n)
        for c, cells, factor in decays:
            h[c][cells] *= factor
        for t in wide_faces:
            # mu0 d(H + sum M)/dt = -curl E with the magnetization terms M of the faces: the
            # update above made H* = H + (what the curl and the sources add); the terms take
            # their share of it, H' = H* - [g (H* + H) + sum am1 M] / (1 + g)
            flat = h[t.comp].reshape(-1)
            new = flat[t.cells]
            new += t.gain * (new - t.prev)         # a face that is cut: over its part outside
            new -= (t.g * (new + t.prev) + t.m @ t.am1) / (F32(1.0) + t.g)
            t.m += t.m * t.am1 + t.kb * (new + t.prev)[:, None]
            flat[t.cells] = new
            t.prev[:] = new * t.left
        for t in cut_faces:
            # faces partly in a perfect conductor: what the step added, over their part outside
            flat = h[t.comp].reshape(-1)
            new = flat[t.cells]
            new += t.gain * (new - t.prev)
            flat[t.cells] = new
            t.prev[:] = new * t.left
        for t in magnets:
            # media with a permeability: what the step added, over the permeability
            flat = h[t.comp].reshape(-1)
            new = _magnetize(t, flat[t.cells] - t.prev)
            flat[t.cells] = new
            t.prev[:] = new
        if ferrites is not None:
            _precess(ferrites, h)

    def step_e(n: int) -> None:
        if changing is not None:
            _modulate(changing, n, sc.dt, ca, cb)
        if tensor is not None:
            before = _dot(tensor, tensor.m1, e)
        if nonlinear is not None:
            for c, (mine, cells) in enumerate(nonlinear.rows):
                nonlinear.before[:, mine] = nonlinear.scale * parts(e[c].reshape(-1)[cells])
        for t in mixed:                    # both sets of poles as far as E^n takes them
            en = parts(e[t.comp].reshape(-1)[t.cells]).reshape(t.d.shape)
            t.sums = _half(t.arith, en), _half(t.harm, t.d)
        # Ex: dHz/dy - dHy/dz;  Ey: dHx/dz - dHz/dx;  Ez: dHy/dx - dHx/dy
        for c, (f_a, ax_a, f_b, ax_b) in enumerate(((hz, 1, hy, 2), (hx, 2, hz, 0),
                                                    (hy, 0, hx, 1))):
            curl(f_a, ax_a, f_b, ax_b, _backward, slabs_e, 2 * c)
            t = poles.get(c)
            if t is not None:
                # P <- A P + B E^n; the curl loses (eps0 / dt) times the change of 2 Re(P)
                dp = t.am1 * t.p + t.b * parts(e[c].reshape(-1)[t.cells][t.owner])
                t.p += dp
                lost = np.add.reduceat(2.0 * dp.real, t.first, axis=-1)
                lost = eps0_dt * (lost[0] + 1j * lost[1] if cplx else lost)
                w1.reshape(-1)[t.cells] -= lost
                if lost_at is not None:
                    lost_at[c].reshape(-1)[t.cells] = lost
            np.multiply(w1, cb[c], out=w1)
            if not plain[c]:
                np.multiply(e[c], ca[c], out=e[c])
            np.add(e[c], w1, out=e[c])
            for ax, rows in walls[c]:
                e[c][_take(ax, rows)] = 0.0
        for w in waves:
            target = ex if w.pol == 0 else ey
            target[:, :, w.ks] += cb[w.pol][:, :, w.ks] * w.coef_e * w.hy_inc[n]
        for m in profiles:                 # the profile of H, with the amplitude at the half step
            for comp, coef, profile in ((m.t[0], m.coef_e[0], m.h2), (m.t[1], m.coef_e[1], m.h1)):
                view = _on_plane(e[comp], m.axis, m.ks)
                view += (_on_plane(cb[comp], m.axis, m.ks) * coef
                         * _times(profile, m.amp_h[n], cplx))
        for c, idx, coef, value in boxes_e:            # with H at the half step
            e[c].reshape(-1)[idx] += cb[c].reshape(-1)[idx] * coef * value(n)
        for c, idx, coef, amp in dip_e:    # with cb of the cell: a dipole on a conductor is off
            np.add.at(e[c], tuple(idx.T), -(cb[c][tuple(idx.T)]) * coef * amp[n])
        if tensor is not None:
            # E of these cells and of those around them is the curl of H so far, with the sources
            new = before + _dot(tensor, tensor.m2, e)
            if tensor.near is not None:
                new += _near(tensor, e)
            if lost_at is not None:        # the poles of a neighbour are no part of the average
                new += _dot(tensor, tensor.m2, lost_at, own=False)
            for c in range(3):
                mine = tensor.comp == c
                e[c].reshape(-1)[tensor.cell[mine]] = new[mine]
                for ax, rows in walls[c]:
                    e[c][_take(ax, rows)] = 0.0
        for t in mixed:
            flat = e[t.comp].reshape(-1)
            t.total += F32(sc.dt / cpml.EPSILON_0) * parts(flat[t.cells]).reshape(t.d.shape)
            sp, sq = t.sums
            t.d = (t.total - t.k1 * sq - t.rest * sp) * t.inv
            new = t.k2 * t.d + sq
            t.arith.p += t.arith.b * new[:, t.arith.owner]
            t.harm.p += t.harm.b * t.d[:, t.harm.owner]
            flat[t.cells] = whole(new)
        if nonlinear is not None:
            lin = np.empty_like(nonlinear.before)
            for c, (mine, cells) in enumerate(nonlinear.rows):
                lin[:, mine] = nonlinear.scale * parts(e[c].reshape(-1)[cells])
            more = _solve_nonlinear(nonlinear, lin) / nonlinear.scale
            for c, (mine, cells) in enumerate(nonlinear.rows):
                e[c].reshape(-1)[cells] += whole(more[:, mine]).astype(kind)
        for t in wide_edges:
            # An edge on a rim holds its current, the curl of H at n + 1/2. The conductor
            # takes a part of it and the rest charges the permittivity at the edge; over the
            # step the conductor holds the mean of the old and the new E (surface_wide_e)
            flat = e[t.comp].reshape(-1)
            current = flat[t.cells]
            memory = t.scale * (t.psi @ (F32(1.0) + t.am1) + t.d.sum() * t.prev)
            r = t.scale * t.now
            new = ((t.q - F32(1.0)) * t.e + F32(2.0) * (r * current - memory)) / (t.q + F32(1.0))
            taken = (F32(0.5) * (new + t.e) + memory) / r
            t.psi += t.psi * t.am1 + t.d * (taken + t.prev)[:, None]
            flat[t.cells] = new
            t.prev[:] = taken
            t.e[:] = new
        for t in poles.values():           # P <- P + B E^{n+1}, with the sources in E
            t.p += t.b * parts(e[t.comp].reshape(-1)[t.cells][t.owner])
        if one_way is not None:
            one_way.whole(e)

    if sc.tilt is not None:
        # a plane wave of a fixed angle: another step, with the same fields at the same times
        from openem import tilted
        late = tilted.NumpyStep(sc, n_total)
        step_h, step_e, e, h = late.half, late.whole, late.e, late.h
        fields = [*e, *h]

    def accumulate(n: int) -> None:
        for m in planes:
            if not m.sampled:
                continue
            t1, t2 = m.t
            e_vals = np.stack([e[t1][m.here], e[t2][m.here]]).astype(wide) * m.turn
            h_vals = 0.5 * m.turn * (np.stack([h[t1][m.here], h[t2][m.here]]).astype(wide)
                                     + np.stack([h[t1][m.below], h[t2][m.below]]).astype(wide) * m.factor)
            m.dft.add(n, e_vals, h_vals)
        for m in boxes:
            m.dft.add(n, np.stack([f[m.index] for f in e]), np.stack([f[m.index] for f in h]))

    def energies() -> tuple[float, float, float]:
        """As ``solver._energies``, on the state as it is."""
        m_e2 = sum(_sum2(v, a) for v, a in zip(vols, e))
        w_e = sum(_sum2(v * ep, a) for v, ep, a in zip(vols, eps32, e))
        if sc.stores:
            w_e += sum(float(np.sum(w * np.abs(t.p) ** 2, dtype=np.float64)) for t, w in held)
            m_e2 = w_e
        w_h = sum(_sum2(v, a) for v, a in zip(vols, h))
        w_h += sum(_sum2(t.extra * vols[t.comp].reshape(-1)[t.cells], h[t.comp].reshape(-1)[t.cells])
                   for t in magnets)
        if ferrites is not None:
            w_h += float(np.sum(ferrite_holds[0] * ferrites.mag.ravel() ** 2)
                         - np.sum(ferrite_holds[1] * ferrites.s ** 2))
        return m_e2, 0.5 * (cpml.EPSILON_0 * w_e + cpml.MU_0 * w_h), 0.5 * cpml.MU_0 * w_h

    def check(step: int) -> bool:
        """The three early-termination criteria on the state after ``step`` steps."""
        m_e2, m_u, m_h = energies()
        fl, largest = [], 0.0
        if settles:                        # as solver._run_bloch: complex runs go without it
            named = {m.name: m for m in planes}
            fl, largest = shutoff_mod.fluxes(
                sc, lambda name: named[name].dft.phasors().reshape(4, -1, *named[name].shape))
        stop = pol.check(step, m_e2, m_u, fl, m_h, largest) and step > source_end and step >= guard
        stop = pol.ran_away(m_u, source_end) or stop
        trace.append((step, pol.field_decay.ratio if pol.field_decay else float("nan")))
        if verbose and len(trace) % 25 == 0:
            print(f"  step {step:7d} / {n_total}  {pol.summary()}", flush=True)
        return stop

    front = None if nonlinear is None else Front(sc)

    def look_at_fronts(step: int):
        """As solver._look_at_fronts."""
        now = np.empty_like(nonlinear.before)
        for c, (mine, cells) in enumerate(nonlinear.rows):
            now[:, mine] = nonlinear.scale * parts(e[c].reshape(-1)[cells])
        change = np.abs(now - nonlinear.before)
        front.look(step, float(change.max()), float((np.sqrt(nonlinear.a0) * change).max()),
                   float(np.abs(now).max()))

    t0 = time.time()
    for tm in tmons:                       # the sample at t = 0 is the zero field before the loop
        _sample_time(tm, 0, fields)
    plane_time.sample(0, ftmons, e, h)
    steps_run, triggered = 0, False
    for n in range(n_total):
        step_h(n)
        step_e(n)
        # here E is at (n+1) dt and H at (n+1/2) dt
        for tm in tmons:
            _sample_time(tm, n + 1, fields)
        plane_time.sample(n + 1, ftmons, e, h)
        accumulate(n)
        steps_run = n + 1
        if nonlinear is not None and steps_run % SHUTOFF_INTERVAL == 0:
            look_at_fronts(steps_run)
        if steps_run % pol.interval:
            if use_shutoff and shutoff_mod.looks(steps_run, source_end, pol.interval):
                pol.look(steps_run, *energies()[:2])
        else:
            if progress is not None:
                progress(steps_run, n_total)
            if use_shutoff and check(steps_run):
                triggered = True
                if verbose:
                    print(f"  early termination at step {steps_run}: {pol.reason} (stopping is "
                          f"only allowed after the source ends at step {source_end})")
                break
    wall = time.time() - t0

    phasors = {m.name: Phasors(name=m.name, data=m.dft.phasors().reshape(4, -1, *m.shape),
                               freqs=m.dft.freqs) for m in planes}
    field_phasors = {m.name: m.dft.phasors().reshape(6, -1, *m.box) for m in boxes}
    if sc.tilt is not None:
        field_phasors = tilted.to_space(sc, field_phasors)
    time_samples, time_slots = {}, {}
    for tm in tmons:
        # a slot counts once the second half of H has arrived, as in readout._readout
        off = min(steps_run - 1, tm.end - 1) - tm.beg
        filled = 0 if off < 0 else min(tm.slots, off // tm.iv + 1)
        time_samples[tm.name] = tm.buf[:, :filled].copy()
        time_slots[tm.name] = filled
    bad = [name for name, a in list(field_phasors.items())
           + [(k, p.data) for k, p in phasors.items()] if not np.all(np.isfinite(a))]
    if bad:
        print(f"[openem] WARNING: non-finite values in monitors {bad}: the run has diverged")
    return Result(
        phasors=phasors, steps_run=steps_run, shutoff_triggered=triggered, decay_trace=trace,
        energy_trace=(pol.energy_decay.abs_history if pol.energy_decay is not None else []),
        source_end=int(source_end), left=pol.left(source_end), wall_seconds=wall, stop_reason=pol.reason,
        shutoff_summary=pol.summary(),
        fields=({name: arr.copy() for name, arr in zip(COMPONENTS, fields)}
                if return_fields else {}),
        field_phasors=field_phasors, time_samples=time_samples, time_slots=time_slots,
        flux_time=plane_time.readout(ftmons))
