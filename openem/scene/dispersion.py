# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""**Assemble** the material pole tables and the per-cell geometric weights into the CSR tables the
solver wants.

Division of labour: :mod:`openem.scene.poles` deals only with materials,
:mod:`openem.scene.weights` only with geometry, and this module only assembles.

It produces two tables: :class:`~openem.model.Dispersion` (the poles of eps, for pure material
cells and cells on an interface parallel to an axis) and :class:`~openem.model.DispersionMix` (for
slanted interface cells, the weighted sum of an arithmetic and a harmonic branch).
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from openem import cpml, knobs

from openem.grid import Grid
from openem.model import Dispersion, DispersionMix
from openem.scene import boundaries, graded
from openem.scene import media as _media
from openem.scene._util import COORD_KEYS, E_KEYS
from openem.scene.kinds import is_a, library
from openem.scene.poles import (
    CUSTOM_DISPERSIVE, DISPERSIVE, pole_residue, sigma_si, split_dc_pole,
    stabilize_lossless, trap_coeffs, trap_from_poles, zeta_poles, check_split,
)
from openem.scene.weights import (
    WEIGHT_FLOOR, column_groups, decompose_full, fit_frequencies, media_columns,
    scalar_pole_residue, widen_if_ill_conditioned)

if TYPE_CHECKING:
    import tidy3d as td


#: Cells whose poles are written at a time: few enough for the arrays in between to stay in the
#: processor's cache.
ROWS = 1 << 14


def _write_poles(am1_out: np.ndarray, b_out: np.ndarray, am1: np.ndarray, b: np.ndarray,
                 strength: np.ndarray, which: np.ndarray, level: np.ndarray | None,
                 shift: np.ndarray | None, dt: float) -> None:
    """Write the ``(n, npole)`` pole coefficients of ``n`` cells that hold the same media.

    ``am1`` and ``b`` are the ``(npole,)`` coefficients of those media, one medium after the other,
    or ``(n, npole)`` where they differ from cell to cell, and ``which`` says whose each is. In a cell the ``B`` of a medium is multiplied by its
    ``strength``, ``(n_media, n)``. ``level`` and ``shift`` are the damping of the cells inside the
    absorbing layers (:class:`openem.scene.boundaries.PoleDamping`), None where there is none.
    """
    if am1.ndim == 2:
        am1_out[:], b_out[:] = am1, b * strength.T[:, which]
        if shift is not None:
            deep = np.flatnonzero(level)
            am1_out[deep], up, down = boundaries.damped_poles(am1[deep], shift[level[deep], None], dt)
            b_out[deep] *= up / down
        return
    if shift is not None:
        am1_at, up, down = boundaries.damped_poles(am1, shift[:, None], dt)     # (levels, npole)
    for lo in range(0, am1_out.shape[0], ROWS):
        part = slice(lo, lo + ROWS)
        b_part = b * strength[:, part].T[:, which]
        if shift is None:
            am1_out[part] = am1
        else:
            at = level[part]
            am1_out[part] = am1_at[at]
            deep = np.flatnonzero(at)
            b_part[deep] = b_part[deep] * up[at[deep]] / down[at[deep]]
        b_out[part] = b_part


class _Cells(NamedTuple):
    """The cells of one component in which the same dispersive media are active: their flat
    indices, those media as ``(A-1, B)`` of their poles, ``(npole,)`` or a row for every cell, and
    ``(n_media, n)`` by which the ``B`` of each is multiplied in a cell."""

    comp: int
    cells: np.ndarray
    media: list[tuple[np.ndarray, np.ndarray]]
    strength: np.ndarray


def _dispersive_cells(comp: int, w: np.ndarray, harm: np.ndarray,
                      disp: list[tuple[int, np.ndarray, np.ndarray]],
                      pole_scale: np.ndarray | None = None) -> list[_Cells]:
    """The dispersive cells of one component, **grouped by which set of dispersive materials is
    active**: within a group every cell has the same poles in the same arrangement, so there is no
    per-cell Python loop. The largest example in the validation set has several million dispersive
    cells, where a loop would run all night. ``harm`` marks the cells that belong to the
    :class:`DispersionMix` and are left out here.
    """
    wf = w.reshape(w.shape[0], -1)
    # For a Custom dispersive medium whose coefficients vary cell by cell, the pole table belongs to
    # a **reference cell**, so the residues are additionally multiplied by that cell's strength s_c.
    # The eps_inf term is not: the geometric weight already carries it.
    sf = (None if pole_scale is None
          else np.asarray(pole_scale, dtype=np.float64).reshape(wf.shape))
    # A dispersive material counts as "active" in a cell when its **actual residue strength** is
    # non-zero, i.e. geometric weight times per-cell strength s_c exceeds the floor, not merely the
    # geometric weight. For a Custom dispersive medium with per-cell coefficients, a cell of zero
    # density has s_c=0, so the residue b = base*w*s_c is identically zero and contributes nothing
    # to eps(omega). Such a cell must not enter the dispersive set, or a plane wave source plane
    # landing on it would be wrongly refused as "inside a dispersive medium"; that is exactly what
    # happened to the normalization run of an all-zero-density design. A non-per-cell medium has
    # s_c=1, which degenerates back to the original "geometric weight > floor".
    strength = [wf[i] if sf is None else wf[i] * sf[i] for i, *_ in disp]
    sig = np.zeros(wf.shape[1], dtype=np.uint8 if len(disp) <= 8 else np.int64)
    for bit, s in enumerate(strength):
        sig |= (np.abs(s) > WEIGHT_FLOOR).astype(sig.dtype) << bit
    sig[harm.ravel()] = 0

    out = []
    for s in np.unique(sig):
        if s == 0:
            continue
        members = [bit for bit in range(len(disp)) if int(s) >> bit & 1]
        cells = np.flatnonzero(sig == s)
        out.append(_Cells(comp, cells.astype(np.int32), [_terms(disp[m][1:], cells) for m in members],
                          np.stack([strength[m][cells] for m in members])))
    return out


def _terms(poles: tuple, cells: np.ndarray) -> tuple:
    """``(A-1, B)`` of a medium for some of the cells: a row for each where it is graded."""
    if isinstance(poles[0], graded.Graded):
        rows = np.searchsorted(poles[0].cells, cells)
        return poles[0].am1[rows], poles[0].b[rows]
    return poles


def _side_by_side(parts: list, n: int) -> np.ndarray:
    """The coefficients of several media, one medium after the other; ``(n, npole)`` when those of
    any of them differ from cell to cell."""
    if any(p.ndim == 2 for p in parts):
        parts = [np.broadcast_to(p, (n, p.shape[-1])) for p in parts]
    return np.concatenate(parts, axis=-1)


def _metal_cells(t: dict, w: np.ndarray, mixp: dict | None, omega: float, dt: float) -> np.ndarray:
    """Which cells of a component, flat, hold some of a metal: a medium whose permittivity is negative at
    ``omega`` and still at a quarter of it, unlike one that is negative above a resonance only. A pulse whose
    middle lies above the plasma frequency therefore never makes a medium a metal, however wide it is."""
    z = np.exp(1j * np.array([omega, 0.25 * omega]) * dt)[:, None, None]
    there = np.zeros(w[0].size, dtype=bool)
    for i, *poles in t["disp"]:
        own = isinstance(poles[0], graded.Graded)
        am1, b = (np.atleast_2d(a) for a in ((poles[0].am1, poles[0].b) if own else poles))
        chi = (z + 1.0) * (b / (z - 1.0 - am1) + np.conj(b) / (z - 1.0 - np.conj(am1)))
        eps = (poles[0].eps_inf if own else t["eps_inf_of"][i]) + chi.sum(axis=-1).real    # (2, rows)
        metal = (eps < 0.0).all(axis=0)
        if own:
            there[poles[0].cells[metal]] = True
        elif metal[0]:
            there |= np.abs(w[i].reshape(-1)) > WEIGHT_FLOOR
            if mixp is not None:
                there[mixp["cells"][np.abs(mixp["frac"][:, i]) > WEIGHT_FLOOR]] = True
    return there


def _with_conduction(groups: list[_Cells], sigma: np.ndarray, damping, dt: float) -> list[_Cells]:
    """``groups`` with the conductivity of their cells inside the absorbing layers as one more pole, at
    zero; it is taken out of ``sigma``, in place.

    There the poles are moved (:data:`boundaries.PML_POLE_DAMP`), and the conductivity has to move with them.
    Free carriers, ``wp^2 / (s (s + gamma))``, are a conductivity and a pole at ``-gamma`` that nearly cancel:
    with the pole alone moved by ``a`` their ``wp^2`` grows by ``(gamma + a) / gamma``, the double or more.
    """
    am1, b = trap_coeffs([(0.0, 1.0 / (2.0 * cpml.EPSILON_0))], dt)
    flat, out = sigma.reshape(-1), []
    for gr in groups:
        moved = (damping.level[gr.cells] > 0) & (flat[gr.cells] != 0.0)
        for part, more in ((~moved, False), (moved, True)):
            if not part.any():
                continue
            media = [tuple(a[part] if a.ndim == 2 else a for a in m) for m in gr.media]
            strength = gr.strength[:, part]
            if more:
                media, strength = [*media, (am1, b)], np.vstack([strength, flat[gr.cells[part]]])
            out.append(_Cells(gr.comp, gr.cells[part], media, strength))
        flat[gr.cells[moved]] = 0.0
    return out


def _table(groups: list[_Cells], dampings: list, dt: float) -> Dispersion:
    """The groups of all three components, one after the other, as one :class:`Dispersion`; ``dampings``
    holds the :class:`boundaries.PoleDamping` of each component, or None. The
    arrays are allocated once and written in place: they take several GB in a large scene."""
    n_pole = [sum(am1.shape[-1] for am1, _ in gr.media) for gr in groups]
    n = sum(gr.cells.size for gr in groups)
    total = sum(gr.cells.size * k for gr, k in zip(groups, n_pole))
    comp, cell = np.empty(n, dtype=np.int32), np.empty(n, dtype=np.int32)
    ofs, g = np.zeros(n + 1, dtype=np.int32), np.empty(n)
    am1, b = np.empty(total, dtype=np.complex128), np.empty(total, dtype=np.complex128)
    e = p = 0
    for gr, k in zip(groups, n_pole):
        m = gr.cells.size
        rows, slots = slice(e, e + m), slice(p, p + m * k)
        comp[rows], cell[rows] = gr.comp, gr.cells
        ofs[e + 1:e + m + 1] = p + k * np.arange(1, m + 1)
        damping = dampings[gr.comp]
        level = damping.level[gr.cells] if damping is not None else None
        b_rows = b[slots].reshape(m, k)
        _write_poles(am1[slots].reshape(m, k), b_rows,
                     _side_by_side([a for a, _ in gr.media], m), _side_by_side([r for _, r in gr.media], m),
                     gr.strength, np.repeat(np.arange(len(gr.media)), [a.shape[-1] for a, _ in gr.media]),
                     level, damping.shift if damping is not None else None, dt)
        # g = 2 sum Re(B): linear in the strengths, but where the poles were damped the sum itself
        if any(r.ndim == 2 for _, r in gr.media):
            g[rows] = 2.0 * np.sum(b_rows.real, axis=1)
        else:
            g[rows] = np.array([2.0 * float(np.sum(r.real)) for _, r in gr.media]) @ gr.strength
        if level is not None:
            deep = np.flatnonzero(level)
            g[e + deep] = np.sum(2.0 * b_rows[deep].real, axis=1)
        e, p = e + m, p + m * k
    return Dispersion(comp=comp, cell=cell, pole_ofs=ofs, am1=am1, b=b, g=g)


def _arith_pole_terms(sigma: float, poles: list, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """``(A-1, B)`` of a medium in the arithmetic branch (the poles of **eps**), the pole of its
    conductivity first.

    Conductivity has to become a **pole** again here: the solver fills these cells' ``ca/cb`` with
    0/1, which disables the semi-implicit sigma path. sigma corresponds to a pole at ``s=0`` with
    residue ``sigma/(2*eps0)`` (``sigma = 2*Re(c)*eps0``, see :func:`split_dc_pole`), a pure
    integrator with ``A=1``. The kernel composes the arithmetic branch as ``SP = sum 2*Re(P)``, and
    that single slot gives exactly sigma/eps0. The harmonic branch needs nothing: zeta_poles has
    always folded sigma into the poles of 1/eps. At beta=0 this differs in origin from the E-form
    semi-implicit sigma (an integrator versus a semi-implicit update), and their agreement is held
    down by tests/test_dispersion.py::test_mix_sigma_beta_zero_matches_semi_implicit.
    """
    dc = [(0.0, sigma / (2.0 * cpml.EPSILON_0))] if sigma else []
    return trap_coeffs(dc + list(poles), dt)


def _harm_pole_terms(zeta, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """``(A-1, B)`` of a medium in the harmonic branch (the poles of **1/eps**); nothing for a
    medium whose 1/eps cannot be used (:func:`_zeta_or_none`).

    Marginally stable zeta poles, the +-i*omega_L of a lossless material (see poles.zeta_poles),
    used to be rejected here on the grounds that long-term boundedness in fp32 had not been
    verified. **It was verified, they are bounded, and they are now allowed through.**

    Why it was a concern: the trapezoidal rule maps the imaginary axis exactly onto the unit circle
    (|A| = 1), and the continuous system is marginally stable to begin with. Let fp32 rounding push
    |A| above 1 and after N steps the growth is |A|^N.

    Why it turns out to be fine: ``trap_coeffs`` stores **A-1** rather than A (see
    kernels/dispersion.cu). At small omega*dt, A is about 1 + i*omega*dt, and storing A-1 puts the
    rounding error at the scale of omega*dt instead of 1. Measured in fp32, |A|-1 comes out between
    1e-13 and 6e-9, far below the naive estimate of 6e-8.

    How it was measured end to end: an undriven free oscillation, stepped the way the kernel does it
    (``P += (A-1)*P``) entirely in complex64 for **250,000 steps**, which is more than the longest
    run in the validation set at 248,863, measuring |P_N/P_0|::

        omega*dt   0.005    0.05     0.2      0.5      1.0 (extreme)
        ratio      0.99999  0.99996  1.00011  1.00018  1.00161

    Worst case 1.0016. **No clamping is applied**: the smallest safe clamp would introduce an
    artificial decay of about 1e-7 per step, losing 2.5% over 250k steps, which is worse than this
    0.16% growth. tests/test_zeta_stability.py pins the property down.
    """
    if zeta is None:
        return np.zeros(0, np.complex128), np.zeros(0, np.complex128)
    _, pp, rr = zeta
    return trap_from_poles(pp, rr, dt)


def _mix_entries(comp: int, mixp: dict, kept: list, sigma_of: np.ndarray,
                 eps_inf_of: np.ndarray, zeta_of: list, dt: float, damping=None) -> dict:
    """The mixed cells of one component, turned into the raw material for a
    :class:`DispersionMix`. ``mixp`` is what :func:`openem.scene.weights.decompose_full` returns.

    The arithmetic branch uses the poles of **eps** (:func:`_arith_pole_terms`) and the harmonic
    branch the poles of **1/eps** (:func:`_harm_pole_terms`), with the residues of both scaled by
    the fill fraction. The cells are grouped by the media they hold: within a group all have the
    same poles in the same order.
    """
    frac, beta = mixp["frac"], np.array(mixp["beta"], dtype=np.float64)
    n_media = frac.shape[1]
    there = np.abs(frac) > WEIGHT_FLOOR
    # harmonic branch unusable for a medium of the cell: fall back to pure arithmetic
    beta[there[:, [z is None for z in zeta_of]].any(axis=1)] = 0.0
    arith = [_arith_pole_terms(sigma_of[m], kept[m], dt) for m in range(n_media)]
    harm = [_harm_pole_terms(zeta_of[m], dt) for m in range(n_media)]

    held = np.flatnonzero(there.any(axis=0))
    if held.size > 63:
        raise NotImplementedError(f"{held.size} media in mixed cells exceed the 63-bit limit of "
                                  "the grouping signature")
    sig = there[:, held] @ (1 << np.arange(held.size, dtype=np.int64))
    order, p_cnt, q_cnt = [], [], []
    poles: dict[str, list] = {"pa": [], "pb": [], "qa": [], "qb": []}
    for s in np.unique(sig):
        rows = np.flatnonzero(sig == s)
        members = [int(m) for bit, m in enumerate(held) if s >> bit & 1]
        order.append(rows)
        level = damping.level[mixp["cells"][rows]] if damping is not None else None
        for a_key, b_key, terms, count in (("pa", "pb", arith, p_cnt), ("qa", "qb", harm, q_cnt)):
            sizes = [terms[m][0].size for m in members]
            count.append(np.full(rows.size, sum(sizes), np.int64))
            am1, b = np.empty((2, rows.size, sum(sizes)), dtype=np.complex128)
            _write_poles(am1, b, np.concatenate([terms[m][0] for m in members]),
                         np.concatenate([terms[m][1] for m in members]),
                         frac[np.ix_(rows, members)].T, np.repeat(np.arange(len(members)), sizes),
                         level, damping.shift if damping is not None else None, dt)
            poles[a_key].append(am1.ravel())
            poles[b_key].append(b.ravel())
    order = np.concatenate(order)
    return {
        "comp": np.full(order.size, comp, np.int32),
        "cell": mixp["cells"][order].astype(np.int32),
        "p_cnt": np.concatenate(p_cnt), "q_cnt": np.concatenate(q_cnt),
        **{k: np.concatenate(v) for k, v in poles.items()},
        "beta": beta[order], "eps_inf": (frac @ eps_inf_of)[order],
        "zeta_inf": (frac @ (1.0 / eps_inf_of))[order],
    }

def _staircase_weights(w: np.ndarray, harm: np.ndarray):
    """Experimental knob ``OPENEM_DISP_STAIRCASE=1``: staircase the interface cells of a dispersive
    medium, keeping only the highest-weight material in each cell.

    That is equivalent to the material layout at subpixel=False. Returns ``(w, harm, mixp)``, with
    ``w`` one-hot, ``harm`` all False, and ``mixp`` None, so every mixed cell falls back to the
    arithmetic path.

    One scene diverged with subpixel on and matched the reference with it off (amplitude ratio
    0.997), and this knob was used to localize and work around that instability in dispersive mixed
    cells. A weaker knob once existed that only disabled the harmonic branch on slanted interface
    cells, to isolate the suspicion that the harmonic branch was the unstable one; this knob
    subsumes it and it has been removed.
    """
    w_flat = w.reshape(w.shape[0], -1)
    onehot = np.zeros_like(w_flat)
    onehot[np.argmax(w_flat, axis=0), np.arange(w_flat.shape[1])] = 1.0
    return onehot.reshape(w.shape), np.zeros_like(harm, dtype=bool), None


def _stack_mix(parts: list) -> DispersionMix:
    """Join the fragments of all three components into one :class:`DispersionMix`."""
    def cat(key):
        return np.concatenate([p[key] for p in parts])
    return DispersionMix(
        comp=cat("comp"), cell=cat("cell"),
        p_ofs=np.concatenate([[0], np.cumsum(cat("p_cnt"))]).astype(np.int32),
        pa=cat("pa"), pb=cat("pb"),
        q_ofs=np.concatenate([[0], np.cumsum(cat("q_cnt"))]).astype(np.int32),
        qa=cat("qa"), qb=cat("qb"),
        beta=cat("beta"), eps_inf=cat("eps_inf"), zeta_inf=cat("zeta_inf"))

def _zeta_or_none(eps_inf, kept, sigma):
    """The poles of zeta = 1/eps; returns ``None`` when the fitted eps has a zero in the right half
    plane.

    For such a material, typically a broadband pole fit to tabulated data, as with the metals in
    some scenes, 1/eps is not a stable system and the harmonic branch cannot be used. Returning None
    makes :func:`_mix_entries` fall back to pure arithmetic averaging (beta=0) on **the slanted
    interface cells involving that material**; every other cell still takes the eps branch and is
    unaffected. Only the accuracy of the normal component on slanted interface cells is affected.
    """
    try:
        return zeta_poles(eps_inf, kept, sigma)
    except Exception as e:
        if "right half plane" not in str(e):
            raise
        print(f"[openem] the poles of 1/eps fall in the right half plane; slanted interface cells "
              f"involving this material fall back to arithmetic averaging ({str(e)[:70]})")
        return None


def _material_tables(dt: float, mediums: list, freqs: np.ndarray) -> dict:
    """One column of scalar media, turned into every pole table for that column.

    ``mediums`` is selected per axis by :func:`media_columns`, so these tables are naturally a
    mapping from (medium, axis) to pole table: an anisotropic medium gets one per axis, while an
    isotropic one gets the same input on all three axes and produces bitwise identical results.
    """
    prs = [pole_residue(m) for m in mediums]
    # For a Custom dispersive medium with per-cell coefficients, the pole table is the scalar
    # version of a **reference cell**, and the per-cell variation is carried by the pole_scale that
    # weights computes. Both sides pick the reference cell the same way
    # (weights.scalar_pole_residue), which is what makes the convention self-consistent.
    scal = []
    for m, pr in zip(mediums, prs):
        if pr is not None and hasattr(getattr(pr, "eps_inf", None), "values"):
            ei, pl = scalar_pole_residue(pr)
            pr = library(pr).PoleResidue(eps_inf=ei, poles=pl)
            m = pr
        scal.append((m, pr))
    mediums = [x[0] for x in scal]
    prs = [x[1] for x in scal]
    eps_inf_of = np.array([
        float(pr.eps_inf) if pr is not None else float(m.permittivity)
        for m, pr in zip(mediums, prs)])
    # A pole at a=0 inside a dispersive medium is first converted to sigma (see :func:`split_dc_pole`)
    kept, sigma_dc = [], []
    for pr in prs:
        if pr is None:
            kept.append([])
            sigma_dc.append(0.0)
        else:
            k_, s_ = split_dc_pole(pr, dt)
            kept.append(k_)
            sigma_dc.append(s_)
    sigma_of = np.array([sigma_si(m, pr, float(freqs[len(freqs) // 2])) + sd
                         for m, pr, sd in zip(mediums, prs, sigma_dc)])
    # The self-check uses the original poles **before any loss is injected**: the correctness of the
    # split, at a 1e-10 tolerance, has nothing to do with stabilization and cannot absorb a
    # perturbation of order gamma_rel ~ 1e-6.
    check_split(mediums, prs, kept, sigma_dc, eps_inf_of, sigma_of, freqs)

    # Inject a tiny artificial loss into lossless poles (poles.stabilize_lossless; bitwise unchanged
    # when gamma_rel=0). A marginally stable pole with |A| identically 1 diverges over a long run on
    # the GPU solver; one case went NaN after 62k steps. The magnitude argument is in
    # poles.LOSSLESS_DAMPING_REL. Everything downstream starts from this stabilized table: the eps
    # branch (trap_coeffs), the 1/eps branch (zeta_poles) and the slanted interface cells (the
    # t["kept"] that _mix_entries receives), so both branches share one convention, and the zeta
    # poles of a lossless material land strictly in the left half plane.
    kept = [stabilize_lossless(k_, dt=dt) for k_ in kept]

    disp = [(i, *trap_coeffs(k_, dt))
            for i, k_ in enumerate(kept) if k_]
    if len(disp) > 63:
        raise NotImplementedError(f"{len(disp)} dispersive materials exceeds the 63-bit limit of the "
                                  "grouping signature")

    zeta_of = [_zeta_or_none(eps_inf_of[i], kept[i], sigma_of[i]) if prs[i] is not None
               or sigma_of[i] else (1.0 / eps_inf_of[i], np.zeros(0, complex),
                                    np.zeros(0, complex))
               for i in range(len(mediums))]
    return {"eps_inf_of": eps_inf_of, "kept": kept, "sigma_of": sigma_of,
            "disp": disp, "zeta_of": zeta_of}


def _with_own_poles(mediums: list) -> list[int]:
    """Which of the media have poles that are read cell by cell: every dispersive one that varies
    in space as soon as one of them needs it (:func:`openem.scene.graded.is_graded`)."""
    if not any(graded.is_graded(m) for m in mediums):
        return []
    return [i for i, m in enumerate(mediums) if is_a(m, *CUSTOM_DISPERSIVE)]


def build(
    sim: td.Simulation, grid: Grid, dt: float | None = None
) -> tuple:
    """``(eps_inf, sigma, Dispersion, DispersionMix | None)`` at the three Yee component positions.

    ``eps_inf`` and ``sigma`` are likewise linear combinations of the weights, so arithmetic
    averaging holds for them too.

    The pole tables are **built once per axis** (:func:`media_columns` takes the diagonal component
    per axis for an anisotropic medium). In an isotropic scene all three axes get the same input and
    produce bitwise identical tables, which is no different from sharing one.

    An **axis with no dispersive medium**, which only arises when an anisotropic medium is
    dispersive on some axes only, does not go through the least-squares inversion: a column of
    entirely static media has a necessarily collinear design matrix, since the columns of lossless
    constant media are multiples of one another. That case is exactly what the already-verified
    static extraction handles, so it calls :func:`openem.scene.media.eps_and_sigma` directly.

    Inside the psi-PML bands the poles get a damping on top, but not those of a metal
    (:data:`boundaries.PML_POLE_DAMP`).

    ``dt`` is the time step of the run. It has to be given when ``sim`` is a copy with some of its
    media taken out, whose own step may be another one.
    """
    dt = float(sim.dt if dt is None else dt)
    axes: list[dict | None] = []
    for c in range(3):
        mediums = media_columns(sim, axis=c)
        if not any(is_a(m, *DISPERSIVE) for m in mediums):
            axes.append(None)              # static axis: use the static extraction
            continue
        # Group the collinear columns first: the number of sample frequencies must follow the
        # **merged** column count. Which frequencies the probe itself uses does not affect the
        # result, since proportionality is independent of the frequency grid (see
        # weights.column_groups).
        own = _with_own_poles(mediums)
        rest = [i for i in range(len(mediums)) if i not in own]
        groups = [[rest[i] for i in group] for group in column_groups(
            [mediums[i] for i in rest], fit_frequencies(sim, len(mediums)))]
        freqs = fit_frequencies(sim, len(groups))
        freqs = widen_if_ill_conditioned(freqs, [mediums[g[0]] for g in groups], COORD_KEYS[c])
        nothing = library(sim).Medium()           # keeps the place of a medium with its own poles
        tables = _material_tables(dt, [nothing if i in own else m for i, m in enumerate(mediums)],
                                  freqs)
        tables["eps_inf_of"][own] = 0.0
        axes.append({"mediums": mediums, "freqs": freqs, "groups": groups, "graded": own, **tables})
    if not all(axes):
        freq_ref, freq2_ref = _media.reference_freq_pair(sim)

    eps: dict[str, np.ndarray] = {}
    sigma: dict[str, np.ndarray | None] = {}
    groups_of: list[_Cells] = []
    mparts: list[dict] = []
    everywhere = boundaries.pole_damping(sim, grid)
    dampings = [everywhere] * 3
    for c, key in enumerate(E_KEYS):
        t = axes[c]
        if t is None:
            eps[key], sigma[key] = _media.eps_and_sigma(
                sim, COORD_KEYS[c], freq_ref, freq2_ref)
            continue
        w, mixp, harm, pole_scale = decompose_full(
            sim, COORD_KEYS[c], t["freqs"], t["mediums"], t["groups"], t["graded"])
        if knobs.env("DISP_STAIRCASE") == "1":
            # Compute one version and then override it: the mixed fit for mixp still runs, so its
            # residual check and error behaviour are unchanged, and the result is then overridden by
            # the staircased one. See _staircase_weights.
            w, harm, mixp = _staircase_weights(w, harm)
        eps[key] = np.tensordot(t["eps_inf_of"], w, axes=(0, 0))
        sig = np.tensordot(t["sigma_of"], w, axes=(0, 0))
        for i in t["graded"]:
            part = w[i].reshape(-1)
            cells = np.flatnonzero(part > WEIGHT_FLOOR)
            at = graded.poles_in(sim, COORD_KEYS[c], t["mediums"][i], cells, dt)
            eps[key].reshape(-1)[cells] += part[cells] * at.eps_inf
            sig.reshape(-1)[cells] += part[cells] * at.sigma
            t["disp"].append((i, at))
        # Harmonic cells take no part in the E form: the solver fills their ca/cb with 0/1
        groups = _dispersive_cells(c, w, harm, t["disp"], pole_scale)
        if everywhere is not None:
            metal = _metal_cells(t, w, mixp, everywhere.omega, dt)
            damping = dampings[c] = everywhere._replace(level=np.where(metal, 0, everywhere.level))
            groups = _with_conduction(groups, sig, damping, dt)
        groups_of += groups
        sigma[key] = sig if float(np.max(np.abs(sig))) > 0.0 else None
        if mixp is not None:
            mparts.append(_mix_entries(c, mixp, t["kept"], t["sigma_of"],
                                       t["eps_inf_of"], t["zeta_of"],
                                       dt, dampings[c]))

    d = _table(groups_of, dampings, dt)
    d.validate(grid.shape)
    mm = None
    if mparts:
        mm = _stack_mix(mparts)
        mm.validate(grid.shape, d)
    return eps, sigma, d, mm


def _keep_rows(keep: np.ndarray, ofs: np.ndarray, *columns) -> tuple:
    """``(offsets, columns)`` of a compressed table with only the entries ``keep`` left."""
    count = np.diff(ofs)
    poles = np.repeat(keep, count)
    new = np.concatenate([[0], np.cumsum(count[keep])]).astype(ofs.dtype)
    return new, *(column[poles] for column in columns)


def without(disp: Dispersion | None, mix: DispersionMix | None, taken: list, shape: tuple) -> tuple:
    """``(disp, mix)`` without the entries of the field components in ``taken``, flat cell
    indices per component: those that a perfect conductor holds at zero, or whose medium is a
    full tensor. A table that has none of them comes back as it is."""
    ncell = int(np.prod(shape))
    gone = np.concatenate([np.asarray(cells, dtype=np.int64) + c * ncell
                           for c, cells in enumerate(taken)])

    def left(table):
        return ~np.isin(table.comp.astype(np.int64) * ncell + table.cell, gone)

    if disp is not None and not (keep := left(disp)).all():
        ofs, am1, b = _keep_rows(keep, disp.pole_ofs, disp.am1, disp.b)
        disp = Dispersion(comp=disp.comp[keep], cell=disp.cell[keep], pole_ofs=ofs, am1=am1, b=b,
                          g=disp.g[keep])
    if mix is not None and not (keep := left(mix)).all():
        mix = _rows(mix, keep)
    return disp, mix


def _rows(mix: DispersionMix, keep: np.ndarray) -> DispersionMix:
    """The entries ``keep`` of ``mix``."""
    p_ofs, pa, pb = _keep_rows(keep, mix.p_ofs, mix.pa, mix.pb)
    q_ofs, qa, qb = _keep_rows(keep, mix.q_ofs, mix.qa, mix.qb)
    return DispersionMix(comp=mix.comp[keep], cell=mix.cell[keep], p_ofs=p_ofs, pa=pa, pb=pb,
                         q_ofs=q_ofs, qa=qa, qb=qb, beta=mix.beta[keep],
                         eps_inf=mix.eps_inf[keep], zeta_inf=mix.zeta_inf[keep])


def beside_conductors(disp: Dispersion | None, mix: DispersionMix | None, conf, slower: dict) -> tuple:
    """``(disp, mix)`` for a grid whose edges the surfaces of conductors cut
    (:class:`openem.model.Conformal`).

    The E of a cut edge is stored as its mean over the whole edge: a part ``w`` of the field outside. Its
    update takes ``w`` of the curl of H, and of the polarization current ``w`` as well. The poles see the
    stored field, which is smaller by ``w`` already, so their strength is divided by ``w``. In a cell of
    ``mix`` the curl makes a D, from which all the rest follows in proportion, and nothing has to be done.

    ``slower``: per component the cells whose permittivity is raised, and by how much
    (:attr:`openem.scene.conformal.Cut.slower`). That of the solver's own arrays is raised by the caller,
    that of ``mix`` here. The poles of ``disp`` stay, which only add to it."""
    def places(table, comp, cell) -> tuple:
        """Which of the edges are in ``table``, and the entry of each of those."""
        size = 1 + max(int(table.cell.max()), int(cell.max()))
        known, asked = (c.astype(np.int64) * size + i for c, i in ((table.comp, table.cell), (comp, cell)))
        order = np.argsort(known)
        at = order[np.minimum(np.searchsorted(known, asked, sorter=order), known.size - 1)]
        here = known[at] == asked
        return here, at[here]

    if disp is not None and disp.n_entry and conf is not None and conf.n_edge:
        here, at = places(disp, conf.edge_comp, conf.edge_cell)
        by = np.ones(disp.n_entry)
        by[at] = 1.0 / conf.edge_part[here]
        if at.size:
            disp = replace(disp, b=disp.b * np.repeat(by, np.diff(disp.pole_ofs)).astype(disp.b.real.dtype))
    if mix is not None and mix.n_entry and any(cells.size for cells, _ in slower.values()):
        by = np.ones(mix.n_entry)
        for c, key in enumerate(E_KEYS):
            if key in slower and slower[key][0].size:
                cells, factor = slower[key]
                here, at = places(mix, np.full(cells.size, c), cells)
                by[at] = factor[here]
        of_p, of_q = (np.repeat(by, np.diff(ofs)).astype(mix.pb.real.dtype) for ofs in (mix.p_ofs, mix.q_ofs))
        mix = replace(mix, eps_inf=mix.eps_inf * by, zeta_inf=mix.zeta_inf / by, pb=mix.pb * of_p,
                      qb=mix.qb / of_q)
    return disp, mix


def settled(eps: dict, mix: DispersionMix | None) -> DispersionMix | None:
    """``mix`` without its cells that have no poles at all, which go back to the ordinary update: what such
    a cell averages is one number, and it is put into ``eps`` (changed in place)."""
    if mix is None or (keep := np.diff(mix.p_ofs) + np.diff(mix.q_ofs) > 0).all():
        return mix
    for c, key in enumerate(E_KEYS):
        rows = ~keep & (mix.comp == c)
        beta = mix.beta[rows]
        eps[key].reshape(-1)[mix.cell[rows]] = (1 - beta) * mix.eps_inf[rows] + beta / mix.zeta_inf[rows]
    return _rows(mix, keep) if keep.any() else None
