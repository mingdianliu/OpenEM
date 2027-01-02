# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The GPU run of a plane wave that keeps its angle at every frequency (:mod:`openem.tilted`).

Both fields live at every half step, so there are two time levels, each with its own ``U``, ``Q``,
E, H, absorbing layers and poles. One step of the run brings level 1 to ``(n + 1/2) dt`` and then
level 0 to ``(n + 1) dt``. The H of level 1 and the E of level 0 are at the times of the ordinary
step, and they are what :mod:`openem.solver` calls ``h_arr`` and ``e_arr``: the monitors, the
transforms and the stop checks are its own.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import cupy as cp
import numpy as np

from openem import cpml, tilted
from openem.coeffs import _psi_alloc
from openem.device_tables import (
    MIX_STATE,
    _alloc_fields,
    _axis_device_tables,
    _dispersion_tables,
    _dual_volumes_eps,
    _mix_table,
    _step_clock,
)
from openem.pitch import _f32, _pad_z_to

__all__ = ["run", "step"]


def run(sc, num_steps, use_shutoff, kernels, verbose, return_fields, policy):
    """:func:`openem.solver.run` for a scene with a :class:`~openem.model.Tilt`."""
    from openem import solver as sv

    k = kernels or sv.Kernels()
    n_total = int(num_steps if num_steps is not None else sc.num_time_steps)
    P = sv.StepPlan(sc=sc, k=k, n_total=n_total, verbose=verbose)
    P.update(_alloc_fields(sc))
    P.tabs = [a.index_tables() for a in sc.grid.axes]
    P.update(_axis_device_tables(sc, P.tabs, (P.pe_np, P.ph_np), P.dims))
    P.mons, P.fmons, P.tmons, P.ftmons, P.dftab = sv._monitor_buffers(
        sc, P.dims, n_total, batch_cap=sv._dft_batch_cap(use_shutoff))
    P.update(_dual_volumes_eps(sc, P.dims, gpu=False))                          # vols eps_dev
    P.absb = P.disp = P.mix = P.ten = P.tmon_batch = P.nl = None
    stop = sv._shutoff_setup(P, policy, P.mons, P.vols, P.eps_dev)
    P.g3, P.b3 = sv.grid_3d(P.nx, P.ny, P.nz)
    P.g2, P.b2 = sv.grid_2d(P.nx, P.ny)
    sv._bind_kernels(P)
    sv._share_snapshots(P.fmons, verbose)
    sv._fmon_launch_tables(P.fmons, verbose)
    P.update(_step_clock(n_total, sc.dt))                               # stepdev t_e_dev t_h_dev
    P.tilted = _plan(P, sc, n_total)

    t0 = time.time()
    P.stepdev[:] = 0
    steps_run, triggered = sv._time_loop(P, stop, use_shutoff)
    wall = time.time() - t0
    flux, boxes, *_, fields = sv._readout(P.mons, P.fmons, P.tmons, P.ftmons, steps_run,
                                          P.e_arr, P.h_arr, P.nz, return_fields)
    sv._warn_nonfinite(flux, boxes)
    return sv._result(stop, steps_run, triggered, wall, fields, phasors=flux,
                      field_phasors=tilted.to_space(sc, boxes))


def _plan(P, sc, n_total: int) -> list:
    """The two time levels as lists of ``(kernel, grid, block, arguments)``, in the order in which
    they are launched."""
    t = tilted.Tables(sc, n_total)
    (u, v, w), (su, sv), eta = t.axes, t.s, cpml.ETA_0
    k, dims = P.k, P.dims

    def table(a):
        return _f32(_pad_z_to(np.asarray(a), dims.nz, dims.nzp))

    inv, back = [table(a) for a in t.inv], [table(a) for a in t.back]
    den_e, den_h = table(t.inv_w), table(t.inv_h)
    base = _dispersion_tables(sc, dims)
    disp, mix = base["disp"], _mix_table(sc, dims)
    whole = table(np.ones(sc.shape))
    keep = [whole] * 3
    if mix is not None:                     # these cells collect the curl of one step alone
        keep = [whole.copy() for _ in range(3)]
        for c in range(3):
            keep[c].reshape(-1)[mix["cell"][mix["comp"] == c]] = 0.0
    to_u, to_q = np.float32(sc.dt / cpml.EPSILON_0), np.float32(sc.dt / cpml.MU_0)
    gain = [whole * to_u] * 3
    lean = tuple(np.float32(x) for x in (su / eta, sv / eta, su * eta, sv * eta))
    beside = (P.nxt[u], P.nxt[v], P.prv[u], P.prv[v], *(_f32(a) for a in t.before))
    where = (np.int32(u), np.int32(v), *P.n32)
    wave = _wave(t, dims)
    amp_e, amp_h = _f32(sc.tilt.amp_e), _f32(sc.tilt.amp_h)

    def fields():
        return tuple(cp.zeros(dims.shape, cp.float32) for _ in range(3))

    levels = []
    for number in range(2):
        first = number == 0
        levels.append(SimpleNamespace(
            u=fields(), q=fields(), e=P.e_arr if first else fields(),
            h=fields() if first else P.h_arr,
            psi_h=P.psi_h if first else _psi_alloc(dims.shape, [a != 0 for a in P.on32]),
            psi_e=P.psi_e if first else _psi_alloc(dims.shape, [a != 0 for a in P.on32]),
            disp=disp if first or disp is None else {
                **disp, **{s: cp.zeros_like(disp[s]) for s in ("p_re", "p_im")}},
            mix=mix if first or mix is None else {
                **mix, **{s: cp.zeros_like(mix[s]) for s in MIX_STATE}}))

    def advance(new, now, odd: int) -> list:
        d, m, out = new.disp, new.mix, []

        def launch(name, grid, *args):
            out.append((k[name], *grid, args))

        if d is not None:
            poles = (d["lut_b_re"], d["lut_b_im"], d["cidx"], d["comp"], d["cell"], d["ofs"])
            launch("dispersion_pre", d["launch"], d["p_re"], d["p_im"], *base["hist"],
                   d["lut_am1_re"], d["lut_am1_im"], *poles, *new.e, d["n"])
        if m is not None:
            launch("mix_pre", m["launch"], *(m[s] for s in (
                "p_re", "p_im", "q_re", "q_im", "sp", "sq", "pa_re", "pa_im", "pb_re", "pb_im",
                "qa_re", "qa_im", "qb_re", "qb_im", "p_ofs", "q_ofs", "comp", "cell", "d_h")),
                *new.e, m["n"])
        volume = (P.g3, P.b3)
        launch("update_e", volume, *new.u, *now.h, *new.psi_e, *P.on32, *keep, *gain,
               *P.idl_d, *P.pml_e[0], *P.pml_e[1], *P.pml_e[2], *P.prv, *P.mpv, *P.pec,
               *base["hist"], base["cw"], *base["hist_box"], *P.n32)
        launch("update_h", volume, *new.q, *now.e, *new.psi_h, *P.on32, *P.idl_p, *P.pml_h[0],
               *P.pml_h[1], *P.pml_h[2], *P.nxt, *P.mnx, to_q, *P.n32)
        launch("tilted_wave", wave["launch"], new.u[u], new.u[v], new.q[u], new.q[v],
               amp_e, amp_h, P.stepdev, np.int32(odd), *wave["args"])
        if m is not None:
            launch("tilted_mix", m["launch"], *new.u, *(m[s] for s in (
                "d_tot", "comp", "cell", "sp", "sq", "k1", "k2", "omb", "invd", "n")))
        launch("tilted_across", volume, new.e[w], new.h[w], new.u[u], new.u[v], new.u[w],
               new.q[u], new.q[v], new.q[w], inv[u], inv[v], den_e, den_h, *beside, *lean, *where)
        launch("tilted_along", volume, new.e[u], new.e[v], new.h[u], new.h[v],
               new.u[u], new.u[v], new.u[w], new.e[w], new.h[w], new.q[u], new.q[v],
               inv[u], inv[v], back[u], back[v], back[w], P.pec[w], *beside, *lean, *where)
        if d is not None:
            launch("dispersion_post", d["launch"], d["p_re"], d["p_im"], *poles, *new.e,
                   d["lut_b_re"], np.int32(0), d["n"])
        if m is not None:
            launch("tilted_mix_post", m["launch"], *new.e, *(m[s] for s in (
                "d_h", "p_re", "p_im", "q_re", "q_im", "pb_re", "pb_im", "qb_re", "qb_im",
                "p_ofs", "q_ofs", "comp", "cell", "sq", "k2", "n")))
        return out

    return advance(levels[1], levels[0], 0) + advance(levels[0], levels[1], 1)


def _wave(t: tilted.Tables, dims) -> dict:
    """The launch of ``tilted_wave`` and its arguments that do not change."""
    u, v, w = t.axes
    stride = (dims.ny * dims.nzp, dims.nzp, 1)
    planes = [plane for _, _, plane, _, _ in t.wave]
    n = (dims.nx, dims.ny, dims.nz)
    block = (32, 8)
    grid = ((n[v] + block[0] - 1) // block[0], (n[u] + block[1] - 1) // block[1], 1)
    return {"launch": (grid, (*block, 1)),
            "args": (*(np.float32(factor) for _, _, _, factor, _ in t.wave),
                     np.int32(planes[0] * stride[w]), np.int32(planes[2] * stride[w]),
                     np.int32(stride[u]), np.int32(stride[v]), np.int32(n[u]), np.int32(n[v]))}


def step(P) -> None:
    """One time step: every launch of :func:`_plan`."""
    for kernel, grid, block, args in P.tilted:
        kernel(grid, block, args)
