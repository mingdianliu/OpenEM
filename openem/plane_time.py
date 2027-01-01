# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""What both solvers sample in time beside the fields themselves: the power through a plane
(FluxTimeMonitor), the amplitudes of its modes (ModeTimeMonitor) and the density of the free
carriers of nonlinear media (AuxFieldTimeMonitor).

Every step reduces the fields on the plane to a few numbers, so only these are stored. For the
power, the spatial convention (interpolation weights, signed trapezoidal area elements) all lives
in :func:`openem.flux.flux_time_geometry`; for the modes, in the weights of
:class:`openem.model.ModeTimeMonitor`. The arrays are those of the module ``xp`` that
:func:`buffers` gets, numpy or cupy.
"""

from __future__ import annotations

import functools

import numpy as np

from openem import flux as flux_mod
from openem.model import Scene


def buffers(sc: Scene, xp=np) -> list:
    """Buffers and geometry of every monitor.

    The time average of H keeps the two-shot structure of the field time monitors, and the second
    shot has to be paired with "the colocated E plane of the previous step", so two small planes
    are kept.
    """
    out = []
    for m in sc.flux_time_monitors:
        flux_mod.refuse_an_open_end(sc, m)
        g = flux_mod.flux_time_geometry(sc.grid, m, sc.bloch_k)
        for key in ("wlo", "whi", "areas"):
            if key in g:
                g[key] = [xp.asarray(w) for w in g[key]]
        for p in (0, 1) if "dS" in g else ():   # parity weights of the folded axis
            if g["fold_lo"][p]:
                g["idx_lo"][p] = xp.asarray(g["idx_lo"][p])
                g["wlo_c"][p] = {k: xp.asarray(v) for k, v in g["wlo_c"][p].items()}
        if "dS" in g:
            g["dS"] = xp.asarray(g["dS"])
        out.append({
            "name": m.name,
            "geom": g,
            "beg": m.step_begin,
            "end": m.step_end,
            "iv": m.interval,
            "slots": m.num_slots,
            "buf": xp.zeros(m.num_slots, xp.float64),
            "e1": None,
            "e2": None,
            "filled": 0,
        })
    for m in sc.mode_time_monitors:
        parts = [(c, tuple(slice(o, o + n) for o, n in zip(at, w.shape[1:])),
                  xp.asarray(w.reshape(w.shape[0], -1)))
                 for c, at, w in zip(m.comps, m.origins, m.weights)]
        out.append(_summed(m, xp.zeros((m.num_slots, m.weights[0].shape[0]), xp.complex128),
                           functools.partial(_mode_shares, parts)))
    return out


def _summed(m, buf, shares) -> dict:
    """The entry of a monitor whose samples are ``at + (before + after) / 2``: ``shares`` gives,
    from the fields, what is known ``at`` a step and what half a step ``before`` it."""
    return {"name": m.name, "shares": shares, "beg": m.step_begin, "end": m.step_end,
            "iv": m.interval, "slots": m.num_slots, "buf": buf, "filled": 0}


def _mode_shares(parts: list, fields) -> tuple:
    """What E and what H add to the amplitudes, ``fields`` being the six of them."""
    shares = [0.0, 0.0]
    for comp, box, weights in parts:
        shares[comp // 3] = shares[comp // 3] + weights @ fields[comp][box].ravel()
    return tuple(shares)


def entries(sc: Scene, m) -> tuple[np.ndarray, tuple]:
    """The nonlinear cells inside a :attr:`~openem.model.Scene.carrier_time_monitors` entry: their
    rows in :class:`openem.model.Nonlinearity`, and where they belong in its samples,
    ``(component, i, j, k)`` within its box."""
    if not sc.any_nonlinear or not sc.nonlinear.carriers:
        return np.zeros(0, np.int64), tuple(np.zeros((4, 0), np.int64))
    nl = sc.nonlinear
    place = np.stack(np.unravel_index(nl.cell, sc.shape)) - np.asarray(m.origin)[:, None]
    row = np.full(3, -1)
    row[list(m.comps)] = np.arange(len(m.comps))
    inside = np.all((place >= 0) & (place < np.asarray(m.box)[:, None]), axis=0) & (row[nl.comp] >= 0)
    return np.flatnonzero(inside), (row[nl.comp[inside]], *place[:, inside])


def carrier_buffers(sc: Scene, carriers, xp=np) -> list:
    """Those of the monitors of the free carriers, ``carriers`` being their densities in the
    nonlinear cells (None without such cells), which the solver steps in place."""
    out = []
    for m in sc.carrier_time_monitors:
        rows = xp.asarray(entries(sc, m)[0])
        out.append(_summed(m, xp.zeros((m.num_slots, rows.size), xp.float64),
                           lambda fields, rows=rows: (0.0, carriers[rows] if rows.size else 0.0)))
    return out


def sample(m_step: int, ftmons, e_arr, h_arr) -> None:
    """Time-domain flux sampling; the two-shot structure matches that of the field time monitors.

    Instantaneous flux is linear in H, so the time average splits into two terms::

        s(m) = E^m x H_bar^m = 0.5*E^m x H^{m-1/2} + 0.5*E^m x H^{m+1/2}

    The first shot, at step m where E^m and H^{m-1/2} are in hand, computes the first term and
    stores the colocated E planes into e1/e2 while it is there. The second shot, at step m+1 where
    H^{m+1/2} is in hand, uses those stored E planes for the second term. Both shots fire under
    exactly the same sampling condition, so e1/e2 can never be read stale. But the **second shot
    has to go first**, because it reads the E planes stored on the previous step: with interval=1
    both shots happen in the same call, and the other order would have the first shot overwrite
    e1/e2 before the second could read them.

    ``filled`` only advances on the second shot, so if early termination lands between the two, the
    last slot is dropped rather than kept half-formed.

    The spatial convention -- colocated integration over each primal plane, flux composed linearly
    by frac plus trapezoidal area elements -- lives entirely in ``flux.colocated_component`` and
    ``flux_time_geometry``, the same implementation the tests use as their host reference
    (``flux.flux_time_sample``). Composition, colocation and time averaging are all linear, so
    their order can be exchanged.

    Of complex fields the flux is that of the real parts, taken after the
    colocation, which turns the phase of what it reads across a periodic end.
    """
    def planes(field, g, comp):
        return [flux_mod.colocated_component(field, g, comp, p).real
                for p in range(len(g["planes"]))]

    for fm in ftmons:
        if "shares" in fm:
            _sample_sums(m_step, fm, (*e_arr, *h_arr))
            continue
        g = fm["geom"]
        t1, t2 = g["tax"]
        for phase, m_ref in ((1, m_step - 1), (0, m_step)):
            off = m_ref - fm["beg"]
            if off < 0 or m_ref >= fm["end"] or off % fm["iv"]:
                continue
            slot = off // fm["iv"]
            if slot >= fm["slots"]:
                continue
            if phase == 0:
                fm["e1"] = planes(e_arr[t1], g, "Eu")
                fm["e2"] = planes(e_arr[t2], g, "Ev")
            s = 0.0
            for p, (pe, hu, hv) in enumerate(zip(g["planes"], planes(h_arr[t1], g, "Hu"),
                                                 planes(h_arr[t2], g, "Hv"))):
                # The 0.5 is H's half share of the time average; the face elements already carry
                # normal_dir and the flux sign convention
                s = s + pe["w"] * 0.5 * flux_mod.summed(fm["e1"][p], fm["e2"][p], hu, hv, g)
            if phase == 0:
                fm["buf"][slot] = s
            else:
                fm["buf"][slot] += s
                fm["filled"] = slot + 1


def _sample_sums(m_step: int, fm: dict, fields) -> None:
    """:func:`sample` for the monitors of :func:`_summed`."""
    shares = None
    for phase, m_ref in ((1, m_step - 1), (0, m_step)):
        off = m_ref - fm["beg"]
        slot = off // fm["iv"]
        if off < 0 or m_ref >= fm["end"] or off % fm["iv"] or slot >= fm["slots"]:
            continue
        at, between = shares = shares or fm["shares"](fields)
        if phase == 0:
            fm["buf"][slot] = at + 0.5 * between
        else:
            fm["buf"][slot] += 0.5 * between
            fm["filled"] = slot + 1


def readout(ftmons) -> dict:
    """The samples taken by each monitor, up to the last whole one, as numpy arrays."""
    out = {}
    for fm in ftmons:
        taken = fm["buf"][: fm["filled"]]
        out[fm["name"]] = taken.get() if hasattr(taken, "get") else taken.copy()
    return out
