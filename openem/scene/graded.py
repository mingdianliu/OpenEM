# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Dispersive media whose poles vary in space (``CustomPoleResidue`` and its like): every cell gets
poles of its own.

The numbers of the medium in the form of pole pairs, ``eps_inf``, ``a`` and ``c``, are read at the
position of the field component by the ``interp_method`` of the medium, or at the nearest position
within the bounds of its structures and of its data. A cell belongs to such a medium as a whole,
unless its ``subpixel`` flag is set; then the cells at its surface hold the mean by volume.

Where only the strength of the poles varies, the poles of one cell serve for all of them and
:func:`openem.scene.weights._decompose_percell` finds the strength; nothing here is needed then.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from openem import cpml
from openem.scene.media import media_structures
from openem.scene.poles import (
    CUSTOM_DISPERSIVE, damped_lossless, free_charges, is_conductivity, takes_back)
from openem.scene.kinds import is_a
from openem.scene.weights import _along

if TYPE_CHECKING:
    import tidy3d as td

#: Largest relative difference between cells that counts as none.
SAME_RTOL = 1e-9


class Graded(NamedTuple):
    """One such medium in the cells of one component: the flat indices of its cells, ``eps_inf``
    and conductivity (S/m) in each, and the ``(A-1, B)`` of its poles, ``(n, npole)``."""

    cells: np.ndarray
    eps_inf: np.ndarray
    sigma: np.ndarray
    am1: np.ndarray
    b: np.ndarray


def _values(data) -> np.ndarray:
    return np.asarray(getattr(data, "values", data))


def _uniform(values: np.ndarray) -> bool:
    return bool(np.ptp(values.real) <= SAME_RTOL * np.abs(values).max()
                and np.ptp(values.imag) <= SAME_RTOL * np.abs(values).max())


def is_graded(medium) -> bool:
    """Whether the poles of a medium vary in space by more than one common factor."""
    if not is_a(medium, *CUSTOM_DISPERSIVE):
        return False
    if not is_a(medium, "CustomPoleResidue", "CustomLorentz"):
        return True
    pr = medium.pole_residue
    if not _uniform(_values(pr.eps_inf)) or not all(_uniform(_values(a)) for a, _ in pr.poles):
        return True
    c = np.stack([np.ravel(_values(r)) for _, r in pr.poles])                  # (npole, n)
    first = c[:, np.argmax(np.abs(c[0]))]
    share = np.vdot(first, first).real
    along = (np.conj(first) @ c).real / share if share else np.zeros(c.shape[1])
    return bool(np.abs(c - first[:, None] * along).max() > SAME_RTOL * np.abs(c).max())


def _read(data, at: list[np.ndarray], method: str) -> np.ndarray:
    """Data over ``(x, y, z)`` at the points ``at``, three arrays of the same length."""
    values = _values(data)
    out = np.zeros(at[0].size, dtype=values.dtype)
    corners = [(np.ones(at[0].size), [])]
    for d, p in enumerate(at):
        x = np.asarray(data.coords["xyz"[d]], dtype=np.float64)
        if x.size == 1:
            sides = [(np.zeros(p.size, dtype=np.int64), 1.0)]
        elif method == "nearest":                    # the lower one halfway between two
            sides = [(np.searchsorted(0.5 * (x[1:] + x[:-1]), p, side="left"), 1.0)]
        else:
            i = np.clip(np.searchsorted(x, p, side="right") - 1, 0, x.size - 2)
            t = np.clip((p - x[i]) / (x[i + 1] - x[i]), 0.0, 1.0)
            sides = [(i, 1.0 - t), (i + 1, t)]
        corners = [(w * part, index + [i]) for w, index in corners for i, part in sides]
    for w, index in corners:
        out += w * values[tuple(index)]
    return out


def poles_in(sim: td.Simulation, coord_key: str, medium, cells: np.ndarray, dt: float) -> Graded:
    """The poles of ``medium`` in the flat ``cells`` of the component ``coord_key``."""
    axis, grid = "xyz".index(coord_key[1]), sim.grid[coord_key]
    lines = [np.asarray(getattr(grid, a), dtype=np.float64) for a in "xyz"]
    at = [x[i] for x, i in zip(lines, np.unravel_index(cells, [x.size for x in lines]))]
    key = _along(medium, axis)[1]
    bounds = [st.geometry.bounds for st in media_structures(sim) if _along(st.medium, axis)[1] == key]
    if bounds and _along(sim.medium, axis)[1] != key:
        low, high = np.min([b[0] for b in bounds], axis=0), np.max([b[1] for b in bounds], axis=0)
        at = [np.clip(x, low[d], high[d]) for d, x in enumerate(at)]

    pr = medium.pole_residue
    method = getattr(medium, "interp_method", None) or "nearest"
    sigma = np.zeros(cells.size)
    am1, b = [], []
    for a, c in pr.poles:
        q, r = (_read(data, at, method).astype(np.complex128) for data in (a, c))
        if np.all(is_conductivity(_values(a), _values(c), dt)):
            sigma += 2.0 * r.real * cpml.EPSILON_0
            continue
        if np.all(takes_back(_values(a), _values(c), dt)):
            q, r, more = free_charges(q, r, dt)
            sigma += more
        q = damped_lossless(q, dt)
        below = 1.0 - q * dt / 2.0
        am1.append((1.0 + q * dt / 2.0) / below - 1.0)
        b.append((r * dt / 2.0) / below)
    none = np.zeros((cells.size, 0), dtype=np.complex128)
    return Graded(cells, _read(pr.eps_inf, at, method).astype(np.float64), sigma,
                  np.stack(am1, axis=1) if am1 else none, np.stack(b, axis=1) if b else none)
