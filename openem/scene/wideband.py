# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The loss tangent of a dielectric over a whole band, on the cells of a scene.

A ``td.Medium`` holds the loss of a dielectric as a conductivity, which gives its loss tangent
at one frequency: at a fifth of it the same conductivity is a tangent five times as large. A
simulation asks for a loss that holds over a band with two attributes, both under the key
``"openem"`` (:data:`openem.ports.ATTRS_KEY`), where the ports of a simulation travel too:

- ``sim.attrs["openem"]["loss_band"] = (lowest, highest)`` in Hz: the band;
- ``medium.attrs["openem"]["loss_tangent"]``: marks a medium whose conductivity stands for a
  loss tangent, the one it gives at the middle of the band. The entry holds the tangent for the
  reader; what counts here is the conductivity.

Without them nothing changes, and a program that does not know them reads the simulation as the
one that is right at the middle of the band.

**What is done.** Scene building has already turned every cell into a permittivity and a
conductivity, with whatever averaging the cells on an interface take. The part of that
conductivity which comes from marked media is the imaginary part of the permittivity of the cell
at the middle of the band, ``s = sigma / (w0 eps0)``. It is replaced by Debye terms that keep
this imaginary part over the whole band (:func:`openem.wideband.constant_loss`), and the
permittivity of the cell is lowered by what the terms add to its real part at the middle of the
band, so that there the cell is what it was. This is exact to first order in the loss whatever
the averaging of the cell was, because to that order the imaginary part of an average is the
same linear function of the imaginary parts of its materials as its real part is of theirs.

The terms go to the solver as a :class:`openem.model.Dispersion`, the table of the dispersive
media, with one entry per cell and component that has such a loss. Left as they are:

- cells of perfect conductors, whose field is zero;
- the cells of a lumped port, whose resistor is read out as a plain conductivity;
- the share of a loss that would take the permittivity at infinite frequency below one, which
  the time step does not allow (a foam with a large loss tangent); it stays a conductivity.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from openem import cpml, wideband
from openem.grid import Grid
from openem.model import Dispersion
from openem.ports import ATTRS_KEY
from openem.scene import media
from openem.scene._util import COORD_KEYS, E_KEYS
from openem.scene.kinds import name_of
from openem.scene.poles import trap_coeffs
from openem.wideband import BAND, TANGENT

if TYPE_CHECKING:
    import tidy3d as td

#: An imaginary part of the permittivity below this is no loss worth a term.
FLOOR = 1e-9


def band(sim: td.Simulation) -> tuple[float, float] | None:
    """The band over which ``sim`` asks its losses to hold, in Hz, or None."""
    value = ((getattr(sim, "attrs", None) or {}).get(ATTRS_KEY) or {}).get(BAND)
    if value is None:
        return None
    lo, hi = (float(v) for v in value)
    if not 0.0 < lo <= hi:
        raise ValueError(f"{ATTRS_KEY}.{BAND} must be (lowest, highest) in Hz, got {value!r}")
    return lo, hi


def marked(medium) -> bool:
    """Whether the conductivity of ``medium`` stands for a loss tangent."""
    return bool(((getattr(medium, "attrs", None) or {}).get(ATTRS_KEY) or {}).get(TANGENT))


def _plain(medium) -> bool:
    return name_of(medium) == "Medium" and float(medium.conductivity) == 0.0


def _tangent_conductivity(sim: td.Simulation, sigma: dict) -> dict | None:
    """Per component, the part of the conductivity of the cells that comes from marked media;
    None when no medium is marked.

    When every lossy medium is marked, that is all of it. Otherwise the conductivity is read a
    second time from a copy of the simulation whose marked media have none, and the difference
    is taken."""
    mediums = [sim.medium] + [s.medium for s in sim.structures]
    if not any(marked(m) for m in mediums):
        return None
    if all(marked(m) or _plain(m) or media.is_pec_like(m) for m in mediums):
        return dict(sigma)

    def bare(m):
        return m.updated_copy(conductivity=0.0) if marked(m) else m

    rest = sim.updated_copy(
        medium=bare(sim.medium),
        structures=[s.updated_copy(medium=bare(s.medium)) for s in sim.structures])
    freq, freq2 = media.reference_freq_pair(sim)
    if media.has_pec(rest):
        rest = media.pec_free_sim(rest)
    out = {}
    for key, coord in zip(E_KEYS, COORD_KEYS):
        if sigma[key] is None:
            out[key] = None
            continue
        _, other = media.eps_and_sigma(rest, coord, freq, freq2)
        out[key] = sigma[key] if other is None else np.clip(sigma[key] - other, 0.0, None)
    return out


def dielectric(sim: td.Simulation, grid: Grid, eps: dict, sigma: dict, pec: dict | None,
               skip: dict | None = None) -> tuple[dict, dict, Dispersion | None]:
    """``(eps, sigma, Dispersion)`` with the loss tangents of the marked media of ``sim`` held
    over its band. ``Dispersion`` is None, and the other two are the arrays that came in, when
    the simulation does not ask for it or has no such loss.

    Args:
        eps / sigma: Permittivity and conductivity at the three Yee component positions, from
            :func:`openem.scene.media.epsilon_and_sigma` (``sigma[key]`` may be None).
        pec: The PEC masks (flat cell indices per component) or None.
        skip: ``{component index: flat cell indices}`` of cells to leave as they are (ports).
    """
    limits = band(sim)
    if limits is None:
        return eps, sigma, None
    part = _tangent_conductivity(sim, sigma)
    if part is None or all(v is None or not np.any(v) for v in part.values()):
        return eps, sigma, None
    terms = wideband.constant_loss(*limits)
    f0 = 0.5 * (limits[0] + limits[1])
    w0 = 2.0 * np.pi * f0
    real0 = wideband.real_part(terms, f0)
    # one pole per term, in the convention of kernels/dispersion.cu: dP/dt = q P + r E with the
    # polarization 2 Re(P), so a Debye term d / (1 + j w / p) is q = -p, r = d p / 2
    am1, b = trap_coeffs([(-p, 0.5 * d * p) for p, d in zip(terms.rates, terms.weights)],
                         float(sim.dt))
    g = float(np.sum(2.0 * b.real))
    eps, sigma = dict(eps), dict(sigma)
    parts = []
    for c, key in enumerate(E_KEYS):
        if part[key] is None:
            continue
        s = np.asarray(part[key], dtype=np.float64) / (w0 * cpml.EPSILON_0)
        flat = s.reshape(-1).copy()
        for cells in ((pec or {}).get(key), (skip or {}).get(c)):
            if cells is not None and len(cells):
                flat[np.asarray(cells, dtype=np.int64)] = 0.0
        # the permittivity at infinite frequency stays at one or above
        room = np.clip(np.asarray(eps[key], dtype=np.float64).reshape(-1) - 1.0, 0.0, None) / real0
        taken = np.minimum(flat, room)
        cells = np.flatnonzero(taken > FLOOR)
        if cells.size == 0:
            continue
        taken = taken[cells]
        whole = taken == s.reshape(-1)[cells]
        new_eps = np.array(eps[key], dtype=np.float64, copy=True)
        new_eps.reshape(-1)[cells] -= real0 * taken
        new_sigma = np.array(sigma[key], dtype=np.float64, copy=True)
        # a cell that gives all of its loss to the terms keeps exactly the rest
        new_sigma.reshape(-1)[cells] -= np.where(whole, part[key].reshape(-1)[cells],
                                                 taken * (w0 * cpml.EPSILON_0))
        eps[key] = new_eps
        sigma[key] = new_sigma
        parts.append((np.full(cells.size, c, dtype=np.int32), cells.astype(np.int32),
                      np.tile(am1, cells.size), (taken[:, None] * b[None, :]).reshape(-1),
                      g * taken))
    if not parts:
        return eps, sigma, None
    # the conductivity of the three components is there for all of them or for none
    if not any(np.any(v) for v in sigma.values()):
        sigma = dict.fromkeys(E_KEYS)
    n = sum(p[0].size for p in parts)
    table = Dispersion(
        comp=np.concatenate([p[0] for p in parts]),
        cell=np.concatenate([p[1] for p in parts]),
        pole_ofs=(np.arange(n + 1, dtype=np.int64) * am1.size).astype(np.int32),
        am1=np.concatenate([p[2] for p in parts]),
        b=np.concatenate([p[3] for p in parts]),
        g=np.concatenate([p[4] for p in parts]))
    table.validate(grid.shape)
    return eps, sigma, table
