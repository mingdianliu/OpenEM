# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Extracting ``nonlinear_spec``: media whose polarization has a part that grows with the field.

The models, with their parameters in the units of the objects (um, V/um, W, s):

- ``SecondOrderSusceptibility``: ``P = eps0 chi2 E^2``, which Tidy3D does not have;
- ``NonlinearSusceptibility``: ``P = eps0 chi3 E^3``;
- ``KerrNonlinearity``: the same with ``chi3 = 4/3 n0^2 eps0 c0 n2``, so that the index of a wave of
  intensity ``I`` is ``n0 + n2 I``;
- ``TwoPhotonAbsorption``: a wave of intensity ``I`` loses ``beta I^2`` per length. In the time
  domain that is the current ``2/3 (c0 eps0 n0)^2 beta E^3``: the average of ``E^4`` over a period
  is 3/8 of the fourth power of the amplitude, and ``I = c0 eps0 n0 E0^2 / 2``. The pairs of
  photons leave free carriers, ``dN/dt = beta I^2 / (2 hbar omega) - N / tau``, which absorb
  (``sigma N`` per length) and change the index (``c_e N^e_e + c_h N^e_h``).

Every field component acts on itself alone, as in Tidy3D: ``E`` above is one component. Which
edges of the grid are nonlinear is decided as for the modulation (:mod:`openem.scene.modulation`):
those with their Yee point inside the structure, the one listed last having the point.

The fields of the solver differ from V/um by a factor that depends on the kind of source
(:func:`openem.normalize.time_scale`). The linear part of the update does not care; here the
factor is needed, and it goes into the table as ``scale``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from openem.cpml import C_0, EPSILON_0
from openem.grid import Grid
from openem.model import Nonlinearity
from openem.scene import media, modulation, poles as _poles
from openem.scene.kinds import name_of
from openem.units import UM

if TYPE_CHECKING:
    import tidy3d as td

MODELS = ("SecondOrderSusceptibility", "NonlinearSusceptibility", "KerrNonlinearity", "TwoPhotonAbsorption")
HBAR = 1.054571817e-34      # J s
C_UM, EPS_UM = C_0 / UM, EPSILON_0 * UM              # um/s and F/um


def models(medium) -> tuple:
    """The nonlinear models of a scalar medium. A model may also stand in ``nonlinear_spec``
    itself, the older way to write it."""
    spec = getattr(medium, "nonlinear_spec", None)
    if spec is None:
        return ()
    return tuple(spec.models) if hasattr(spec, "models") else (spec,)


def any_nonlinear(sim: td.Simulation) -> bool:
    """Whether any medium of the simulation has a nonlinear model."""
    return any(models(p) for m in (sim.medium, *(st.medium for st in media.media_structures(sim)))
               for p in _poles.medium_parts(m))


def refuse_unsupported_spec(name: str, medium) -> None:
    """Raise when a medium has a nonlinear model that :func:`build` cannot read."""
    for part in _poles.medium_parts(medium):
        for model in models(part):
            if name_of(model) not in MODELS:
                raise NotImplementedError(
                    f"{name} has the nonlinear model {type(model).__name__}; supported are "
                    + ", ".join(MODELS))
            if name_of(part) != "Medium" and name_of(part) not in _poles.DISPERSIVE:
                raise NotImplementedError(
                    f"{name} is a {type(part).__name__} with a nonlinear model; supported are "
                    f"Medium and the dispersive media {', '.join(_poles.DISPERSIVE)}")


def _source_frequency(sim: td.Simulation, need: str) -> float:
    """The central frequency that all sources share."""
    freqs = sorted({float(s.source_time.freq0) for s in sim.sources})
    if len(freqs) != 1:
        raise ValueError(f"the central frequencies of the sources differ ({freqs}), so {need} of a "
                         "nonlinear model has to be given")
    return freqs[0]


def _index(sim: td.Simulation, medium, model) -> float:
    """The real part of the linear refractive index that a model refers to."""
    if model.n0 is not None:
        return float(np.real(model.n0))
    freq = _source_frequency(sim, "n0")
    return float(np.real(np.sqrt(complex(np.asarray(medium.eps_model(freq)).ravel()[0]))))


def parameters(sim: td.Simulation, medium) -> np.ndarray:
    """The row of :class:`openem.model.Nonlinearity` for one scalar medium: its models add up."""
    row = dict.fromkeys(Nonlinearity.PARAMETERS, 0.0)
    row["exp_e"] = row["exp_h"] = 1.0
    for model in models(medium):
        if name_of(model) == "SecondOrderSusceptibility":
            row["chi2"] += float(model.chi2)
            continue
        if name_of(model) == "NonlinearSusceptibility":
            row["chi3"] += float(model.chi3)
            continue
        n0 = _index(sim, medium, model)
        if name_of(model) == "KerrNonlinearity":
            row["chi3"] += 4.0 / 3.0 * n0 ** 2 * EPS_UM * C_UM * float(model.n2)
            continue
        beta = float(model.beta)
        row["tpa"] += 2.0 / 3.0 * C_UM ** 2 * EPS_UM * n0 ** 2 * beta
        if model.tau > 0.0:                       # without a lifetime no carriers build up
            freq = _source_frequency(sim, "freq0") if model.freq0 is None else float(model.freq0)
            row["gen"] = ((C_UM * EPS_UM * n0) ** 2 * beta / (3.0 * HBAR * 2.0 * np.pi * freq))
            row["tau"] = float(model.tau)
            row["fca"] = C_UM * n0 * float(model.sigma)
            row.update(shift_e=2.0 * n0 * float(model.c_e), exp_e=float(model.e_e),
                       shift_h=2.0 * n0 * float(model.c_h), exp_h=float(model.e_h))
    return np.array([row[name] for name in Nonlinearity.PARAMETERS])


def build(sim: td.Simulation, grid: Grid, scale: float, pec: dict | None = None,
          disp_mix=None, tensor=None, mod=None) -> Nonlinearity | None:
    """The nonlinear cells of ``sim``, without the conducting ones; None when there are none.

    ``scale`` turns a field of the solver into V/um.

    Raises:
        NotImplementedError: a nonlinear cell has another update than the ordinary one.
    """
    if not any_nonlinear(sim):
        return None
    structures = media.media_structures(sim)
    rows: list[np.ndarray] = []
    comp, cell, which = [], [], []
    for c, key in enumerate(("ex", "ey", "ez")):
        for flat, _x, _y, _z, part in modulation.governed(
                sim, structures, c, grid.shape, lambda m: m if models(m) else None):
            if pec is not None:
                flat = flat[~np.isin(flat, pec[key])]
            comp.append(np.full(flat.size, c, np.int32))
            cell.append(flat.astype(np.int32))
            which.append(np.full(flat.size, len(rows), np.int32))
            rows.append(parameters(sim, part))
    if not rows:
        return None
    out = Nonlinearity(comp=np.concatenate(comp), cell=np.concatenate(cell),
                       which=np.concatenate(which), table=np.array(rows), scale=float(scale))
    acts = [not name.startswith("exp") for name in Nonlinearity.PARAMETERS]
    keep = np.any(out.table[out.which][:, acts] != 0.0, axis=1)
    if not keep.any():
        return None
    out = Nonlinearity(comp=out.comp[keep], cell=out.cell[keep], which=out.which[keep],
                       table=out.table, scale=out.scale)
    out.validate(grid.shape)
    n = int(np.prod(grid.shape))
    here = out.comp.astype(np.int64) * n + out.cell
    true = None if tensor is None else tensor.coupled_mask()
    for table, chosen, what in (
            (disp_mix, slice(None), "on a slanted interface of a dispersive medium (switch the "
                                    "subpixel averaging of dielectrics off)"),
            (tensor, true, "in a fully anisotropic medium"),
            (mod, slice(None), "in a time-varying medium")):
        if table is not None and np.isin(
                here, table.comp[chosen].astype(np.int64) * n + table.cell[chosen]).any():
            raise NotImplementedError(f"nonlinear cells {what} are not supported yet")
    return out
