# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Extracting ``modulation_spec`` (time-modulated media), and failing closed.

The mathematical convention is **taken from the tidy3d client**,
``components/time_modulation.py``, not guessed:

    δε(r,t) = Re[amp_time(t) · amp_space(r)]
    amp_time = A_t · exp(i·φ_t − i·2π·f·t)
    amp_space = A_r(r) · exp(i·φ_r(r))
    ⇒ δε = A_t·A_r · cos(2πf·t − φ_t − φ_r)

Which cells count as modulated: **those whose Yee sample point is inside the geometry**, i.e. a
point-sampling convention, the structure listed last winning. The basis is a note in the reference
notebook: when subpixel averaging is on it is applied to the passive part of the medium but not to
the active modulation part. So the static eps goes through subpixel averaging as usual while the
modulated part does not, and the mask is decided with ``geometry.inside`` at the Yee points.

What is supported: ``Medium`` (with or without conductivity) and the dispersive media that reduce
to poles, on any number of structures and as the background, alone or as a component of an
``AnisotropicMedium``; the permittivity and the conductivity modulated, each with its frequency;
scalar amplitudes and phases or ones that vary in space. The modulation of a dispersive medium is
one of its high-frequency permittivity.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from openem.grid import Grid, unravel_cells
from openem.model import TimeModulation
from openem.scene import media, poles as _poles
from openem.scene._util import yee_coords
from openem.scene.kinds import name_of

if TYPE_CHECKING:
    import tidy3d as td


def _spec(medium) -> td.ModulationSpec | None:
    """The ModulationSpec that is **in effect** on a medium; both fields None counts as no
    modulation.
    """
    ms = getattr(medium, "modulation_spec", None)
    if ms is None or not (ms.permittivity is not None or ms.conductivity is not None):
        return None
    return ms


def any_modulated(sim: td.Simulation) -> bool:
    """Whether the scene has any modulation_spec in effect, background and anisotropic components
    included, for deciding which path to take.
    """
    for st in media.media_structures(sim):
        for p in _poles.medium_parts(st.medium):
            if _spec(p) is not None:
                return True
    return any(_spec(p) is not None for p in _poles.medium_parts(sim.medium))


def refuse_unsupported_spec(name: str, medium) -> None:
    """Whether a medium's modulation_spec is one that :func:`build` can read; raise loudly if not.

    Called from :func:`media.refuse_unsupported`; returns immediately when there is no
    modulation_spec.
    """
    for part in _poles.medium_parts(medium):
        ms = _spec(part)
        if ms is None:
            continue
        if name_of(part) != "Medium" and name_of(part) not in _poles.DISPERSIVE:
            raise NotImplementedError(
                f"{name} is a {type(part).__name__} carrying a modulation_spec; time modulation "
                "supports Medium plus dispersive media that reduce to PoleResidue "
                f"({', '.join(_poles.DISPERSIVE)})")
        for what in ("permittivity", "conductivity"):
            stm = getattr(ms, what)
            if stm is not None:
                _refuse_unsupported_wave(f"the {what} modulation of {name}", stm)


def _refuse_unsupported_wave(name: str, stm) -> None:
    """Whether one ``SpaceTimeModulation`` is a continuous wave with amplitudes and phases that
    :func:`_sample_space` can read."""
    if name_of(stm.time_modulation) != "ContinuousWaveTimeModulation":
        raise NotImplementedError(
            f"{name} has the time dependence {type(stm.time_modulation).__name__}; only "
            "ContinuousWaveTimeModulation is supported")
    sm = stm.space_modulation
    if name_of(sm) != "SpaceModulation":
        raise NotImplementedError(
            f"{name} has the space dependence {type(sm).__name__}; only SpaceModulation is supported")
    for f in ("amplitude", "phase"):
        v = getattr(sm, f)
        # Both a scalar and a SpatialDataArray are supported; the latter is read in
        # build at each entry's Yee coordinates. A travelling-wave modulation, for instance, has
        # its phase varying cell by cell along y.
        if not isinstance(v, (int, float)) and not hasattr(v, "interp"):
            raise NotImplementedError(
                f"{name} has a space {f} of type {type(v).__name__}; only a scalar or "
                "a SpatialDataArray is supported")


def _sample_space(v, base: float, X, Y, Z, flat, method: str):
    """Value of a space-modulated quantity at the selected entries: ``base + v(r)``.

    A scalar ``v`` broadcasts; a ``SpatialDataArray`` is read at each entry's Yee coordinates by
    ``method`` (nearest or linear), as its ``SpaceModulation.interp_method`` says. The coordinates
    are first clamped into the data range: a Yee point in the modulated region can sit half a cell
    beyond the data coordinates, where extrapolation would produce NaN, and clamping at the
    boundary is physically just "keep using the nearest value".
    """
    if isinstance(v, (int, float)):
        return np.full(flat.size, base + float(v), dtype=np.float64)
    import xarray as xr
    pts = {}
    for key, arr in (("x", X), ("y", Y), ("z", Z)):
        c = np.asarray(v.coords[key], dtype=np.float64)
        pts[key] = xr.DataArray(
            np.clip(arr.ravel()[flat], c.min(), c.max()), dims="u")
    out = np.asarray(v.interp(**pts, method=method), dtype=np.float64).ravel()
    if not np.all(np.isfinite(out)):
        raise ValueError("interpolating the space modulation produced a non-finite value; the "
                         "coordinates or the data range are wrong")
    return base + out


def governed(sim: td.Simulation, structures: list, c: int, shape, pick) -> list[tuple]:
    """The Yee points of E component ``c`` that belong to a medium with a certain property: one
    ``(flat indices, X, Y, Z, property)`` per such medium, the structure listed last having the
    point. ``pick`` gives the property of a scalar medium, or None."""
    xs = tuple(yee_coords(sim, "xyz"[c], meters=False))
    if tuple(v.size for v in xs) != shape:
        raise AssertionError(
            f"the Yee coordinates of E{'xyz'[c]}, {tuple(v.size for v in xs)}, do not match the grid {shape}")

    def found_in(medium):
        parts = _poles.medium_parts(medium)
        return pick(parts[c] if len(parts) == 3 else parts[0])

    here = [found_in(st.medium) for st in structures]
    behind = found_in(sim.medium)
    X, Y, Z = np.meshgrid(*xs, indexing="ij")
    free = np.ones(shape, dtype=bool)             # not yet taken by a structure listed later
    first = 0 if behind is not None else next(
        (i for i, what in enumerate(here) if what is not None), len(here))
    found = []
    for st, what in zip(reversed(structures[first:]), reversed(here[first:])):
        inside = free & np.asarray(st.geometry.inside(X, Y, Z), dtype=bool)
        free &= ~inside
        if what is not None and inside.any():
            found.append((np.flatnonzero(inside.ravel()), X, Y, Z, what))
    if behind is not None and free.any():
        found.append((np.flatnonzero(free.ravel()), X, Y, Z, behind))
    return found[::-1]


def _wave(stm, X, Y, Z, flat) -> tuple[float, np.ndarray, np.ndarray]:
    """``(frequency, amplitude, phase)`` of one ``SpaceTimeModulation`` at the cells ``flat``. The
    time part is a scalar; the space part multiplies its amplitude and adds to its phase."""
    tm, sm = stm.time_modulation, stm.space_modulation
    return (float(tm.freq0),
            float(tm.amplitude) * _sample_space(sm.amplitude, 0.0, X, Y, Z, flat, sm.interp_method),
            _sample_space(sm.phase, float(tm.phase), X, Y, Z, flat, sm.interp_method))


def build(sim: td.Simulation, grid: Grid, eps: dict[str, np.ndarray],
          sigma: dict[str, np.ndarray | None], pec: dict | None = None) -> TimeModulation | None:
    """Extract a :class:`TimeModulation` from sim; return None when there is no modulation.

    Precondition: :func:`media.refuse_unsupported` has already rejected what cannot be read.

    Args:
        eps / sigma: the static tables of the scene, for the check that eps(t) stays positive and
            that the conductivity does not turn into a gain.
        pec: the conducting cells per component; they are not modulated.
    """
    structures = media.media_structures(sim)
    if not any_modulated(sim):
        return None
    shape = grid.shape
    rows, freqs = [], []

    def index_of(freq):
        if freq not in freqs:
            freqs.append(freq)
        return freqs.index(freq)

    for c, key in enumerate(("ex", "ey", "ez")):
        for flat, X, Y, Z, ms in governed(sim, structures, c, shape, _spec):
            if pec is not None:
                flat = flat[~np.isin(flat, pec[key])]
            amp = phase = amp_s = phase_s = np.zeros(flat.size)
            which = which_s = 0
            if ms.permittivity is not None:
                freq, amp, phase = _wave(ms.permittivity, X, Y, Z, flat)
                which = index_of(freq)
                # the reference notebook notes that eps_inf must be positive
                low = eps[key].ravel()[flat] - np.abs(amp)
                if flat.size and float(np.min(low)) <= 0.0:
                    raise ValueError(
                        f"a modulated E{'xyz'[c]} cell has eps_s - |amp| = {float(np.min(low)):.4f} "
                        "<= 0, so eps(t) would become non-positive and the scheme unstable")
            if ms.conductivity is not None:
                freq, amp_s, phase_s = _wave(ms.conductivity, X, Y, Z, flat)
                which_s = index_of(freq)
                amp_s = amp_s * media.SIGMA_T3D_TO_SI
                have = 0.0 if sigma[key] is None else sigma[key].ravel()[flat]
                if flat.size and float(np.min(have - np.abs(amp_s))) < -1e-9 * np.max(np.abs(amp_s)):
                    print("[openem] the modulated conductivity is negative during a part of the "
                          "period: the medium gives the wave energy then")
            rows.append((np.full(flat.size, c, np.int32), flat.astype(np.int32), amp, phase,
                         np.full(flat.size, which, np.int32), amp_s, phase_s,
                         np.full(flat.size, which_s, np.int32)))
    if not rows or sum(r[0].size for r in rows) == 0:
        raise ValueError("a modulation_spec is in effect but the geometry covers no Yee point at "
                         "all; the mask convention may be wrong, so stop rather than continue")
    comp, cell, amp, phase, which, amp_s, phase_s, which_s = (
        np.concatenate(column) for column in zip(*rows))
    mod = TimeModulation(freq=freqs[0] if len(freqs) == 1 else np.array(freqs), comp=comp,
                         cell=cell, amp=amp, phase=phase, which=which, sigma_amp=amp_s,
                         sigma_phase=phase_s, sigma_which=which_s)
    mod.validate(shape)
    return mod


def check_placement(mod: TimeModulation, shape: tuple[int, int, int], srcs) -> None:
    """Fail closed on every combination of modulation and source placement whose convention is
    undecided.

    ``srcs`` is a :class:`openem.scene.sources.BuiltSources`.

    - **A plane wave injection plane crossing a modulated cell**: the incident table is fixed from
      the static eps, so the injection would silently have the wrong amplitude.
    - **TFSF**: the incident wave of the box is that of the static medium, so the modulated cells
      have to be inside the box, clear of its faces.

    A dipole on a modulated cell is a current: it enters the equation of D like the curl of H, and
    the injection reads the ``cb`` of the step (kernels/modulation.cu). So does a mode source
    whose plane crosses modulated cells; its profile is the one of the static medium, as in
    Tidy3D.
    """
    ii, jj, kk = unravel_cells(mod.cell, shape)
    for t in srcs.tfsf_srcs:
        (ilo, jlo, klo), (ihi, jhi, khi) = t.box_lo, t.box_hi
        if not np.all((ii >= ilo + 2) & (ii <= ihi - 3) & (jj >= jlo + 2) & (jj <= jhi - 3)
                      & (kk >= klo + 2) & (kk <= khi - 3)):
            raise NotImplementedError(
                "modulated cells outside the TFSF box or within two cells of its faces are not "
                "supported: the incident wave of the box is that of the static medium")
    for src in srcs.planes:
        if np.any((ii, jj, kk)[src.axis] == src.plane_index):
            raise NotImplementedError(
                f"the plane wave injection plane {'xyz'[src.axis]}={src.plane_index} crosses a "
                "modulated cell; put the source outside the modulated medium")
