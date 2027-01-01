# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Three kinds of monitor: flux, frequency-domain field, time-domain field."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from openem import flux as flux_mod
from openem import waveform
from openem.grid import Grid, normal_axis, transverse_axes
from openem.scene import boundaries, derived, mode_time, modes, projection
from openem.scene._util import plane_index, sign_of
from openem.model import (
    ModeMonitorSpec,
    ModeTimeMonitor,
    COMPONENTS,
    FieldMonitor,
    FieldTimeMonitor,
    FluxMonitor,
    FluxTimeMonitor,
    BoxFluxMonitor,
    PermittivityMonitor,
    ProjectionMonitor,
)
from openem.scene.kinds import is_a, is_own, library
from openem.units import UM

if TYPE_CHECKING:
    import tidy3d as td

#: Ceiling on the device buffer of one FieldMonitor. An H800 has 80 GB and the fields plus the
#: coefficients already take most of it; 24 GB covers every case in the validation set (the largest
#: one measured is far below it), so going over it is almost always a configuration mistake.
FIELD_MONITOR_MAX_BYTES = 24e9

#: What a monitor may store more than its own box to have the other end of a periodic axis as well
#: (:func:`stored_box`). Beyond it the last half cell of the period takes its values from one side.
PERIOD_MAX_BYTES = 1e9

#: Tolerance (in meters) for deciding whether a grid point falls inside the transverse range of a
#: FluxMonitor. The floating-point representations a parent and a child monitor give for the same
#: coordinate differ by about 5e-16, so 1e-12 is plenty.
COORD_TOL = 1e-12

#: Ceiling on the time-domain buffer. Going over it fails closed: truncating silently would leave a
#: stretch missing from the comparison without a word.
TIME_BUFFER_LIMIT_BYTES = 4 << 30

#: Name template for the six face monitors a 3-D FluxMonitor is split into (same shape as
#: projection.SURFACE_NAME).
BOX_FACE_NAME = "{name}__face_{axis}{sign}"


def _monitor_box(mon, grid: Grid) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """The cell index box ``(origin, box)`` the monitor has to store, at the Yee positions.

    The two kinds of axis are handled separately:

    - **An axis with thickness**: cover the primal boundaries inside the monitor's range, with
      **2 extra cells at each end**. The margin is necessary: colocating onto boundary ``i`` needs
      cell ``i-1``, and the Yee points Tidy3D reports also reach past the monitor's nominal bounds
      (measured on CavityFOM: 2 cells past).
    - **A zero-thickness axis** (the normal of a point or plane monitor): take the **3-cell
      neighborhood** of the cell containing that point. A component may sit at the cell center or
      on a cell boundary, and 3 cells cover the linear interpolation in either case.
    """
    lo, hi = mon.bounds
    origin, box = [], []
    for ax in range(3):
        e = grid.axes[ax].edges
        n = grid.axes[ax].n
        a, b = float(lo[ax]) * UM, float(hi[ax]) * UM
        if float(mon.size[ax]) == 0.0:
            c = int(np.clip(np.searchsorted(e, a, side="right") - 1, 0, n - 1))
            i0 = max(c - 1, 0)
            i1 = min(c + 1, n - 1)
        else:
            rounding = 1e-6 * float(np.diff(e).min())          # a line on the edge of the monitor is inside
            first = int(np.searchsorted(e, a - rounding, side="left"))
            last = int(np.searchsorted(e, b + rounding, side="right")) - 1
            first, last = max(first, 0), min(max(last, first), n)
            i0 = max(first - 2, 0)
            # One extra cell at the high end: after the colocation endpoint backs off by 1e-9 it
            # still has to be covered by the index box
            i1 = min(last + 3, n - 1)
        origin.append(i0)
        box.append(max(i1 - i0 + 1, 1))
    return tuple(origin), tuple(box)                        # type: ignore[return-value]


def stored_box(mon, grid: Grid, cell_bytes: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """The cell index box of a field monitor, ``cell_bytes`` of which are needed for one cell.

    It is the one of :func:`_monitor_box`, but along a periodic axis whose end the monitor reaches
    it is the whole period: half a cell from the end a component lies between the last sample and
    the first one, and :func:`openem.colocate.with_neighbours` finds both only there.
    """
    origin, box = (list(v) for v in _monitor_box(mon, grid))
    for ax, axis in enumerate(grid.axes):
        if not axis.is_periodic or axis.n == 1 or box[ax] == axis.n:
            continue
        lo, hi = (float(b[ax]) * UM for b in mon.bounds)
        tiny = 1e-9 * float(axis.edges[-1] - axis.edges[0])
        # the first sample between two lines and the last one on a line
        if lo < axis.centers[0] - tiny or hi > axis.edges[-2] + tiny:
            wider = [axis.n if d == ax else n for d, n in enumerate(box)]
            if cell_bytes * int(np.prod(wider)) <= PERIOD_MAX_BYTES:
                origin[ax], box = 0, wider
    return tuple(origin), tuple(box)                        # type: ignore[return-value]


def field_bytes(mon) -> int:
    """What a field monitor stores in every cell: six complex numbers at each frequency."""
    return 6 * int(np.atleast_1d(np.asarray(mon.freqs)).size) * 2 * 8


def _apodization(mon) -> tuple[float | None, float | None, float] | None:
    """``mon.apodization`` → ``(start, end, width)`` in seconds, or ``None`` for no apodization.

    With neither start nor end given, the window is identically 1, which **is mathematically no
    apodization**, so it is normalized to ``None`` (giving width alone is the same: width only sets
    the width of the ramp, and with no ramp it does nothing).
    """
    apo = getattr(mon, "apodization", None)
    if apo is None:
        return None
    start, end, width = (getattr(apo, f, None) for f in ("start", "end", "width"))
    if start is None and end is None:
        return None
    if width is None:
        raise ValueError(
            f"the apodization of monitor {mon.name} gives start/end but no width")
    return (
        None if start is None else float(start),
        None if end is None else float(end),
        float(width),
    )


def _refuse_monitor_extras(mon, allow_interval_space: bool = False) -> None:
    """Options on a monitor that are not supported yet.

    ``allow_interval_space``: a frequency-domain FieldMonitor may carry spatial downsampling. The
    solver still accumulates at **full resolution** (what Tidy3D downsamples is a subset of the
    same Yee points, so taking the subset afterwards is exact), and the stride is recorded in
    :class:`FieldMonitor.interval_space` for the write-back. Time-domain monitors are let through
    the same way (2026-09-04, AnimationTutorial): the buffer stays at full resolution and the
    subset is taken at write-back following Tidy3D's point-selection rule
    (``nb.backend._downsample_inds``).
    """
    step = tuple(int(v) for v in getattr(mon, "interval_space", (1, 1, 1)))
    if step != (1, 1, 1) and not allow_interval_space:
        raise NotImplementedError(
            f"monitor {mon.name} has interval_space={step} (spatial downsampling), not supported "
            "yet"
        )


def _time_window(sim: td.Simulation, mon) -> tuple[int, int, int, int]:
    """``(step_begin, step_end, interval, num_slots)`` of a time-domain monitor.

    The sampling window comes straight from Tidy3D's ``time_inds`` rather than being rewritten
    here.
    """
    beg, end = (int(v) for v in mon.time_inds(sim.steps if is_own(sim) else np.asarray(sim.tmesh)))
    interval = int(mon.interval or 1)
    num_slots = (max(end - beg, 0) + interval - 1) // interval
    return beg, end, interval, num_slots


def _t_bounds(mon, ax: int) -> tuple[tuple[float, float], tuple[float, float]]:
    """The physical bounds of the two tangential axes in meters, ``((lo1, hi1), (lo2, hi2))``,
    needed by the colocated integration convention (flux.monitor_flux_colocated /
    flux_time_geometry)."""
    lo_b, hi_b = mon.bounds
    return tuple((float(lo_b[t]) * UM, float(hi_b[t]) * UM)
                 for t in transverse_axes(ax))


def time_buffer_bytes(sim: td.Simulation, mon, grid: Grid, interval: int | None = None) -> int:
    """Bytes the solver holds for a ``td.FieldTimeMonitor``: one float32 per component, sampled
    step and cell of its storage box. ``interval`` stands in for the monitor's own."""
    beg, end, own, _ = _time_window(sim, mon)
    step = own if interval is None else int(interval)
    num_slots = (max(end - beg, 0) + step - 1) // step
    each = len(mon.fields) * num_slots * 4
    _, box = stored_box(mon, grid, each)
    return each * box[0] * box[1] * box[2]


def field_time_monitor(sim: td.Simulation, mon, grid: Grid) -> FieldTimeMonitor:
    """``td.FieldTimeMonitor`` → :class:`FieldTimeMonitor`."""
    _refuse_monitor_extras(mon, allow_interval_space=True)
    beg, end, interval, num_slots = _time_window(sim, mon)
    # Nfx, the density of the carriers in an AuxFieldTimeMonitor, belongs to Ex, and so on
    comps = tuple(COMPONENTS.index(str(f).replace("Nf", "E")) for f in mon.fields)
    origin, box = stored_box(mon, grid, len(comps) * num_slots * 4)

    nbytes = len(comps) * num_slots * box[0] * box[1] * box[2] * 4
    if nbytes > TIME_BUFFER_LIMIT_BYTES:
        raise NotImplementedError(
            f"the time-domain buffer of monitor {mon.name} needs {nbytes / (1 << 30):.1f} GiB "
            f"({len(comps)} components × {num_slots} slots × {box}), over the ceiling of "
            f"{TIME_BUFFER_LIMIT_BYTES >> 30} GiB"
        )
    return FieldTimeMonitor(
        name=mon.name,
        comps=comps,
        origin=origin,
        box=box,
        step_begin=beg,
        step_end=end,
        interval=interval,
        num_slots=num_slots,
    )


def field_monitor(sim: td.Simulation, mon, grid: Grid) -> FieldMonitor:
    """``td.FieldMonitor`` → :class:`FieldMonitor`: work out the cell index box to store.

    The box keeps one cell of margin at the low end, because colocating onto a cell boundary needs
    ``F[i-1]`` and ``F[i]``.
    """
    _refuse_monitor_extras(mon, allow_interval_space=True)
    origin, box = stored_box(mon, grid, field_bytes(mon))
    # Device memory guard: the device buffer is (6, nf, ni, nj, nk) of re+im float64. A monitor
    # with spatial downsampling is stored at full resolution (the subset is taken exactly at
    # write-back), so a large volume plus many frequency points blows up device memory here.
    # Better to show the user the arithmetic while building the scene than to let cupy throw an
    # opaque OOM.
    nf = int(np.atleast_1d(np.asarray(mon.freqs)).size)
    nbytes = field_bytes(mon) * int(np.prod(box))
    if nbytes > FIELD_MONITOR_MAX_BYTES:
        raise NotImplementedError(
            f"the device buffer of FieldMonitor {mon.name} needs {nbytes / 1e9:.1f} GB "
            f"(box {box} × {nf} frequency points × 6 components × complex float64), over the "
            f"ceiling of {FIELD_MONITOR_MAX_BYTES / 1e9:.0f} GB. Use fewer frequency points, "
            "shrink the box, or push the interval_space downsampling all the way down into "
            "storage (not implemented yet).")
    return FieldMonitor(
        name=mon.name,
        freqs=np.asarray(mon.freqs, dtype=np.float64),
        origin=origin,
        box=box,
        apodization=_apodization(mon),
        interval_space=tuple(int(v) for v in getattr(mon, "interval_space", (1, 1, 1))),
    )



def _flux_plane(mon, grid: Grid) -> tuple[int, tuple | None]:
    """The spatial convention of a frequency-domain flux plane, ``(axis, transverse)`` (a range of
    staggered grid points).

    The transverse range is the primal grid points inside the monitor's bounds. It is left as None
    when the monitor covers the whole face (this saves a multiplication and makes "not filled in"
    and "filled in as the whole face" mean the same thing). **It has to be given when the monitor
    does not cover the full transverse extent**, otherwise the whole plane gets integrated.
    """
    ax = normal_axis(mon.size)
    lo, hi = mon.bounds
    trans, full = [], True
    for t in transverse_axes(ax):
        e = grid.axes[t].edges[:-1]
        a, b = float(lo[t]) * UM, float(hi[t]) * UM
        keep = np.flatnonzero((e >= a - COORD_TOL) & (e <= b + COORD_TOL))
        if keep.size == 0:
            raise ValueError(
                f"flux monitor {mon.name} covers no grid point on {'xyz'[t]}: range "
                f"[{a / UM:.4f}, {b / UM:.4f}] µm")
        trans.append((int(keep[0]), int(keep[-1])))
        full &= (keep.size == grid.axes[t].n)
    return ax, (None if full else (trans[0], trans[1]))


def _cuts_a_conductor(sim, mon, grid: Grid, ax: int) -> bool:
    """Whether a point of the grid on the plane of a flux monitor lies in or on a conductor."""
    from openem.scene import media
    from openem.scene.poles import is_pec_like

    low, high = (np.array(b, dtype=float) for b in mon.bounds)
    if not any(is_pec_like(st.medium) and np.all(np.array(st.geometry.bounds[0]) <= high)
               and np.all(np.array(st.geometry.bounds[1]) >= low) for st in sim.structures):
        return False
    points: list = [None] * 3
    points[ax] = np.atleast_1d(float(mon.center[ax]))
    for t in transverse_axes(ax):
        lines = grid.axes[t].edges / UM
        points[t] = lines[(lines >= low[t]) & (lines <= high[t])]
    sample = media.pec_point_sample_sim(sim)
    return bool(media.in_conductor(sample, [v.ravel() for v in np.meshgrid(*points)]).any())


def flux_monitor(sim: td.Simulation, mon, grid: Grid) -> FluxMonitor:
    """``td.FluxMonitor`` → :class:`FluxMonitor`. For a simulation of :mod:`openem.em` a plane that cuts
    a conductor is integrated in place (:mod:`openem.flux`); for one of Tidy3D the convention stays."""
    ax, transverse = _flux_plane(mon, grid)
    freqs = np.asarray(mon.freqs, dtype=np.float64)
    return FluxMonitor(
        name=mon.name,
        axis=ax,
        transverse=transverse,
        # Tangential physical bounds in meters: needed by the colocated integration convention
        # (flux.monitor_flux_colocated, 2026-09-06)
        t_bounds=_t_bounds(mon, ax),
        in_place=is_own(sim) and _cuts_a_conductor(sim, mon, grid, ax),
        plane_index=plane_index(grid, ax, mon.center[ax]),
        normal_dir=sign_of(mon.normal_dir),
        freqs=freqs,
        source_spectrum=waveform.spectrum(
            sim.sources[0].source_time, sim.dt, sim.num_time_steps, freqs
        ),
        apodization=_apodization(mon),
    )


def flux_time_monitor(sim: td.Simulation, mon, grid: Grid) -> FluxTimeMonitor:
    """``td.FluxTimeMonitor`` → :class:`FluxTimeMonitor`.

    The spatial convention is that of :func:`flux_monitor`: **colocated integration** (the reference
    implementation hard-codes ``use_colocated_integration=True`` for FluxTimeMonitor), and in place where
    a plane cuts a conductor in a simulation of :mod:`openem.em`, or where the plane ends on a wall of
    the domain or lies on one, which the other cannot do. The tangential directions store the
    monitor's bound coordinates ``t_bounds`` (the face elements are truncated exactly by them, see
    ``flux.flux_time_geometry``), **not** the staggered grid-point range of :func:`_flux_plane`.
    The time window goes through Tidy3D's own ``time_inds`` (the same path as
    :func:`field_time_monitor`). The buffer is one float64 scalar per slot, so it does not need the
    :data:`TIME_BUFFER_LIMIT_BYTES` gate.

    The plane may sit **off the Yee boundaries** (none of NanobeamCavity's 6 faces is on one): it
    is interpolated to the exact coordinate under the ``colocate=True`` convention (weight
    ``frac``). When it lands all but exactly on a boundary (within COORD_TOL) it collapses to
    ``frac=0`` and takes exactly the same arithmetic as sitting on the boundary.
    """
    _refuse_monitor_extras(mon)
    ax = normal_axis(mon.size)
    e = grid.axes[ax].edges
    x0 = float(mon.center[ax]) * UM
    km, frac = int(np.argmin(np.abs(e - x0))), 0.0
    if abs(x0 - float(e[km])) >= COORD_TOL:
        km = int(np.searchsorted(e, x0, side="right")) - 1
        if not 0 <= km < grid.axes[ax].n:
            raise ValueError(
                f"monitor {mon.name} has its plane {'xyz'[ax]}={x0 / UM:.6f} µm outside the grid")
        frac = (x0 - float(e[km])) / float(e[km + 1] - e[km])
    beg, end, interval, num_slots = _time_window(sim, mon)
    out = FluxTimeMonitor(
        name=mon.name,
        axis=ax,
        plane_index=km,
        normal_dir=sign_of(mon.normal_dir),
        t_bounds=_t_bounds(mon, ax),
        frac=frac,
        step_begin=beg,
        step_end=end,
        interval=interval,
        num_slots=num_slots,
        in_place=is_own(sim) and _cuts_a_conductor(sim, mon, grid, ax),
    )
    turns = boundaries.bloch_vector(sim)
    if not out.in_place:
        try:
            flux_mod.flux_time_geometry(grid, out, turns)
        except (ValueError, NotImplementedError) as why:
            print(f"[openem] monitor {mon.name} cannot use the colocated convention ({str(why)[:70]}...), "
                  "falling back to the in-place Yee integration")
            out = dataclasses.replace(out, in_place=True)
    # fail closed: verify interpolation and face range now
    flux_mod.flux_time_geometry(grid, out, turns)
    return out


def permittivity_monitor(sim: td.Simulation, mon, grid: Grid) -> PermittivityMonitor:
    """``td.PermittivityMonitor`` → :class:`PermittivityMonitor`.

    **apodization is not checked**: it windows a time integral, and ε does not depend on time.
    ``interval_space`` thins the points when the data are put together.
    """
    origin, box = _monitor_box(mon, grid)
    return PermittivityMonitor(
        name=mon.name,
        freqs=np.asarray(mon.freqs, dtype=np.float64),
        origin=origin,
        box=box,
    )


@dataclasses.dataclass
class MonitorSet:
    """What :func:`build` produces: the monitors sorted into lists by type (the eight monitor
    fields of Scene)."""
    flux: list[FluxMonitor] = dataclasses.field(default_factory=list)
    field: list[FieldMonitor] = dataclasses.field(default_factory=list)
    field_time: list[FieldTimeMonitor] = dataclasses.field(default_factory=list)
    flux_time: list[FluxTimeMonitor] = dataclasses.field(default_factory=list)
    permittivity: list[PermittivityMonitor] = dataclasses.field(default_factory=list)
    projection: list[ProjectionMonitor] = dataclasses.field(default_factory=list)
    box_flux: list[BoxFluxMonitor] = dataclasses.field(default_factory=list)
    mode: list[ModeMonitorSpec] = dataclasses.field(default_factory=list)
    mode_time: list[ModeTimeMonitor] = dataclasses.field(default_factory=list)
    carrier_time: list[FieldTimeMonitor] = dataclasses.field(default_factory=list)


def _diffraction_as_flux(mon) -> td.FluxMonitor:
    """A diffraction monitor is a plane, and underneath it takes the colocated tangential phasors
    (the same as a FluxMonitor); the near-field to diffraction-order FFT happens on the readout
    side (nb.backend._diffraction_data)."""
    return library(mon).FluxMonitor(center=mon.center, size=mon.size, freqs=mon.freqs,
                                    name=mon.name, normal_dir=mon.normal_dir,
                                    apodization=mon.apodization)


def _box_flux(sim: td.Simulation, mon, grid: Grid) -> tuple[list[FluxMonitor], BoxFluxMonitor]:
    """A 3-D FluxMonitor is the total flux through a closed surface, split into six faces (for the
    meaning and the signs see :class:`BoxFluxMonitor`).

    exclude_surfaces (BullseyeCavityPSO, LedLEECalculation): an excluded face gets no monitor and
    does not count towards the total flux; a face monitor itself must not carry this field (Tidy3D
    only allows it on a box monitor, and updated_copy raises on it), so it is cleared explicitly.

    For a simulation of :mod:`openem.em` the box is moved to the nearest lines of the grid and its faces
    are integrated in place (:mod:`openem.flux`). What the box takes up is a small difference between the
    power that goes in and the power that comes out, and only so is it zero in a box without losses.
    """
    faces: list[FluxMonitor] = []
    names = []
    own = is_own(sim)
    if own:
        mon = _on_the_lines(mon, grid)
    excl = set(getattr(mon, "exclude_surfaces", None) or ())
    for fm, sign, ax in projection.surface_monitors(mon, sim, name_template=BOX_FACE_NAME):
        axl = "xyz"[ax]              # surface_monitors only ever returns int axes
        if f"{axl}{sign}" in excl:
            continue
        nm = fm.name
        face = flux_monitor(
            sim, mon.updated_copy(center=fm.center, size=fm.size,
                                  name=nm, normal_dir=sign,
                                  exclude_surfaces=None), grid)
        faces.append(dataclasses.replace(face, in_place=True) if own else face)
        names.append(nm)
    return faces, BoxFluxMonitor(name=mon.name, face_names=tuple(names))


def _on_the_lines(mon, grid: Grid):
    """A box monitor whose faces lie on the nearest lines of the grid; one beyond the grid stays there."""
    low, high = (np.array(b, dtype=float) for b in mon.bounds)
    for d, axis in enumerate(grid.axes):
        for end in (low, high):
            if not axis.is_flat and axis.edges[0] / UM < end[d] < axis.edges[-1] / UM:
                end[d] = axis.edges[np.argmin(np.abs(axis.edges - end[d] * UM))] / UM
        if not low[d] < high[d]:
            raise ValueError(f"flux monitor {mon.name}: its box is thinner than a cell along {'xyz'[d]}")
    box = library(mon).Box.from_bounds(tuple(low), tuple(high))
    return mon.updated_copy(center=box.center, size=box.size)


def _box_flux_time(sim: td.Simulation, mon, grid: Grid
                   ) -> tuple[list[FluxTimeMonitor], BoxFluxMonitor]:
    """:func:`_box_flux` for a FluxTimeMonitor with a volume."""
    own = is_own(sim)
    if own:
        mon = _on_the_lines(mon, grid)
    excluded = set(getattr(mon, "exclude_surfaces", None) or ())
    faces = []
    for ax, name in enumerate("xyz"):
        for sign, at in zip("-+", (mon.bounds[0][ax], mon.bounds[1][ax])):
            if f"{name}{sign}" in excluded:
                continue
            center, size = list(mon.center), list(mon.size)
            center[ax], size[ax] = at, 0.0
            face = flux_time_monitor(sim, mon.updated_copy(
                center=center, size=size, normal_dir=sign, exclude_surfaces=None,
                name=BOX_FACE_NAME.format(name=mon.name, axis=name, sign=sign)), grid)
            faces.append(dataclasses.replace(face, in_place=True) if own else face)
    return faces, BoxFluxMonitor(name=mon.name, face_names=tuple(f.name for f in faces))


def build(sim: td.Simulation, grid: Grid) -> MonitorSet:
    """Every monitor, dispatched by type.

    ``PermittivityMonitor`` has to be tested before ``FieldMonitor``: the two have the same data
    shape, but the former is not a subclass of the latter, so getting the order wrong would only
    miss a match rather than produce a wrong one; this is just being explicit about it.

    **A far-field projection monitor is expanded into six face FieldMonitors**: the solver only has
    to produce the phasors on those six faces, and the transform itself is left to the client in
    post-processing (``scene/projection.py``).
    """
    out = MonitorSet()
    for mon in sim.monitors:
        if hasattr(getattr(mon, "mode_spec", None), "impedance_specs"):
            modes.check_impedance_paths(mon)
        if modes.is_mode_monitor(mon):
            # expanded into one planar FieldMonitor; the mode decomposition is done in
            # ``scene/modes.py``
            fm = modes.plane_monitor(mon)
            out.field.append(field_monitor(sim, fm, grid))
            out.mode.append(ModeMonitorSpec(name=mon.name, plane_name=fm.name))
        elif projection.is_projection(mon):
            # no need to refuse apodization: surface_monitors has already passed it to every face
            # monitor
            faces = projection.surface_monitors(mon, sim)
            for fm, _, _ in faces:
                out.field.append(field_monitor(sim, fm, grid))
            out.projection.append(ProjectionMonitor(
                name=mon.name,
                surface_names=tuple(fm.name for fm, _, _ in faces),
                normal_dirs=tuple(sign for _, sign, _ in faces)))
        elif derived.is_derived(mon):
            out.field.extend(field_monitor(sim, part, grid) for part in derived.recorded(sim, mon))
        elif is_a(mon, "PermittivityMonitor"):
            out.permittivity.append(permittivity_monitor(sim, mon, grid))
        elif is_a(mon, "ModeTimeMonitor"):
            out.mode_time.append(mode_time.monitor(sim, mon, grid, _time_window(sim, mon)))
        elif is_a(mon, "AuxFieldTimeMonitor"):
            out.carrier_time.append(field_time_monitor(sim, mon, grid))
        elif is_a(mon, "FieldTimeMonitor"):
            out.field_time.append(field_time_monitor(sim, mon, grid))
        elif is_a(mon, "FluxTimeMonitor"):
            if all(v > 0 for v in mon.size):
                faces, box = _box_flux_time(sim, mon, grid)
                out.flux_time.extend(faces)
                out.box_flux.append(box)
            else:
                out.flux_time.append(flux_time_monitor(sim, mon, grid))
        elif type(mon).__name__ == "DiffractionMonitor":
            out.flux.append(flux_monitor(sim, _diffraction_as_flux(mon), grid))
        elif is_a(mon, "FieldMonitor"):
            out.field.append(field_monitor(sim, mon, grid))
        elif type(mon).__name__ in ("ModeSolverMonitor", "MicrowaveModeSolverMonitor"):
            # Mode profile monitor: it needs no FDTD field and is computed at assembly time with
            # tidy3d's local mode solver (the ModeSolverMonitor branch of nb.backend.build).
            continue
        elif is_a(mon, "FluxMonitor"):
            if all(v > 0 for v in mon.size):
                faces, box = _box_flux(sim, mon, grid)
                out.flux.extend(faces)
                out.box_flux.append(box)
            else:
                out.flux.append(flux_monitor(sim, mon, grid))
        else:
            raise NotImplementedError(
                f"a {type(mon).__name__} ({mon.name}) is not supported yet"
            )
    return out
