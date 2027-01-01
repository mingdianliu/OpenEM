# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The adjoint sources of field and mode monitors, as the exact transpose of the read-out.

For an objective of the data of a ``FieldMonitor`` the tidy3d client writes one current for each
value of the data: the derivative with respect to the value, divided by the cell of its point (half
way to the neighbours on either side, a full step at the two ends), as a ``CustomCurrentSource`` of
the size of the monitor. The data reach up to a cell beyond the monitor, so a source of its size
leaves out the outermost points: with an objective spread evenly over a plane of 12 by 8 cells the
gradient came out as 0.73 of the finite difference, over a volume as 0.57.

What a value of the data really is, is a weighted sum of samples at Yee positions
(``nb.backend._field_data``, :mod:`openem.colocate`). So :func:`transposed` takes the currents back
to one moment for each value and gives every sample its share by the same weights. The weights are
got from the read-out itself, axis by axis, and follow it when it changes.

For the amplitude of a mode the client writes a ``ModeSource`` that sends the mode back. It sends out
a wave that the monitor reads as an amplitude of 1; what belongs to the amplitude is the wave whose
power on the grid is 1, and with 10 to 15 cells per wavelength the two are 1 to 4 % apart (measured:
the field of the source against the amplitude of a current at the same place, 1.036 and 0.973 for the
two polarizations of a slab at 10 cells, 1.016 and 0.982 at 15). The amplitude is an overlap integral
of the same colocated fields, so its transpose is made in the same way: 1.00000 in both cases.
One source of the client serves all the frequencies of an objective, with the profile at their
middle; the currents take the profile of every one (:func:`_shared`). With two frequencies 3 % apart
the gradient of the power of a mode was 2.6 % off without that, and 0.1 % with it.

:func:`transposed` leaves a source as it is when it cannot match it to a monitor, and for plane waves
of a fixed angle.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

UM = 1e-6
#: How far, in um, a point of a source may lie from the point of the data it belongs to.
SAME = 1e-6


def record(simulation, sc) -> SimpleNamespace:
    """What :func:`transposed` needs of a run forwards; no arrays of the size of the grid."""
    return SimpleNamespace(
        simulation=simulation, grid=sc.grid, bloch_k=sc.bloch_k, tilt=getattr(sc, "tilt", None),
        field_monitors=[SimpleNamespace(name=m.name, origin=m.origin, box=m.box) for m in sc.field_monitors])


def _weights(run, monitor, component: str) -> tuple:
    """Per axis the positions of the data (um), and the share of every sample of the storage box in
    every value: ``(positions, matrices (samples, values), first cell of the box)``."""
    from openem import colocate
    from openem.nb import backend

    sim = run.simulation
    colocated = bool(getattr(monitor, "colocate", False))
    at = backend._apply_interval_space(monitor, *backend._comp_coords(
        sim.discretize_monitor(monitor), component, colocate=colocated))
    origin, box = backend.mon_origin(run, monitor), backend.mon_box(run, monitor)
    samples = colocate.sample_coords(run.grid, origin, box, component)
    freq = np.atleast_1d(np.asarray(monitor.freqs, float))[:1]
    matrices = []
    for ax in range(3):
        n = box[ax]
        shape = [n, 1, 1, 1]
        shape[1 + ax] = n
        # every sample of this axis on its own, along the first dimension; the other axes at one
        # of their samples, where nothing is interpolated
        coords = [samples[d] if d == ax else samples[d][:1] for d in range(3)]
        to = [np.asarray(at[d], float) * UM if d == ax else coords[d] for d in range(3)]
        held, src = colocate.with_neighbours(run, np.eye(n).reshape(shape), coords, origin, to,
                                             np.repeat(freq, n))
        to = [np.clip(t, s.min(), s.max()) for t, s in zip(to, src)]
        if colocated:
            to[ax] = backend._snap_thin_axis_target(to[ax], src[ax], run.grid.axes[ax].edges)
        out = colocate.interp_to(held, src, to, backend._by_way_of(sim, run, monitor))
        matrices.append(out.reshape(n, len(at[ax])))
    return at, matrices, origin


def _spread(run, monitor, component: str, points: list, moments: np.ndarray) -> tuple | None:
    """The current density at the Yee positions of ``component`` that has the given ``moments`` at
    the ``points`` (um) of the data: ``(positions in um, density)``. None when the points are not
    those of the data."""
    from openem import colocate

    at, matrices, origin = _weights(run, monitor, component)
    if any(len(a) != len(p) or np.abs(np.asarray(a) - p).max() > SAME for a, p in zip(at, points)):
        return None
    where, density = [], moments
    for ax, matrix in enumerate(matrices):
        axis = run.grid.axes[ax]
        centred = colocate.AT_CENTER[component][ax]
        used = np.flatnonzero(np.any(matrix != 0.0, axis=1)) + origin[ax]
        # one sample more on either side: a data set with one position counts as a sheet
        lo, hi = max(int(used[0]) - 1, 0), min(int(used[-1]) + 2, axis.n)
        share = np.zeros((axis.n, matrix.shape[1]), dtype=matrix.dtype)
        share[origin[ax]:origin[ax] + matrix.shape[0]] = matrix
        cell = 1.0 if axis.n == 1 else (axis.dl if centred else axis.dl_inside)[lo:hi, None] / UM
        density = np.moveaxis(np.tensordot(share[lo:hi] / cell, density, axes=(1, ax)), 0, ax)
        where.append((axis.centers if centred else axis.edges[:-1])[lo:hi] / UM)
    return where, density


def transposed(adjoint, run):
    """The simulation ``adjoint`` with the currents of the field and mode monitors of ``run``
    (:func:`record`) where the read-out takes its samples. A source that belongs to none stays."""
    import tidy3d as td

    from openem.scene import media

    monitors = [m for m in run.simulation.monitors if type(m).__name__ in ("FieldMonitor", "ModeMonitor")]
    if not monitors or run.tilt is not None:
        return adjoint
    fields = [m for m in monitors if type(m).__name__ == "FieldMonitor"]
    modes = [m for m in monitors if type(m).__name__ == "ModeMonitor"]
    sources, more = [], []
    # the modes of the read-out, which were solved with the permittivity averaged as in the run
    with media.cloud_emulation(), media.local_subpixel(bool(run.simulation.subpixel)):
        for source in adjoint.sources:
            if type(source).__name__ == "ModeSource":
                source, *others = _of_a_mode(source, modes, run, adjoint, td)
                more += others
            else:
                source = _exact(source, fields, run, td)
            sources.append(source)
    return adjoint.updated_copy(sources=[*sources, *more])       # the data count per pulse of the first


def _overlap(run, monitor, way: int, mode: int, freq: float):
    """How the amplitude of one mode of a mode monitor is made from the fields on its plane:
    ``{component: weights}`` over the points of the plane, and these points. The areas are those of
    the cells around the points, as far as they lie inside the monitor; the two factors of the
    overlap integral (E of the mode with H of the field, and the other way round) are measured with
    two fields drawn at random, and checked with a third. None when this is not how it is made."""
    from openem.scene import modes
    from openem.scene.kinds import library

    md = modes.mode_solver_data(run.simulation, monitor)
    back = modes.backward_modes(run.simulation, monitor)
    ours = md if way == 1 or back is None else back
    lib, plane = library(monitor), modes.plane_monitor(monitor)
    normal = [float(v) == 0.0 for v in monitor.size].index(True)
    t1, t2 = (normal + 1) % 3, (normal + 2) % 3
    f = int(np.argmin(np.abs(np.asarray(md.Ex.f.values, float) - freq)))
    profile = {c: np.conj(getattr(ours, c).isel(mode_index=mode, f=f).transpose("x", "y", "z").values)
               for c in (letter + "xyz"[t] for letter in "EH" for t in (t1, t2))}
    points = [np.asarray(md.Ex.coords[a].values, float) for a in "xyz"]
    area = np.ones((1, 1, 1))
    for t in (t1, t2):
        at = points[t]
        if at.size == 1:
            continue
        middle = np.concatenate([at[:1], (at[1:] + at[:-1]) / 2, at[-1:]])
        inside = np.diff(np.clip(middle, monitor.bounds[0][t], monitor.bounds[1][t]))
        area = area * inside.reshape([-1 if d == t else 1 for d in range(3)])
    e1, e2, h1, h2 = (profile[c + "xyz"[t]] * area for c in "EH" for t in (t1, t2))
    parts = ({"H" + "xyz"[t2]: e1, "H" + "xyz"[t1]: -e2}, {"E" + "xyz"[t1]: h2, "E" + "xyz"[t2]: -h1})

    rng = np.random.default_rng(0)
    freqs = md.Ex.f.values
    both, given = [], []
    for _ in range(3):
        fields = {c: rng.normal(size=(*(p.size for p in points), freqs.size))
                  + 1j * rng.normal(size=(*(p.size for p in points), freqs.size))
                  for c in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")}
        data = lib.FieldData(
            monitor=plane, symmetry=md.symmetry, symmetry_center=md.symmetry_center,
            grid_expanded=md.grid_expanded,
            **{c: lib.ScalarFieldDataArray(v, coords=dict(zip("xyzf", (*points, freqs))))
               for c, v in fields.items()})
        given.append(complex(modes.amplitudes(md, data, back=back)["+" if way == 1 else "-"][mode, f]))
        both.append([sum(np.sum(w * fields[c][..., f]) for c, w in part.items()) for part in parts])
    factors = np.linalg.solve(both[:2], given[:2])
    if abs(given[2] - factors @ both[2]) > 1e-6 * abs(given[2]):
        return None
    return {c: factor * w for factor, part in zip(factors, parts) for c, w in part.items()}, points


def _own_overlap(run, monitor, way: int, mode: int, freq: float):
    """The same where OpenEM's own solver makes the modes (:func:`openem.scene.modes.by_our_solver`):
    the weights of the samples of the grid, and the first cell of the block for every component."""
    from openem import pullback

    asked = np.zeros((2, 1, int(monitor.mode_spec.num_modes)))
    asked[0 if way == 1 else 1, 0, mode] = 1.0
    found = pullback.of_modes(run.simulation, run.grid,
                              SimpleNamespace(monitor=monitor.updated_copy(freqs=[freq])), asked)
    return {s.name: np.conj(s.values[..., 0]) for s in found}, {s.name: s.start for s in found}


def _on_samples(run, component: str, start, moments: np.ndarray) -> tuple:
    """The current density that has the given ``moments`` at a block of samples: ``(positions in um,
    density)``, with a row of zeros on either side (see :func:`_spread`)."""
    from openem import colocate

    where, density = [], moments
    for ax, axis in enumerate(run.grid.axes):
        centred = colocate.AT_CENTER[component][ax]
        lo, hi = start[ax], start[ax] + moments.shape[ax]
        rows = (int(lo > 0), int(hi < axis.n))
        density = np.pad(density, [rows if d == ax else (0, 0) for d in range(3)])
        there = slice(lo - rows[0], hi + rows[1])
        if axis.n > 1:
            cell = (axis.dl if centred else axis.dl_inside)[there] / UM
            density = density / cell.reshape([-1 if d == ax else 1 for d in range(3)])
        where.append((axis.centers if centred else axis.edges[:-1])[there] / UM)
    return where, density


def _shared(source_time, freqs: np.ndarray, times: np.ndarray) -> tuple[list, np.ndarray]:
    """Pulses that together carry a profile for each frequency, and the matrix ``(pulses,
    frequencies)`` that turns these profiles into the strength of every pulse: with it the sum of the
    pulses has at each frequency what ``source_time`` has, times the profile there. The first is
    ``source_time`` itself. Three do for any number of frequencies, since a profile changes slowly."""
    if freqs.size == 1:
        return [source_time], np.ones((1, 1))
    shifts = np.array([0.0, 0.5, -0.5])[:freqs.size] * source_time.fwidth
    pulses = [source_time, *(source_time.updated_copy(freq0=source_time.freq0 + d) for d in shifts[1:])]
    turn = np.exp(2j * np.pi * freqs[:, None] * times)
    there = np.stack([turn @ np.real(p.amp_time(times)) for p in pulses], axis=1)
    return pulses, np.linalg.pinv(there / there[:, :1])


def _of_a_mode(source, monitors, run, adjoint, td) -> list:
    """The mode source written for an amplitude of a mode monitor, as the currents that are the
    transpose of the amplitude at every frequency of the run ``adjoint``."""
    way = 1 if source.direction == "+" else -1
    for monitor in monitors:
        if (np.abs(np.subtract(monitor.center, source.center)).max() < SAME
                and np.allclose(monitor.size, source.size, atol=SAME)
                and monitor.mode_spec == source.mode_spec
                and getattr(monitor, "conjugated_dot_product", True)):
            break
    else:
        return [source]
    asked = [np.asarray(m.freqs, float) for m in adjoint.monitors if hasattr(m, "freqs")]
    freqs = np.intersect1d(np.asarray(monitor.freqs, float), np.concatenate([*asked, []]))
    if not freqs.size:
        freqs = np.array([float(source.source_time.freq0)])
    from openem.scene import modes

    ours = modes.by_our_solver(run.simulation, monitor.mode_spec)
    overlap = _own_overlap if ours else _overlap
    found = [overlap(run, monitor, -way, int(source.mode_index), float(f)) for f in freqs]
    if any(one is None for one in found):
        return [source]
    plane, out = modes.plane_monitor(monitor), []
    pulses, share = _shared(source.source_time, freqs, np.asarray(adjoint.tmesh, float))
    for pulse, parts in zip(pulses, share):
        arrays = {}
        for name in found[0][0]:
            weight = sum(part * weights[name] for part, (weights, _) in zip(parts, found))
            moments = (-4.0 if name[0] == "E" else 4.0) * weight
            arrays[name] = (_on_samples(run, name, found[0][1][name], moments) if ours
                            else _spread(run, plane, name, found[0][1], moments))
            if arrays[name] is None:
                return [source]
        out.append(_currents(source.updated_copy(source_time=pulse), arrays, [float(pulse.freq0)], td))
    return out


def _currents(source, arrays: dict, freq, td):
    """``arrays``: ``{component: (positions in um, density)}``, in the place of ``source``."""
    centre, reach, parts = np.asarray(source.center, float), np.zeros(3), {}
    for name, (where, density) in arrays.items():
        relative = [w - c for w, c in zip(where, centre)]
        reach = np.maximum(reach, [np.abs(r).max() if r.size > 1 else 0.0 for r in relative])
        parts[name] = td.ScalarFieldDataArray(density[..., None], coords=dict(zip("xyz", relative), f=freq))
    return td.CustomCurrentSource(
        center=source.center, size=tuple(2.0 * r + (SAME if r else 0.0) for r in reach),
        source_time=source.source_time, current_dataset=td.FieldDataset(**parts))


def _exact(source, monitors, run, td):
    """One adjoint source, moved to the samples of the monitor it belongs to."""
    kind = type(source).__name__
    if kind not in ("CustomCurrentSource", "PointDipole"):
        return source
    centre = np.asarray(source.center, float)
    beside = [m for m in monitors if np.abs(np.asarray(m.center, float) - centre).max() < SAME
              and np.allclose(m.size, source.size, atol=SAME)]
    if not beside:
        return source
    if kind == "PointDipole":
        if any(a.n == 1 for a in run.grid.axes):
            return source
        arrays = {source.polarization: (np.zeros(3), np.ones((1, 1, 1)), [float(source.source_time.freq0)])}
    else:
        arrays = {}
        for name, array in source.current_dataset.field_components.items():
            values = np.asarray(array.values)
            if values.shape[-1] != 1:
                return source
            arrays[name] = ([np.asarray(array.coords[a].values, float) for a in "xyz"], values[..., 0],
                            np.asarray(array.coords["f"].values))
    spread = {}
    for name, (at, values, freq) in arrays.items():
        if not np.any(values):
            continue
        points = [np.atleast_1d(at[d]) + centre[d] for d in range(3)]
        moments = np.asarray(values, dtype=complex)
        for ax, p in enumerate(points):
            if p.size > 1:
                moments = moments * np.gradient(p).reshape([-1 if d == ax else 1 for d in range(3)])
        for monitor in beside:
            found = _spread(run, monitor, name, points, moments) if name in monitor.fields else None
            if found is not None:
                break
        else:
            return source
        spread[name] = found
    return _currents(source, spread, freq, td) if spread else source
