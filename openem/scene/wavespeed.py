# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Making up for the wave on the grid, which is a little slower than the true one.

On cubic cells of a twentieth of a wavelength a wave along an axis is 0.3 % slow. The error of its phase
grows with the way it goes, so a large object has a larger error than a small one on the same cells.

How slow the wave is follows from the cells and the time step alone, and so does the frequency, a little
below the one asked for, at which the wave on the grid has the true wavelength. A simulation that asks
for it (``attrs={"openem": {"compensate_wave_speed": True}}``) records its fields there, gives them back
under the frequencies asked for, and works out the fields at a distance with the true wavenumber. The
update of the fields stays as it is, and every frequency has its own correction.

What it makes up for is the wave in the background medium, along the way the incident waves travel, or
on average over all directions without one. A wave inside a dielectric body is slowed down more, and
that part remains: refine the cells there. The media are taken at the frequency of the record.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from openem.ports import ATTRS_KEY
from openem.scene.kinds import is_own, name_of
from openem.scene.waves import travel
from openem.units import C_UM

if TYPE_CHECKING:
    import tidy3d as td

#: The key under ``attrs["openem"]`` by which a simulation asks for it.
COMPENSATE = "compensate_wave_speed"

#: The key under which the simulation that goes to the solver has its pairs of the frequency that is
#: recorded and the one that was asked for.
RECORDED = "recorded_frequencies"

#: Monitors whose data are recorded at the lower frequency.
MONITORS = ("FieldMonitor", "FluxMonitor", "FieldProjectionAngleMonitor", "FieldProjectionCartesianMonitor",
            "FieldProjectionKSpaceMonitor", "DirectivityMonitor")

#: Sources that send a wave in one direction.
WAVES = ("PlaneWave", "TFSF", "GaussianBeam", "AstigmaticGaussianBeam")


def _entry(sim: td.Simulation, key: str):
    return ((sim.attrs or {}).get(ATTRS_KEY) or {}).get(key)


def _cells(sim: td.Simulation) -> list[float]:
    """The cell size (um) along each axis that slows a wave down as much as the cells of the domain do on
    average; the effect goes with the square of the size. 0 for an axis without a size."""
    out = []
    for center, size, edges in zip(sim.center, sim.size, sim.grid.boundaries.to_list):
        d = np.diff(np.clip(np.asarray(edges, dtype=np.float64), center - size / 2, center + size / 2))
        out.append(float(np.sqrt((d ** 3).sum() / d.sum())) if size > 0 else 0.0)
    return out


def _directions(sim: td.Simulation) -> np.ndarray:
    """Unit vectors (n, 3) over which to average."""
    ways = [travel(s) for s in sim.sources if name_of(s) in WAVES]
    if ways:
        return np.array(ways)
    thick = [a for a in range(3) if sim.size[a] > 0]
    phi = (np.arange(32) + 0.5) * np.pi / 16
    if len(thick) < 3:
        out = np.zeros((phi.size, 3))
        for axis, part in zip(thick, (np.cos(phi), np.sin(phi)) if len(thick) == 2 else (1.0,)):
            out[:, axis] = part
        return out
    z = (np.arange(16) + 0.5) / 8 - 1                          # equal parts of the sphere
    z, phi = (v.ravel() for v in np.meshgrid(z, phi))
    return np.stack([np.sqrt(1 - z ** 2) * np.cos(phi), np.sqrt(1 - z ** 2) * np.sin(phi), z], axis=1)


def recorded_frequencies(sim: td.Simulation, freqs) -> np.ndarray:
    """The frequencies (Hz) at which the wave on the grid of ``sim`` has the true wavelength of ``freqs``."""
    medium = sim.medium
    if (name_of(medium) != "Medium" or float(medium.conductivity) != 0
            or getattr(medium, "is_magnetic", False)):
        raise NotImplementedError(
            f"attrs['openem']['{COMPENSATE}'] needs a background that is the same in all directions, without "
            f"a loss or a permeability and at every frequency (Medium); this one is a {name_of(medium)}")
    freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    speed = C_UM / np.sqrt(float(medium.permittivity))
    k, half = 2 * np.pi * freqs / speed, speed * float(sim.dt) / 2
    # (sin(w dt / 2) / (c dt))^2 = sum over the axes of (sin(k_a d_a / 2) / d_a)^2; an axis without a size
    # has no part in it
    parts = [(np.sin(np.multiply.outer(k, way) * d / 2) / d) ** 2
             for way, d in zip(_directions(sim).T, _cells(sim)) if d > 0]
    across = 2 * half * np.sqrt(sum(parts))
    if np.any(across >= 1):
        raise ValueError(f"attrs['openem']['{COMPENSATE}']: the cells are too large for {freqs.max():.4g} Hz")
    return (np.arcsin(across) / (np.pi * float(sim.dt))).mean(axis=1)


def _refuse(sim: td.Simulation) -> None:
    if _entry(sim, "ports"):
        raise NotImplementedError(
            f"attrs['openem']['{COMPENSATE}'] together with ports: the fields and what the ports read "
            "would belong to two frequencies")
    for mon in sim.monitors:
        if hasattr(mon, "freqs") and name_of(mon) not in (*MONITORS, "PermittivityMonitor"):
            raise NotImplementedError(
                f"attrs['openem']['{COMPENSATE}'] together with a {name_of(mon)} ({mon.name}) is not supported "
                f"yet; it works with {', '.join(MONITORS)}")
    sides = [side for axis in "xyz" for boundary in (getattr(sim.boundary_spec, axis),)
             for side in (boundary.minus, boundary.plus)]
    if any("Bloch" in name_of(side) for side in sides):
        raise NotImplementedError(f"attrs['openem']['{COMPENSATE}'] together with Bloch boundaries is not "
                                  "supported yet")


def for_the_solver(sim: td.Simulation) -> td.Simulation:
    """``sim`` with its monitors at the frequencies to record; ``sim`` itself when it does not ask for
    the compensation."""
    if not _entry(sim, COMPENSATE):
        return sim
    _refuse(sim)
    pairs, monitors = {}, []
    for mon in sim.monitors:
        if name_of(mon) in MONITORS:
            at = recorded_frequencies(sim, mon.freqs)
            pairs.update(zip(at.tolist(), np.atleast_1d(np.asarray(mon.freqs, dtype=np.float64)).tolist()))
            mon = mon.updated_copy(freqs=tuple(at.tolist()))
        monitors.append(mon)
    attrs = dict(sim.attrs)
    attrs[ATTRS_KEY] = {**attrs[ATTRS_KEY], RECORDED: [list(p) for p in pairs.items()]}
    return sim.updated_copy(monitors=tuple(monitors), attrs=attrs)


def check(sim: td.Simulation) -> None:
    """Refuse a simulation that asks for the compensation and comes from a way of running that does not do it."""
    if _entry(sim, COMPENSATE) and _entry(sim, RECORDED) is None:
        raise NotImplementedError(f"attrs['openem']['{COMPENSATE}'] works with openem.run only")


def _asked(sim: td.Simulation, freqs) -> list[float]:
    pairs = dict(map(tuple, _entry(sim, RECORDED)))
    return [pairs.get(float(f), float(f)) for f in np.atleast_1d(np.asarray(freqs))]


def _changed(data, /, **changes):
    return dataclasses.replace(data, **changes) if is_own(data) else data.updated_copy(**changes)


def _relabel(sim: td.Simulation, data, /, **changes):
    """The data of a monitor of ``sim``, the simulation that went to the solver, under the frequencies asked for."""
    for name in (data.__dataclass_fields__ if is_own(data) else type(data).model_fields):
        values = getattr(data, name)
        if "f" in getattr(values, "coords", ()):
            changes[name] = values.assign_coords(f=_asked(sim, values.f.values))
    return _changed(data, **changes)


def near_fields(sim: td.Simulation, mon, faces: list, datas: list) -> tuple:
    """A projection monitor, its faces and their fields as asked for, so that the projection has the true
    wavenumber (:func:`openem.scene.projection.project`)."""
    if _entry(sim, RECORDED) is None:
        return mon, faces, datas
    there = [(m.updated_copy(freqs=tuple(_asked(sim, m.freqs))), *rest) for m, *rest in faces]
    return (mon.updated_copy(freqs=tuple(_asked(sim, mon.freqs))), there,
            [_relabel(sim, data, monitor=face[0]) for data, face in zip(datas, there)])


def as_asked(sim: td.Simulation, taken: td.Simulation, data):
    """The data of ``taken`` (:func:`for_the_solver`) as those of ``sim``."""
    if _entry(taken, RECORDED) is None:
        return data
    monitors = {m.name: m for m in sim.monitors}
    return _changed(data, simulation=sim, data=tuple(
        _relabel(taken, d, monitor=monitors[d.monitor.name]) for d in data.data))
