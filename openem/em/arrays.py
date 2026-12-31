# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Data on a grid of its own that is part of a simulation: a permittivity that varies in space, the
currents of a source. It is kept as an ``xarray.DataArray``, whose axes have names and positions
(um, Hz); xarray is only loaded when there is such data.
"""

from __future__ import annotations

import numpy as np

from openem.em.base import Component, component, entry, optional

SPACE = ("x", "y", "z")


def SpatialDataArray(values, coords):
    """Values over ``x``, ``y`` and ``z`` (um): ``SpatialDataArray(v, coords={"x": x, "y": y, "z":
    z})`` with ``v`` of the shape ``(len(x), len(y), len(z))``."""
    import xarray as xr
    return xr.DataArray(values, coords={d: coords[d] for d in SPACE}, dims=SPACE)


def TimeDataArray(values, coords):
    """Values over the time ``t`` (s): ``TimeDataArray(v, coords={"t": t})``."""
    import xarray as xr
    return xr.DataArray(values, coords={"t": coords["t"]}, dims=("t",))


def data_over(*dims: str):
    """An ``xarray.DataArray`` over these axes, with increasing positions and finite values; kept
    as a copy that cannot be written to."""
    def convert(value):
        if not hasattr(value, "dims") or not hasattr(value, "coords"):
            raise ValueError(f"must be data with the axes {', '.join(dims)}, such as "
                             "em.SpatialDataArray(values, coords=...)")
        if set(value.dims) != set(dims):
            raise ValueError(f"must have the axes {', '.join(dims)}, not {', '.join(value.dims)}")
        kind = np.complex128 if np.iscomplexobj(value.values) else np.float64
        values = np.array(value.transpose(*dims).values, dtype=kind)
        at = {d: np.array(value.coords[d].values, dtype=np.float64) for d in dims}
        if not values.size or not np.all(np.isfinite(values)):
            raise ValueError("must hold finite values")
        for d, x in at.items():
            if not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 0):
                raise ValueError(f"must have increasing positions along {d}")
        for part in (values, *at.values()):
            part.setflags(write=False)
        import xarray as xr
        return xr.DataArray(values, coords=at, dims=dims)
    return convert


@component
class FieldDataset(Component):
    """Field or current components over ``(x, y, z, f)``; None for those that are not there."""

    Ex: object = entry(optional(data_over(*SPACE, "f")), None)
    Ey: object = entry(optional(data_over(*SPACE, "f")), None)
    Ez: object = entry(optional(data_over(*SPACE, "f")), None)
    Hx: object = entry(optional(data_over(*SPACE, "f")), None)
    Hy: object = entry(optional(data_over(*SPACE, "f")), None)
    Hz: object = entry(optional(data_over(*SPACE, "f")), None)


@component
class TimeDataset(Component):
    """A quantity over time ``t`` (s)."""

    values: object = entry(data_over("t"))


def interpolated(data, x, y, z, method: str) -> np.ndarray:
    """The data on the grid of three coordinate vectors: the value at the nearest position of the
    data (the lower one halfway between two), or straight lines between them. Outside the box the
    data covers it is the nearest value with either method."""
    nearest = line = np.asarray(data.values)
    outside = np.zeros((1, 1, 1), dtype=bool)
    for axis, at in enumerate((x, y, z)):
        own, at = np.asarray(data.coords[SPACE[axis]].values), np.asarray(at, dtype=np.float64)
        closest = np.searchsorted((own[1:] + own[:-1]) / 2, at, side="left")
        nearest = nearest.take(closest, axis)
        if method == "nearest":
            continue
        if own.size == 1:                        # the data does not vary along this axis
            line = line.take(closest, axis)
            continue
        i = np.clip(np.searchsorted(own, at) - 1, 0, own.size - 2)
        shape = [-1 if a == axis else 1 for a in range(3)]
        part = ((at - own[i]) / (own[i + 1] - own[i])).reshape(shape)
        line = line.take(i, axis) * (1 - part) + line.take(i + 1, axis) * part
        outside = outside | ((at < own[0]) | (at > own[-1])).reshape(shape)
    return nearest if method == "nearest" else np.where(outside, nearest, line)
