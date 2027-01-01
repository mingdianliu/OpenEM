# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The power that lossy bodies take from a field, and the specific absorption rate (SAR) of tissue.

With the conductivity ``sigma``, the density ``rho`` and the amplitude ``E`` of the field (its peak, not its
effective value), the power per volume and the SAR at a point are::

    p = sigma |E|^2 / 2                       W/m^3
    SAR = p / rho                             W/kg

and the SAR of a mass ``m`` is the power that the tissue in a cube takes over what this tissue weighs::

    SAR_m = (integral of p over the tissue in the cube) / (integral of rho over the cube),
    with the side of the cube such that the integral of rho is m

:func:`absorbed` gives ``p`` on the cells of a grid, from a monitor of the field and one of the
permittivity over the same box, both at the positions of the solver (``colocate=False``).
:func:`averaged` gives ``SAR_m``; the limits for the exposure of people use 1 g or 10 g.

**At the edge of a body** the rule is simpler than that of the standard for such computations
(IEC/IEEE 62704-1). Here every cell of tissue has a cube around its own middle, which grows until the
tissue in it weighs ``m``, however much air it holds. The standard takes such a cube only if it holds
little air, and gives the other cells near the surface the value of a neighbouring cube, or of one that
stands on the surface. The two agree for every cube that lies in the body. Around a cell at a flat surface
the cube here is 1.26 times as wide and reaches 0.63 times as deep as one of the same mass that stands on
the surface, so where a field dies out inwards the value here is the higher one.

The field belongs to the power that the source of the run sends; for an antenna divide by
``data.power_available(port)`` and multiply by the power that it is fed with."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

EPS_0 = 8.8541878128e-12


def _edges(centers: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """The grid lines between which the cells with the given centers lie."""
    first = int(np.argmin(np.abs(0.5 * (lines[:-1] + lines[1:]) - centers[0])))
    return lines[first:first + len(centers) + 1]


def absorbed(field, permittivity, grid):
    """The power per volume that a body takes, mean over a period, in W/m^3.

    Every component of the field gives its share where the solver keeps it, on the edges of the cells,
    with the conductivity that the solver uses there; a cell takes the mean of its four edges along each
    direction. In a body of one material that is second order in the cell, and the sum over all cells is
    the power that the solver loses there.

    Args:
        field: What a ``FieldMonitor`` with ``colocate=False`` recorded at one frequency, with ``Ex``, ``Ey``
            and ``Ez``.
        permittivity: What a ``PermittivityMonitor`` over the same box recorded at that frequency.
        grid: The grid of the run, ``run.simulation.grid``.

    Returns:
        ``(density, edges)``: an array over the cells that lie within the box, and the three arrays of the
        grid lines between them, in um.
    """
    parts, spans = [], []
    lines = [np.asarray(b, dtype=float) for b in grid.boundaries.to_list]
    for a, c in enumerate("xyz"):
        e = getattr(field, "E" + c)
        eps = getattr(permittivity, "eps_" + 2 * c)
        if e.sizes["f"] != 1 or eps.sizes["f"] != 1:
            raise ValueError("absorbed: one frequency at a time")
        loss = 2 * np.pi * e.f.values.item() * EPS_0 * np.imag(eps.isel(f=0).values)          # S/m
        where = [[round(float(v), 6) for v in d[q].values] for d in (e, eps) for q in "xyz"]
        if where[:3] != where[3:]:
            raise ValueError(f"absorbed: E{c} and eps_{2 * c} are not at the same points: two monitors "
                             "over one box, with colocate=False")
        parts.append(0.5 * loss * np.abs(1e6 * e.isel(f=0).values) ** 2)                      # field in V/um
        spans.append([e[q].values for q in "xyz"])
    edges = []
    for a in range(3):                          # the cells that have all of their edges
        centers = spans[a][a]
        across = [spans[b][a] for b in range(3) if b != a]
        low, high = max(v[0] for v in across), min(v[-1] for v in across)
        keep = lines[a][(lines[a] >= low - 1e-9 * abs(low)) & (lines[a] <= high + 1e-9 * abs(high))]
        mid = 0.5 * (keep[:-1] + keep[1:])
        edges.append(_edges(mid[(mid >= centers[0] - 1e-6) & (mid <= centers[-1] + 1e-6)], lines[a]))
    total = 0.0
    for a, part in enumerate(parts):
        for b in range(3):
            at = spans[a][b]
            start = 0.5 * (edges[b][0] + edges[b][1]) if a == b else edges[b][0]
            first = int(np.argmin(np.abs(at - start)))
            part = np.take(part, range(first, first + len(edges[b]) - (a == b)), axis=b)
            if a != b:
                part = 0.5 * (np.take(part, range(part.shape[b] - 1), axis=b)
                              + np.take(part, range(1, part.shape[b]), axis=b))
        total = total + part
    return total, edges


def averaged(density, edges, mass_density, mass: float = 1e-3) -> np.ndarray:
    """The mean of the SAR over the cube around each cell that holds ``mass``, in W/kg.

    The cube stands along the axes of the grid and grows around the middle of the cell until the tissue
    in it weighs ``mass``. What is not tissue, with density zero, neither weighs nor counts as absorbing, so
    at the surface of a body the cube is larger. This is not the rule of the standard: see the top of the
    module.

    Args:
        density: Power per volume on the cells, W/m^3, from :func:`absorbed`.
        edges: The grid lines between the cells, um.
        mass_density: kg/m^3 on the cells, zero outside the tissue.
        mass: kg; 1e-3 and 1e-2 are usual.

    Returns:
        W/kg on the cells, and zero outside the tissue.
    """
    rho = np.asarray(mass_density, dtype=float)
    steps = [1e-6 * np.diff(e) for e in edges]
    volume = steps[0][:, None, None] * steps[1][None, :, None] * steps[2][None, None, :]
    if mass <= 0 or (rho * volume).sum() < mass:
        raise ValueError(f"averaged: the tissue weighs {(rho * volume).sum():.3g} kg, and the cube is to "
                         f"hold {mass:g}")

    def integral(values):
        """From the lower corner of the box up to every grid point; it is trilinear within a cell."""
        out = np.zeros([n + 1 for n in values.shape])
        out[1:, 1:, 1:] = (values * volume).cumsum(0).cumsum(1).cumsum(2)
        return out

    weight, power = integral(rho), integral(np.where(rho > 0, density, 0.0))
    inside = np.argwhere(rho > 0)
    middle = [1e-6 * 0.5 * (e[:-1] + e[1:])[inside[:, a]] for a, e in enumerate(edges)]
    lines = [1e-6 * np.asarray(e) for e in edges]

    def within(table, half, cells=slice(None)):
        """What the cubes of the given half sides around ``cells`` hold: the integral at their corners."""
        places = [[np.interp(middle[a][cells] + s * half, e, np.arange(len(e))) for s in (-1, 1)]
                  for a, e in enumerate(lines)]
        return sum((-1) ** (3 - sum(corner)) * map_coordinates(
            table, [places[a][side] for a, side in enumerate(corner)], order=1, mode="nearest")
            for corner in np.ndindex(2, 2, 2))

    # A cube in even tissue has its size at once. The others grow or shrink as if the tissue around them went
    # on as it is inside, and by halves where that leaves the bounds that are known by then or takes long.
    half = 0.5 * np.cbrt(mass / rho[rho > 0])
    low, high = np.zeros(len(inside)), np.full(len(inside), max(e[-1] - e[0] for e in lines))
    open_, rounds = np.arange(len(inside)), 0
    while open_.size:
        rounds += 1
        size = half[open_]
        weighs = within(weight, size, open_)
        enough = weighs >= mass
        low[open_], high[open_] = np.where(enough, low[open_], size), np.where(enough, size, high[open_])
        new = size * np.cbrt(mass / np.maximum(weighs, 1e-3 * mass))
        outside = (new < low[open_]) | (new > high[open_]) | (rounds > 20)
        new = np.where(outside, 0.5 * (low[open_] + high[open_]), new)
        half[open_] = new
        open_ = open_[np.abs(new - size) > 1e-6 * size]
    out = np.zeros(rho.shape)
    out[tuple(inside.T)] = within(power, half) / within(weight, half)
    return out
