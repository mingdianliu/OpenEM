# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""OpenEM's own grid for a simulation.

    from openem.scene import meshing

    sim = meshing.auto_grid(sim, cells_per_wavelength=20, freq_max=12e9,
                            min_cells={"substrate": (0, 0, 3)})
    print(meshing.describe(sim))

:func:`auto_grid` collects one mesh region per structure, lets :mod:`openem.mesh` place the grid
lines, and returns a copy of the simulation that carries those lines as an explicit grid. The
absorber cells outside the domain are still added by the simulation object, with the size of the
outermost cell.

What a structure asks of the grid:

- a dielectric asks for ``cells_per_wavelength`` cells per wavelength in it at the highest
  frequency, and for grid lines on the faces of its bounding box;
- a metal (a perfect conductor, a lossy metal, a medium with a negative permittivity or with far
  more loss than permittivity) asks for the lines on its faces only: no wave has to be resolved
  inside it;
- a sheet (no thickness along one axis) asks for a line in its plane;
- the free edges of a perfectly conducting sheet and of a film get the one-third rule of
  :mod:`openem.mesh` (a line a third of a cell inside the sheet, the next one two thirds outside)
  instead of a line on the edge, so that the sheet acts with its true size. An edge is free where
  no other conductor carries on beyond it; ``edge_correction=False`` puts the lines back on the
  edges. For a film that is right for the current towards the edge, whatever its resistance. The
  current along the edge fills the film evenly, so there the last line counts with the part of its
  cell that the film covers, see :func:`film_edges`. Where the edge of a film and that of a perfect
  conductor are too close for the rule, the film keeps its line and the conductor gets the rule;
- a gap between two perfectly conducting sheets of one plane (two coupled lines, a slot) gets
  equal cells across, the two outer ones holding its edges: as few as keep them no longer than
  the cells of the sheets beside it, but none thinner than the cells normal to the sheets, or
  ``gap_cells`` of them. In these cells the edges are placed by :func:`openem.mesh.edge_reach`,
  which is the one-third rule where the cells are square; a gap that is wide against the cells
  at its edges is left to the one-third rule. A port in the gap (the feed gap of a dipole)
  changes nothing of that;
- ``min_cells`` adds a least number of cells across a named structure, per axis, for the layers
  and strips that are thin against the wavelength.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from openem import mesh
from openem.scene.kinds import is_a, library
from openem.scene.poles import is_pec_like
from openem.scene.refinement import regions_asked
from openem.units import C_UM

if TYPE_CHECKING:
    import tidy3d as td

__all__ = ["auto_grid", "crowded_edges_of", "describe", "domain_lines", "film_edges", "gaps_of",
           "lines_asked", "regions_of"]


def _index(medium, freq: float) -> float | None:
    """Refractive index a wave has to be resolved in, or None for a metal."""
    if is_pec_like(medium) or type(medium).__name__ in ("LossyMetalMedium", "Medium2D"):
        return None
    try:
        eps = np.atleast_1d(np.asarray(medium.eps_diagonal(freq), dtype=complex))
    except Exception:
        return 1.0                        # no single value (it varies in space): no demand
    if getattr(medium, "is_magnetic", False):
        eps = eps * medium.mu_largest(freq)
    real, imag = float(np.max(eps.real)), float(np.max(np.abs(eps.imag)))
    if real < 1.0 or imag > 100.0 * max(real, 1.0):
        return None
    return float(np.sqrt(real))


def _freq_max(sim: td.Simulation, freq_max: float | None) -> float:
    if freq_max is not None:
        return float(freq_max)
    if not sim.sources:
        raise ValueError("the simulation has no source: pass freq_max, the highest frequency the "
                         "grid has to resolve")
    return float(sim.frequency_range[1])


def _sheet_faces(k: int, boxes: list) -> tuple[list, list] | None:
    """For the conducting box ``boxes[k]``, if it is a sheet: which of its faces carry a grid
    line and which are free edges, as ``(snap, edge)`` with one ``(low, high)`` pair per axis.

    A face of a sheet is its end along an axis of its plane. Where another conducting box in the
    same plane carries on beyond that end along its whole length (a feed line running into a
    patch), the conductor does not end there: the face is neither an edge nor a place for a grid
    line. Every other face is a free edge. ``boxes`` holds ``(lo, hi)`` for the conducting boxes
    and None for everything else.
    """
    lo, hi = boxes[k]
    flat = [d for d in range(3) if hi[d] == lo[d]]
    if len(flat) != 1:
        return None
    n = flat[0]
    tol = 1e-9 * float(np.max(hi - lo))
    snap, edge = [(True, True)] * 3, [(False, False)] * 3
    for d in range(3):
        if d == n:
            continue
        t = 3 - n - d
        free = []
        for side, e in ((-1, lo[d]), (+1, hi[d])):
            carried_on = False
            for m, other in enumerate(boxes):
                if m == k or other is None:
                    continue
                olo, ohi = other
                in_plane = olo[n] - tol <= lo[n] <= ohi[n] + tol
                whole_length = olo[t] <= lo[t] + tol and ohi[t] >= hi[t] - tol
                beyond = (olo[d] < e - tol <= ohi[d]) if side < 0 else (olo[d] <= e + tol < ohi[d])
                carried_on = carried_on or (in_plane and whole_length and beyond)
            free.append(not carried_on)
        snap[d] = edge[d] = tuple(free)
    return snap, edge


def _without_joints(faces: tuple, lo, hi, odd: list) -> tuple:
    """The result of :func:`_sheet_faces` for the sheet ``[lo, hi]`` without the faces beyond which
    one of the sheets of another outline ``odd`` carries on (a line that runs into a taper)."""
    n = next(d for d in range(3) if hi[d] == lo[d])
    near = 1e-6 * min(hi[d] - lo[d] for d in range(3) if d != n)
    shapes = [(shape, True) for shape in odd if shape is not None]
    out = []
    for part in faces:
        out.append(list(part))
        for d in (d for d in range(3) if d != n):
            t = 3 - n - d
            free = list(part[d])
            for side in (0, 1):
                points = np.empty((3, 3))
                points[:, n] = lo[n]
                points[:, d] = (lo[d] - near, hi[d] + near)[side]
                points[:, t] = lo[t] + (hi[t] - lo[t]) * np.array([0.1, 0.5, 0.9])
                free[side] = free[side] and not _in_metal(points, shapes, n)
            out[-1][d] = tuple(free)
    return tuple(out)


def _outlines(geometry) -> list:
    """The outlines ``[(u, v), ...]`` of the polygons a shape is made of."""
    if is_a(geometry, "PolySlab"):
        return [np.asarray(geometry.vertices, dtype=np.float64)]
    if is_a(geometry, "ClipOperation"):
        return _outlines(geometry.geometry_a) + _outlines(geometry.geometry_b)
    return []


def _flat_axis(geometry) -> int | None:
    lo, hi = geometry.bounds
    flat = [d for d in range(3) if hi[d] == lo[d]]
    return flat[0] if len(flat) == 1 else None


def _sides_of(geometry, n: int) -> list:
    """The sides of a flat shape across axis ``n`` that run along a grid axis and have the shape on
    one side of them only, as ``(d, position, side, points)``: the side is a line of constant
    ``d``, ``side`` is +1 when the shape lies above it, and ``points`` are three points along the
    side, a little beyond it."""
    lo, hi = geometry.bounds
    axes = [d for d in range(3) if d != n]
    near = 1e-6 * min(hi[d] - lo[d] for d in axes)       # a line that goes on behind a port is metres long
    out = []
    for outline in _outlines(geometry):
        for p, q in zip(outline, np.roll(outline, -1, axis=0)):
            along = np.abs(q - p) > near
            if along.sum() != 1:
                continue                                   # a slanted side, or a doubled point
            i = int(np.argmin(along))
            points = np.empty((2, 3, 3))
            points[..., n] = lo[n]
            points[..., axes[1 - i]] = p[1 - i] + (q[1 - i] - p[1 - i]) * np.array([0.1, 0.5, 0.9])
            points[0, :, axes[i]], points[1, :, axes[i]] = p[i] - near, p[i] + near
            below, above = (np.asarray(geometry.inside(*part.T)) for part in points)
            if above.all() and not below.any():
                out.append((axes[i], float(p[i]), +1, points[0]))
            elif below.all() and not above.any():
                out.append((axes[i], float(p[i]), -1, points[1]))
    return out


def _flat_ends(geometry) -> tuple:
    """Per axis whether the low and the high end of a body take a grid line. Those of a surface of
    triangles do where the surface has a flat face there, and not where a round or a slanted side
    only comes that far: a line at such a point gains nothing, and beside the edge of something
    else it makes cells that are far too small."""
    if not is_a(geometry, "TriangleMesh"):
        return ((True, True),) * 3
    corners = np.asarray(geometry.triangles, dtype=np.float64).reshape(-1, 3, 3)
    ends = np.array(geometry.bounds, dtype=np.float64)
    near = 1e-9 * float((ends[1] - ends[0]).max())
    return tuple(tuple(bool((np.abs(corners[:, :, d] - end) <= near).all(axis=1).any())
                       for end in ends[:, d]) for d in range(3))


def _in_metal(points: np.ndarray, shapes: list, n: int) -> bool:
    """Whether all ``points``, in a plane across axis ``n``, lie in a conductor. ``shapes`` holds
    ``(geometry, whether it conducts)``, each one over those before it."""
    metal = np.zeros(len(points), dtype=bool)
    for shape, conducts in shapes:
        lo, hi = shape.bounds
        near = 1e-9 * max(1.0, abs(lo[n]), abs(hi[n]))
        if lo[n] - near <= points[0, n] <= hi[n] + near:
            at = points.copy()
            at[:, n] = np.clip(at[:, n], lo[n], hi[n])
            metal[np.asarray(shape.inside(*at.T))] = conducts
    return bool(metal.all())


def _gaps(boxes: list, sheets: dict) -> list:
    """The gaps between two conducting sheets that lie in one plane and face each other with
    free edges, as ``(axis across the gap, low edge, high edge, low corner, high corner, k, m)``
    with the corners of the open rectangle between the two sheets ``k`` and ``m``.

    A gap needs the two sheets to overlap along the edges and nothing conducting in between; a
    third sheet between two others makes two gaps.
    """
    out = []
    keys = sorted(sheets)
    for i, k in enumerate(keys):
        for m in keys[i + 1:]:
            n = [d for d in range(3) if boxes[k][1][d] == boxes[k][0][d]][0]
            tol = 1e-9 * float(max(np.max(boxes[k][1] - boxes[k][0]),
                                   np.max(boxes[m][1] - boxes[m][0])))
            if boxes[m][1][n] != boxes[m][0][n] or abs(boxes[m][0][n] - boxes[k][0][n]) > tol:
                continue
            for d in range(3):
                if d == n:
                    continue
                t = 3 - n - d
                for a, b in ((k, m), (m, k)):
                    low, high = boxes[a][1][d], boxes[b][0][d]
                    t0 = max(boxes[a][0][t], boxes[b][0][t])
                    t1 = min(boxes[a][1][t], boxes[b][1][t])
                    if not (high - low > tol and t1 - t0 > tol):
                        continue
                    if not (sheets[a][1][d][1] and sheets[b][1][d][0]):
                        continue
                    lo, hi = np.array(boxes[a][0]), np.array(boxes[a][1])
                    lo[d], hi[d], lo[t], hi[t] = low, high, t0, t1
                    between = any(
                        other is not None and j not in (a, b)
                        and other[0][n] - tol <= lo[n] <= other[1][n] + tol
                        and other[0][d] < high - tol and other[1][d] > low + tol
                        and other[0][t] < t1 - tol and other[1][t] > t0 + tol
                        for j, other in enumerate(boxes))
                    if not between:
                        out.append((d, float(low), float(high), lo, hi, a, b))
    return out


def _layer(regions: list, index: list, n: int, lo, hi, above: bool) -> int | None:
    """The dielectric on one side of the plane of a sheet, at the rectangle ``[lo, hi]`` of that
    plane: its position in ``regions``, or None for the background. A later structure covers an
    earlier one."""
    found = None
    for k, (r, ref) in enumerate(zip(regions, index)):
        if ref is None or not r.hi[n] > r.lo[n]:
            continue
        holds = r.lo[n] <= lo[n] < r.hi[n] if above else r.lo[n] < lo[n] <= r.hi[n]
        if holds and not any(r.hi[t] <= lo[t] or r.lo[t] >= hi[t] for t in range(3) if t != n):
            found = k
    return found


def _normal_cell(regions: list, index: list, n: int, lo, hi, air: tuple, grading: float,
                 cells: dict | None = None, limits: list = ()) -> float:
    """Thickness of the cells normal to a sheet, at the rectangle ``[lo, hi]`` of its plane, as
    :func:`openem.mesh.edge_reach` takes it: on either side the cell that the dielectric there
    gets (``air = (step, permittivity)`` of the background where there is none), no more than
    ``grading`` times the cell of the other side, and the two combined by
    :func:`openem.mesh.normal_cell`. ``cells`` replaces the number of cells across a region, by
    its position in ``regions``. A region of ``limits`` with a largest cell along ``n`` holds on the
    sides of the plane that it covers, wherever it lies in the plane: a grid line goes through the
    whole domain."""
    sides = []
    for above in (False, True):
        k = _layer(regions, index, n, lo, hi, above)
        if k is None:
            sides.append(air)
            continue
        r = regions[k]
        thickness = r.hi[n] - r.lo[n]
        count = (cells or {}).get(k, r.cells[n])
        step = min(r.step[n], thickness)
        if count > 0:
            step = min(step, thickness / count)
        sides.append((step, index[k] ** 2))
    held = [min((r.step[n] for r in limits if r.step is not None
                 and (r.lo[n] <= lo[n] < r.hi[n] if above else r.lo[n] < lo[n] <= r.hi[n])),
                default=np.inf) for above in (False, True)]
    (below, eps_below), (above, eps_above) = [(min(s, most), eps) for (s, eps), most in zip(sides, held)]
    return mesh.normal_cell(min(below, grading * above), min(above, grading * below),
                            eps_below, eps_above)


def _edge_step(regions: list, d: int, edges: tuple, lo, hi, largest: float, limits: list = ()) -> float:
    """Largest cell along axis ``d`` that the regions allow at the two ``edges`` of the gap
    ``[lo, hi]``: the smallest step among the regions that hold one of the edges and touch the
    gap along the other two axes, and among the ``limits`` that hold one of the edges, wherever they
    lie along the other two; ``largest`` where none asks for anything."""
    found = [largest] + [r.step[d] for r in limits if r.step is not None
                         and any(r.lo[d] <= e <= r.hi[d] for e in edges)]
    for r in regions:
        if any(r.hi[t] < lo[t] or r.lo[t] > hi[t] for t in range(3) if t != d):
            continue
        if not (r.hi[d] > r.lo[d] and any(r.lo[d] <= e <= r.hi[d] for e in edges)):
            continue
        if r.step is not None:
            found.append(r.step[d])
        if r.cells[d] > 0:
            found.append((r.hi[d] - r.lo[d]) / r.cells[d])
    return float(min(found))


def regions_of(sim: td.Simulation, freq_max: float, cells_per_wavelength: float = 20.0,
               min_cells: dict | None = None, edge_correction: bool = True,
               gap_cells: int | None = None, grading: float = 1.4,
               limits: list = ()) -> list[mesh.Region]:
    """One mesh region per structure of ``sim``, in the order of the structures, followed by one
    per gap between conducting sheets.

    Args:
        min_cells: least number of cells across a structure, by structure name: one number for
            all axes or one per axis (0 asks for nothing).
        edge_correction: apply the one-third rule at the free edges of perfectly conducting
            sheets: boxes without thickness along one axis, and polygons without thickness at
            those of their sides that run along a grid axis.
        gap_cells: number of cells across a gap between two such sheets of one plane, at least
            2; the first and the last of them hold the two edges where the reach of an edge in
            such a cell puts them (:func:`openem.mesh.gap_cell`), which is a third of their
            length when the cells are square. Fewer are made when the cells normal to the
            sheets are too thick for that many. By default :func:`openem.mesh.gap_cells`
            chooses. 0 leaves the gaps to the other rules. Needs ``edge_correction``.
        grading: the grading target of the grid, which limits the cells beside a thin layer.
        limits: regions that the grid gets besides these. Their largest cells count where the cells
            at a gap, normal to it and across it, decide how its edges are held.
    """
    if gap_cells and gap_cells < 2:
        raise ValueError(f"gap_cells is {gap_cells}; a gap takes 2 cells or more (the two that "
                         "hold its edges), or 0 for no rule")
    min_cells = dict(min_cells or {})
    known = {s.name for s in sim.structures if s.name}
    unknown = sorted(set(min_cells) - known)
    if unknown:
        raise ValueError(f"min_cells names structures that do not exist: {unknown}; the "
                         f"simulation has {sorted(known)}")
    index = [_index(st.medium, freq_max) for st in sim.structures]
    boxes = [tuple(np.asarray(b, dtype=np.float64) for b in st.geometry.bounds)
             if n is None and is_a(st.geometry, "Box") else None
             for st, n in zip(sim.structures, index)]
    # conducting sheets of another outline than a rectangle
    odd = [st.geometry if n is None and boxes[k] is None and _flat_axis(st.geometry) is not None
           else None for k, (st, n) in enumerate(zip(sim.structures, index))]
    shapes = [(st.geometry, n is None) for st, n in zip(sim.structures, index)] if any(odd) else []
    out, sheets, sides = [], {}, []
    for k, (st, n) in enumerate(zip(sim.structures, index)):
        lo, hi = st.geometry.bounds
        step = None if n is None else C_UM / (freq_max * n * cells_per_wavelength)
        faces = None
        film = is_a(st.medium, "Medium2D")
        thin = edge_correction and (is_pec_like(st.medium) or film)
        if thin and boxes[k] is not None:
            faces = _sheet_faces(k, boxes)
            if faces is not None and any(odd):
                faces = _without_joints(faces, lo, hi, odd)
            if faces is not None and film and not is_pec_like(st.medium):
                faces = ((True, True),) * 3, faces[1]      # its length between two conductors counts
        if faces is not None:
            sheets[k] = faces
        snap, edge = faces if faces is not None else (_flat_ends(st.geometry), False)
        if odd[k] is not None:
            # a line in its plane, and at its straight sides; none at the ends of a slanted or a
            # round one
            flat = _flat_axis(st.geometry)
            snap, edge = tuple(d == flat for d in range(3)), False
            for d, at, side, beyond in _sides_of(st.geometry, flat):
                if _in_metal(beyond, shapes, flat):
                    continue                               # the metal goes on there
                low, high = list(lo), list(hi)
                (low if side > 0 else high)[d] = at
                face = [(False, False)] * 3
                face[d] = (side > 0, side < 0)
                sides.append(mesh.Region(low, high, snap=face, conductor=True,
                                         edge=face if thin else False,
                                         name=st.name or f"structures[{k}]"))
        out.append(mesh.Region(lo, hi, step=step, cells=min_cells.get(st.name, 0), snap=snap,
                               conductor=n is None, edge=edge, yields=film and not is_pec_like(st.medium),
                               name=st.name or f"structures[{k}]"))
    n_bg = _index(sim.medium, freq_max) or 1.0
    air = (C_UM / (freq_max * n_bg * cells_per_wavelength), n_bg * n_bg)
    for gap in _gap_plans(out, index, _gaps(boxes, sheets) if gap_cells != 0 else [], air,
                          gap_cells, grading, limits):
        # equal cells from inside one sheet to inside the other, the outer two holding the edges
        step = [float("inf")] * 3
        step[gap["axis"]] = gap["cell"]
        out.append(mesh.Region(gap["lo"], gap["hi"], step=step, snap=False,
                               edge_cell=(gap["axis"], gap["cell"], gap["inset"]),
                               name="gap between {} and {}".format(*gap["between"])))
    return out + sides


def film_edges(sim) -> list:
    """The free edges of the films of ``sim`` that run along a grid axis, as ``(index of the structure, d,
    low, high, (from, to))``: the film lies between ``low`` and ``high`` along ``d``, one of them the edge and
    the other infinite or its second edge, and the edge runs ``from`` .. ``to`` along the other axis of the
    plane."""
    kinds = [is_a(st.medium, "Medium2D") and not is_pec_like(st.medium) for st in sim.structures]
    metal = [film or _index(st.medium, 1e9) is None for film, st in zip(kinds, sim.structures)]
    shapes = [(st.geometry, conducts) for st, conducts in zip(sim.structures, metal)]
    boxes = [tuple(np.asarray(b, dtype=np.float64) for b in st.geometry.bounds)
             if conducts and is_a(st.geometry, "Box") else None
             for st, conducts in zip(sim.structures, metal)]
    out = []
    for k, st in enumerate(sim.structures):
        n = _flat_axis(st.geometry) if kinds[k] else None
        if n is None:
            continue
        if boxes[k] is not None:
            (lo, hi), (_, free) = boxes[k], _sheet_faces(k, boxes)
            out += [(k, d, lo[d] if free[d][0] else -np.inf, hi[d] if free[d][1] else np.inf,
                     (lo[3 - n - d], hi[3 - n - d])) for d in range(3) if d != n and any(free[d])]
            continue
        for d, at, side, beyond in _sides_of(st.geometry, n):
            if not _in_metal(beyond, shapes, n):
                ends = beyond[1, 3 - n - d] + np.array([-1, 1]) * abs(np.ptp(beyond[:, 3 - n - d])) / 1.6
                out.append((k, d, *((at, np.inf) if side > 0 else (-np.inf, at)), tuple(ends)))
    return out


def _gap_plans(regions: list, index: list, gaps: list, air: tuple, gap_cells: int | None,
               grading: float, limits: list = ()) -> list[dict]:
    """What the grid does with each gap of :func:`_gaps` that gets a rule, see :func:`gaps_of`."""
    out = []
    for d, low, high, lo, hi, a, b in gaps:
        n = [t for t in range(3) if hi[t] == lo[t]][0]
        width = high - low
        thick = _normal_cell(regions, index, n, lo, hi, air, grading, limits=limits)
        asked = gap_cells or mesh.gap_cells(width, thick,
                                            _edge_step(regions, d, (low, high), lo, hi, air[0], limits))
        if not asked:
            continue          # wide against the cells at its edges: they keep their own rule
        count, cell, inset = mesh.gap_cell(width, asked, thick)
        plan = {"axis": d, "normal_axis": n, "lo": lo, "hi": hi, "width": float(width),
                "between": (regions[a].name, regions[b].name), "asked": gap_cells,
                "cells": count, "cell": cell, "inset": inset, "normal": thick,
                "limited": inset >= mesh.INSET_MAX * cell * (1 - 1e-9), "layer": None}
        want = max(count, gap_cells or 0)
        plan["needs"] = mesh.gap_normal_limit(width, want)
        if plan["limited"] or want > count:
            # the cells across the layer under (or over) the gap that would mend it
            for above in (False, True):
                k = _layer(regions, index, n, lo, hi, above)
                if k is None:
                    continue
                r = regions[k]
                now = max(1, int(np.ceil((r.hi[n] - r.lo[n]) / min(
                    [r.step[n]] + ([(r.hi[n] - r.lo[n]) / r.cells[n]] if r.cells[n] > 0 else []))
                    - 1e-9)))
                for cells in range(now + 1, 20 * now + 20):
                    thinner = _normal_cell(regions, index, n, lo, hi, air, grading, {k: cells}, limits)
                    if thinner <= plan["needs"]:
                        plan["layer"] = (r.name, cells)
                        break
                if plan["layer"]:
                    break
        out.append(plan)
    return out


def gaps_of(sim: td.Simulation, freq_max: float, cells_per_wavelength: float = 20.0,
            min_cells: dict | None = None, gap_cells: int | None = None,
            grading: float = 1.4, limits: list = ()) -> list[dict]:
    """What the grid does with the gaps between perfectly conducting sheets of one plane.

    One entry per gap that gets its own cells, with the arguments of :func:`regions_of`:
    ``between`` (the names of the two sheets), ``axis`` (across the gap), ``normal_axis``,
    ``width``, ``cells`` (made across it), ``asked`` (``gap_cells``, None when left to the
    grid), ``cell``, ``inset``, ``normal`` (the thickness of the cells normal to the sheets
    that the rule reckons with, in um like the rest), ``needs`` (the thickest such cells that hold
    the edges with the cells made or asked for), ``limited`` (the cells normal to the
    sheets are too thick for the edges to be placed where they act as drawn) and ``layer``:
    ``(name, cells)`` of the dielectric beside the gap and the number of cells across it that
    lifts the limit or makes room for the cells asked for, None when nothing is in the way.
    ``limits`` as in :func:`regions_of`.
    """
    index = [_index(st.medium, freq_max) for st in sim.structures]
    boxes = [tuple(np.asarray(b, dtype=np.float64) for b in st.geometry.bounds)
             if n is None and is_a(st.geometry, "Box") else None
             for st, n in zip(sim.structures, index)]
    sheets = {k: faces for k, st in enumerate(sim.structures)
              if boxes[k] is not None and is_pec_like(st.medium)
              and (faces := _sheet_faces(k, boxes)) is not None}
    regions = regions_of(sim, freq_max, cells_per_wavelength, min_cells, True, 0, grading)
    n_bg = _index(sim.medium, freq_max) or 1.0
    air = (C_UM / (freq_max * n_bg * cells_per_wavelength), n_bg * n_bg)
    return _gap_plans(regions, index, _gaps(boxes, sheets) if gap_cells != 0 else [], air,
                      gap_cells, grading, limits)


def _grid_request(sim: td.Simulation, cells_per_wavelength: float, freq_max: float | None,
                  grading: float, min_cells: dict | None, extra_regions, min_step: float | None,
                  edge_correction: bool, gap_cells: int | None) -> tuple:
    """What :func:`auto_grid` asks of :func:`openem.mesh.grid_lines` for ``sim``, with its own
    arguments: ``(lo, hi, regions, max_step, min_step, symmetric)``."""
    freq = _freq_max(sim, freq_max)
    n_bg = _index(sim.medium, freq) or 1.0
    max_step = C_UM / (freq * n_bg * cells_per_wavelength)
    regions = regions_of(sim, freq, cells_per_wavelength, min_cells, edge_correction,
                         gap_cells, grading, extra_regions) + list(extra_regions)
    lo, hi = sim.bounds
    if min_step is None:
        asked = [max_step]
        for r in regions:
            if r.step is not None:
                asked += [v for v in r.step if np.isfinite(v)]
            asked += [(r.hi[d] - r.lo[d]) / r.cells[d] for d in range(3)
                      if r.cells[d] > 0 and r.hi[d] > r.lo[d]]
        min_step = min(asked) / 20.0
    return lo, hi, regions, max_step, min_step, tuple(v != 0 for v in sim.symmetry)


def crowded_edges_of(sim: td.Simulation, cells_per_wavelength: float = 20.0,
                     freq_max: float | None = None, grading: float = 1.4,
                     min_cells: dict | None = None, extra_regions=(),
                     min_step: float | None = None, gap_cells: int | None = None) -> list[dict]:
    """The pairs of free edges of perfectly conducting sheets that the grid of :func:`auto_grid`
    (same arguments, with ``edge_correction``) cannot hold where they act as drawn, because the
    two lie closer together than the cells there allow: the edge of a line above the edge of an
    opening in its ground plane, the two edges of a strip narrower than a cell. See
    :func:`openem.mesh.crowded_edges` for the entries; lengths in um."""
    lo, hi, regions, max_step, min_step, symmetric = _grid_request(
        sim, cells_per_wavelength, freq_max, grading, min_cells, extra_regions, min_step, True,
        gap_cells)
    return mesh.crowded_edges(lo, hi, regions, max_step, min_step, symmetric)


def auto_grid(sim: td.Simulation, cells_per_wavelength: float = 20.0,
              freq_max: float | None = None, grading: float = 1.4, min_cells: dict | None = None,
              extra_regions=(), min_step: float | None = None,
              max_cells: int = 2_000_000_000, edge_correction: bool = True,
              gap_cells: int | None = None) -> td.Simulation:
    """A copy of ``sim`` on a grid placed by OpenEM's own mesh generator.

    Args:
        cells_per_wavelength: cells per wavelength in every medium at ``freq_max``.
        freq_max: highest frequency to resolve, in Hz; by default the top of the band of the
            sources.
        grading: target for the largest ratio between neighbouring cells.
        min_cells: least number of cells across named structures, see :func:`regions_of`.
        extra_regions: further :class:`openem.mesh.Region` boxes (in um), such as the box of a
            port.
        min_step: grid lines closer than this (um) are merged; by default a twentieth of the
            smallest step anything asks for.
        max_cells: refuse a grid with more cells than this.
        edge_correction: apply the one-third rule at the free edges of perfectly conducting
            sheets, see :func:`regions_of`.
        gap_cells: number of cells across a gap between two such sheets of one plane, see
            :func:`regions_of`.

    Raises:
        openem.mesh.MeshError: the grid cannot be built or would be too large.
    """
    lo, hi, regions, max_step, min_step, symmetric = _grid_request(
        sim, cells_per_wavelength, freq_max, grading, min_cells, extra_regions, min_step,
        edge_correction, gap_cells)
    lines = mesh.grid_lines(lo, hi, regions, max_step, grading=grading, min_step=min_step,
                            symmetric=symmetric, max_cells=max_cells)
    lib = library(sim)
    spec = lib.GridSpec(**{f"grid_{name}": lib.CustomGridBoundaries(coords=x)
                           for name, x in zip("xyz", lines)})
    return sim.updated_copy(grid_spec=spec)


def lines_asked(sim, spec, freq: float) -> list[np.ndarray]:
    """The lines along the three axes that ``spec``, an :class:`openem.em.AutoGrid` or a
    :class:`openem.em.QuasiUniformGrid`, gives for a simulation of :mod:`openem.em` at the frequency
    ``freq`` (Hz), with everything else that ``sim.grid_spec`` asks for."""
    quasi = is_a(spec, "QuasiUniformGrid")
    cells = C_UM / (freq * spec.dl) if quasi else spec.min_steps_per_wvl
    asked, closest = regions_asked(sim.updated_copy(lumped_elements=()) if quasi else sim,
                                   C_UM / (freq * cells))
    drawn = [o for o in sim.grid_spec.override_structures if is_a(o, "Structure")]
    sim = sim.updated_copy(structures=(*sim.structures, *drawn))
    lo, hi, regions, max_step, min_step, symmetric = _grid_request(
        sim, cells, freq, spec.max_scale, None, (), spec.dl_min, not quasi, 0 if quasi else None)
    if quasi:
        max_step = spec.dl
        regions = [dataclasses.replace(r, step=None) for r in regions + asked]
        min_step = spec.dl_min or max_step / 20.0
    else:
        regions += asked
        if spec.min_steps_per_sim_size:
            max_step = min(max_step, max(sim.size) / spec.min_steps_per_sim_size)
        if spec.dl_min is None:
            steps = [v for r in asked if r.step is not None for v in r.step if np.isfinite(v)]
            min_step = min([min_step, closest, max_step / 20.0] + [v / 20.0 for v in steps])
    return mesh.grid_lines(lo, hi, regions, max_step, grading=spec.max_scale, min_step=min_step,
                           symmetric=symmetric)


def domain_lines(sim: td.Simulation) -> list[np.ndarray]:
    """The grid lines of ``sim`` inside its domain, without the absorber cells around it."""
    out = []
    for d, name in enumerate("xyz"):
        b = np.asarray(sim.grid.boundaries.to_dict[name], dtype=np.float64)
        n_lo, n_hi = sim.num_pml_layers[d]
        out.append(b[n_lo:b.size - n_hi])
    return out


def describe(sim: td.Simulation) -> dict:
    """Numbers about the grid of ``sim`` for a person to check before a run: the report of
    :func:`openem.mesh.report` for the domain (lengths in um), the cells including the absorber,
    the time step and the number of time steps."""
    out = mesh.report(domain_lines(sim))
    cells = [int(n) for n in sim.grid.num_cells]
    out.update(cells_with_absorber=cells, total_cells_with_absorber=int(np.prod(cells)),
               time_step=float(sim.dt), time_steps=int(sim.num_time_steps))
    return out
