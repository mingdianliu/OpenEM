# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""What an automatic grid resolves beyond the structures themselves: boxes with a cell size of
their own, and layers whose corners, edges and faces are found and refined.

These objects only say what is wanted; :mod:`openem.scene.refinement` works out from them what is
asked of the mesh generator.
"""

from __future__ import annotations

import math

from openem.em.base import (Component, component, entry, finite, flag, instance, integer, not_negative,
                            one_of, optional, positive, several)
from openem.em.constants import inf
from openem.em.geometry import Box, Geometry


def limit(value) -> float | None:
    """A smallest distance of two lines; 0 is the same as None, the choice of the generator."""
    return None if value is None else not_negative(finite(value)) or None


@component
class MeshOverrideStructure(Component):
    """A cell size for the box around ``geometry``, which is no body in the simulation.

    ``dl`` is the largest cell along each axis (um) and ``min_steps_per_size`` the least number of
    cells across; the smaller cell of the two counts, and an axis with None for both keeps its
    cells. The faces of the box lie on grid lines.

    Where the box covers a structure, or an earlier box, along the other axes, its cell size takes
    the place of theirs, be it finer or coarser; where it covers only a part, the finer one counts.
    With ``shadow`` False the finer one always counts, with ``enforce`` always that of this box.
    Of several boxes the later one counts as later, or the one with the higher ``priority``. A box
    outside the simulation is left out; with ``drop_outside_sim`` False it still counts along the
    axes on which it overlaps the simulation.
    """

    geometry: Geometry = entry(instance("Geometry"))
    dl: tuple = entry(several(optional(positive), 3), (None, None, None))
    min_steps_per_size: tuple = entry(several(optional(positive), 3), (None, None, None))
    enforce: bool = entry(flag, False)
    shadow: bool = entry(flag, True)
    drop_outside_sim: bool = entry(flag, True)
    priority: int = entry(integer(-math.inf), 0)


@component
class GridRefinement(Component):
    """Cells of the size ``dl`` (um), or of that in vacuum divided by ``refinement_factor``, the
    smaller of the two where both are given and half of that in vacuum where none is. Around a point
    they fill ``num_cells`` cells, around a body as many beyond it on each side."""

    refinement_factor: float | None = entry(optional(positive), None)
    dl: float | None = entry(optional(positive), None)
    num_cells: int = entry(integer(1), 3)

    def step(self, in_vacuum: float) -> float:
        """The cell (um) where the cell in vacuum is ``in_vacuum``."""
        asked = [] if self.dl is None else [self.dl]
        if self.refinement_factor is not None or not asked:
            asked.append(in_vacuum / (self.refinement_factor or 2.0))
        return min(asked)


@component
class CornerFinderSpec(Component):
    """Which corners of the structures count in a :class:`LayerRefinementSpec`.

    ``medium`` is ``"metal"`` (perfect conductors and lossy metals, which count as one body where
    they touch), ``"dielectric"`` (everything else, each medium for itself) or ``"all"``. A corner is
    a point where the edge turns by more than ``angle_threshold``, and an edge runs along an axis when
    it is within ``axis_aligned_angle_threshold`` of it (radians). ``convex_resolution``,
    ``concave_resolution`` and ``mixed_resolution`` let lines come as close as that part of an edge
    between two corners that stick out, two that go in, or one of each.

    ``distance_threshold`` and ``corner_rounding_collapse_extent`` (um), which smooth an outline before
    corners are looked for, are refused when the grid is made.
    """

    medium: str = entry(one_of("metal", "dielectric", "all"), "metal")
    angle_threshold: float = entry(not_negative, math.pi / 4)
    distance_threshold: float | None = entry(optional(positive), None)
    axis_aligned_angle_threshold: float = entry(not_negative, math.pi / 180)
    corner_rounding_collapse_extent: float | None = entry(optional(positive), None)
    concave_resolution: int | None = entry(optional(integer(1)), None)
    convex_resolution: int | None = entry(optional(integer(1)), None)
    mixed_resolution: int | None = entry(optional(integer(1)), None)


def _edges(value):
    if value is None or value == "mirror_corner":
        return value
    return instance("GridRefinement")(value)


@component
class LayerRefinementSpec(Box):
    """The grid in a layer across ``axis``, such as the metal of a circuit.

    Along ``axis``: at least ``min_steps_along_axis`` cells across the layer, the cells of
    ``bounds_refinement`` around its two faces, and lines on its ``bounds_snapping``: the
    ``"lower"`` or ``"upper"`` face, both (``"bounds"``) or the ``"center"``.

    In the plane, for the structures cut by the plane through the middle of the layer: lines
    through every corner that ``corner_finder`` finds (``corner_snapping``) and the cells of
    ``corner_refinement`` around it; the cells of ``in_plane_edge_refinement`` around bodies with
    edges that do not run along an axis (``"mirror_corner"``: those of the corners); at least
    ``min_steps_per_geometry`` cells across each body; and at least two cells across the gap between
    two edges along an axis, unless ``gap_meshing_iters`` is 0. With ``corner_finder`` None none of
    this.

    Corners outside the simulation do not count; with ``refinement_inside_sim_only`` False they still
    do along the axes on which they lie within it.

    A line through the corners of a thin conducting sheet takes the place of the rule that
    :mod:`openem.mesh` has for such edges, which puts the edge between two lines so that the sheet
    acts with its true size: ``corner_snapping=False`` keeps that rule.
    ``dl_min_from_gap_width`` and ``interior_disjoint_geometries`` are accepted and change nothing:
    gaps always count for the smallest distance of two lines, and bodies may overlap.
    """

    axis: int = entry(one_of(0, 1, 2))
    min_steps_along_axis: float | None = entry(optional(positive), None)
    bounds_refinement: GridRefinement | None = entry(optional(instance("GridRefinement")), None)
    bounds_snapping: str | None = entry(optional(one_of("bounds", "lower", "upper", "center")), "lower")
    corner_finder: CornerFinderSpec | None = entry(
        optional(instance("CornerFinderSpec")), CornerFinderSpec())
    corner_snapping: bool = entry(flag, True)
    corner_refinement: GridRefinement | None = entry(
        optional(instance("GridRefinement")), GridRefinement())
    in_plane_edge_refinement: GridRefinement | str | None = entry(_edges, "mirror_corner")
    min_steps_per_geometry: float | None = entry(optional(positive), 2.0)
    refinement_inside_sim_only: bool = entry(flag, True)
    gap_meshing_iters: int = entry(integer(0), 1)
    dl_min_from_gap_width: bool = entry(flag, True)
    interior_disjoint_geometries: bool = entry(flag, True)

    @classmethod
    def from_layer_bounds(cls, axis: int, bounds: tuple, **fields) -> "LayerRefinementSpec":
        """The layer between two positions along ``axis``, without an end in its plane."""
        ends = [[-inf] * 3, [inf] * 3]
        ends[0][axis], ends[1][axis] = bounds
        return cls.from_bounds(*ends, axis=axis, **fields)

    @classmethod
    def from_structures(cls, structures, axis: int | None = None, **fields) -> "LayerRefinementSpec":
        """The box around some structures; ``axis`` is the one along which it is thinnest when it is
        not given."""
        bounds = [s.geometry.bounds for s in structures]
        low = [min(b[0][d] for b in bounds) for d in range(3)]
        high = [max(b[1][d] for b in bounds) for d in range(3)]
        if axis is None:
            axis = min(range(3), key=lambda d: high[d] - low[d])
        return cls.from_bounds(low, high, axis=axis, **fields)

    @property
    def length_axis(self) -> float:
        """Thickness of the layer."""
        return self.size[self.axis]

    @property
    def center_axis(self) -> float:
        """Position of the middle of the layer along its axis."""
        return self.center[self.axis]


def snapping_point(value) -> tuple:
    """A point some of whose coordinates may be None."""
    out = several(optional(finite), 3)(value)
    if out == (None,) * 3:
        raise ValueError("must have at least one coordinate that is not None")
    return out
