# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""What a grid specification asks for beside the structures: boxes with their own cells, points,
layers with refined corners, and grids of given or nearly equal cells."""

import numpy as np
import pytest

import openem.em as em
from openem.scene import meshing, refinement

F0 = 2e14
VACUUM = em.C_0 / F0 / 10  # the cell in vacuum, 0.15 um
SILICON = VACUUM / 12**0.5


def _lines(lib=em, structures=(), size=(6, 4, 4), along=None, **asked) -> np.ndarray:
    """The lines along x of a periodic domain with ``along`` on all axes."""
    along = along or lib.AutoGrid()
    return np.asarray(
        lib.Simulation(
            size=size,
            run_time=1e-13,
            structures=structures,
            boundary_spec=lib.BoundarySpec.all_sides(lib.Periodic()),
            grid_spec=lib.GridSpec(
                grid_x=along, grid_y=along, grid_z=along, wavelength=lib.C_0 / F0, **asked
            ),
        ).grid.boundaries.to_list[0]
    )


def _cell(lines: np.ndarray, x: float) -> float:
    """Size of the cell at ``x``."""
    i = np.searchsorted(lines, x, side="right") - 1
    return float(lines[i + 1] - lines[i])


def _on_a_line(lines: np.ndarray, x: float) -> bool:
    return bool(np.min(np.abs(lines - x)) < 1e-12)


def _block(lib):
    return lib.Structure(geometry=lib.Box(size=(2, 1, 1)), medium=lib.Medium(permittivity=12))


def _box(lib, size, dl, center=(0, 0, 0), **fields):
    return lib.MeshOverrideStructure(geometry=lib.Box(center=center, size=size), dl=(dl,) * 3, **fields)


# what is drawn, the boxes, and the largest cell expected at three positions along x
OVERRIDES = {
    "covers the block": (True, lambda lib: [_box(lib, (3, 2, 2), 0.14)], {0.1: 0.14, 0.9: 0.14, 2.5: VACUUM}),
    "inside the block": (True, lambda lib: [_box(lib, (1, 0.5, 0.5), 0.14)], {0.1: SILICON, 0.9: SILICON}),
    "inside, enforced": (
        True,
        lambda lib: [_box(lib, (1, 0.5, 0.5), 0.14, enforce=True)],
        {0.05: 0.14, 0.9: SILICON},
    ),
    "covers half of it": (True, lambda lib: [_box(lib, (1, 2, 2), 0.14)], {0.05: 0.14, 0.9: SILICON}),
    "finer": (True, lambda lib: [_box(lib, (1, 0.5, 0.5), 0.02)], {0.1: 0.02, 0.9: SILICON}),
    "without shadow": (
        True,
        lambda lib: [_box(lib, (3, 2, 2), 0.14, shadow=False)],
        {0.1: SILICON, 1.4: 0.14},
    ),
    "later wins": (
        False,
        lambda lib: [_box(lib, (3, 1, 1), 0.02), _box(lib, (1, 1, 1), 0.1)],
        {0.05: 0.1, 1.2: 0.02},
    ),
    "priority wins": (
        False,
        lambda lib: [_box(lib, (3, 1, 1), 0.02, priority=2), _box(lib, (1, 1, 1), 0.1)],
        {0.05: 0.02, 1.2: 0.02},
    ),
    "steps per size": (
        False,
        lambda lib: [
            lib.MeshOverrideStructure(geometry=lib.Box(size=(1, 1, 1)), min_steps_per_size=(20, None, None))
        ],
        {0.1: 0.05, 2.5: VACUUM},
    ),
    "outside": (False, lambda lib: [_box(lib, (1, 1, 1), 0.02, center=(0, 5, 0))], {0.1: VACUUM}),
    "outside, but kept": (
        False,
        lambda lib: [_box(lib, (1, 1, 1), 0.02, center=(0, 5, 0), drop_outside_sim=False)],
        {0.1: 0.02},
    ),
}


@pytest.mark.parametrize("name", OVERRIDES)
@pytest.mark.parametrize("library", ["openem", "tidy3d"])
def test_boxes_with_cells_of_their_own(library, name):
    """Each cell is as large as asked for, down to what fits a whole number of them. The rules are
    those of Tidy3D's grid, so the same bounds hold for it."""
    lib = em if library == "openem" else pytest.importorskip("tidy3d")
    block, boxes, expected = OVERRIDES[name]
    lines = _lines(lib, [_block(lib)] if block else [], override_structures=boxes(lib))
    for x, largest in expected.items():
        assert 0.7 * largest < _cell(lines, x) <= largest * (1 + 1e-6), (x, _cell(lines, x))
    if name.startswith("covers the"):
        assert not _on_a_line(lines, 1.0) and _on_a_line(lines, 1.5)


def test_points_that_lines_go_through():
    lines = _lines(snapping_points=[(0.23, None, None), (0.9, 7, 0)])
    assert _on_a_line(lines, 0.23) and _on_a_line(lines, 0.9)
    assert np.diff(lines).max() <= VACUUM * (1 + 1e-9)
    with pytest.raises(ValueError, match="at least one coordinate"):
        em.GridSpec(snapping_points=[(None, None, None)])


def test_a_structure_that_only_the_grid_sees():
    lines = _lines(override_structures=[_block(em)])
    np.testing.assert_array_equal(lines, _lines(structures=[_block(em)]))


def test_nearly_equal_cells():
    """The media do not count, the faces of the structures do."""
    block = em.Structure(geometry=em.Box(size=(2.03, 1, 1)), medium=em.Medium(permittivity=12))
    lines = _lines(structures=[block], along=em.QuasiUniformGrid(dl=0.1))
    assert _on_a_line(lines, 1.015) and np.diff(lines).max() <= 0.1 + 1e-12 and np.diff(lines).min() > 0.095


def test_a_domain_small_against_the_wavelength():
    assert _lines(size=(0.5, 0.4, 0.4)).size - 1 == 4
    assert _lines(size=(0.5, 0.4, 0.4), along=em.AutoGrid(min_steps_per_sim_size=10)).size - 1 == 10


@pytest.mark.parametrize("fields", [{}, {"custom_offset": -0.5}, {"custom_offset": -0.6}])
@pytest.mark.parametrize("size", [0.5, 0.7, 1.5])
def test_cells_of_given_sizes(size, fields):
    td = pytest.importorskip("tidy3d")
    ours, theirs = (
        _lines(lib, size=(size, 1, 1), along=lib.CustomGrid(dl=(0.2, 0.1, 0.1, 0.3), **fields))
        for lib in (em, td)
    )
    np.testing.assert_allclose(ours, theirs, atol=1e-12)


# --- layers ----------------------------------------------------------------------------------


def _bodies(lib) -> dict:
    """Structures in the layer 0 < z < 1."""

    def body(geometry, medium=None):
        return lib.Structure(geometry=geometry, medium=medium or lib.PECMedium())

    def box(x, y, *size):
        return lib.Box(center=(x, y, 0.5), size=(*size, 1))

    glass = lib.Medium(permittivity=2)
    star = [(0, 0), (2, 0.2), (0.4, 0.6), (0.3, 1.8), (-0.4, 0.5)]
    turned = lib.Transformed(geometry=lib.Box(size=(2, 1, 1)), transform=lib.Transformed.rotation(0.4, 2))
    return {
        "a patch": [body(box(0, 0, 2, 1))],
        "two that overlap": [body(box(0, 0, 2, 1)), body(box(0.5, 1, 1, 1.4))],
        "two that touch": [body(box(0, 0, 2, 1)), body(box(1.5, 0, 1, 1))],
        "a cross": [body(box(0, 0, 3, 0.5)), body(box(0.1, 0, 0.5, 3))],
        "a star": [body(lib.PolySlab(vertices=star, slab_bounds=(0, 1), axis=2))],
        "a disc with a feed": [
            body(lib.Cylinder(center=(0, 0, 0.5), radius=1, length=1, axis=2)),
            body(box(1.5, 0, 2, 0.4)),
        ],
        "a lying cylinder": [body(lib.Cylinder(center=(0.2, 0, 0.5), radius=0.3, length=2, axis=0))],
        "a turned box": [body(turned)],
        "a ring cut open": [
            body(
                lib.ClipOperation(
                    operation="difference",
                    geometry_a=lib.Cylinder(center=(0, 0, 0.5), radius=1, length=1, axis=2),
                    geometry_b=box(0.8, 0, 1, 0.3),
                )
            )
        ],
        "metal under glass": [body(box(0, 0, 2, 1)), body(box(1, 0.4, 1, 0.5), glass)],
        "lossy metal beside a perfect one": [
            body(box(0, 0, 2, 1)),
            body(box(1.5, 0, 1, 1), lib.LossyMetalMedium(conductivity=10, frequency_range=(1e14, 3e14))),
        ],
    }


@pytest.mark.parametrize("name", _bodies(em))
def test_corners_are_those_of_the_bodies_together(name):
    """The corners that Tidy3D finds with polygons are found on small circles."""
    td = pytest.importorskip("tidy3d")
    sim = em.Simulation(size=(8, 8, 8), run_time=1e-13, structures=_bodies(em)[name])
    bodies = refinement._Bodies(sim, sim.structures, 2, 0.5)
    wanted = [i for i, s in enumerate(sim.structures) if refinement._counts(s.medium, "metal")]
    ours, _ = bodies.corners(wanted, em.CornerFinderSpec())
    theirs = td.CornerFinderSpec().corners(normal_axis=2, coord=0.5, structure_list=_bodies(td)[name])
    theirs = np.asarray(theirs)
    assert len(ours) == len(theirs)
    apart = np.linalg.norm(ours[:, None] - theirs[None], axis=-1)
    # circles are drawn with edges, one of 1 degree here
    assert apart.min(axis=0).max() < 5e-3 and apart.min(axis=1).max() < 5e-3


def _layered(structures, **fields) -> list:
    """The lines of a domain of 10 um at a wavelength of 5 um with a refined layer 0 < z < 1."""
    layer = em.LayerRefinementSpec.from_layer_bounds(axis=2, bounds=(0, 1), **fields)
    sim = em.Simulation(
        size=(10, 10, 10),
        run_time=1e-13,
        structures=structures,
        boundary_spec=em.BoundarySpec.all_sides(em.Periodic()),
        grid_spec=em.GridSpec.auto(wavelength=5, layer_refinement_specs=[layer]),
    )
    return sim.grid.boundaries.to_list


def test_a_layer_across():
    x, _, z = _layered((), min_steps_along_axis=5, bounds_snapping="bounds")
    assert _on_a_line(z, 0) and _on_a_line(z, 1) and np.sum((z >= 0) & (z < 1 - 1e-9)) == 5
    assert np.diff(x).max() > 0.49
    z = _layered((), bounds_refinement=em.GridRefinement(dl=0.05, num_cells=4), bounds_snapping="center")[2]
    assert _on_a_line(z, 0.5) and _cell(z, 0.02) <= 0.05 + 1e-12 and _cell(z, 0.98) <= 0.05 + 1e-12
    assert _cell(z, 0.5) > 0.1
    np.testing.assert_allclose(np.diff(_layered((), bounds_snapping=None)[2]), 0.5)


def test_a_layer_in_its_plane():
    patch = _bodies(em)["a patch"]
    x, y, _ = _layered(patch)
    assert all(_on_a_line(x, v) for v in (-1, 1)) and all(_on_a_line(y, v) for v in (-0.5, 0.5))
    assert _cell(x, 0.99) <= 0.25 + 1e-12 and _cell(y, 0.51) <= 0.25 + 1e-12
    finer = _layered(patch, corner_refinement=em.GridRefinement(refinement_factor=10))[0]
    assert _cell(finer, 0.99) <= 0.05 + 1e-12 and _cell(finer, 0) > 0.2
    glass = [patch[0].updated_copy(medium=em.Medium(permittivity=1.5))]
    kinds = [
        _cell(_layered(glass, corner_finder=em.CornerFinderSpec(medium=kind))[0], 0.99)
        for kind in ("metal", "dielectric", "all")
    ]
    assert kinds[0] > 0.3 and max(kinds[1:]) <= 0.25 + 1e-12


def test_gaps_slanted_edges_and_narrow_bodies():
    def patch(x, width):
        return em.Structure(geometry=em.Box(center=(x, 0, 0.5), size=(width, 1, 1)), medium=em.PECMedium())

    pair = [patch(-0.55, 1), patch(0.55, 1)]  # 0.1 um apart
    options = dict(corner_refinement=None, min_steps_per_geometry=None)
    assert _cell(_layered(pair, **options)[0], 0) == pytest.approx(0.05)
    assert _cell(_layered(pair, gap_meshing_iters=0, **options)[0], 0) == pytest.approx(0.1)
    narrow = _layered([patch(0, 0.1)], corner_refinement=None, min_steps_per_geometry=4)[0]
    assert _cell(narrow, 0) <= 0.025 + 1e-12
    disc = _bodies(em)["a disc with a feed"][:1]
    assert _cell(_layered(disc)[0], 0) <= 0.25 + 1e-12
    assert _cell(_layered(disc, in_plane_edge_refinement=em.GridRefinement(dl=0.1))[1], 0) <= 0.1 + 1e-12
    assert _cell(_layered(disc, in_plane_edge_refinement=None)[0], 0) > 0.3


def test_layers_around_structures_and_what_they_refuse():
    patch = _bodies(em)["a patch"]
    layer = em.LayerRefinementSpec.from_structures(patch)
    assert layer.axis == 1 and layer.length_axis == 1 and layer.center_axis == 0
    assert em.LayerRefinementSpec.from_structures(patch, axis=2).bounds == ((-1, -0.5, 0), (1, 0.5, 1))
    with pytest.raises(NotImplementedError, match="draw the corners sharp"):
        _layered(patch, corner_finder=em.CornerFinderSpec(distance_threshold=0.1))
    # lines may come closer where an edge is short: here a fifth of the shorter edge
    sim = em.Simulation(size=(8, 8, 8), run_time=1e-13, structures=patch)
    finder = em.CornerFinderSpec(convex_resolution=5)
    bodies = refinement._Bodies(sim, sim.structures, 2, 0.5)
    assert bodies.shortest_edge(*bodies.corners([0], finder), finder) == pytest.approx(0.2)


@pytest.mark.parametrize("behind", [0, 2e6])
def test_the_facets_of_a_round_end_are_no_sides(behind):
    """A line with a round end that is drawn as an outline of short sides, and that goes on for two metres
    behind a port: only its two long sides and its square end get lines of the grid."""
    turn = np.linspace(-np.pi / 2, np.pi / 2, 91)
    end = np.column_stack([8000 + 800 * np.cos(turn), 800 * np.sin(turn)])
    far = -10000 - behind
    line = em.PolySlab(vertices=[(far, -800), *end.tolist(), (far, 800)], axis=2, slab_bounds=(0, 0))
    sides = [(d, round(at, 3), side) for d, at, side, _ in meshing._sides_of(line, 2)]
    assert sorted(sides) == [(0, far, 1), (1, -800, 1), (1, 800, -1)]
