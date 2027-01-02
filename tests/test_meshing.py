# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""OpenEM's own grid for a Tidy3D simulation: what every structure asks of it, and that Tidy3D
takes the lines as they are."""

import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

from openem import mesh                                    # noqa: E402
from openem.scene import meshing                           # noqa: E402

MM = 1e3                                                    # um per mm
F_MAX = 12e9
LAMBDA = td.C_0 / F_MAX                                     # um, in air


def _board(symmetry=(0, 0, 0), extra=()):
    """A patch on a thin substrate over a ground plane, in millimetres."""
    sub = td.Structure(name="substrate", medium=td.Medium(permittivity=2.2),
                       geometry=td.Box.from_bounds((-15 * MM, -20 * MM, 0), (15 * MM, 20 * MM, 0.794 * MM)))
    ground = td.Structure(name="ground", medium=td.PECMedium(),
                          geometry=td.Box.from_bounds((-15 * MM, -20 * MM, 0), (15 * MM, 20 * MM, 0)))
    patch = td.Structure(name="patch", medium=td.PECMedium(),
                         geometry=td.Box.from_bounds((-6.225 * MM, -8 * MM, 0.794 * MM),
                                                     (6.225 * MM, 8 * MM, 0.794 * MM)))
    return td.Simulation(
        center=(0, 0, 5 * MM), size=(40 * MM, 50 * MM, 20 * MM), run_time=1e-9,
        structures=[sub, ground, patch, *extra], symmetry=symmetry,
        boundary_spec=td.BoundarySpec.all_sides(td.PML()),
        grid_spec=td.GridSpec.uniform(dl=1 * MM))


def test_every_structure_gets_what_it_asks_for():
    sim = meshing.auto_grid(_board(), cells_per_wavelength=20, freq_max=F_MAX,
                            min_cells={"substrate": (0, 0, 3)}, edge_correction=False)
    x, y, z = meshing.domain_lines(sim)
    lo, hi = sim.bounds
    for lines, d in ((x, 0), (y, 1), (z, 2)):
        assert lines[0] == lo[d] and lines[-1] == hi[d]
    # lines on the faces of the substrate and on the edges of the patch, to the last digit
    for value in (0.0, 0.794 * MM):
        assert value in z
    for value in (-6.225 * MM, 6.225 * MM, -15 * MM, 15 * MM):
        assert value in x
    for value in (-8 * MM, 8 * MM, -20 * MM, 20 * MM):
        assert value in y
    # three cells across the substrate; the wavelength in the substrate under it, in air elsewhere
    assert np.count_nonzero((z > 0) & (z < 0.794 * MM)) == 2
    in_board = (x[:-1] >= -15 * MM) & (x[1:] <= 15 * MM)
    assert np.diff(x)[in_board].max() <= LAMBDA / (20 * np.sqrt(2.2)) * (1 + 1e-9)
    assert np.diff(x).max() <= LAMBDA / 20 * (1 + 1e-9)
    assert np.diff(z)[z[:-1] >= 0.794 * MM].max() == pytest.approx(LAMBDA / 20, rel=0.2)
    for lines in (x, y, z):
        assert mesh.quality(lines)["max_ratio"] <= 1.4 + 1e-6
    # the absorber cells come on top, with the size of the outermost cell
    full = np.asarray(sim.grid.boundaries.x)
    n_lo, n_hi = sim.num_pml_layers[0]
    assert n_lo > 0 and np.array_equal(full[n_lo:full.size - n_hi], x)
    assert np.allclose(np.diff(full)[:n_lo], x[1] - x[0])
    rep = meshing.describe(sim)
    assert rep["total_cells"] == (x.size - 1) * (y.size - 1) * (z.size - 1)
    assert rep["total_cells_with_absorber"] > rep["total_cells"]
    assert rep["smallest_cell"] == pytest.approx(0.794 * MM / 3)
    assert rep["time_step"] > 0 and rep["time_steps"] > 1


def _edge_cell(lines, edge):
    """The cell that holds ``edge`` and where in it the edge sits (0 at its lower line)."""
    i = int(np.searchsorted(lines, edge))
    return lines[i - 1], lines[i], (edge - lines[i - 1]) / (lines[i] - lines[i - 1])


def test_the_free_edges_of_conducting_sheets_get_the_one_third_rule():
    step = LAMBDA / (20 * np.sqrt(2.2))                     # the cells of the board
    sim = meshing.auto_grid(_board(), cells_per_wavelength=20, freq_max=F_MAX,
                            min_cells={"substrate": (0, 0, 3)})
    x, y, z = meshing.domain_lines(sim)
    # no line on an edge of the patch or of the ground sheet; each edge sits a third of a cell
    # from the line inside the sheet, and the board gives up the lines on its faces
    for lines, edges in ((x, (6.225 * MM, 15 * MM)), (y, (8 * MM, 20 * MM))):
        for e in edges:
            assert not np.any(np.abs(np.abs(lines) - e) < 1e-6)
            a, b, at = _edge_cell(lines, e)
            assert b - a == pytest.approx(step) and at == pytest.approx(1 / 3)
            assert _edge_cell(lines, -e)[2] == pytest.approx(2 / 3)
        assert mesh.quality(lines)["max_ratio"] <= 1.4 + 1e-6
    # the planes of the sheets are untouched
    assert 0.0 in z and 0.794 * MM in z and np.count_nonzero((z > 0) & (z < 0.794 * MM)) == 2
    # cells asked across the patch lie between its two inner lines
    sim = meshing.auto_grid(_board(), freq_max=F_MAX, min_cells={"patch": (30, 0, 0)})
    x = meshing.domain_lines(sim)[0]
    assert np.count_nonzero((x > -6.225 * MM) & (x < 6.225 * MM)) - 1 == 30
    a, b, at = _edge_cell(x, 6.225 * MM)
    assert b - a == pytest.approx(12.45 * MM / 30) and at == pytest.approx(1 / 3)


def test_a_sheet_that_runs_into_another_does_not_end_there():
    """A feed line that meets the patch, a port sheet on its other end, and a wall on the far
    edge of the patch."""
    line = td.Structure(name="line", medium=td.PECMedium(),
                        geometry=td.Box.from_bounds((-1.23 * MM, -16 * MM, 0.794 * MM),
                                                    (1.23 * MM, -8 * MM, 0.794 * MM)))
    wall = td.Structure(name="wall", medium=td.PECMedium(),
                        geometry=td.Box.from_bounds((-6.225 * MM, 8 * MM, 0),
                                                    (6.225 * MM, 8 * MM, 0.794 * MM)))
    board = _board(extra=[line, wall])
    by_name = {r.name: r for r in meshing.regions_of(board, F_MAX, 20)}
    assert all(r.conductor == (name != "substrate") for name, r in by_name.items())
    # the line: free along its two sides and at its lower end; the patch carries on at the other
    assert by_name["line"].edge == ((True, True), (True, False), (False, False))
    assert by_name["line"].snap == ((True, True), (True, False), (True, True))
    # the patch is wider than the line, so its edge is free there too
    assert by_name["patch"].edge == ((True, True), (True, True), (False, False))
    assert not any(any(pair) for pair in by_name["substrate"].edge)
    port = mesh.Region((-1.23 * MM, -16 * MM, 0), (1.23 * MM, -16 * MM, 0.794 * MM),
                       cells=(2, 0, 1), name="port")
    sim = meshing.auto_grid(board, freq_max=F_MAX, min_cells={"line": (6, 0, 0)},
                            extra_regions=[port])
    x, y, _ = meshing.domain_lines(sim)
    # where the line meets the patch: the rule of the patch, as if the line were not there
    assert not np.any(np.abs(y + 8 * MM) < 1e-6)
    assert _edge_cell(y, -8 * MM)[2] == pytest.approx(2 / 3)
    # the port keeps its plane, so the line ends on a grid line there
    assert np.any(np.abs(y + 16 * MM) < 1e-6)
    # the wall stands on the far edge of the patch: its plane stays, and so does the edge
    assert np.any(np.abs(y - 8 * MM) < 1e-6)
    # the sides of the line: six cells between the inner lines, the port gives up its faces
    assert not np.any(np.abs(np.abs(x) - 1.23 * MM) < 1e-6)
    assert np.count_nonzero(np.abs(x) < 1.23 * MM) - 1 == 6
    a, b, at = _edge_cell(x, 1.23 * MM)
    assert b - a == pytest.approx(2.46 * MM / 6) and at == pytest.approx(1 / 3)
    # with the rule switched off every sheet is a plain box again
    plain = {r.name: r for r in meshing.regions_of(board, F_MAX, 20, edge_correction=False)}
    assert not any(any(pair) for r in plain.values() for pair in r.edge)
    assert all(all(pair) for r in plain.values() for pair in r.snap)


def test_metals_ask_for_their_faces_only():
    # beside the board, so that only the block itself could ask for small cells there
    copper = td.Structure(name="block", medium=td.Medium(conductivity=58.0),
                          geometry=td.Box.from_bounds((16 * MM, 2 * MM, 3 * MM), (19 * MM, 9 * MM, 8 * MM)))
    glass = td.Structure(name="glass", medium=td.Medium(permittivity=9.0),
                         geometry=td.Box.from_bounds((-12 * MM, 5 * MM, 3 * MM), (-5 * MM, 12 * MM, 8 * MM)))
    regions = meshing.regions_of(_board(extra=[copper, glass]), F_MAX, 20)
    by_name = {r.name: r for r in regions}
    assert by_name["ground"].step is None and by_name["patch"].step is None
    assert by_name["block"].step is None
    assert by_name["glass"].step == pytest.approx((LAMBDA / 60,) * 3)
    assert by_name["substrate"].step == pytest.approx((LAMBDA / (20 * np.sqrt(2.2)),) * 3)
    assert by_name["patch"].lo[2] == by_name["patch"].hi[2] == 0.794 * MM
    # (lines on the edges of the board: the one-third rule there would leave a short cell
    # between its outer line and the block, which is not what this test is about)
    sim = meshing.auto_grid(_board(extra=[copper, glass]), freq_max=F_MAX, edge_correction=False)
    x, y, z = meshing.domain_lines(sim)
    inside = (x[:-1] >= 16 * MM) & (x[1:] <= 19 * MM)
    assert np.diff(x)[inside].min() > LAMBDA / 30           # as coarse as the air around it
    assert 16 * MM in x and 19 * MM in x and 3 * MM in z and 8 * MM in z


def test_symmetry_and_wrong_input():
    sim = meshing.auto_grid(_board(symmetry=(1, -1, 0)), freq_max=F_MAX)
    x, y, _ = meshing.domain_lines(sim)
    np.testing.assert_allclose(x, -x[::-1], atol=1e-9)
    np.testing.assert_allclose(y, -y[::-1], atol=1e-9)
    assert 0.0 in x and 0.0 in y
    with pytest.raises(ValueError, match="freq_max"):
        meshing.auto_grid(_board())
    with pytest.raises(ValueError, match="do not exist"):
        meshing.auto_grid(_board(), freq_max=F_MAX, min_cells={"board": 3})
    with pytest.raises(mesh.MeshError, match="cells"):
        meshing.auto_grid(_board(), freq_max=F_MAX, cells_per_wavelength=400, max_cells=10_000_000)
    # the band of the sources stands in for freq_max
    src = td.PointDipole(center=(0, 0, 5 * MM), polarization="Ez",
                         source_time=td.GaussianPulse(freq0=8e9, fwidth=1e9))
    sim = meshing.auto_grid(_board().updated_copy(sources=[src]), cells_per_wavelength=10)
    top = sim.frequency_range[1]
    assert np.diff(meshing.domain_lines(sim)[0]).max() <= td.C_0 / top / 10 * (1 + 1e-9)


def test_an_extra_region_is_resolved():
    port = mesh.Region((-1.23 * MM, -20 * MM, 0), (1.23 * MM, -20 * MM, 0.794 * MM),
                       cells=(4, 0, 0), name="port")
    sim = meshing.auto_grid(_board(), freq_max=F_MAX, extra_regions=[port])
    x = meshing.domain_lines(sim)[0]
    assert -1.23 * MM in x and 1.23 * MM in x
    assert np.count_nonzero((x > -1.23 * MM) & (x < 1.23 * MM)) >= 3


def _lines(*strips, plane=0.794):
    """Strips ``(name, x0, x1)`` in mm that run along y over the substrate of ``_board``."""
    extra = [td.Structure(name=name, medium=td.PECMedium(),
                          geometry=td.Box.from_bounds((x0 * MM, y0 * MM, z * MM),
                                                      (x1 * MM, y1 * MM, z * MM)))
             for name, x0, x1, y0, y1, z in
             [(s + (-20, 20, plane))[:6] if len(s) == 3 else s for s in strips]]
    board = _board(extra=extra)
    keep = [s for s in board.structures if s.name != "patch"]
    return board.updated_copy(structures=keep)


FINE = {"a": (6, 0, 0), "b": (6, 0, 0), "substrate": (0, 0, 12)}


def _beside(cells_z):
    """Thickness that the gap rule reckons with for the cells on either side of the plane of the
    lines of ``_lines``: ``cells_z`` cells across the 0.794 mm of permittivity 2.2 below, a cell
    1.4 times as thick in the air above."""
    below = 0.794 * MM / cells_z
    return mesh.normal_cell(below, 1.4 * below, 2.2, 1.0)


@pytest.mark.parametrize("cells", [2, 3, 5])
def test_a_gap_between_two_sheets_of_one_plane_gets_its_cells(cells):
    """Two coupled lines 0.4 mm apart: the cells across the gap are equal, and the first and the
    last hold the two edges where the reach of an edge in such a cell puts them."""
    board = _lines(("a", -2.2, -0.2), ("b", 0.2, 2.2))
    sim = meshing.auto_grid(board, freq_max=F_MAX, min_cells=FINE, gap_cells=cells)
    x = meshing.domain_lines(sim)[0]
    count, cell, inset = mesh.gap_cell(0.4 * MM, cells, _beside(12))
    assert count == cells
    assert cells * cell - 2 * inset == pytest.approx(0.4 * MM)
    assert inset == pytest.approx(mesh.edge_reach(cell, _beside(12)))
    want = -0.2 * MM - inset + cell * np.arange(cells + 1)
    got = x[(x > want[0] - 1e-6) & (x < want[-1] + 1e-6)]
    np.testing.assert_allclose(got, want, atol=1e-6)
    # the outer edges of the two lines keep the rule of the lines themselves
    a, b, at = _edge_cell(x, 2.2 * MM)
    assert at == pytest.approx(1 / 3) and b - a == pytest.approx(2 * MM / 6)
    (gap,) = meshing.gaps_of(board, F_MAX, min_cells=FINE, gap_cells=cells)
    assert gap["between"] == ("a", "b") and gap["cells"] == cells and gap["asked"] == cells
    assert (gap["axis"], gap["normal_axis"], gap["limited"], gap["layer"]) == (0, 2, False, None)
    assert gap["width"] == pytest.approx(0.4 * MM) and gap["normal"] == pytest.approx(_beside(12))


def test_the_cells_of_a_gap_follow_the_cells_beside_it():
    """Left to itself a gap takes as few cells as the cells of the sheets at its edges ask for,
    and none that are thin against the cells normal to the sheets."""
    # the reach of an edge: a third of a square cell, a quarter of the long side of a flat one
    assert mesh.edge_reach(1.0, 1.0) == pytest.approx(0.34, abs=0.001)
    assert mesh.edge_reach(1.0, 0.05) == pytest.approx(0.25, abs=0.001)
    assert mesh.edge_reach(0.05, 1.0) == pytest.approx(0.25, abs=0.001)
    # (gap, cells normal to the sheets, cells of the sheets at the edges)
    assert [mesh.gap_cells(*case) for case in (
        (0.4, 0.3, 0.33), (0.4, 0.15, 0.17), (0.4, 0.076, 0.083), (0.4, 0.076, 0.33),
        (0.4, 0.23, 0.125), (1.6, 0.15, 0.17), (12.0, 0.3, 0.33))] == [2, 3, 5, 2, 2, 0, 0]
    # cells that are thick against the gap leave room for fewer cells, and in the end for none
    # that hold the edges where they act as drawn
    assert mesh.gap_cell(0.4, 5, 0.076)[0] == 5 and mesh.gap_cell(0.4, 5, 0.3)[0] == 2
    count, cell, inset = mesh.gap_cell(0.2, 2, 0.3)
    assert inset == pytest.approx(mesh.INSET_MAX * cell) and 2 * cell - 2 * inset == pytest.approx(0.2)
    assert mesh.gap_cell(0.2, 2, mesh.gap_normal_limit(0.2, 2) * 0.999)[2] < mesh.INSET_MAX * cell
    board = _lines(("a", -2.2, -0.2), ("b", 0.2, 2.2))
    for across, cells_z, want in ((6, 3, 2), (12, 6, 3), (24, 12, 5), (6, 12, 2), (16, 4, 2)):
        cells = {"a": (across, 0, 0), "b": (across, 0, 0), "substrate": (0, 0, cells_z)}
        x = meshing.domain_lines(meshing.auto_grid(board, freq_max=F_MAX, min_cells=cells))[0]
        count, cell, inset = mesh.gap_cell(0.4 * MM, want, _beside(cells_z))
        inside = x[(x > -0.2 * MM - inset - 1e-6) & (x < 0.2 * MM + inset + 1e-6)]
        # the cells of the gap stay whole, also between lines with finer cells than theirs
        np.testing.assert_allclose(np.diff(inside), cell, rtol=1e-6)
        assert count == want and inside.size == want + 1


def test_a_gap_under_thick_cells_says_what_it_needs():
    board = _lines(("a", -2.1, -0.1), ("b", 0.1, 2.1))
    cells = {"a": (6, 0, 0), "b": (6, 0, 0), "substrate": (0, 0, 3)}
    (gap,) = meshing.gaps_of(board, F_MAX, min_cells=cells)
    assert gap["limited"] and gap["cells"] == 2 and gap["layer"] == ("substrate", 4)
    cells["substrate"] = (0, 0, 4)
    (gap,) = meshing.gaps_of(board, F_MAX, min_cells=cells)
    assert not gap["limited"] and gap["layer"] is None
    # a number of cells that the board has no room for is lowered, and the entry says what
    # makes room
    (gap,) = meshing.gaps_of(board, F_MAX, min_cells=cells, gap_cells=4)
    assert (gap["asked"], gap["cells"], gap["limited"]) == (4, 2, False)
    name, needed = gap["layer"]
    cells["substrate"] = (0, 0, needed)
    (gap,) = meshing.gaps_of(board, F_MAX, min_cells=cells, gap_cells=4)
    assert name == "substrate" and gap["cells"] == 4 and gap["layer"] is None
    assert meshing.gaps_of(board, F_MAX, min_cells=cells, gap_cells=0) == []


def test_a_gap_counts_the_largest_cells_that_another_region_allows_beside_it():
    """Cells of 0.1 mm on both sides of the plane of two lines, asked for by a region far from the gap (a
    grid line goes through the whole domain): the gap is laid out for them. On one side alone they bring
    the other side down by the grading; where they stop short of the plane nothing changes."""
    board = _lines(("a", -2.1, -0.1), ("b", 0.1, 2.1))
    plane, cells = board.structures[-1].geometry.center[2], {"a": (6, 0, 0), "b": (6, 0, 0)}

    def gap(*heights):
        limits = [mesh.Region((3 * MM, 3 * MM, plane + a), (4 * MM, 4 * MM, plane + b), snap=False,
                              step=(np.inf, np.inf, 0.1 * MM)) for a, b in heights]
        (found,) = meshing.gaps_of(board, F_MAX, min_cells=cells, limits=limits)
        sim = meshing.auto_grid(board, freq_max=F_MAX, min_cells=cells, extra_regions=limits)
        return found, meshing.domain_lines(sim)[0]

    alone, _ = gap()
    both, x = gap((-MM, MM))
    assert alone["limited"] and not both["limited"] and both["normal"] == pytest.approx(0.1 * MM)
    want = -0.1 * MM - both["inset"] + both["cell"] * np.arange(both["cells"] + 1)
    np.testing.assert_allclose(x[(x > want[0] - 1e-6) & (x < want[-1] + 1e-6)], want, atol=1e-6)
    above, _ = gap((0.0, MM))
    assert 0.1 * MM < above["normal"] <= 0.14 * MM
    assert gap((0.01 * MM, MM))[0]["normal"] == alone["normal"]


def test_a_gap_gets_no_longer_cells_than_another_region_allows_across_it():
    """Cells of 0.05 mm normal to two lines let a gap of 0.2 mm take four cells, but the lines ask for no more
    than two. Cells of 0.05 mm across an edge, asked for anywhere along it, bring four; still shorter ones
    make the gap a wide one, whose edges keep a rule of their own."""
    board, cells = _lines(("a", -2.1, -0.1), ("b", 0.1, 2.1)), {"a": (6, 0, 0), "b": (6, 0, 0)}
    plane = board.structures[-1].geometry.center[2]

    def gaps(across):
        return meshing.gaps_of(board, F_MAX, min_cells=cells, limits=[
            mesh.Region((-0.3 * MM, 3 * MM, plane - MM), (0.3 * MM, 4 * MM, plane + MM), snap=False,
                        step=(across, np.inf, 0.05 * MM))])

    assert [g["cells"] for g in gaps(np.inf)] == [2] and [g["cells"] for g in gaps(0.05 * MM)] == [4]
    assert gaps(0.03 * MM) == []


def test_the_gap_rule_can_be_switched_off_and_leaves_a_wide_gap_alone():
    narrow = _lines(("a", -2.2, -0.2), ("b", 0.2, 2.2))
    cells = {"a": (6, 0, 0), "b": (6, 0, 0)}
    x = meshing.domain_lines(meshing.auto_grid(narrow, freq_max=F_MAX, min_cells=cells,
                                               gap_cells=0))[0]
    # without the rule the two edge cells collide, so both edges keep a line: one cell across
    assert np.any(np.abs(x + 0.2 * MM) < 1e-6) and np.any(np.abs(x - 0.2 * MM) < 1e-6)
    assert np.count_nonzero(np.abs(x) < 0.2 * MM - 1e-6) == 0
    with pytest.raises(ValueError, match="gap_cells"):
        meshing.auto_grid(narrow, freq_max=F_MAX, gap_cells=1)
    wide = _lines(("a", -8.0, -6.0), ("b", 6.0, 8.0))
    with_rule = meshing.domain_lines(meshing.auto_grid(wide, freq_max=F_MAX, min_cells=cells))[0]
    without = meshing.domain_lines(meshing.auto_grid(wide, freq_max=F_MAX, min_cells=cells,
                                                     gap_cells=0))[0]
    np.testing.assert_allclose(with_rule, without, atol=1e-9)


def test_which_pairs_of_sheets_make_a_gap():
    def gaps(board):
        return sorted(r.name for r in meshing.regions_of(board, F_MAX, 20)
                      if r.name.startswith("gap between"))

    assert gaps(_lines(("a", -2.2, -0.2), ("b", 0.2, 2.2))) == ["gap between a and b"]
    # a third line between two others: two gaps, none across the middle line
    assert gaps(_lines(("a", -3.0, -1.0), ("b", -0.5, 0.5), ("c", 1.0, 3.0))) == [
        "gap between a and b", "gap between b and c"]
    # lines on different layers, and lines that do not run side by side
    assert gaps(_lines(("a", -2.2, -0.2), ("b", 0.2, 2.2, -20, 20, 0.4))) == []
    assert gaps(_lines(("a", -2.2, -0.2, -20, -5, 0.794), ("b", 0.2, 2.2, 5, 20, 0.794))) == []
    # end to end along y: the gap runs across y
    ends = _lines(("a", -1.0, 1.0, -20, -0.3, 0.794), ("b", -1.0, 1.0, 0.3, 20, 0.794))
    assert gaps(ends) == ["gap between a and b"]
    y = meshing.domain_lines(meshing.auto_grid(ends, freq_max=F_MAX))[1]
    # two cells across the gap: the one cell of the board under it is thicker than the gap is
    # wide, which leaves room for no more
    assert np.count_nonzero(np.abs(y) < 0.3 * MM) == 1
    y = meshing.domain_lines(meshing.auto_grid(ends, freq_max=F_MAX, gap_cells=3))[1]
    assert np.count_nonzero(np.abs(y) < 0.3 * MM) == 1
    y = meshing.domain_lines(meshing.auto_grid(ends, freq_max=F_MAX, gap_cells=3,
                                               min_cells={"substrate": (0, 0, 6)}))[1]
    assert np.count_nonzero(np.abs(y) < 0.3 * MM) == 2
    # the ground sheet of the board lies in another plane and makes no gap with anything
    assert gaps(_board()) == []
    assert gaps(_lines(("a", -2.2, -0.2), ("b", 0.2, 2.2))) == \
        [r.name for r in meshing.regions_of(_lines(("a", -2.2, -0.2), ("b", 0.2, 2.2)), F_MAX, 20)][-1:]


@pytest.mark.parametrize("reach", [1, 19.5, 20, 25])
def test_a_port_in_a_gap_changes_nothing_of_its_cells(reach):
    """Two lines side by side with a port from one to the other, over 1 mm of their 40, over nearly all of
    it, over all of it and beyond: the gap has the cells it has without the port, and finer ones from a finer
    mesh."""
    lines = _lines(("a", -2.2, -0.5), ("b", 0.5, 2.2))
    port = mesh.Region((-0.5 * MM, -reach * MM, 0.794 * MM), (0.5 * MM, reach * MM, 0.794 * MM),
                       cells=(1, 2, 0), name="port 1")
    cells = []
    for fine in (1, 2):
        how = {"freq_max": F_MAX, "min_cells": {"substrate": (0, 0, 4 * fine), "a": (6 * fine, 0, 0)}}
        alone = meshing.domain_lines(meshing.auto_grid(lines, **how))[0]
        x = meshing.domain_lines(meshing.auto_grid(lines, extra_regions=[port], **how))[0]
        np.testing.assert_allclose(x, alone, atol=1e-6)
        cells.append(np.diff(x)[np.searchsorted(x, -0.5 * MM) - 1])       # the one that holds the edge of a
    assert cells[1] < 0.7 * cells[0]
