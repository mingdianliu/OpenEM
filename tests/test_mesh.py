# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The graded mesh generator: grid lines land on the fixed positions, respect the step of every
interval, and grade between fine and coarse regions."""

import numpy as np
import pytest

from openem import mesh
from openem.mesh import AxisSpec, MeshError, axis_lines, quality


def _steps_inside(lines, lo, hi):
    d = np.diff(lines)
    mid = 0.5 * (lines[1:] + lines[:-1])
    return d[(mid > lo) & (mid < hi)]


def test_uniform_axis():
    lines = axis_lines(AxisSpec(lo=-1.0, hi=1.0, max_step=0.1))
    np.testing.assert_allclose(np.diff(lines), 0.1, rtol=1e-12)
    assert lines[0] == -1.0 and lines[-1] == 1.0 and lines.size == 21


def test_step_is_never_exceeded_and_ends_are_exact():
    lines = axis_lines(AxisSpec(lo=0.0, hi=10.37, max_step=0.3))
    d = np.diff(lines)
    assert lines[0] == 0.0 and lines[-1] == 10.37
    assert d.max() <= 0.3 * (1 + 1e-12)
    np.testing.assert_allclose(d, d[0], rtol=1e-9)          # nothing to grade: uniform
    assert d.size == int(np.ceil(10.37 / 0.3))


def test_fixed_lines_are_hit_exactly():
    fixed = [1.234, 2.5, 7.77, 7.78]
    lines = axis_lines(AxisSpec(lo=0.0, hi=10.0, max_step=0.5, fixed=fixed))
    for p in fixed:
        assert p in lines
    assert np.all(np.diff(lines) > 0)


def test_fine_region_grades_into_coarse():
    spec = AxisSpec(lo=0.0, hi=100.0, max_step=5.0, intervals=[(40.0, 42.0, 0.25)], grading=1.4)
    lines = axis_lines(spec)
    q = quality(lines)
    assert 40.0 in lines and 42.0 in lines
    fine = _steps_inside(lines, 40.0, 42.0)
    np.testing.assert_allclose(fine, 0.25, rtol=1e-9)
    assert q["max_ratio"] <= 1.4 * (1 + 1e-9)
    assert q["max_step"] <= 5.0 * (1 + 1e-12)
    # the ramp makes it cheap: far fewer cells than the fine step everywhere
    assert q["cells"] < 60
    # and the coarse step is reached away from the fine region
    assert _steps_inside(lines, 0.0, 15.0).max() > 4.0


def test_minimum_cells_across_a_thin_layer():
    # a substrate 0.794 thick asked for 4 cells, in a domain meshed at 2.0
    spec = AxisSpec(lo=-20.0, hi=20.0, max_step=2.0, fixed=[0.0, 0.794],
                    intervals=[(0.0, 0.794, 0.794 / 4)])
    lines = axis_lines(spec)
    inside = _steps_inside(lines, 0.0, 0.794)
    assert inside.size == 4
    np.testing.assert_allclose(inside, 0.794 / 4, rtol=1e-9)
    assert quality(lines)["max_ratio"] <= 1.4 * (1 + 1e-9)


def test_close_fixed_lines_refine_locally_and_min_step_merges_them():
    spec = AxisSpec(lo=0.0, hi=10.0, max_step=1.0, fixed=[5.0, 5.05])
    lines = axis_lines(spec)
    assert 5.0 in lines and 5.05 in lines
    assert quality(lines)["min_step"] == pytest.approx(0.05)
    merged = axis_lines(AxisSpec(lo=0.0, hi=10.0, max_step=1.0, fixed=[5.0, 5.05], min_step=0.2))
    assert 5.0 in merged and 5.05 not in merged
    assert quality(merged)["min_step"] >= 0.2


def test_no_grading_gives_piecewise_uniform():
    spec = AxisSpec(lo=0.0, hi=10.0, max_step=1.0, intervals=[(4.0, 6.0, 0.1)], grading=1.0)
    lines = axis_lines(spec)
    np.testing.assert_allclose(_steps_inside(lines, 4.0, 6.0), 0.1, rtol=1e-9)
    np.testing.assert_allclose(_steps_inside(lines, 0.0, 4.0), 1.0, rtol=1e-9)


def test_random_descriptions_keep_their_promises():
    rng = np.random.default_rng(0)
    worst = 1.0
    for _ in range(300):
        lo, hi = 0.0, float(rng.uniform(5, 200))
        max_step = float(rng.uniform(0.5, 5.0))
        ivs = []
        for _ in range(int(rng.integers(0, 5))):
            a = float(rng.uniform(lo, hi))
            b = float(min(hi, a + rng.uniform(0.2, 30)))
            if b - a > 0.05:
                ivs.append((a, b, float(rng.uniform(0.03, max_step))))
        fixed = [float(v) for v in rng.uniform(lo, hi, size=int(rng.integers(0, 6)))]
        g = float(rng.choice([1.2, 1.4, 2.0]))
        spec = AxisSpec(lo=lo, hi=hi, max_step=max_step, intervals=ivs, fixed=fixed, grading=g,
                        min_step=0.02)
        lines = axis_lines(spec)
        d = np.diff(lines)
        mid = 0.5 * (lines[1:] + lines[:-1])
        assert lines[0] == lo and lines[-1] == hi and np.all(d > 0)
        assert d.max() <= max_step * (1 + 1e-9)
        for a, b, s in ivs:
            sel = (mid > a) & (mid < b)
            assert np.all(d[sel] <= max(s, 0.02) * (1 + 1e-9)), (a, b, s, d[sel].max())
        for p in fixed:
            assert np.min(np.abs(lines - p)) < 0.02 + 1e-12      # on a line, or merged into one
        worst = max(worst, quality(lines)["max_ratio"] / g)
    # grading is a target: fixed lines a little more than one cell apart cannot comply, but the
    # generator never misses it by much
    assert worst < 2.05, worst


def test_too_many_cells_is_refused():
    with pytest.raises(MeshError, match="cells"):
        axis_lines(AxisSpec(lo=0.0, hi=1e6, max_step=1.0, max_cells=1000))
    with pytest.raises(MeshError, match="empty axis"):
        AxisSpec(lo=1.0, hi=1.0, max_step=0.1)
    with pytest.raises(MeshError, match="non-positive"):
        AxisSpec(lo=0.0, hi=1.0, max_step=0.1, intervals=[(0.2, 0.4, 0.0)])


def test_grid_lines_resolve_regions():
    """A thin substrate with a strip on it, inside a larger box of air."""
    sub = mesh.Region((-20, -20, 0), (20, 20, 0.8), step=1.0, cells=(0, 0, 3), name="substrate")
    strip = mesh.Region((-1.2, -20, 0.8), (1.2, 20, 0.8), cells=(6, 0, 0), name="strip")
    x, y, z = mesh.grid_lines((-20, -20, -5), (20, 20, 15), [sub, strip], max_step=2.0)
    for lines, lo, hi in ((x, -20, 20), (y, -20, 20), (z, -5, 15)):
        assert lines[0] == lo and lines[-1] == hi and np.all(np.diff(lines) > 0)
    # the faces of the substrate and the edges of the strip carry lines, exactly
    for value in (0.0, 0.8):
        assert value in z
    for value in (-1.2, 1.2):
        assert value in x
    # three cells across the substrate, six across the strip, and the step of the substrate
    assert np.count_nonzero((z > 0) & (z < 0.8)) == 2
    assert np.count_nonzero((x > -1.2) & (x < 1.2)) == 5
    assert np.diff(y).max() <= 1.0 + 1e-12
    assert np.diff(z)[z[:-1] >= 0.8].max() <= 2.0 + 1e-12
    for lines in (x, y, z):
        assert mesh.quality(lines)["max_ratio"] <= 1.4 + 1e-6
    rep = mesh.report([x, y, z])
    assert rep["total_cells"] == (x.size - 1) * (y.size - 1) * (z.size - 1)
    assert rep["smallest_cell"] == pytest.approx(0.8 / 3)


def test_grid_lines_symmetry_and_limits():
    box = mesh.Region((0.13, -0.4, -1), (0.9, 0.7, 1), step=0.05, name="off-centre box")
    x, y, z = mesh.grid_lines((-2, -2, -2), (2, 2, 2), [box], max_step=0.3,
                              symmetric=(True, False, True))
    np.testing.assert_allclose(x, -x[::-1], atol=1e-12)
    np.testing.assert_allclose(z, -z[::-1], atol=1e-12)
    assert 0.0 in x and 0.13 in x and -0.13 in x and 0.9 in x and -0.9 in x
    assert not np.allclose(y, -y[::-1])
    # a region outside the domain is ignored; one that sticks out is clipped
    far = mesh.Region((5, 5, 5), (6, 6, 6), step=0.001)
    out = mesh.Region((1.5, -9, -9), (9, 9, 9), step=0.1)
    x2, _, _ = mesh.grid_lines((-2, -2, -2), (2, 2, 2), [far, out], max_step=0.3)
    assert np.diff(x2).min() > 0.05 and np.diff(x2)[x2[:-1] >= 1.5].max() <= 0.1 + 1e-12
    with pytest.raises(mesh.MeshError, match="cells"):
        mesh.grid_lines((-2, -2, -2), (2, 2, 2), [box], max_step=0.3, max_cells=1000)
    with pytest.raises(mesh.MeshError, match="below"):
        mesh.Region((0, 0, 1), (1, 1, 0))
    # a sheet asks for a line in its plane and nothing else
    sheet = mesh.Region((-1, -1, 0.37), (1, 1, 0.37), name="sheet")
    _, _, z3 = mesh.grid_lines((-2, -2, -2), (2, 2, 2), [sheet], max_step=0.5)
    assert 0.37 in z3 and np.diff(z3).min() > 0.2


# ---------------------------------------------------------------------------------------------
# The one-third rule at the free edges of thin conductors
# ---------------------------------------------------------------------------------------------

def _edge_cell(lines, edge):
    """The cell that holds ``edge`` and where in it the edge sits (0 at its lower line)."""
    i = int(np.searchsorted(lines, edge))
    return lines[i - 1], lines[i], (edge - lines[i - 1]) / (lines[i] - lines[i - 1])


def test_edge_rule_puts_a_sheet_edge_at_a_third_of_its_cell():
    """A conducting patch with twenty cells across it, on a board, in air."""
    board = mesh.Region((-30, -30, 0), (30, 30, 1.6), step=2.0, name="board")
    patch = mesh.Region((-18.6, -14.4, 1.6), (18.6, 14.4, 1.6), cells=(20, 0, 0), conductor=True,
                        edge=True, name="patch")
    x, y, z = mesh.grid_lines((-60, -60, -30), (60, 60, 40), [board, patch], max_step=4.0)
    d = 37.2 / 20                                          # the step the patch asks for along x
    for edge, inside in ((-18.6, +1), (18.6, -1)):
        assert not np.any(np.abs(x - edge) < 1e-9)         # no line on the edge itself
        a, b, at = _edge_cell(x, edge)
        assert b - a == pytest.approx(d)                   # one cell of the local step
        # a third of it lies inside the conductor
        assert (at if inside < 0 else 1 - at) == pytest.approx(1 / 3)
    # the cells the patch asked for lie between the two inner lines
    assert np.count_nonzero((x > -18.6) & (x < 18.6)) - 1 == 20
    # along y the patch asks for nothing: the local step is that of the board
    a, b, at = _edge_cell(y, 14.4)
    assert b - a == pytest.approx(2.0) and at == pytest.approx(1 / 3)
    # the plane of the sheet still carries a line, and the grading holds
    assert 1.6 in z
    for lines in (x, y, z):
        assert mesh.quality(lines)["max_ratio"] <= 1.4 + 1e-6
    # without the flag the lines sit on the edges, as for any other box
    plain = mesh.Region(patch.lo, patch.hi, cells=(20, 0, 0), conductor=True, name="patch")
    x0, _, _ = mesh.grid_lines((-60, -60, -30), (60, 60, 40), [board, plain], max_step=4.0)
    assert 18.6 in x0 and -18.6 in x0


@pytest.mark.parametrize("off", [0.0, 1e-13, -1e-13, 1e-9])
def test_the_cells_of_a_port_reach_to_the_edge_of_its_strip(off):
    """A port as wide as the strip it feeds asks for two cells across it. They hold at the edges of the strip
    too, also where the same width, worked out in two ways, differs in the last digits."""
    strip = mesh.Region((-20, -0.565, 0), (20, 0.565, 0), conductor=True, edge=True, name="strip")
    port = mesh.Region((-20, -0.565 + off, -0.5), (-20, 0.565 - off, 0), cells=(0, 2, 1), name="port")
    y = mesh.grid_lines((-30, -30, -10), (30, 30, 10), [strip, port], max_step=3.0)[1]
    for edge in (-0.565, 0.565):
        a, b, _ = _edge_cell(y, edge)
        assert b - a == pytest.approx(0.565)


def test_edge_rule_gives_up_a_line_that_can_be_given_up():
    """The face of a dielectric that ends where the sheet ends goes; two sheets with the same
    outline share one edge cell."""
    board = mesh.Region((-10, -10, 0), (10, 10, 1), step=1.0, name="board")
    ground = mesh.Region((-10, -10, 0), (10, 10, 0), conductor=True, edge=True, name="ground")
    top = mesh.Region((-10, -10, 1), (10, 10, 1), conductor=True, edge=True, name="top")
    x, _, z = mesh.grid_lines((-30, -30, -20), (30, 30, 20), [board, ground, top], max_step=2.0)
    assert not np.any(np.abs(np.abs(x) - 10) < 1e-9)
    a, b, at = _edge_cell(x, 10.0)
    assert b - a == pytest.approx(1.0) and at == pytest.approx(1 / 3)
    assert 0.0 in z and 1.0 in z
    assert np.diff(x).min() > 0.9                          # no sliver next to the edge


@pytest.mark.parametrize("case", ["domain end", "other sheet", "conductor face", "port plane",
                                  "narrow slot", "narrow strip"])
def test_edge_rule_keeps_a_line_on_the_edge_where_it_has_no_room(case):
    sheet = mesh.Region((-5, -5, 0), (5, 5, 0), conductor=True, edge=True, name="sheet")
    lo, hi, extra, edge = (-20, -20, -20), (20, 20, 20), [], 5.0
    if case == "domain end":                               # less than two thirds of a cell away
        hi = (5.5, 20, 20)
    elif case == "other sheet":                            # a wall that stands on the edge
        extra = [mesh.Region((5, -5, 0), (5, 5, 3), conductor=True, name="wall")]
    elif case == "conductor face":                         # a block one cell away: a sliver would
        extra = [mesh.Region((6, -5, -1), (8, 5, 1), conductor=True, name="block")]   # be left
    elif case == "port plane":                             # a port sheet that stands on the edge
        extra = [mesh.Region((5, -2, -3), (5, 2, 0), cells=(0, 2, 1), name="port")]
    elif case == "narrow slot":                            # a second sheet one cell further on
        extra = [mesh.Region((6, -5, 0), (12, 5, 0), conductor=True, edge=True, name="second")]
    else:                                                  # the sheet itself is half a cell wide
        sheet = mesh.Region((4.5, -5, 0), (5, 5, 0), conductor=True, edge=True, name="strip")
    x, _, _ = mesh.grid_lines(lo, hi, [sheet, *extra], max_step=1.0)
    assert np.any(np.abs(x - edge) < 1e-9)
    if case in ("other sheet", "conductor face", "port plane"):
        # the opposite edge of the sheet is free and still gets the rule
        assert not np.any(np.abs(x + 5.0) < 1e-9)
        assert _edge_cell(x, -5.0)[2] == pytest.approx(2 / 3)
    if case == "narrow slot":
        assert np.any(np.abs(x - 6.0) < 1e-9)              # the slot is resolved as drawn
    assert np.diff(x).min() >= 0.5 - 1e-9                  # and nowhere a sliver of a cell


def test_edge_rule_leaves_no_sliver_next_to_an_edge_cell():
    """Lines that come close to an edge cell: one that can be given up goes, one that cannot
    makes the edge keep its own line, and one far enough away changes nothing."""
    sheet = mesh.Region((-5, -5, 0), (5, 5, 0), conductor=True, edge=True, name="sheet")
    for face, firm, rule in ((5.8, False, True), (5.8, True, False), (6.4, True, True),
                             (5 + 2 / 3, True, True)):
        other = mesh.Region((face, -5, -1), (9, 5, 1), step=1.0, conductor=firm, name="other")
        x, _, _ = mesh.grid_lines((-20, -20, -20), (20, 20, 20), [sheet, other], max_step=1.0)
        assert np.any(np.abs(x - 5.0) < 1e-9) != rule
        if rule:
            a, b, at = _edge_cell(x, 5.0)
            assert b - a == pytest.approx(1.0) and at == pytest.approx(1 / 3)
        assert np.any(np.abs(x - face) < 1e-9) == firm
        assert np.diff(x).min() >= 0.5 - 1e-9


def test_edge_rule_with_symmetry_and_faces_given_one_by_one():
    sheet = mesh.Region((-4, -3, 0), (4, 3, 0), conductor=True, edge=True, name="sheet")
    x, y, _ = mesh.grid_lines((-10, -10, -10), (10, 10, 10), [sheet], max_step=1.0,
                              symmetric=(True, False, False))
    np.testing.assert_allclose(x, -x[::-1], atol=1e-12)
    assert _edge_cell(x, 4.0)[2] == pytest.approx(1 / 3)
    assert _edge_cell(x, -4.0)[2] == pytest.approx(2 / 3)
    # one face is an edge, one carries a line, one carries nothing
    part = mesh.Region((-4, -3, 0), (4, 3, 0), conductor=True, name="part",
                       snap=((True, False), True, True),
                       edge=((True, False), (False, True), False))
    x, y, _ = mesh.grid_lines((-10, -10, -10), (10, 10, 10), [part], max_step=1.0)
    assert _edge_cell(x, -4.0)[2] == pytest.approx(2 / 3)  # the low face along x: an edge
    assert not np.any(np.abs(x - 4.0) < 1e-9)              # the high face along x: nothing
    assert -3.0 in y                                       # the low face along y: a line
    assert _edge_cell(y, 3.0)[2] == pytest.approx(1 / 3)   # the high face along y: an edge
    with pytest.raises(mesh.MeshError, match="pair"):
        mesh.Region((0, 0, 0), (1, 1, 1), edge=((True, False, True), True, True))
    with pytest.raises(mesh.MeshError, match="three"):
        mesh.Region((0, 0, 0), (1, 1, 1), snap=(True, False))


def test_an_edge_cell_stays_whole_next_to_finer_cells():
    """The cell that holds an edge is one cell, whatever the grading asks: a line inside it
    would move the edge, since a sheet holds the field points that lie inside it."""
    lines = axis_lines(AxisSpec(0.0, 10.0, 1.0, intervals=[(0.0, 4.0, 0.2)], fixed=[4.0, 5.0],
                                whole=[(4.0, 5.0)]))
    assert 4.0 in lines and 5.0 in lines
    assert not np.any((lines > 4.0 + 1e-9) & (lines < 5.0 - 1e-9))
    assert np.diff(lines)[lines[:-1] < 4.0 - 1e-9].max() <= 0.2 + 1e-9
    # without the mark the grading splits the same cell
    lines = axis_lines(AxisSpec(0.0, 10.0, 1.0, intervals=[(0.0, 4.0, 0.2)], fixed=[4.0, 5.0]))
    assert np.any((lines > 4.0 + 1e-9) & (lines < 5.0 - 1e-9))
    # a sheet whose edge meets a finely meshed region: the edge cell keeps the local step
    sheet = mesh.Region((-5, -5, 0), (5, 5, 0), conductor=True, edge=True, name="sheet")
    fine = mesh.Region((5.9, -5, -1), (9, 5, 1), step=0.25, snap=False, name="fine")
    x, _, _ = mesh.grid_lines((-20, -20, -20), (20, 20, 20), [sheet, fine], max_step=1.0)
    a, b, at = _edge_cell(x, 5.0)
    assert b - a == pytest.approx(1.0) and at == pytest.approx(1 / 3)


def test_the_reach_of_an_edge_and_the_cells_of_a_gap():
    # a third of a square cell, a quarter of the longer side of a cell far from square
    assert mesh.edge_reach(1.0, 1.0) == pytest.approx(0.34, abs=0.001)
    assert mesh.edge_reach(1.0, 0.05) == pytest.approx(0.25, abs=0.001)
    assert mesh.edge_reach(0.05, 1.0) == pytest.approx(0.25, abs=0.001)
    assert mesh.edge_reach(2.0, 6.0) == pytest.approx(2 * mesh.edge_reach(1.0, 3.0))
    # unequal cells on the two sides of the sheet: the side with the higher permittivity counts
    # for more
    assert mesh.normal_cell(1.0, 1.0) == pytest.approx(1.0)
    assert 1.0 < mesh.normal_cell(1.0, 2.0, 10.0, 1.0) < mesh.normal_cell(1.0, 2.0) < 2.0
    # (gap, cells normal to the sheets, cells of the sheets at the edges)
    assert [mesh.gap_cells(*case) for case in (
        (0.4, 0.3, 0.33), (0.4, 0.15, 0.17), (0.4, 0.076, 0.083), (0.4, 0.076, 0.33),
        (0.4, 0.23, 0.125), (1.6, 0.15, 0.17), (12.0, 0.3, 0.33))] == [2, 3, 5, 2, 2, 0, 0]
    for gap, count, normal in ((0.4, 2, 0.3), (0.4, 3, 0.15), (0.4, 5, 0.076), (0.4, 2, 0.076)):
        made, cell, inset = mesh.gap_cell(gap, count, normal)
        assert made == count and count * cell - 2 * inset == pytest.approx(gap)
        assert inset == pytest.approx(mesh.edge_reach(cell, normal))
    # thick cells normal to the sheets leave room for fewer cells across the gap; with two left
    # the edges go as far inside as a sheet can hold them
    assert mesh.gap_cell(0.4, 5, 0.3)[0] == 2
    made, cell, inset = mesh.gap_cell(0.2, 2, 0.3)
    assert inset == pytest.approx(mesh.INSET_MAX * cell) and 2 * cell - 2 * inset == pytest.approx(0.2)
    limit = mesh.gap_normal_limit(0.4, 4)
    assert mesh.gap_cell(0.4, 4, 0.999 * limit)[0] == 4 and mesh.gap_cell(0.4, 4, 1.001 * limit)[0] == 3


def test_the_edges_of_a_gap_are_held_by_the_cells_of_the_gap():
    """Two sheets 0.4 apart with cells of 0.1 across them: the gap is given two cells of 0.3
    that begin 0.1 inside the sheets, and they stay whole between the finer cells."""
    a = mesh.Region((-3, -5, 0), (-0.2, 5, 0), step=0.1, conductor=True, edge=True, name="a")
    b = mesh.Region((0.2, -5, 0), (3, 5, 0), step=0.1, conductor=True, edge=True, name="b")
    gap = mesh.Region((-0.2, -5, 0), (0.2, 5, 0), step=(0.3, np.inf, np.inf), snap=False,
                      edge_cell=(0, 0.3, 0.1), name="gap")
    x, _, _ = mesh.grid_lines((-10, -10, -10), (10, 10, 10), [a, b, gap], max_step=1.0)
    np.testing.assert_allclose(x[(x > -0.31) & (x < 0.31)], [-0.3, 0.0, 0.3], atol=1e-9)
    assert np.diff(x)[(x[:-1] > -2.9) & (x[:-1] < -0.31)].max() <= 0.1 + 1e-9
    # the outer edges of the two sheets keep the one-third rule
    assert _edge_cell(x, 3.0)[2] == pytest.approx(1 / 3)
    # without the cells of the gap the two edge cells of 0.1 leave a cell between them
    x, _, _ = mesh.grid_lines((-10, -10, -10), (10, 10, 10), [a, b], max_step=1.0)
    assert _edge_cell(x, -0.2)[2] == pytest.approx(1 / 3)
    assert _edge_cell(x, 0.2)[2] == pytest.approx(2 / 3)
    assert np.count_nonzero(np.abs(x) < 0.2) == 3
    # a symmetric domain folds the gap onto its upper half
    x, _, _ = mesh.grid_lines((-10, -10, -10), (10, 10, 10), [a, b, gap], max_step=1.0,
                              symmetric=(True, False, False))
    np.testing.assert_allclose(x[(x > -0.31) & (x < 0.31)], [-0.3, 0.0, 0.3], atol=1e-9)


def test_two_edges_that_crowd_each_other_are_reported():
    """The edge of a line above the edge of an opening in its ground plane, 0.3 apart with cells
    of 0.5: neither gets the cell of the one-third rule, and the pair is reported with the cell
    that would hold both."""
    ground = mesh.Region((0.9, -5, 0), (10, 5, 0), conductor=True, edge=True, name="ground")
    line = mesh.Region((-1.2, -5, 0.8), (1.2, 5, 0.8), conductor=True, edge=True, name="line")
    lo, hi = (-10, -10, -10), (20, 10, 10)
    x, _, _ = mesh.grid_lines(lo, hi, [ground, line], max_step=0.5)
    assert np.any(np.abs(x - 0.9) < 1e-9) and np.any(np.abs(x - 1.2) < 1e-9)
    pairs = mesh.crowded_edges(lo, hi, [ground, line], max_step=0.5)
    assert [(c["axis"], c["at"], c["names"]) for c in pairs] == [
        (0, (0.9, 1.2), (["ground"], ["line"]))]
    assert pairs[0]["step"] == pytest.approx(0.5)
    # the cell of the edge of the ground reaches a third of a cell up, that of the edge of the
    # line a third of a cell down, and half a cell has to lie between the two
    assert pairs[0]["room"] == pytest.approx(0.3 / (1 / 3 + 1 / 3 + 1 / 2))
    # ten cells across the line are that small: both edges are held and nothing is reported
    fine = mesh.Region(line.lo, line.hi, cells=(10, 0, 0), conductor=True, edge=True, name="line")
    assert 2.4 / 10 <= pairs[0]["room"]
    x, _, _ = mesh.grid_lines(lo, hi, [ground, fine], max_step=0.5)
    assert not np.any(np.abs(x - 0.9) < 1e-9) and not np.any(np.abs(x - 1.2) < 1e-9)
    assert _edge_cell(x, 0.9)[2] == pytest.approx(2 / 3)
    assert _edge_cell(x, 1.2)[2] == pytest.approx(1 / 3)
    assert mesh.crowded_edges(lo, hi, [ground, fine], max_step=0.5) == []
    # the two edges of a strip narrower than the cells make such a pair as well
    strip = mesh.Region((4.5, -5, 0), (5, 5, 0), conductor=True, edge=True, name="strip")
    pairs = mesh.crowded_edges((-20, -20, -20), (20, 20, 20), [strip], max_step=1.0)
    assert [(c["axis"], c["at"], c["names"]) for c in pairs] == [
        (0, (4.5, 5.0), (["strip"], ["strip"]))]
    assert pairs[0]["room"] == pytest.approx(0.5 * 6 / 7)


@pytest.mark.parametrize("sides, reach", [((+1, -1), 2 / 3), ((-1, +1), 4 / 3), ((-1, -1), 1.0),
                                          ((+1, +1), 1.0)])
def test_the_room_of_two_close_edges_follows_from_the_side_their_conductors_lie_on(sides, reach):
    """Two sheets in different planes end 0.3 apart; each lies above (+1) or below (-1) its
    edge. The largest cell that holds both leaves half a cell between their two cells."""
    def sheet(edge, side, z, name):
        low, high = (edge, 9.0) if side > 0 else (-9.0, edge)
        return mesh.Region((low, -5, z), (high, 5, z), conductor=True, edge=True, name=name)

    sheets = [sheet(0.0, sides[0], 0.0, "a"), sheet(0.3, sides[1], 1.0, "b")]
    lo, hi = (-4, -3, -3), (4, 3, 3)                   # the far ends lie outside: not edges
    pairs = mesh.crowded_edges(lo, hi, sheets, max_step=0.5)
    assert [(c["axis"], c["at"], c["names"]) for c in pairs] == [(0, (0.0, 0.3), (["a"], ["b"]))]
    room = pairs[0]["room"]
    assert room == pytest.approx(0.3 / (reach + 0.5))
    x, _, _ = mesh.grid_lines(lo, hi, sheets, max_step=0.5)
    assert np.any(np.abs(x) < 1e-9) and np.any(np.abs(x - 0.3) < 1e-9)
    # with cells of that size around them, both edges get their cell
    around = mesh.Region((-1, -3, -3), (1, 3, 3), step=0.999 * room, name="around")
    assert mesh.crowded_edges(lo, hi, [*sheets, around], max_step=0.5) == []
    x, _, _ = mesh.grid_lines(lo, hi, [*sheets, around], max_step=0.5)
    assert not np.any(np.abs(x) < 1e-9) and not np.any(np.abs(x - 0.3) < 1e-9)
    # and with cells a little larger they do not
    around = mesh.Region((-1, -3, -3), (1, 3, 3), step=1.05 * room, name="around")
    assert len(mesh.crowded_edges(lo, hi, [*sheets, around], max_step=0.5)) == 1
