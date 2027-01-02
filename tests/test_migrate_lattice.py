# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Periodic cells that are no rectangles, as rectangles that repeat the same way."""

import numpy as np
import pytest
from openem.migrate.lattice import Lattice, area, hull

H = np.sqrt(3) / 2
HEXAGON = [(1, 0), (.5, H), (-.5, H), (-1, 0), (-.5, -H), (.5, -H)]


def over(o, points) -> np.ndarray:
    """Which of the points an object of a description covers, seen from above."""
    p = np.asarray(points)
    if o["shape"] == "cylinder":
        return np.hypot(*(p - o["center"][:2]).T) < o["radius"]
    if o["shape"] == "box":
        return np.all(np.abs(p - o["center"][:2]) < np.array(o["size"][:2]) / 2, axis=1)

    def inside(line):
        a = np.asarray(line, float)
        b, out = np.roll(a, -1, axis=0), np.zeros(len(p), bool)
        for (x0, y0), (x1, y1) in zip(a, b):
            if y0 != y1:
                out ^= ((p[:, 1] < y0) != (p[:, 1] < y1)) & (
                    p[:, 0] < x0 + (p[:, 1] - y0) * (x1 - x0) / (y1 - y0))
        return out
    return inside(o["vertices"]) & ~np.any([inside(h) for h in o.get("holes", [])] or [p[:, 0] > 1e9], axis=0)


@pytest.mark.parametrize("outline, size, turn", [
    (HEXAGON, (3, 2 * H), 0),
    ([(y, x) for x, y in HEXAGON], (2 * H, 3), 30),
    ([(0, 0), (1, 0), (1.5, H), (.5, H)], (1, 2 * H), 0),
    ([(1, 0), (0, 1), (-1, 0), (0, -1)], (2, 2), 45),
    ([(0, 0), (2, 0), (3, 1), (1, 1)], (2, 2), 0)])
def test_the_rectangle_of_a_cell(outline, size, turn):
    cell = Lattice(hull([*outline, (.5, .3)], 1e-9), 1e-9)
    assert cell.high - cell.low == pytest.approx(size) and abs(cell.turn) == pytest.approx(turn)
    assert cell.count == 2 and 2 * cell.area == pytest.approx(np.prod(size))
    assert (cell.low + cell.high) / 2 == pytest.approx(np.mean([np.min(outline, 0), np.max(outline, 0)], 0))
    # the copies fill the rectangle once
    points = np.random.default_rng(1).uniform(cell.low, cell.high, (4000, 2))
    held = sum(over({"shape": "polygon", "vertices": cell.outline + t}, points).astype(int)
               for t in cell.moves)
    assert np.all(held == 1)


@pytest.mark.parametrize("outline, reason", [
    ([(0, 0), (1, 0), (0, 1)], "3 corners"),
    ([(0, 0), (3, 0), (2, 1), (1, 1)], "not the same"),
    (np.array(HEXAGON) @ [[np.cos(.2), np.sin(.2)], [-np.sin(.2), np.cos(.2)]], "does not repeat"),
    ([(0, 0), (1, 0), (1.2, 1), (.2, 1)], "holds 5 cells")])
def test_what_has_no_such_rectangle(outline, reason):
    with pytest.raises(ValueError, match=reason):
        Lattice(hull(outline, 1e-9), 1e-9)


def test_objects_of_a_cell_in_every_cell():
    """Layers go through without a seam, and a post stands in every cell as often as it should."""
    cell = Lattice(hull(HEXAGON, 1e-9), 1e-9)
    hole = [(.4, 0), (0, .4), (-.4, 0), (0, -.4)]
    layer = {"name": "layer", "shape": "polygon", "axis": "z", "range": [0, 1], "material": "glass",
             "vertices": HEXAGON}
    post = {"name": "post", "shape": "cylinder", "axis": "z", "center": [.2, .1, .5], "radius": .45,
            "length": 1, "material": "air"}
    got = cell.spread([layer, {**layer, "holes": [hole]}, post], cell.low, cell.high, 1e-9)
    whole, pierced, *posts = (o for o, _ in got)
    assert whole["shape"] == "box" and whole["size"] == pytest.approx([3, 2 * H, 1])
    assert all(first is post for _, first in got[2:])
    points = np.random.default_rng(1).uniform(cell.low, cell.high, (200_000, 2))
    wide = 2 * cell.area
    assert over(pierced, points).mean() * wide == pytest.approx(wide - 2 * area(hole), rel=2e-3)
    assert sum(over(o, points).mean() for o in posts) * wide == pytest.approx(2 * np.pi * .45**2, rel=1e-2)
    assert np.ptp([pierced["vertices"]], axis=1).min() > 3 * 2 * H - 1e-9
