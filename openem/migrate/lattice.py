# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A periodic cell that is no rectangle, such as a hexagon, as a rectangle that repeats the same way."""

from __future__ import annotations

import numpy as np

from ..spec import bounds

#: So many cells at most in one rectangle. A hexagon or a rhombus along the axes takes two.
MOST_CELLS = 4
#: How far the moves from cell to cell are followed, in cells each way.
REACH = 6


def hull(points, near: float) -> np.ndarray:
    """The corners of the convex outline around points of a plane, counterclockwise. A point closer than
    ``near`` to the line between its neighbours is none."""
    points = sorted({(float(x), float(y)) for x, y in points})

    def half(rows) -> list:
        out = []
        for p in rows:
            while len(out) > 1 and _off(out[-2], p, out[-1]) <= near:
                out.pop()
            out.append(p)
        return out[:-1]

    out = half(points) + half(points[::-1])
    far = [p for i, p in enumerate(out) if np.hypot(*np.subtract(p, out[i - 1])) > near]
    return np.array([p for i, p in enumerate(far) if _off(far[i - 1], far[(i + 1) % len(far)], p) > near])


def _off(a, b, p) -> float:
    """How far ``p`` lies to the right of the way from ``a`` to ``b``."""
    (ux, uy), (vx, vy) = np.subtract(b, a), np.subtract(p, a)
    return float((uy * vx - ux * vy) / max(np.hypot(ux, uy), 1e-300))


def area(outline) -> float:
    x, y = np.asarray(outline).T
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


class Lattice:
    """A plane covered with copies of the cell inside ``outline``, a parallelogram or a hexagon whose opposite
    sides are the same. ``low`` and ``high`` are the corners of the smallest rectangle along the axes that
    repeats with the lattice, around the middle of the cell, ``count`` the number of cells that it holds and
    ``area`` that of one cell. ``moves`` bring the cell to each of its places that reaches into the rectangle,
    the first one to its own, and ``turn`` is the angle in degrees from x to the side closest to it.
    Raises ValueError with the reason where there is no such rectangle."""

    def __init__(self, outline, near: float):
        self.outline = np.asarray(outline, float)
        n = len(self.outline)
        if n not in (4, 6):
            raise ValueError(f"its outline has {n} corners, and the plane is covered with cells of 4 or 6")
        ends = np.roll(self.outline, -1, axis=0)
        way, middle = ends - self.outline, (ends + self.outline) / 2
        if np.abs(way[:n // 2] + way[n // 2:]).max() > near:
            raise ValueError("its opposite sides are not the same")
        first, second = (middle[n // 2:] - middle[:n // 2])[:2]
        angles = np.degrees(np.arctan2(*way[:n // 2].T[::-1]))
        self.turn = float(min((angles + 90) % 180 - 90, key=abs))
        steps = np.arange(-REACH, REACH + 1)
        places = np.array([a * first + b * second for a in steps for b in steps])
        size = []
        for d in (0, 1):
            along = places[(np.abs(places[:, 1 - d]) <= near) & (places[:, d] > near), d]
            if not len(along):
                raise ValueError("it does not repeat along x and y")
            size.append(float(along.min()))
        self.area = area(self.outline)
        self.count = round(size[0] * size[1] / self.area)
        if self.count > MOST_CELLS:
            raise ValueError("the smallest rectangle along x and y that repeats the same way holds "
                             f"{self.count} cells")
        low, high = self.outline.min(axis=0), self.outline.max(axis=0)
        self.low, self.high = (low + high) / 2 - np.array(size) / 2, (low + high) / 2 + np.array(size) / 2
        inside = np.all((low + places < self.high - near) & (high + places > self.low + near), axis=1)
        self.moves = sorted(places[inside].tolist(), key=lambda t: np.hypot(*t))

    def side(self, points, near: float) -> int | None:
        """The number of the side of the cell on which all of these points lie."""
        for i, (a, b) in enumerate(zip(self.outline, np.roll(self.outline, -1, axis=0))):
            if all(abs(_off(a, b, p)) <= near for p in points):
                return i
        return None

    def holds(self, points, near: float) -> bool:
        """Whether all of these points lie in the cell or on its sides."""
        return all(_off(a, b, p) <= near for a, b in zip(self.outline, np.roll(self.outline, -1, axis=0))
                   for p in points)

    def spread(self, objects: list, low, high, near: float) -> list:
        """``(object, the one that it is a copy of)`` for the objects of one cell in every cell that reaches
        into the box from ``low`` to ``high``. One that fills the cell from side to side goes through without
        a seam."""
        out = []
        for o in objects:
            at = [np.array(b, float)[:2] for b in bounds(o)]
            moves = [t for t in self.moves if np.all(at[0] + t < high[:2] - near)
                     and np.all(at[1] + t > low[:2] + near)]
            if o["shape"] == "polygon" and o["axis"] == "z" and abs(
                    area(hull(o["vertices"], near)) / self.area - 1) < 1e-6:
                out.append((self._through(o, moves, low, high), o))
            else:
                out += [(moved(o, t) if any(t) else o, o) for t in moves]
        return out

    def _through(self, o: dict, moves: list, low, high) -> dict:
        """A layer from side to side of the cell as one over the whole rectangle, with its holes in every
        cell. It is drawn on by a rectangle each way, so that no side of it cuts a hole."""
        keep = {k: v for k, v in o.items() if k not in ("shape", "axis", "vertices", "range", "holes")}
        (x0, y0), (x1, y1) = low[:2], high[:2]
        w, h = x1 - x0, y1 - y0
        if not o.get("holes"):
            a, b = o["range"]
            return {**keep, "shape": "box", "center": [(x0 + x1) / 2, (y0 + y1) / 2, (a + b) / 2],
                    "size": [w, h, b - a]}
        return {**o, "vertices": [[x0 - w, y0 - h], [x1 + w, y0 - h], [x1 + w, y1 + h], [x0 - w, y1 + h]],
                "holes": [(np.array(q, float) + t).tolist() for t in moves for q in o["holes"]]}


def moved(o: dict, by) -> dict:
    """An object of a description at another place of the plane across z."""
    by, o = np.array([*by, 0.0]), dict(o)
    if "center" in o:
        o["center"] = (np.array(o["center"], float) + by).tolist()
    if o["shape"] == "mesh":
        o["vertices"] = (np.array(o["vertices"], float) + by).tolist()
    elif o["shape"] == "polygon":
        along = "xyz".index(o["axis"])
        across = np.delete(by, along)
        o["vertices"] = (np.array(o["vertices"], float) + across).tolist()
        o["range"] = [x + float(by[along]) for x in o["range"]]
        if o.get("holes"):
            o["holes"] = [(np.array(h, float) + across).tolist() for h in o["holes"]]
    return o
