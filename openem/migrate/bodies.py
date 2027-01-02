# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Domains and faces of a finished geometry as the objects of an OpenEM description.

A domain becomes the simplest object that has its form: a box, a cylinder along an axis, a sphere, a polygon
with holes, and a closed surface of triangles for the rest. In a description the later object wins where two
overlap, so a domain that holds others is written without its hollows, and what fills them follows
(:class:`Cells`)."""

from __future__ import annotations

import numpy as np

from .solids import Shape

#: Two lengths are the same when they differ by less than this part of the size of the geometry.
SAME = 1e-6
#: Two areas or volumes are the same when they differ by less than this part.
EQUAL = 1e-5
#: A flat shape is a strip when it is so many times as long as wide, along x, y or z.
SLENDER = 4


def points_of(shape: Shape, edges) -> np.ndarray:
    rows = [p for e in edges for p in shape.edges[e]["points"]]
    return np.array(rows, float).reshape(-1, 3)


def depth(o: dict) -> float:
    """The volume of an object given by triangles over its surface."""
    a, b, c = np.moveaxis(np.array(o["vertices"], float)[np.array(o["faces"])], 1, 0)
    return float(abs(np.sum(a * np.cross(b, c))) / 3 / np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())


def extent(shape: Shape, dimension: int, which) -> tuple:
    """The lowest and the highest corner of the box around domains, faces or edges."""
    if dimension == 0:
        at = shape.corners[list(which)]
    else:
        faces = [shape.faces[k] for i in which for k in shape.domains[i]["faces"]] if dimension == 3 else [
            shape.faces[k] for k in which] if dimension == 2 else []
        edges = {e for f in faces for e in f["edges"]} if dimension > 1 else set(which)
        at = points_of(shape, edges)
        at = np.concatenate([at, *(f["triangles"].reshape(-1, 3) for f in faces if "triangles" in f)])
    return at.min(axis=0), at.max(axis=0)


def loops(shape: Shape, faces) -> list:
    """The outlines of a group of faces, each as the list of its points: what one face of the group has
    alone."""
    count, owner = {}, {}
    for k in faces:
        for e in shape.faces[k]["edges"]:
            count[e] = count.get(e, 0) + 1
            owner[e] = k
    edges = [e for e, n in count.items() if n == 1]
    at, near = {}, {}
    for e in edges:
        pts = np.array(shape.edges[e]["points"], float)
        ends = [_corner(shape, e, p) for p in (pts[0], pts[-1])]
        at[e] = (ends, pts)
        for c in ends:
            near.setdefault(c, []).append(e)
    found, used = [], set()
    for first in edges:
        if first in used:
            continue
        used.add(first)
        (start, here), pts = at[first]
        chain = [pts]
        last = first
        while here != start:
            ahead = [e for e in near[here] if e not in used]
            if not ahead:
                raise ValueError("the outline of a face is open")
            # where two outlines touch in a corner, the walk stays with its face
            last = next((e for e in ahead if owner[e] == owner[last]), ahead[0])
            used.add(last)
            (a, b), pts = at[last]
            chain.append(pts if a == here else pts[::-1])
            here = b if a == here else a
        found.append(np.concatenate([c[:-1] for c in chain]))
    return found


def _corner(shape: Shape, e: int, p) -> int:
    of = shape.edges[e]["corners"]
    if len(of) == 1:
        return of[0]
    return min(of, key=lambda c: float(np.linalg.norm(shape.corners[c] - p)))


def area(uv) -> float:
    u, v = np.asarray(uv, float).T
    return 0.5 * float(u @ np.roll(v, -1) - v @ np.roll(u, -1))


def straight(uv) -> np.ndarray:
    """An outline without the points that lie on the line between their neighbours."""
    uv = np.asarray(uv, float)
    before, after = uv - np.roll(uv, 1, axis=0), np.roll(uv, -1, axis=0) - uv
    off = np.abs(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0])
    return uv[off > 1e-6 * np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)]


def narrowest(uv, near: float) -> float:
    """The least width of a flat shape: between two of its edges along one of the axes, or for a round or slanted
    one its area over half of its rim, which is the width of a long strip and the radius of a disc."""
    uv = straight(uv)
    to = np.roll(uv, -1, axis=0)
    out = 2 * abs(area(uv)) / np.linalg.norm(to - uv, axis=1).sum()
    for d in (0, 1):
        at = np.unique(uv[np.abs(to - uv)[:, d] <= near, d])
        apart = np.diff(at)
        out = min([out, *apart[apart > near]])
    return float(out)


def shortest(uv, axis: int) -> float:
    """The shortest way through a flat shape along one of its two axes, for a shape with sides along them."""
    a, b = np.asarray(uv, float), np.roll(uv, -1, axis=0)
    at, out = np.unique(a[:, 1 - axis]), np.inf
    for y in (at[1:] + at[:-1]) / 2:                         # the sides it crosses, two by two
        x = np.sort(a[(a[:, 1 - axis] < y) != (b[:, 1 - axis] < y), axis])
        out = min([out, *(x[1::2] - x[::2])])
    return float(out)


def strip(uv, near: float) -> float:
    """The least width of a flat shape between two sides of it along an axis that have only the shape between
    them and run beside each other for :data:`SLENDER` times as long as they are apart. inf where there are none."""
    uv = straight(uv)
    to, out = np.roll(uv, -1, axis=0) - uv, np.inf
    for d in (0, 1):
        on = np.abs(to[:, d]) <= near
        at, ends = uv[on, d], np.sort(np.stack([uv[on, 1 - d], (uv + to)[on, 1 - d]]), axis=0)
        first = to[on, 1 - d] * area(uv) * (2 * d - 1) > 0       # the shape goes on from it to higher places
        for i in np.nonzero(first)[0]:
            apart = at - at[i]
            beside = np.minimum(ends[1], ends[1, i]) - np.maximum(ends[0], ends[0, i])
            out = min([out, *apart[~first & (apart > near) & (beside > SLENDER * apart)]])
    return float(out)


def slender(outlines: list, near: float) -> float:
    """The width of a flat strip with round or slanted sides, or of a slot in the shape if that is narrower: the
    area over half of the rim. inf where every side runs along an axis, and for a shape or a hole that is not
    :data:`SLENDER` times as long as wide, such as a disc or the hole around a pin."""
    parts = [np.asarray(uv, float) for uv in outlines]
    sides = [np.roll(uv, -1, axis=0) - uv for uv in map(straight, parts)]
    if all(np.all(np.abs(to).min(axis=1) <= near) for to in sides):
        return np.inf
    areas, rims = [abs(area(uv)) for uv in parts], [np.linalg.norm(to, axis=1).sum() for to in sides]
    widths = [2 * (areas[0] - sum(areas[1:])) / sum(rims), *(2 * a / r for a, r in zip(areas[1:], rims[1:]))]
    return float(min((w for w, uv in zip(widths, parts) if SLENDER * w < np.ptp(uv, axis=0).max()), default=np.inf))


def neat(x: float, near: float) -> float:
    """The number with the fewest digits within ``near`` of ``x``: 0.5 for 0.4999999998."""
    if abs(x) <= near:
        return 0.0
    for digits in range(1, 16):
        y = float(f"{x:.{digits}g}")
        if abs(y - x) <= near:
            return y
    return float(x)


def circle(uv, near) -> tuple | None:
    """Middle and radius when an outline of curved parts is a whole circle."""
    uv = np.asarray(uv, float)
    if len(uv) < 24:
        return None
    a = np.column_stack([2 * uv, np.ones(len(uv))])
    (x, y, c), *_ = np.linalg.lstsq(a, (uv**2).sum(axis=1), rcond=None)
    r = float(np.sqrt(max(c + x * x + y * y, 0.0)))
    off = np.abs(np.linalg.norm(uv - [x, y], axis=1) - r).max()
    steps = np.linalg.norm(np.roll(uv, -1, axis=0) - uv, axis=1)
    if off > near or steps.max() > 0.2 * r:
        return None
    return (neat(float(x), near / 10), neat(float(y), near / 10)), neat(r, near / 10)


def _others(axis: int) -> list:
    return [a for a in range(3) if a != axis]


def prism(outlines: list, axis: int, low: float, high: float, near: float) -> dict:
    """The object with these outlines (the first around, the others holes) between two heights; equal heights
    make a sheet."""
    across = _others(axis)
    uv = [np.asarray(o, float)[:, across] for o in outlines]
    middle = (low + high) / 2
    if len(uv) == 1:
        round_ = circle(uv[0], near)
        if round_:
            center = [0.0, 0.0, 0.0]
            center[axis], (center[across[0]], center[across[1]]) = middle, round_[0]
            return {"shape": "cylinder", "center": center, "radius": round_[1], "length": high - low,
                    "axis": "xyz"[axis]}
        lo, hi = uv[0].min(axis=0), uv[0].max(axis=0)
        if abs(abs(area(uv[0])) - np.prod(hi - lo)) <= EQUAL * np.prod(hi - lo):
            center, size = [0.0] * 3, [0.0] * 3
            center[axis], size[axis] = middle, high - low
            for a, l, h in zip(across, lo, hi):
                center[a], size[a] = (l + h) / 2, h - l
            return {"shape": "box", "center": center, "size": size}
    out = {"shape": "polygon", "axis": "xyz"[axis], "range": [low, high],
           "vertices": straight(uv[0]).tolist()}
    if len(uv) > 1:
        out["holes"] = [straight(h).tolist() for h in uv[1:]]
    return out


def flat_axis(low, high, near) -> int | None:
    """The axis across something flat; None when it has an extent along all three."""
    thin = [a for a in range(3) if high[a] - low[a] <= near]
    return thin[0] if len(thin) == 1 else None


def clusters(shape: Shape, faces) -> list:
    """Groups of faces that hang together by their edges."""
    return _groups({k: shape.faces[k]["edges"] for k in faces})


def _groups(rows: dict) -> list:
    """Sets of keys whose lists share an entry, directly or by way of others."""
    at, out, seen = {}, [], set()
    for k, parts in rows.items():
        for p in parts:
            at.setdefault(p, []).append(k)
    for first in rows:
        if first in seen:
            continue
        group, todo = set(), [first]
        seen.add(first)
        while todo:
            k = todo.pop()
            group.add(k)
            for p in rows[k]:
                for other in at[p]:
                    if other not in seen:
                        seen.add(other)
                        todo.append(other)
        out.append(group)
    return out


def sheets(shape: Shape, faces, axis: int, near: float, thick: float = 0.0) -> list:
    """Flat faces across an axis as sheets, or as plates of a thickness with the faces in their middle: one
    for each part that hangs together."""
    out = []
    for group in clusters(shape, faces):
        rows = sorted(loops(shape, group), key=lambda p: -abs(area(p[:, _others(axis)])))
        height = float(np.mean([p[:, axis].mean() for p in rows]))
        out.append(prism(rows, axis, height - thick / 2, height + thick / 2, near))
    return out


def ribbon(line, thick: float) -> np.ndarray:
    """The outline of a line of points in a plane that gets a thickness, one half of it on each side."""
    along = np.diff(line, axis=0)
    along /= np.linalg.norm(along, axis=1)[:, None]
    along = np.concatenate([along[:1], along, along[-1:]])
    both = along[1:] + along[:-1]                            # at a corner the way between its two sides, and
    both *= 2 / (both**2).sum(axis=1)[:, None]               # as much longer as the corner is farther away
    out = thick / 2 * np.column_stack([-both[:, 1], both[:, 0]])
    return np.concatenate([line + out, (line - out)[::-1]])


def _one_way(rows) -> tuple:
    """Triangles turned so that neighbours agree on what is above, in parts that hang together: ``(rows, part
    of each row)``. Three triangles on one side do not hang together there."""
    sides = {}
    for n, row in enumerate(rows):
        for u, v in zip(row, (*row[1:], row[0])):
            sides.setdefault((min(u, v), max(u, v)), []).append(n)
    rows, part = [list(r) for r in rows], [None] * len(rows)
    for first in range(len(rows)):
        if part[first] is not None:
            continue
        part[first], todo = first, [first]
        while todo:
            n = todo.pop()
            for u, v in zip(rows[n], (*rows[n][1:], rows[n][0])):
                pair = sides[min(u, v), max(u, v)]
                if len(pair) != 2:
                    continue
                m = pair[0] if pair[1] == n else pair[1]
                if part[m] is None:
                    if any((a, b) == (u, v) for a, b in zip(rows[m], (*rows[m][1:], rows[m][0]))):
                        rows[m] = rows[m][::-1]
                    part[m] = first
                    todo.append(m)
    return rows, part


def _joined(shape: Shape, faces) -> tuple:
    """The triangles of faces over one list of points: ``(points, rows, part of each row)``, those of a part
    turned the same way. The faces need their triangles."""
    corners = np.round(np.concatenate([shape.faces[k]["triangles"].reshape(-1, 3) for k in faces]), 9) + 0.0
    points, first, rows = np.unique(corners, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)                                # in the order in which they come
    place = np.empty(len(order), int)
    place[order] = np.arange(len(order))
    rows = place[rows.ravel()].reshape(-1, 3)
    whole = (rows[:, 0] != rows[:, 1]) & (rows[:, 1] != rows[:, 2]) & (rows[:, 2] != rows[:, 0])
    return points[order], *_one_way(rows[whole].tolist())


def shells(shape: Shape, faces, middle, thick: float, inward: bool) -> list:
    """Curved or slanted faces without a thickness as bodies: their triangles, and the same once more at a
    distance ``thick``, on the side of the point ``middle`` or on the other one. Each comes with its slant:
    how many cells of a grid its thickness has to hold so that the steps of the grid leave no hole in it."""
    points, rows, part = _joined(shape, faces)
    return [_thickened(points, np.array([r for r, q in zip(rows, part) if q == which]), middle, thick, inward)
            for which in dict.fromkeys(part)]


def _thickened(points, rows, middle, thick, inward) -> tuple:
    used, rows = np.unique(rows, return_inverse=True)
    points, rows = points[used], rows.reshape(-1, 3)
    a, b, c = (points[rows[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a)                          # as long as the area is large
    if (((a - middle) * normal).sum() < 0) != inward:
        rows, normal = rows[:, ::-1], -normal
    lean = np.zeros_like(points)
    for i in range(3):
        np.add.at(lean, rows[:, i], normal)
    lean /= np.maximum(np.linalg.norm(lean, axis=1), 1e-300)[:, None]
    normal = normal / np.maximum(np.linalg.norm(normal, axis=1), 1e-300)[:, None]
    # less where faces meet at an angle: go further there
    along = np.ones(len(points))
    for i in range(3):
        np.minimum.at(along, rows[:, i], (lean[rows[:, i]] * normal).sum(axis=1))
    lean /= np.maximum(along, 0.5)[:, None]
    n, sides = len(points), {(u, v) for r in rows.tolist() for u, v in zip(r, (*r[1:], r[0]))}
    rim = [(u, v) for u, v in sides if (v, u) not in sides]
    return {"shape": "mesh", "vertices": np.concatenate([points, points + thick * lean]).tolist(),
            "faces": [*rows[:, ::-1].tolist(), *(rows + n).tolist(),
                      *([u, v, v + n] for u, v in rim), *([u, v + n, u + n] for u, v in rim)]
            }, float(np.abs(normal).sum(axis=1).max())


class Levels:
    """The coordinates at which a geometry has corners. Points that miss one by the arithmetic are put on it,
    so that faces that touch in the drawing have the very same coordinate in the description."""

    def __init__(self, points, near: float):
        self.near, self.at = near, []
        for v in np.asarray(points, float).T:
            v = np.sort(v)
            groups = np.split(v, np.nonzero(np.diff(v) > near)[0] + 1)
            self.at.append(np.array([neat(float(g.mean()), near) for g in groups]))

    def __call__(self, points) -> list:
        out = np.array(points, float).reshape(-1, 3)
        for axis, at in enumerate(self.at):
            i = np.clip(np.searchsorted(at, out[:, axis]), 1, len(at) - 1) if len(at) > 1 else np.zeros(
                len(out), int)
            if len(at) > 1:
                i -= np.abs(at[i - 1] - out[:, axis]) < np.abs(at[i] - out[:, axis])
            out[:, axis] = np.where(np.abs(at[i] - out[:, axis]) <= self.near, at[i], out[:, axis])
        return out.tolist()

    def put(self, shape: Shape) -> None:
        """Move the corners, the edges and the triangles of a shape onto the levels."""
        shape.corners = np.array(self(shape.corners))
        for e in shape.edges:
            e["points"] = self(e["points"])
        for f in shape.faces:
            if "triangles" in f:
                f["triangles"] = np.reshape(self(f["triangles"]), (-1, 3, 3))


class Cells:
    """The domains of a geometry and what the box around them holds beside them, as one list of cells that
    fills the box. ``near[face]`` are the cells on the sides of a face."""

    def __init__(self, shape: Shape, rest: Shape | None = None):
        self.shape, self.own = shape, len(shape.domains)
        if rest is not None and rest.domains:
            self._add(rest)
        self.near = shape.sides()
        low, high = extent(shape, 3, range(len(shape.domains)))
        self.size = float((high - low).max())
        self.tol = SAME * self.size

    def _add(self, rest: Shape) -> None:
        """Take the bodies of ``rest`` over. Its faces that lie on faces of the first geometry are the same
        faces."""
        shape = self.shape
        size = float(np.ptp(np.concatenate([shape.corners, rest.corners]), axis=0).max())
        near = 1e-5 * size
        offset = len(shape.corners)
        corner = []
        for p in rest.corners:
            d = np.linalg.norm(shape.corners[:offset] - p, axis=1)
            corner.append(int(d.argmin()) if d.min() < near else None)
        fresh = [p for p, c in zip(rest.corners, corner) if c is None]
        count = iter(range(offset, offset + len(fresh)))
        corner = [next(count) if c is None else c for c in corner]
        shape.corners = np.concatenate([shape.corners, np.array(fresh).reshape(-1, 3)])
        maps = {0: corner}
        for dim, below in ((1, "corners"), (2, "edges"), (3, "faces")):
            have = shape.of(dim)
            known = np.array([r["center"] for r in have]).reshape(-1, 3)
            sizes = np.array([r["measure"] for r in have])
            old, place = len(have), []
            for row in rest.of(dim):
                row = dict(row)
                row["corners"] = sorted({corner[c] for c in row["corners"]})
                if dim > 1:
                    row[below] = sorted({maps[dim - 1][i] for i in row[below]})
                same = None
                if dim < 3 and old:
                    d = np.linalg.norm(known - row["center"], axis=1) + np.abs(
                        sizes - row["measure"]
                    ) / size ** (dim - 1)
                    same = int(d.argmin()) if d.min() < 10 * near else None
                if same is None:
                    place.append(len(have))
                    have.append(row)
                else:
                    place.append(same)
            maps[dim] = place

    def box(self, i: int) -> tuple:
        return extent(self.shape, 3, [i])

    def reached(self, start, without) -> set:
        """The cells that hang together with ``start`` when those of ``without`` are taken away."""
        found, todo = set(start) - set(without), list(set(start) - set(without))
        while todo:
            for k in self.shape.domains[todo.pop()]["faces"]:
                for j in self.near[k]:
                    if j not in found and j not in without:
                        found.add(j)
                        todo.append(j)
        return found

    def volume(self, cells) -> float:
        return sum(self.shape.domains[i]["measure"] for i in cells)

    def body(self, i: int) -> tuple:
        """``(object, held)``: the object for cell ``i``, and the cells inside it that the object covers as
        well and that have to follow it. The object is None when only a surface of triangles has the form."""
        shape, near = self.shape, self.tol
        if "object" in shape.domains[i]:
            return dict(shape.domains[i]["object"]), set(shape.domains[i]["covers"])
        skins = sorted(_groups({k: shape.faces[k]["edges"] for k in shape.domains[i]["faces"]}),
                       key=lambda g: -float(np.prod(np.subtract(*extent(shape, 2, g)[::-1]) + near)))
        outer, held = skins[0], set()
        for inner in skins[1:]:
            held |= self.reached({j for k in inner for j in self.near[k]}, {i})
        low, high = extent(shape, 2, outer)
        whole = self.volume([i, *held])
        size = high - low
        if abs(whole - np.prod(size)) <= EQUAL * np.prod(size):
            return {"shape": "box", "center": ((low + high) / 2).tolist(), "size": size.tolist()}, held
        beside = self._cut_out(i, held, low, high)           # a box that bodies on its faces take a part of
        if beside and abs(whole + self.volume(beside) - np.prod(size)) <= EQUAL * np.prod(size):
            middle = (low + high) / 2
            return {"shape": "box", "center": middle.tolist(), "size": size.tolist()}, held | beside
        r = float(size.mean() / 2)
        if np.ptp(size) < near and abs(whole - 4 / 3 * np.pi * r**3) <= EQUAL * whole:
            middle = (low + high) / 2
            far = np.linalg.norm(
                points_of(shape, {e for k in outer for e in shape.faces[k]["edges"]}) - middle, axis=1
            )
            if np.abs(far - r).max() < near:
                return {"shape": "sphere", "center": middle.tolist(), "radius": r}, held
        for axis in (2, 1, 0):
            found = self._prism(i, outer, held, axis, low[axis], high[axis], whole)
            if found:
                return found
        return None, set()

    def _cut_out(self, i, held, low, high) -> set:
        """The other cells inside a box whose own boxes are smaller, so that they can be drawn after it."""
        found = set()
        for j in range(len(self.shape.domains)):
            if j != i and j not in held:
                lo, hi = self.box(j)
                if np.all(lo >= low - self.tol) and np.all(hi <= high + self.tol) and np.prod(hi - lo) < (
                        1 - EQUAL) * np.prod(high - low):
                    found.add(j)
        return found

    def _prism(self, i, outer, held, axis, low, high, whole) -> tuple | None:
        shape, near, ends = self.shape, self.tol, {0: [], 1: []}
        for k in outer:
            lo, hi = extent(shape, 2, [k])
            if hi[axis] - lo[axis] <= near:
                side = 0 if abs(lo[axis] - low) <= near else 1 if abs(hi[axis] - high) <= near else None
                if side is None:
                    return None
                ends[side].append(k)
            elif abs(lo[axis] - low) > near or abs(hi[axis] - high) > near:
                if not self._side(k, axis, low, high):
                    return None
        # a file may have a curved edge as a spline that is only close to it, so the sides have that much room
        sides = sum(shape.faces[k]["measure"] for k in outer if k not in ends[0] + ends[1])
        for side in (0, 1):
            total = sum(shape.faces[k]["measure"] for k in ends[side]) * (high - low)
            if abs(total - whole) > EQUAL * whole + near * sides:
                return None
        if len(clusters(shape, ends[0])) != 1:
            return None
        across = _others(axis)
        rows = sorted(loops(shape, ends[0]), key=lambda p: -abs(area(p[:, across])))
        kept, more = [rows[0]], set()
        for hole in rows[1:]:
            lo, hi = hole.min(axis=0), hole.max(axis=0)
            lo[axis], hi[axis] = low, high
            fits = {j for j in range(len(shape.domains)) if j != i and j not in held
                    and np.all(self.box(j)[0] >= lo - near) and np.all(self.box(j)[1] <= hi + near)}
            full = abs(area(hole[:, across])) * (high - low)
            # the outline is a polygon inside the round hole, so a little of the contents may stand out of it
            if fits and abs(self.volume(fits) - full) <= 1e-3 * full:
                more |= fits
            else:
                kept.append(hole)
        return prism(kept, axis, low, high, near), held | more

    def _side(self, k: int, axis: int, low: float, high: float) -> bool:
        """Whether a face that does not reach from end to end still is a part of an upright side: another face
        continues it, or the cell was cut there."""
        lines = [np.array(self.shape.edges[e]["points"], float) for e in self.shape.faces[k]["edges"]]
        level = [p for p in lines if np.ptp(p[:, axis]) <= self.tol]
        upright = [p for p in lines if np.ptp(np.delete(p, axis, axis=1), axis=0).max() <= self.tol]
        return len(level) + len(upright) == len(lines)

    def mesh(self, i: int) -> dict:
        """A cell as a closed surface of triangles, hollows and all. Its faces need their triangles."""
        points, rows, part = _joined(self.shape, self.shape.domains[i]["faces"])
        rows, part = np.array(rows), np.array(part)
        a, b, c = (points[rows[:, n]] - points.mean(0) for n in range(3))
        size = (a * np.cross(b, c)).sum(1)                   # six times the volume below each triangle
        sizes = {which: size[part == which].sum() for which in dict.fromkeys(part.tolist())}
        outside = max(sizes, key=lambda which: abs(sizes[which]))
        for which, v in sizes.items():                       # seen from outside, and a hollow from its inside
            if (v > 0) != (which == outside):
                rows[part == which] = rows[part == which][:, ::-1]
        return {"shape": "mesh", "vertices": points.tolist(), "faces": rows.tolist()}
