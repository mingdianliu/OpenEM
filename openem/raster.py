# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Volume fractions of shapes inside the averaging volume of a field component.

**The averaging volume.** A field component of the Yee grid lives on an edge of a cell. Its
permittivity is the average over the *bipyramid* around that edge: the two apexes are the two ends
of the edge, and the base is the rectangle whose corners are the centres of the four cells that
share the edge. The bipyramids of all edges fill space without overlap, each cell contributing a
third of its volume to each of the three directions. This is the volume the reference solver's
subpixel averaging uses, measured from its output: a box face normal to the edge fills the volume
as ``4 t^3`` and a face parallel to it as ``3 t^2 - 2 t^3``, which are the two cross-section
profiles of this bipyramid and of no cuboid.

In coordinates: let ``a`` be the axis of the edge and ``u``, ``v`` the other two. With ``s`` in
``[0, 1]`` running from an apex (``s = 0``) to the base (``s = 1``) on either side, the slice at
``s`` is the rectangle ``[cu - mu s, cu + pu s] x [cv - mv s, cv + pv s]``, where ``mu``, ``pu``,
``mv``, ``pv`` are the half sizes of the neighbouring cells. Every routine below integrates the
area of ``shape x slice`` over ``s``.

**The plain cell** (``Volumes.cell``) is the whole box around the edge: the same base all along it. The
boxes of one direction fill space by themselves, so the shares of a body along a row of cells add up
to its width wherever it lies on the grid. Those of the bipyramids do not: a wall is moved by up to 0.1
cells, back and forth with its position in the cell.

- A box is integrated exactly: the area is piecewise quadratic in ``s``, with known breakpoints.
- A sphere, a cylinder along a coordinate axis and an extruded polygon are integrated by
  Gauss-Legendre quadrature over slices whose area is exact (a disc or a polygon cut by a
  rectangle has a closed form).
- A half space with an arbitrary normal is exact as well (four tetrahedra cut by a plane); it
  also serves the volumes that a single straight edge of a polygon crosses.
- An extruded polygon with slanted walls (:class:`Walls`) is treated in the same way: its walls
  are planes, and the area of a slice through it has a closed form too.
- Any other shape is sampled through its ``inside`` function.

Pure numpy; lengths are in whatever unit the caller uses, consistently.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Volumes", "Walls", "box_fraction", "cylinder_fraction", "disc_rect_area",
           "halfspace_fraction", "polygon_chord", "polygon_contains", "polygon_crossings",
           "polygon_edge_normal", "polygon_edges_through", "polygon_rect_area",
           "polyslab_fraction", "sampled_fraction", "sample_points", "slanted_fraction",
           "sphere_fraction", "transverse"]


def transverse(axis: int) -> tuple[int, int]:
    """The two axes other than ``axis``, in increasing order."""
    return tuple(d for d in range(3) if d != axis)


@dataclass
class Volumes:
    """The averaging volumes of ``n`` field components along one axis.

    Attributes:
        axis: The axis ``a`` of the edges.
        center: ``(n, 3)`` positions of the components (the edge midpoints), in x, y, z order.
        half_a: ``(n,)`` half length of each edge.
        minus, plus: ``(n, 2)`` half sizes of the base towards the low and the high side of the
            two transverse axes (in the order of :func:`transverse`).
        low_a: ``(n,)`` the distance from the base to the apex on the low side, where that is not
            ``half_a``: the edges of the dual grid, along which H lies, go from the middle of one
            cell to the middle of the next, and their base is the grid line in between.
        cell: the volume is the whole box around the edge instead of the bipyramid.
    """

    axis: int
    center: np.ndarray
    half_a: np.ndarray
    minus: np.ndarray
    plus: np.ndarray
    low_a: np.ndarray | None = None
    cell: bool = False

    @property
    def n(self) -> int:
        return int(self.half_a.size)

    @property
    def volume(self) -> np.ndarray:
        w = self.minus + self.plus
        length = 2.0 * self.half_a if self.low_a is None else self.low_a + self.half_a
        return length * w[:, 0] * w[:, 1] / (1.0 if self.cell else 3.0)

    def take(self, idx) -> "Volumes":
        return Volumes(self.axis, self.center[idx], self.half_a[idx], self.minus[idx],
                       self.plus[idx], None if self.low_a is None else self.low_a[idx], self.cell)

    def height(self, side: float) -> np.ndarray:
        """The distance from the base to the apex on the low (``side < 0``) or the high side."""
        return self.half_a if side > 0 or self.low_a is None else self.low_a

    def weight(self, side: float):
        """The share of one side in the volume, in units of a half."""
        if self.low_a is None:
            return 1.0
        return 2.0 * self.height(side) / (self.low_a + self.half_a)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """``(lo, hi)``, each ``(n, 3)``: the bounding box of every volume."""
        lo = self.center.copy()
        hi = self.center.copy()
        u, v = transverse(self.axis)
        lo[:, self.axis] -= self.height(-1.0)
        hi[:, self.axis] += self.half_a
        lo[:, u] -= self.minus[:, 0]
        hi[:, u] += self.plus[:, 0]
        lo[:, v] -= self.minus[:, 1]
        hi[:, v] += self.plus[:, 1]
        return lo, hi


def _overlap(c, m, p, s, lo, hi):
    """Length of ``[c - m s, c + p s]`` inside ``[lo, hi]``."""
    return np.maximum(0.0, np.minimum(c + p * s, hi) - np.maximum(c - m * s, lo))


def _axial_window(vol: Volumes, side: float, lo_a, hi_a) -> tuple[np.ndarray, np.ndarray]:
    """The range of ``s`` on one side of the base for which the slice lies inside ``[lo_a, hi_a]``
    along the edge. The slice at ``s`` sits at ``ca + side * ha * (1 - s)``."""
    ca, high = vol.center[:, vol.axis], vol.height(side)
    if vol.low_a is not None:                     # a side without a height has no slice
        high = np.where(high > 0, high, np.nan)
    with np.errstate(invalid="ignore"):
        if side > 0:
            s1 = 1.0 - (hi_a - ca) / high
            s2 = 1.0 - (lo_a - ca) / high
        else:
            s1 = 1.0 - (ca - lo_a) / high
            s2 = 1.0 - (ca - hi_a) / high
    if vol.low_a is not None:
        s1, s2 = np.nan_to_num(s1, nan=0.0), np.nan_to_num(s2, nan=0.0)
    return (np.broadcast_to(np.clip(s1, 0.0, 1.0), (vol.n,)),
            np.broadcast_to(np.clip(s2, 0.0, 1.0), (vol.n,)))


def box_fraction(vol: Volumes, lo, hi) -> np.ndarray:
    """Fraction of each averaging volume inside the box ``[lo, hi]``. Exact up to rounding.

    ``lo`` and ``hi`` are three numbers each, or ``(n, 3)`` arrays with one box per volume;
    infinite bounds are allowed, and a box with ``lo >= hi`` on some axis is empty.
    """
    lo = np.atleast_2d(np.asarray(lo, dtype=np.float64))
    hi = np.atleast_2d(np.asarray(hi, dtype=np.float64))
    if vol.cell:
        lo_b, hi_b = vol.bounds()
        held = np.maximum(0.0, np.minimum(hi_b, hi) - np.maximum(lo_b, lo))
        return np.prod(held / (hi_b - lo_b), axis=1)
    a = vol.axis
    u, v = transverse(a)
    n = vol.n
    cu, cv = vol.center[:, u], vol.center[:, v]
    mu, pu = vol.minus[:, 0], vol.plus[:, 0]
    mv, pv = vol.minus[:, 1], vol.plus[:, 1]
    lo_u, hi_u, lo_v, hi_v = lo[:, u], hi[:, u], lo[:, v], hi[:, v]
    with np.errstate(divide="ignore", invalid="ignore"):
        cuts = [(hi_u - cu) / pu, (cu - lo_u) / mu, (cu - hi_u) / mu, (lo_u - cu) / pu,
                (hi_v - cv) / pv, (cv - lo_v) / mv, (cv - hi_v) / mv, (lo_v - cv) / pv]
    cuts = [np.broadcast_to(np.clip(np.nan_to_num(c, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0),
                            (n,)) for c in cuts]
    total = np.zeros(n)
    for side in (-1.0, 1.0):
        s1, s2 = _axial_window(vol, side, lo[:, a], hi[:, a])
        t = np.sort(np.stack(cuts + [s1, s2, np.zeros(n), np.ones(n)], axis=1), axis=1)
        left, right = t[:, :-1], t[:, 1:]
        mid = 0.5 * (left + right)
        inside = (mid > s1[:, None]) & (mid < s2[:, None])

        def area(s):
            return (_overlap(cu[:, None], mu[:, None], pu[:, None], s, lo_u[:, None],
                             hi_u[:, None])
                    * _overlap(cv[:, None], mv[:, None], pv[:, None], s, lo_v[:, None],
                               hi_v[:, None]))

        # the area is piecewise quadratic in s between the breakpoints: Simpson is exact
        simpson = (right - left) / 6.0 * (area(left) + 4.0 * area(mid) + area(right))
        total += vol.weight(side) * np.sum(np.where(inside, simpson, 0.0), axis=1)
    return np.clip(total * 3.0 / (2.0 * (mu + pu) * (mv + pv)), 0.0, 1.0)


def _quarter(x, y, r):
    """Area of the disc of radius ``r`` about the origin inside ``[0, x] x [0, y]``, for
    ``0 <= x, y <= r``."""
    xc = np.sqrt(np.maximum(r * r - y * y, 0.0))            # where the arc comes down to height y

    def prim(t):                                             # antiderivative of sqrt(r^2 - t^2)
        ratio = np.divide(t, r, out=np.zeros_like(t), where=r > 0)
        return 0.5 * (t * np.sqrt(np.maximum(r * r - t * t, 0.0))
                      + r * r * np.arcsin(np.clip(ratio, -1.0, 1.0)))

    return np.where(x <= xc, x * y, xc * y + prim(x) - prim(xc))


def disc_rect_area(cy, cz, r, y1, y2, z1, z2):
    """Area of the disc of radius ``r`` about ``(cy, cz)`` inside ``[y1, y2] x [z1, z2]``.
    Exact; all arguments broadcast."""
    cy, cz, r, y1, y2, z1, z2 = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64)
                                                       for v in (cy, cz, r, y1, y2, z1, z2)))
    r = np.maximum(r, 0.0)

    def signed(y, z):
        ay, az = np.minimum(np.abs(y), r), np.minimum(np.abs(z), r)
        return np.sign(y) * np.sign(z) * _quarter(ay, az, r)

    ya, yb, za, zb = y1 - cy, y2 - cy, z1 - cz, z2 - cz
    out = signed(yb, zb) - signed(ya, zb) - signed(yb, za) + signed(ya, za)
    return np.where((yb > ya) & (zb > za), np.maximum(out, 0.0), 0.0)


_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(16)


def _slices(vol: Volumes, side: float, s1, s2):
    """Quadrature slices of one side between ``s1`` and ``s2``: ``(s, weight, a-coordinate,
    u-lo, u-hi, v-lo, v-hi)``, each ``(n, q)``."""
    a = vol.axis
    u, v = transverse(a)
    half = 0.5 * (s2 - s1)[:, None]
    s = 0.5 * (s2 + s1)[:, None] + half * _GL_NODES[None, :]
    w = half * _GL_WEIGHTS[None, :]
    xa = vol.center[:, a][:, None] + side * vol.height(side)[:, None] * (1.0 - s)
    cu, cv = vol.center[:, u][:, None], vol.center[:, v][:, None]
    size = np.ones_like(s) if vol.cell else s
    return (s, w, xa, cu - vol.minus[:, 0][:, None] * size, cu + vol.plus[:, 0][:, None] * size,
            cv - vol.minus[:, 1][:, None] * size, cv + vol.plus[:, 1][:, None] * size)


def _normalize(total: np.ndarray, vol: Volumes) -> np.ndarray:
    w = vol.minus + vol.plus
    return np.clip(total * (1.0 if vol.cell else 3.0) / (2.0 * w[:, 0] * w[:, 1]), 0.0, 1.0)


def sphere_fraction(vol: Volumes, center, radius: float) -> np.ndarray:
    """Fraction of each averaging volume inside a sphere."""
    a = vol.axis
    u, v = transverse(a)
    total = np.zeros(vol.n)
    for side in (-1.0, 1.0):
        s1, s2 = _axial_window(vol, side, center[a] - radius, center[a] + radius)
        _, w, xa, u1, u2, v1, v2 = _slices(vol, side, s1, s2)
        rho = np.sqrt(np.maximum(radius * radius - (xa - center[a]) ** 2, 0.0))
        total += vol.weight(side) * np.sum(
            w * disc_rect_area(center[u], center[v], rho, u1, u2, v1, v2), axis=1)
    return _normalize(total, vol)


def cylinder_fraction(vol: Volumes, center, radius: float, axis: int, lo_w: float,
                      hi_w: float) -> np.ndarray:
    """Fraction of each averaging volume inside a cylinder whose axis is the coordinate axis
    ``axis``, through ``center``, from ``lo_w`` to ``hi_w`` along it."""
    a = vol.axis
    u, v = transverse(a)
    total = np.zeros(vol.n)
    for side in (-1.0, 1.0):
        if axis == a:
            s1, s2 = _axial_window(vol, side, lo_w, hi_w)
            _, w, _, u1, u2, v1, v2 = _slices(vol, side, s1, s2)
            area = disc_rect_area(center[u], center[v], radius, u1, u2, v1, v2)
        else:
            # the circle lies in the plane of the edge and the other transverse axis: at a slice
            # the cylinder is a rectangle, the chord of the circle times the extent along its axis
            s1, s2 = _axial_window(vol, side, center[a] - radius, center[a] + radius)
            _, w, xa, u1, u2, v1, v2 = _slices(vol, side, s1, s2)
            chord = np.sqrt(np.maximum(radius * radius - (xa - center[a]) ** 2, 0.0))
            if axis == u:
                along = np.maximum(0.0, np.minimum(u2, hi_w) - np.maximum(u1, lo_w))
                across = np.maximum(0.0, np.minimum(v2, center[v] + chord)
                                    - np.maximum(v1, center[v] - chord))
            else:
                along = np.maximum(0.0, np.minimum(v2, hi_w) - np.maximum(v1, lo_w))
                across = np.maximum(0.0, np.minimum(u2, center[u] + chord)
                                    - np.maximum(u1, center[u] - chord))
            area = along * across
        total += vol.weight(side) * np.sum(w * area, axis=1)
    return _normalize(total, vol)


#: Number of sample points per volume for shapes with no dedicated routine.
SAMPLES = 512

#: The root of ``g^4 = g + 1``. The points ``(n/g, n/g^2, n/g^3) mod 1`` for ``n = 1, 2, 3, ...`` fill a cube
#: evenly, however many of them are taken, and never fall into rows as those of a lattice do. In one
#: dimension the golden ratio, the root of ``g^2 = g + 1``, does the same.
GOLDEN_3D = 1.2207440846057596

#: The lattice of 32 points ``(k + 1/2) LATTICE / 32`` in the unit cube (modulo 1): along each axis they are
#: spread evenly. Of all such lattices with a 1 in front it gives the shares on one side of a plane, a
#: cylinder and a ball with the least error, .6 % of the volume, once it is turned and mirrored as in
#: `sample_points`.
LATTICE = (1, 19, 25)


def sample_points(vol: Volumes, n: int = SAMPLES) -> tuple[np.ndarray, np.ndarray]:
    """Sample points that integrate over each averaging volume: ``n`` points, a multiple of
    :data:`SAMPLES`, spread evenly over the volume.

    They are points in one sixteenth of it and their images in the others, mirrored along each axis
    and with the two transverse axes exchanged. So two cells that are images of each other get the same
    share of a shape that is its own image, and a symmetric device on a symmetric grid stays exactly
    symmetric: it does not excite a mode that its symmetry forbids, or split a pair that it holds together.

    The price: the eight images across the axis lie at the same place along it, as they must, so ``n`` points
    have ``n / 8`` places there, 64 and not 512. Several flat layers inside one cell, one behind the other
    along the axis, get their shares to 1.3 % in the mean of many such cells, 6 % in the worst. A stack of
    boxes is not sampled and stays exact.

    Returns:
        ``(points, weights)``: ``(n_volumes, n, 3)`` positions and ``(n_volumes, n)`` weights that
        add up to 1, equal unless the two sides of a volume differ.
    """
    a = vol.axis
    u, v = transverse(a)
    if n % SAMPLES:
        raise ValueError(f"{n} sample points: their number has to be a multiple of {SAMPLES}")
    m = SAMPLES // 16
    moved = np.arange(n // SAMPLES)[:, None, None] * GOLDEN_3D ** -np.arange(1.0, 4.0)  # one lattice or more
    t = 0.5 * ((np.outer(np.arange(m) + 0.5, LATTICE) / m + moved) % 1.0).reshape(-1, 3)
    t = np.concatenate([t, t[:, [0, 2, 1]]])
    t = np.concatenate([t, t + [0.5, 0.0, 0.0]])              # t[:, 0] runs through both sides
    for d in (1, 2):
        t = np.concatenate([t, np.where(np.arange(3) == d, 1.0 - t, t)])
    side = np.where(t[:, 0] < 0.5, -1.0, 1.0)
    s = 2.0 * (t[:, 0] % 0.5)
    size = np.ones_like(s) if vol.cell else s ** (1.0 / 3.0)  # the volume up to s grows as s^3
    s = s if vol.cell else size
    pts = np.empty((vol.n, n, 3))
    pts[:, :, a] = vol.center[:, a][:, None] + vol.half_a[:, None] * (side * (1.0 - s))[None, :]
    wts = np.full((vol.n, n), 1.0 / n)
    if vol.low_a is not None:
        low = side < 0
        pts[:, low, a] = vol.center[:, a][:, None] - vol.low_a[:, None] * (1.0 - s[low])[None, :]
        wts[:, low] *= vol.weight(-1.0)[:, None]
        wts[:, ~low] *= vol.weight(1.0)[:, None]
    for d, col in ((u, 0), (v, 1)):
        width = (vol.minus[:, col] + vol.plus[:, col])[:, None]
        pts[:, :, d] = (vol.center[:, d][:, None] - vol.minus[:, col][:, None] * size[None, :]
                        + width * (size * t[:, 1 + col])[None, :])
    return pts, wts


def sampled_fraction(vol: Volumes, inside, n: int = SAMPLES,
                     chunk: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """Fraction of each averaging volume inside an arbitrary shape, by sampling.

    The fallback for shapes with no dedicated routine: about .6 per cent of the volume in
    accuracy, against rounding error for the dedicated ones.

    Args:
        inside: ``inside(x, y, z) -> bool array`` for arrays of equal shape.

    Returns:
        ``(fraction, normal)``: ``(n,)`` fractions and ``(n, 3)`` vectors across the surface, from
        the outside of the shape to its inside (not normalized); zero for a volume that is full or
        empty. The vector is the slope of the linear function of the position that fits the shape
        best over the volume: the first moment of the shape alone leans away from the component
        axis, along which the volume spreads half as far (in variance) as across it.
    """
    frac = np.empty(vol.n)
    normal = np.zeros((vol.n, 3))
    lo, hi = vol.bounds()
    scale = 0.5 * (hi - lo)
    for i0 in range(0, vol.n, chunk):
        sub = vol.take(slice(i0, i0 + chunk))
        pts, w = sample_points(sub, n)
        hit = np.asarray(inside(pts[..., 0], pts[..., 1], pts[..., 2]), dtype=np.float64)
        frac[i0:i0 + chunk] = np.sum(w * hit, axis=1)
        rel = (pts - sub.center[:, None, :]) / scale[i0:i0 + chunk][:, None, :]
        rel -= np.sum(w[..., None] * rel, axis=1, keepdims=True)
        spread = np.einsum("cp,cpd,cpe->cde", w, rel, rel)
        moment = np.sum((w * hit)[..., None] * rel, axis=1)
        normal[i0:i0 + chunk] = (np.linalg.solve(spread, moment[..., None])[..., 0]
                                 / scale[i0:i0 + chunk])
    return frac, normal


def _tetrahedron_below(height: np.ndarray) -> np.ndarray:
    """The part of a tetrahedron below a plane, from the heights ``(n, 4)`` of its corners above it.

    With one corner on one side the part there is the product of the three shares that the plane cuts
    off the edges at that corner. With two on each side it is three tetrahedra, with the cut edges
    between them. Every share is that of an edge from a corner below to one that is not, so that
    corners of equal height never meet in a denominator."""
    h = np.sort(height, axis=1)
    below = np.sum(h < 0.0, axis=1)
    out = np.where(below == 4, 1.0, 0.0)
    for n in (1, 2, 3):
        m = np.flatnonzero(below == n)
        low, high = h[m, :n, None], h[m, None, n:]
        part = low / (low - high)                   # of the edge from corner i below to corner j above
        if n == 1:
            out[m] = part[:, 0].prod(axis=1)
        elif n == 3:
            out[m] = 1.0 - (1.0 - part[:, :, 0]).prod(axis=1)
        else:
            a, b, c, d = part[:, 0, 0], part[:, 0, 1], part[:, 1, 0], part[:, 1, 1]
            out[m] = c * d + a * d * (1.0 - c) + a * b * (1.0 - d)
    return out


def _cell_below(vol: Volumes, normal: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """:func:`halfspace_fraction` of the plain cell: the part of a box below a plane in closed form
    (Scardovelli and Zaleski, J. Comput. Phys. 164, 228, 2000)."""
    lo, hi = vol.bounds()
    step = np.sort(np.abs((hi - lo) * normal), axis=1)        # the rise of the height along each axis
    rise = step.sum(axis=1)
    low = np.minimum(lo * normal, hi * normal).sum(axis=1) - np.sum(vol.center * normal, axis=1)
    level = (offset - low) / np.where(rise > 0, rise, 1.0)    # where the plane is, from 0 to 1
    m = step / np.where(rise > 0, rise, 1.0)[:, None]
    d = np.minimum(level, 1.0 - level)                        # the smaller part is below d, by symmetry
    # an axis along which the plane does not rise drops out; half its rise is that of its middle
    for k in range(2):
        none = m[:, k] < 1e-7
        d = np.where(none, d - 0.5 * m[:, k], d)
        m[:, k] = np.where(none, 0.0, m[:, k])
    a, b, c = m.T
    with np.errstate(divide="ignore", invalid="ignore"):
        edge = d ** 3 - np.maximum(d - a, 0.0) ** 3 - np.maximum(d - b, 0.0) ** 3
        solid = (edge - np.maximum(d - c, 0.0) ** 3) / (6.0 * a * b * c)
        part = np.select([d >= a + b, (d >= a) & (d < b), rise > 0],
                         [(d - 0.5 * (a + b)) / c, a * a / (6.0 * b * c) + d * (d - a) / (2.0 * b * c),
                          solid], 0.0)
    part = np.clip(np.nan_to_num(part), 0.0, 0.5)
    out = np.where(level > 0.5, 1.0 - part, part)
    return np.where(level >= 1, 1.0, np.where(level <= 0, 0.0, out))


def halfspace_fraction(vol: Volumes, normal, offset) -> np.ndarray:
    """Fraction of each averaging volume in the half space ``normal . (r - center) <= offset``.

    Exact: the bipyramid is four tetrahedra around the edge, each cut by :func:`_tetrahedron_below`.
    For the plain cell see :func:`_cell_below`.

    Args:
        normal: ``(3,)`` or ``(n, 3)``; need not be normalized.
        offset: scalar or ``(n,)``, in the units of ``normal . r``.
    """
    a = vol.axis
    u, v = transverse(a)
    nrm = np.broadcast_to(np.asarray(normal, dtype=np.float64), (vol.n, 3))
    off = np.broadcast_to(np.asarray(offset, dtype=np.float64), (vol.n,))
    if vol.cell:
        return _cell_below(vol, nrm, off)
    # heights of the six vertices above the plane
    apex = [-vol.height(-1.0) * nrm[:, a] - off, vol.half_a * nrm[:, a] - off]
    base = []
    for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):          # around the base, in order
        du = -vol.minus[:, 0] if su < 0 else vol.plus[:, 0]
        dv = -vol.minus[:, 1] if sv < 0 else vol.plus[:, 1]
        base.append(du * nrm[:, u] + dv * nrm[:, v] - off)
    # volumes of the four tetrahedra (apex, apex, two neighbouring base corners)
    corners = [(-vol.minus[:, 0], -vol.minus[:, 1]), (vol.plus[:, 0], -vol.minus[:, 1]),
               (vol.plus[:, 0], vol.plus[:, 1]), (-vol.minus[:, 0], vol.plus[:, 1])]
    total = np.zeros(vol.n)
    weight = np.zeros(vol.n)
    for k in range(4):
        k2 = (k + 1) % 4
        # the cross product of the two base corners gives the tetrahedron's share of the volume
        w = np.abs(corners[k][0] * corners[k2][1] - corners[k][1] * corners[k2][0])
        total += w * _tetrahedron_below(np.stack([apex[0], apex[1], base[k], base[k2]], axis=1))
        weight += w
    # a plane that misses the volume leaves it whole or empty, without the rounding of the sum
    heights = np.stack(apex + base, axis=1)
    return np.where(heights.max(axis=1) <= 0, 1.0,
                    np.where(heights.min(axis=1) >= 0, 0.0, total / weight))


# ---------------------------------------------------------------------------------------------
# Polygons (the cross-section of an extruded shape)
# ---------------------------------------------------------------------------------------------

def _ramp(length: np.ndarray) -> np.ndarray:
    """``0 .. length[i] - 1`` for every ``i``, one run after the other."""
    return np.arange(int(length.sum())) - np.repeat(np.cumsum(length) - length, length)


class _Buckets:
    """Intervals sorted into equal buckets along a line, so that the ones reaching a given stretch
    are found without looking at all of them. With it a polygon of thousands of edges costs a cell
    only the few edges near it."""

    def __init__(self, lo: np.ndarray, hi: np.ndarray, width: float, budget: int = 4_000_000):
        n = lo.size
        self.lo, self.hi = lo, hi
        self.origin = float(lo.min())
        span = float(hi.max()) - self.origin
        count = 1
        if span > 0:
            count = int(np.clip(np.ceil(span / max(width, 1e-9 * span)), 1, 4 * n))
            # an interval is listed in every bucket it reaches: keep the list within the budget
            reach = max(float(np.sum(hi - lo)), 1e-300)
            count = int(max(1.0, min(count, (budget - n) * span / reach)))
        self.count = count
        self.scale = count / span if span > 0 else 0.0
        self.first = self._bucket(lo)
        length = self._bucket(hi) - self.first + 1
        bucket = np.repeat(self.first, length) + _ramp(length)
        order = np.argsort(bucket, kind="stable")
        self.item = np.repeat(np.arange(n), length)[order]
        self.offset = np.concatenate([[0], np.cumsum(np.bincount(bucket, minlength=count))])

    def _bucket(self, x) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            b = np.floor((np.asarray(x, dtype=np.float64) - self.origin) * self.scale)
        b = np.nan_to_num(b, nan=0.0, posinf=self.count, neginf=-1.0)
        return np.clip(b, 0, self.count - 1).astype(np.int64)

    def rows(self, per_row: int, elems: int) -> int:
        """How many rows to look up at a time to stay near ``elems`` array elements."""
        occupancy = max(1.0, 2.0 * self.item.size / self.count)
        return int(np.clip(elems / (per_row * occupancy), 1, 1 << 16))

    def pairs(self, x1: np.ndarray, x2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(row, item)`` for every interval that touches ``[x1, x2]`` of the row, ordered by
        row."""
        b1 = self._bucket(x1)
        length = np.maximum(self._bucket(x2) - b1 + 1, 0)
        row = np.repeat(np.arange(x1.size), length)
        bucket = np.repeat(b1, length) + _ramp(length)
        held = self.offset[bucket + 1] - self.offset[bucket]
        item = self.item[np.repeat(self.offset[bucket], held) + _ramp(held)]
        row, bucket = np.repeat(row, held), np.repeat(bucket, held)
        # an interval listed in several buckets of the row counts once, in the first they share
        keep = ((bucket == np.maximum(b1[row], self.first[item]))
                & (self.lo[item] <= x2[row]) & (self.hi[item] >= x1[row]))
        return row[keep], item[keep]


def _starts(row: np.ndarray) -> np.ndarray:
    """Where each run of equal entries begins in the sorted ``row``."""
    return np.flatnonzero(np.r_[True, row[1:] != row[:-1]])


def _sum_rows(out: np.ndarray, row: np.ndarray, part: np.ndarray) -> None:
    """Add ``part`` (one entry per pair, the rows in ascending order) to the rows of ``out``."""
    if row.size:
        start = _starts(row)
        out[row[start]] += np.add.reduceat(part, start, axis=0)


def _polygon_edges(vertices):
    """End points ``(pa, qa, pb, qb)`` of the edges and the orientation (+1 when the polygon runs
    counter-clockwise)."""
    vert = np.asarray(vertices, dtype=np.float64)
    pa, qa = vert[:, 0], vert[:, 1]
    pb, qb = np.roll(pa, -1), np.roll(qa, -1)
    return pa, qa, pb, qb, (1.0 if np.sum(pa * qb - pb * qa) > 0 else -1.0)


def _as_rows(arrays, grouped: bool):
    """The arrays as ``(rows, m)`` and their common shape. With ``grouped`` the first axis of a
    2-D input counts the rows and the ``m`` entries of a row lie close together (the slices of one
    volume); otherwise every entry is a row of its own."""
    arrays = np.broadcast_arrays(*(np.asarray(x, dtype=np.float64) for x in arrays))
    shape = arrays[0].shape
    n = shape[0] if grouped and len(shape) == 2 else arrays[0].size
    return [x.reshape(n, -1) for x in arrays], shape


def _mean_above(ql, qr, a, b):
    """Mean of ``clamp(q, a, b) - a`` for ``q`` running evenly from ``ql`` to ``qr``. Written with
    differences of neighbouring numbers only, so that a nearly level run loses no digits."""
    lo, hi = np.minimum(ql, qr), np.maximum(ql, qr)
    run = hi - lo
    inside = np.maximum(np.minimum(hi, b) - np.maximum(lo, a), 0.0)     # length within [a, b]
    above = np.maximum(hi - np.maximum(lo, b), 0.0)                     # length above b
    u, v = np.clip(lo, a, b) - a, np.clip(hi, a, b) - a
    some = run > 0
    return np.where(some, (inside * 0.5 * (u + v) + above * (b - a)) / np.where(some, run, 1.0), u)


def polygon_rect_area(vertices, p1, p2, q1, q2, grouped: bool = False,
                      chunk_elems: int = 1_000_000) -> np.ndarray:
    """Area of a simple polygon inside each rectangle ``[p1, p2] x [q1, q2]``. Exact.

    The inside of a polygon is what lies below its upper boundary and above its lower one, so the
    area inside a rectangle is a signed sum over the edges of the area between the edge, clamped
    to the rectangle, and the rectangle's lower side. Only the edges above or below a rectangle
    enter its sum.

    Args:
        vertices: ``(nv, 2)`` polygon vertices ``(p, q)``, in either orientation.
        p1, p2, q1, q2: arrays of equal shape, the rectangles.
        grouped: the inputs are ``(n, m)`` and the ``m`` rectangles of a row lie close together.
    """
    pa, qa, pb, qb, orient = _polygon_edges(vertices)
    keep = pa != pb                                      # edges along q bound no area in this sum
    pa, qa, pb, qb = pa[keep], qa[keep], pb[keep], qb[keep]
    (p1, p2, q1, q2), shape = _as_rows((p1, p2, q1, q2), grouped)
    out = np.zeros(p1.shape)
    if pa.size == 0 or p1.size == 0:
        return out.reshape(shape)
    lo_e, hi_e = np.minimum(pa, pb), np.maximum(pa, pb)
    slope = (qb - qa) / (pb - pa)
    # an edge running towards smaller p is an upper boundary for a counter-clockwise polygon
    sign = np.where(pb < pa, orient, -orient)
    lo_r, hi_r = p1.min(axis=1), p2.max(axis=1)
    index = _Buckets(lo_e, hi_e, float(np.mean(hi_r - lo_r)))
    step = index.rows(p1.shape[1], chunk_elems)
    for i0 in range(0, p1.shape[0], step):
        sl = slice(i0, i0 + step)
        r, e = index.pairs(lo_r[sl], hi_r[sl])
        lo = np.maximum(lo_e[e, None], p1[sl][r])
        hi = np.minimum(hi_e[e, None], p2[sl][r])
        ql = qa[e, None] + slope[e, None] * (lo - pa[e, None])
        qr = qa[e, None] + slope[e, None] * (hi - pa[e, None])
        _sum_rows(out[sl], r, sign[e, None] * np.maximum(hi - lo, 0.0)
                  * _mean_above(ql, qr, q1[sl][r], q2[sl][r]))
    return np.maximum(out, 0.0).reshape(shape)


def polygon_chord(vertices, p0, q1, q2, grouped: bool = False,
                  chunk_elems: int = 1_000_000) -> np.ndarray:
    """Length of the part of the line ``p = p0`` between ``q1`` and ``q2`` inside a simple
    polygon. Arrays of equal shape; ``grouped`` as in :func:`polygon_rect_area`."""
    pa, qa, pb, qb, orient = _polygon_edges(vertices)
    keep = pa != pb
    pa, qa, pb, qb = pa[keep], qa[keep], pb[keep], qb[keep]
    (p0, q1, q2), shape = _as_rows((p0, q1, q2), grouped)
    out = np.zeros(p0.shape)
    if pa.size == 0 or p0.size == 0:
        return out.reshape(shape)
    lo_e, hi_e = np.minimum(pa, pb), np.maximum(pa, pb)
    slope = (qb - qa) / (pb - pa)
    sign = np.where(pb < pa, orient, -orient)
    lo_r, hi_r = p0.min(axis=1), p0.max(axis=1)
    index = _Buckets(lo_e, hi_e, float(np.mean(hi_r - lo_r)))
    step = index.rows(p0.shape[1], chunk_elems)
    for i0 in range(0, p0.shape[0], step):
        sl = slice(i0, i0 + step)
        r, e = index.pairs(lo_r[sl], hi_r[sl])
        x, a_ = p0[sl][r], q1[sl][r]
        hit = (x >= lo_e[e, None]) & (x < hi_e[e, None])          # half open: a vertex counts once
        qe = qa[e, None] + slope[e, None] * (x - pa[e, None])
        _sum_rows(out[sl], r, np.where(hit, sign[e, None] * (np.clip(qe, a_, q2[sl][r]) - a_), 0.0))
    return np.maximum(out, 0.0).reshape(shape)


def polygon_edges_through(vertices, p1, p2, q1, q2, chunk_elems: int = 1_000_000):
    """The edges of a polygon that pass through the inside of each rectangle.

    A rectangle that a single edge passes through holds a half plane of the polygon: both ends of
    that edge lie outside, or the next edge would pass through as well.

    Returns:
        ``(row, normal, level)``, one entry per rectangle and edge, in the order of the
        rectangles: the index of the rectangle, the unit normal ``(m, 2)`` of the edge pointing
        out of the polygon, and the level of the edge along it, so that the polygon lies on the
        side ``normal . (p, q) <= level``.
    """
    pa, qa, pb, qb, orient = _polygon_edges(vertices)
    p1, p2, q1, q2 = (np.asarray(x, dtype=np.float64).ravel()
                      for x in np.broadcast_arrays(p1, p2, q1, q2))
    rows, edges = [], []
    if p1.size:
        lo_q, hi_q = np.minimum(qa, qb), np.maximum(qa, qb)
        index = _Buckets(np.minimum(pa, pb), np.maximum(pa, pb), float(np.mean(p2 - p1)))
        step = index.rows(1, chunk_elems)
        for i0 in range(0, p1.size, step):
            sl = slice(i0, i0 + step)
            r, e = index.pairs(p1[sl], p2[sl])
            near = (lo_q[e] <= q2[sl][r]) & (hi_q[e] >= q1[sl][r])
            r, e = r[near] + i0, e[near]
            # clip the edge to the rectangle: it has to run inside over a length
            t0, t1 = np.zeros(r.size), np.ones(r.size)
            ok = np.ones(r.size, dtype=bool)
            for x0, x1, lo, hi in ((pa[e], pb[e], p1[r], p2[r]), (qa[e], qb[e], q1[r], q2[r])):
                d = x1 - x0
                level_run = d == 0
                with np.errstate(divide="ignore", invalid="ignore"):
                    ta, tb = (lo - x0) / d, (hi - x0) / d
                ok &= ~level_run | ((x0 > lo) & (x0 < hi))
                t0 = np.where(level_run, t0, np.maximum(t0, np.minimum(ta, tb)))
                t1 = np.where(level_run, t1, np.minimum(t1, np.maximum(ta, tb)))
            ok &= t1 > t0
            rows.append(r[ok])
            edges.append(e[ok])
    row = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    edge = np.concatenate(edges) if edges else np.zeros(0, dtype=np.int64)
    dp, dq = pb[edge] - pa[edge], qb[edge] - qa[edge]
    length = np.hypot(dp, dq)
    normal = np.stack([orient * dq / length, -orient * dp / length], axis=1)
    return row, normal, normal[:, 0] * pa[edge] + normal[:, 1] * qa[edge]


def polyslab_fraction(vol: Volumes, vertices, axis: int, lo_w: float, hi_w: float) -> np.ndarray:
    """Fraction of each averaging volume inside a polygon extruded along the coordinate axis
    ``axis`` from ``lo_w`` to ``hi_w``. ``vertices`` are ``(nv, 2)`` in the two transverse axes of
    ``axis``, in increasing order."""
    a = vol.axis
    u, v = transverse(a)
    vert = np.asarray(vertices, dtype=np.float64)
    total = np.zeros(vol.n)
    for side in (-1.0, 1.0):
        if axis == a:
            s1, s2 = _axial_window(vol, side, lo_w, hi_w)
            _, w, _, u1, u2, v1, v2 = _slices(vol, side, s1, s2)
            area = polygon_rect_area(vert, u1, u2, v1, v2, grouped=True)
        else:
            p_lo, p_hi = vert.min(axis=0), vert.max(axis=0)
            # position of the edge axis among the two axes of the polygon
            ia = transverse(axis).index(a)
            s1, s2 = _axial_window(vol, side, p_lo[ia], p_hi[ia])
            _, w, xa, u1, u2, v1, v2 = _slices(vol, side, s1, s2)
            if axis == u:
                along = np.maximum(0.0, np.minimum(u2, hi_w) - np.maximum(u1, lo_w))
                t1, t2 = v1, v2
            else:
                along = np.maximum(0.0, np.minimum(v2, hi_w) - np.maximum(v1, lo_w))
                t1, t2 = u1, u2
            # the polygon's coordinates are (a, t) or (t, a), depending on the order of the axes
            verts_at = vert if ia == 0 else vert[:, ::-1]
            area = along * polygon_chord(verts_at, xa, t1, t2, grouped=True)
        total += vol.weight(side) * np.sum(w * area, axis=1)
    return _normalize(total, vol)


def polygon_crossings(vertices, col: int, value: float) -> np.ndarray:
    """Where the line ``coordinate col = value`` crosses the boundary of a polygon: the sorted
    coordinates along the other axis. The polygon lies between the first and the second of them,
    between the third and the fourth, and so on."""
    a = np.asarray(vertices, dtype=np.float64)
    b = np.roll(a, -1, axis=0)
    other = 1 - col
    hit = (a[:, col] <= value) != (b[:, col] <= value)
    t = (value - a[hit, col]) / (b[hit, col] - a[hit, col])
    return np.sort(a[hit, other] + t * (b[hit, other] - a[hit, other]))


def polygon_contains(vertices, p, q, chunk_elems: int = 1_000_000) -> np.ndarray:
    """Whether the points ``(p, q)`` lie inside a simple polygon (even-odd rule). Arrays of equal
    shape."""
    pa, qa, pb, qb, _ = _polygon_edges(vertices)
    keep = qa != qb                                       # an edge along p is never crossed
    pa, qa, pb, qb = pa[keep], qa[keep], pb[keep], qb[keep]
    p, q = np.broadcast_arrays(np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64))
    shape = p.shape
    p, q = p.ravel(), q.ravel()
    out = np.zeros(p.size, dtype=bool)
    if pa.size == 0 or p.size == 0:
        return out.reshape(shape)
    run = (pb - pa) / (qb - qa)
    index = _Buckets(np.minimum(qa, qb), np.maximum(qa, qb), 0.0)
    step = index.rows(1, chunk_elems)
    for i0 in range(0, p.size, step):
        sl = slice(i0, i0 + step)
        r, e = index.pairs(q[sl], q[sl])
        y = q[sl][r]
        cross = ((qa[e] > y) != (qb[e] > y)) & (p[sl][r] < pa[e] + (y - qa[e]) * run[e])
        out[sl] = np.bincount(r[cross], minlength=out[sl].size) % 2 == 1
    return out.reshape(shape)


def polygon_on_edge(vertices, p, q, margin: float, chunk_elems: int = 1_000_000) -> np.ndarray:
    """Whether the points ``(p, q)`` lie on an edge of a polygon, that is no further than ``margin``
    from it. Arrays of equal shape."""
    pa, qa, pb, qb, _ = _polygon_edges(vertices)
    p, q = np.broadcast_arrays(np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64))
    shape = p.shape
    p, q = p.ravel(), q.ravel()
    out = np.zeros(p.size, dtype=bool)
    if p.size == 0:
        return out.reshape(shape)
    dp, dq = pb - pa, qb - qa
    length2 = np.maximum(dp ** 2 + dq ** 2, 1e-300)
    index = _Buckets(np.minimum(qa, qb) - margin, np.maximum(qa, qb) + margin, 0.0)
    step = index.rows(1, chunk_elems)
    for i0 in range(0, p.size, step):
        sl = slice(i0, i0 + step)
        r, e = index.pairs(q[sl], q[sl])
        x, y = p[sl][r] - pa[e], q[sl][r] - qa[e]
        along = np.clip((x * dp[e] + y * dq[e]) / length2[e], 0.0, 1.0)
        on = np.hypot(x - along * dp[e], y - along * dq[e]) <= margin
        out[sl][r[on]] = True
    return out.reshape(shape)


def _nearest_edge(pa, qa, dp, dq, length2, p, q, chunk_elems: int):
    """Index of the edge nearest to each point, looking at every edge."""
    out = np.empty(p.size, dtype=np.int64)
    step = max(1, chunk_elems // max(pa.size, 1))
    for i0 in range(0, p.size, step):
        sl = slice(i0, i0 + step)
        rp, rq = p[sl, None] - pa[None, :], q[sl, None] - qa[None, :]
        t = np.clip((rp * dp[None, :] + rq * dq[None, :]) / length2[None, :], 0.0, 1.0)
        d2 = (rp - t * dp[None, :]) ** 2 + (rq - t * dq[None, :]) ** 2
        out[sl] = np.argmin(d2, axis=1)
    return out


def polygon_edge_normal(vertices, p, q, reach=None, chunk_elems: int = 1_000_000) -> np.ndarray:
    """Unit normal of the polygon edge nearest to each point ``(p, q)``: ``(n, 2)``. The sign is
    not defined (only the direction of the normal matters to the averaging).

    Args:
        reach: a distance within which an edge is expected (scalar or ``(n,)``), such as the size
            of the cell the point sits in. With it only the edges near a point are looked at;
            a point with no edge that near falls back to looking at all of them.
    """
    vert = np.asarray(vertices, dtype=np.float64)
    p, q = np.asarray(p, dtype=np.float64).ravel(), np.asarray(q, dtype=np.float64).ravel()
    pa, qa = vert[:, 0], vert[:, 1]
    dp, dq = np.roll(pa, -1) - pa, np.roll(qa, -1) - qa
    length2 = dp * dp + dq * dq
    keep = length2 > 0
    pa, qa, dp, dq, length2 = pa[keep], qa[keep], dp[keep], dq[keep], length2[keep]
    length = np.sqrt(length2)
    normals = np.stack([dq / length, -dp / length], axis=1)
    nearest = np.full(p.size, -1, dtype=np.int64)
    if reach is not None and p.size:
        far = 2.0 * np.broadcast_to(np.asarray(reach, dtype=np.float64), p.shape)
        index = _Buckets(np.minimum(pa, pa + dp), np.maximum(pa, pa + dp), float(np.mean(far)))
        step = index.rows(1, chunk_elems)
        for i0 in range(0, p.size, step):
            sl = slice(i0, i0 + step)
            r, e = index.pairs(p[sl] - far[sl], p[sl] + far[sl])
            if not r.size:
                continue
            rp, rq = p[sl][r] - pa[e], q[sl][r] - qa[e]
            t = np.clip((rp * dp[e] + rq * dq[e]) / length2[e], 0.0, 1.0)
            d2 = (rp - t * dp[e]) ** 2 + (rq - t * dq[e]) ** 2
            start = _starts(r)
            best = np.minimum.reduceat(d2, start)
            count = np.diff(np.r_[start, r.size])
            # of several edges at the same distance the first, as when looking at all of them
            pick = np.minimum.reduceat(np.where(d2 == np.repeat(best, count), e, pa.size), start)
            # an edge found within the distance searched is the nearest of all
            sure = best <= far[sl][r[start]] ** 2
            nearest[r[start[sure]] + i0] = pick[sure]
    rest = np.flatnonzero(nearest < 0)
    if rest.size:
        nearest[rest] = _nearest_edge(pa, qa, dp, dq, length2, p[rest], q[rest], chunk_elems)
    return normals[nearest]


# ---------------------------------------------------------------------------------------------
# Polygons extruded with slanted walls
# ---------------------------------------------------------------------------------------------

def _positive_run(a, b):
    """The part ``(t0, t1)`` of ``[0, 1]`` on which a number that runs evenly from ``a`` to ``b``
    is positive; ``t0 >= t1`` where it never is."""
    with np.errstate(divide="ignore", invalid="ignore"):
        root = a / (a - b)
    return (np.where(a > 0, 0.0, np.where(b > 0, root, 1.0)),
            np.where(b > 0, 1.0, np.where(a > 0, root, 0.0)))


class Walls:
    """The side walls of a polygon that is extruded with slanted walls.

    The cross-section is the polygon ``low`` at the height ``w0`` along the extrusion axis and
    ``high`` at ``w1``. Its vertices run straight from the one to the other, and every edge stays
    parallel to itself, so that every wall is a plane. Outside ``w0 .. w1`` the planes go on.

    The coordinates of the polygon are called ``(p, q)`` here, the height ``w``.

    Args:
        low, high: ``(nv, 2)`` vertices in the same order, in either orientation. An edge may
            shrink to a point at one of the two ends.
    """

    def __init__(self, low, high, w0: float, w1: float):
        self.low = np.asarray(low, dtype=np.float64)
        self.high = np.asarray(high, dtype=np.float64)
        self.w0, self.w1 = float(w0), float(w1)
        self.rate = (self.high - self.low) / (self.w1 - self.w0)       # of the vertices, per height
        # edge i runs from vertex i to the next one; the two ends together give its direction
        run = (np.roll(self.low, -1, axis=0) - self.low) + (np.roll(self.high, -1, axis=0)
                                                            - self.high)
        self.start = np.flatnonzero(np.any(run != 0, axis=1))
        self.end = (self.start + 1) % len(self.low)
        run = run[self.start]
        size = np.hypot(run[:, 0], run[:, 1])[:, None]
        self.along = run / size
        orient = max((_polygon_area(v) for v in (self.low, self.high)), key=abs)
        orient = 1.0 if orient > 0 else -1.0
        self.out = orient * np.stack([self.along[:, 1], -self.along[:, 0]], axis=1)
        # the planes: normal . (p, q, w) <= level on the side of the shape
        lean = np.sum(self.out * self.rate[self.start], axis=1)
        size = np.sqrt(1.0 + lean * lean)
        self.normal = np.stack([self.out[:, 0], self.out[:, 1], -lean], axis=1) / size[:, None]
        self.level = (np.sum(self.out * self.low[self.start], axis=1) - lean * self.w0) / size
        # the walls as boundaries q(p) above or below the shape, for the areas of slices
        keep = np.flatnonzero(run[:, 0] != 0)
        forward = run[keep, 0] > 0
        self._left = np.where(forward, self.start[keep], self.end[keep])
        self._right = np.where(forward, self.end[keep], self.start[keep])
        self._slope = run[keep, 1] / run[keep, 0]
        self._sign = np.where(forward, -orient, orient)

    def turned(self) -> "Walls":
        """The same walls with the two coordinates of the polygon exchanged."""
        return Walls(self.low[:, ::-1], self.high[:, ::-1], self.w0, self.w1)

    def outline(self, w: float) -> np.ndarray:
        """The vertices at the height ``w``."""
        return self.low + self.rate * (w - self.w0)

    def crossings(self, col: int, value: float, w1: float, w2: float):
        """Where the plane ``coordinate col = value`` cuts the walls between two heights that no
        vertex passes it at: the other coordinate at ``w1`` and at ``w2``, two arrays. The shape
        lies between the first and the second entry, between the third and the fourth, and so on
        (see :func:`polygon_crossings`)."""
        middle = 0.5 * (w1 + w2)
        hit = np.flatnonzero((self._at(self.start, col, middle) <= value)
                             != (self._at(self.end, col, middle) <= value))
        slope = self.along[hit, 1 - col] / self.along[hit, col]
        low, order, high = (self._at(self.start[hit], 1 - col, w)
                            + slope * (value - self._at(self.start[hit], col, w))
                            for w in (w1, middle, w2))
        order = np.argsort(order)
        return low[order], high[order]

    def _at(self, vertex, col: int, w) -> np.ndarray:
        """Coordinate ``col`` of the vertices ``vertex`` at the heights ``w``."""
        return self.low[vertex, col] + self.rate[vertex, col] * (w - self.w0)

    def _extent(self, first, second, col: int, w1: float, w2: float):
        """Smallest and largest coordinate ``col`` of the edges between the vertices ``first`` and
        ``second`` at the heights from ``w1`` to ``w2``."""
        ends = [self._at(vertex, col, w) for vertex in (first, second) for w in (w1, w2)]
        return np.minimum.reduce(ends), np.maximum.reduce(ends)

    def rect_area(self, w, p1, p2, q1, q2, chunk_elems: int = 1_000_000) -> np.ndarray:
        """Area of the cross-section at the height ``w`` inside each rectangle
        ``[p1, p2] x [q1, q2]``. Exact; see :func:`polygon_rect_area`. Arrays ``(n, m)``, the
        ``m`` rectangles of a row lying close together."""
        out = np.zeros(p1.shape)
        if self._left.size == 0 or p1.size == 0:
            return out
        lo_r, hi_r = p1.min(axis=1), p2.max(axis=1)
        lo_e, hi_e = self._extent(self._left, self._right, 0, w.min(), w.max())
        index = _Buckets(lo_e, hi_e, float(np.mean(hi_r - lo_r)))
        step = index.rows(p1.shape[1], chunk_elems)
        for i0 in range(0, p1.shape[0], step):
            sl = slice(i0, i0 + step)
            r, e = index.pairs(lo_r[sl], hi_r[sl])
            h, left, slope = w[sl][r], self._left[e, None], self._slope[e, None]
            p_left, q_left = self._at(left, 0, h), self._at(left, 1, h)
            lo = np.maximum(p_left, p1[sl][r])
            hi = np.minimum(self._at(self._right[e, None], 0, h), p2[sl][r])
            _sum_rows(out[sl], r, self._sign[e, None] * np.maximum(hi - lo, 0.0)
                      * _mean_above(q_left + slope * (lo - p_left), q_left + slope * (hi - p_left),
                                    q1[sl][r], q2[sl][r]))
        return np.maximum(out, 0.0)

    def section_area(self, p, q1, q2, w1, w2, chunk_elems: int = 1_000_000) -> np.ndarray:
        """Area of the cut through the shape at the coordinate ``p`` inside each rectangle
        ``[q1, q2] x [w1, w2]``. Exact. Arrays ``(n, m)`` as in :meth:`rect_area`.

        A wall meets the plane of the cut in a line; it counts at the heights at which the edge
        reaches across ``p``.
        """
        out = np.zeros(p.shape)
        if self._left.size == 0 or p.size == 0:
            return out
        lo_r, hi_r = p.min(axis=1), p.max(axis=1)
        lo_e, hi_e = self._extent(self._left, self._right, 0, w1.min(), w2.max())
        index = _Buckets(lo_e, hi_e, float(np.mean(hi_r - lo_r)))
        step = index.rows(p.shape[1], chunk_elems)
        for i0 in range(0, p.shape[0], step):
            sl = slice(i0, i0 + step)
            r, e = index.pairs(lo_r[sl], hi_r[sl])
            x, lo, hi = p[sl][r], w1[sl][r], w2[sl][r]
            left, right, slope = self._left[e, None], self._right[e, None], self._slope[e, None]
            # half open, as in polygon_chord: a vertex that stays at x counts once
            a, b = x - self._at(left, 0, lo), x - self._at(left, 0, hi)
            t0, t1 = _positive_run(np.where((a == 0) & (b == 0), 1.0, a), b)
            u0, u1 = _positive_run(self._at(right, 0, lo) - x, self._at(right, 0, hi) - x)
            t0, t1 = np.maximum(t0, u0), np.minimum(t1, u1)
            q_at = [self._at(left, 1, h) + slope * (x - self._at(left, 0, h))
                    for h in (lo + t0 * (hi - lo), lo + t1 * (hi - lo))]
            _sum_rows(out[sl], r, self._sign[e, None] * np.maximum(t1 - t0, 0.0)
                      * np.maximum(hi - lo, 0.0) * _mean_above(*q_at, q1[sl][r], q2[sl][r]))
        return np.maximum(out, 0.0)

    def contains(self, p, q, w, chunk_elems: int = 1_000_000) -> np.ndarray:
        """Whether the points ``(p, q)`` lie inside the cross-section at the heights ``w``
        (even-odd rule). Arrays of equal shape."""
        p, q, w = (np.asarray(x, dtype=np.float64) for x in (p, q, w))
        shape = p.shape
        p, q, w = p.ravel(), q.ravel(), w.ravel()
        out = np.zeros(p.size, dtype=bool)
        if self.start.size == 0 or p.size == 0:
            return out.reshape(shape)
        index = _Buckets(*self._extent(self.start, self.end, 1, w.min(), w.max()), 0.0)
        step = index.rows(1, chunk_elems)
        for i0 in range(0, p.size, step):
            sl = slice(i0, i0 + step)
            r, e = index.pairs(q[sl], q[sl])
            x, y, h = p[sl][r], q[sl][r], w[sl][r]
            qa, qb = self._at(self.start[e], 1, h), self._at(self.end[e], 1, h)
            pa, pb = self._at(self.start[e], 0, h), self._at(self.end[e], 0, h)
            with np.errstate(divide="ignore", invalid="ignore"):
                cross = ((qa > y) != (qb > y)) & (x < pa + (y - qa) / (qb - qa) * (pb - pa))
            out[sl] = np.bincount(r[cross], minlength=out[sl].size) % 2 == 1
        return out.reshape(shape)

    def through(self, p1, p2, q1, q2, w1, w2, chunk_elems: int = 1_000_000):
        """The walls that pass through the inside of each box ``[p1, p2] x [q1, q2] x [w1, w2]``.

        A box that a single wall passes through holds a half space of the shape; see
        :func:`polygon_edges_through`.

        Returns:
            ``(row, normal, level)``, one entry per box and wall, in the order of the boxes: the
            index of the box, the unit normal ``(m, 3)`` of the wall in ``(p, q, w)`` pointing out
            of the shape, and the level of the wall along it.
        """
        p1, p2, q1, q2, w1, w2 = (np.asarray(x, dtype=np.float64).ravel()
                                  for x in np.broadcast_arrays(p1, p2, q1, q2, w1, w2))
        rows, walls = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)]
        if p1.size and self.start.size:
            span = w1.min(), w2.max()
            lo_q, hi_q = self._extent(self.start, self.end, 1, *span)
            index = _Buckets(*self._extent(self.start, self.end, 0, *span), float(np.mean(p2 - p1)))
            step = index.rows(1, chunk_elems)
            for i0 in range(0, p1.size, step):
                sl = slice(i0, i0 + step)
                r, e = index.pairs(p1[sl], p2[sl])
                near = (lo_q[e] <= q2[sl][r]) & (hi_q[e] >= q1[sl][r])
                r, e = r[near] + i0, e[near]
                ok = self._passes(e, (p1[r], q1[r]), (p2[r], q2[r]), np.stack([w1[r], w2[r]]))
                rows.append(r[ok])
                walls.append(e[ok])
        wall = np.concatenate(walls)
        return np.concatenate(rows), self.normal[wall], self.level[wall]

    def _passes(self, e, lo, hi, w) -> np.ndarray:
        """Whether wall ``e`` passes through the box ``lo .. hi`` in ``(p, q)`` between the two
        heights ``w``, ``(2, m)``.

        At one height the wall is a piece of a line. The ends of the piece, and the points at
        which the line meets the sides of the box, are positions along the line that change evenly
        with the height; the wall passes through the box at the heights at which every upper bound
        is above every lower one.
        """
        a, b = self.start[e], self.end[e]
        line = sum(self.out[e, c] * self._at(a, c, w) for c in (0, 1))
        lower = [sum(self.along[e, c] * self._at(a, c, w) for c in (0, 1))]
        upper = [sum(self.along[e, c] * self._at(b, c, w) for c in (0, 1))]
        positive = []
        for c in (0, 1):
            at, step = self.out[e, c] * line, self.along[e, c]      # coordinate c along the line
            level_run = step == 0
            with np.errstate(divide="ignore", invalid="ignore"):
                t1, t2 = (lo[c] - at) / step, (hi[c] - at) / step
            lower.append(np.where(level_run, -np.inf, np.minimum(t1, t2)))
            upper.append(np.where(level_run, np.inf, np.maximum(t1, t2)))
            positive += [np.where(level_run, at - lo[c], 1.0), np.where(level_run, hi[c] - at, 1.0)]
        positive += [t2 - t1 for t1 in lower for t2 in upper]
        first, last = np.zeros(e.size), np.ones(e.size)
        for g in positive:
            t0, t1 = _positive_run(g[0], g[1])
            first, last = np.maximum(first, t0), np.minimum(last, t1)
        return last > first


def _polygon_area(vertices) -> float:
    """Signed area of a polygon, positive when it runs counter-clockwise."""
    pa, qa = np.asarray(vertices, dtype=np.float64).T
    return 0.5 * float(np.sum(pa * np.roll(qa, -1) - np.roll(pa, -1) * qa))


def slanted_fraction(vol: Volumes, walls: Walls, axis: int, lo_w: float,
                     hi_w: float) -> np.ndarray:
    """Fraction of each averaging volume between slanted ``walls`` along the coordinate axis
    ``axis``, from ``lo_w`` to ``hi_w``: :func:`polyslab_fraction` for a polygon that changes with
    the height."""
    a = vol.axis
    u, v = transverse(a)
    total = np.zeros(vol.n)
    if axis != a:
        # the polygon's coordinate along the edge first
        walls = walls if transverse(axis)[0] == a else walls.turned()
        lo_b, hi_b = vol.bounds()
        p_lo, p_hi = walls._extent(walls.start, walls.end, 0, max(lo_w, lo_b[:, axis].min()),
                                   min(hi_w, hi_b[:, axis].max()))
        p_lo, p_hi = p_lo.min(), p_hi.max()
    for side in (-1.0, 1.0):
        if axis == a:
            s1, s2 = _axial_window(vol, side, lo_w, hi_w)
            _, w, xa, u1, u2, v1, v2 = _slices(vol, side, s1, s2)
            area = walls.rect_area(xa, u1, u2, v1, v2)
        else:
            s1, s2 = _axial_window(vol, side, p_lo, p_hi)
            _, w, xa, u1, u2, v1, v2 = _slices(vol, side, s1, s2)
            (w1, w2), (t1, t2) = ((u1, u2), (v1, v2)) if axis == u else ((v1, v2), (u1, u2))
            area = walls.section_area(xa, t1, t2, np.maximum(w1, lo_w), np.minimum(w2, hi_w))
        total += vol.weight(side) * np.sum(w * area, axis=1)
    return _normalize(total, vol)
