# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Meshes made by hand and exact fields for the tests of openem.fem."""

from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.special import spherical_jn, spherical_yn

from openem.fem.space import with_middles


def missed(order: int, steps: float) -> tuple[float, float]:
    """What theory expects of elements with so many of them to a wavelength: the relative error of a
    resonance, and that of a field.

    One element as long as h changes the phase of a wave by [p! / (2p)!]^2 (kh)^2p / (4p + 2) of it
    (M. Ainsworth, SIAM J. Numer. Anal. 42, 553 (2004)); over edges of all directions the mean is this by
    2p + 1. The field is a polynomial of degree p - 1 along an edge, which misses a wave by
    (kh / 2)^p / (p! 2^(p - 1)) at the worst point (Chebyshev) and by 1 / sqrt(2) of it on average."""
    p, kh = order, 2 * math.pi / steps
    return ((math.factorial(p) / math.factorial(2 * p)) ** 2 * kh ** (2 * p) / (4 * p + 2) / (2 * p + 1),
            (kh / 2) ** p / (math.factorial(p) * 2 ** (p - 1)) / math.sqrt(2))


def box(n, size=(1.0, 1.0, 1.0)):
    """Corners and elements of a box: ``n`` boxes along each direction, each cut into six tetrahedra."""
    n = np.broadcast_to(n, 3)
    first = np.stack(np.meshgrid(*map(np.arange, n), indexing="ij"), axis=-1).reshape(-1, 3)
    cells = []
    for way in itertools.permutations(np.eye(3, dtype=int)):
        path = first + np.concatenate([[[0, 0, 0]], np.cumsum(way, axis=0)])[:, None]
        cells.append(np.ravel_multi_index(tuple(np.moveaxis(path, -1, 0)), n + 1).T)
    lines = [np.linspace(0, s, k + 1) for s, k in zip(size, n)]
    return np.stack(np.meshgrid(*lines, indexing="ij"), axis=-1).reshape(-1, 3), np.concatenate(cells)


def skin(cells):
    """The triangles that belong to one element only."""
    faces = np.sort(cells[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3), axis=1)
    faces, count = np.unique(faces, axis=0, return_counts=True)
    return faces[count == 1]


def full_box(n, size=(1.0, 1.0, 1.0), bend=0.0):
    """Nodes, elements and skin of a box with the nodes of second order. ``bend`` moves the nodes inside
    the box and along its walls, which curves the elements."""
    nodes, cells = box(n, size)
    nodes, cells, walls = with_middles(nodes, cells, skin(cells))
    wave = np.sin(np.pi * nodes / size)
    return nodes + bend * wave * wave[:, [1, 2, 0]] * [1.0, 0.5, -1.0], cells, walls


def ball(n, hollow=False):
    """Nodes, elements, the sphere of radius 1 and that of radius 1/2, and which elements are inside the
    latter: an octahedron with ``n`` (even) layers of elements, moved out along the radius. A ``hollow``
    one has no elements inside."""
    corners, cells = box(n)
    step = np.rint(corners * n).astype(int)
    a, b, c = np.moveaxis(step[cells], 2, 0)
    cells = cells[np.all((a >= b) & (b >= c), axis=1)]
    octant = np.stack([step[:, 0] - step[:, 1], step[:, 1] - step[:, 2], step[:, 2]], axis=1)
    signs = np.array(list(itertools.product((1, -1), repeat=3)))
    all_cells = np.concatenate([cells + i * len(step) for i in range(8)])
    corners, same = np.unique((octant * signs[:, None]).reshape(-1, 3), axis=0, return_inverse=True)
    used, cells = np.unique(same.ravel()[all_cells], return_inverse=True)
    corners, cells = corners[used] / n, cells.reshape(-1, 4)
    layer = np.rint(np.abs(corners).sum(axis=1) * n).astype(int)
    inside = layer[cells].max(axis=1) <= n // 2
    inner, outer = skin(cells[inside]), skin(cells)
    if hollow:
        cells, inside = cells[~inside], inside[~inside]
    nodes, cells, outer, inner = with_middles(corners, cells, outer, inner)
    radius = np.linalg.norm(nodes, axis=1, keepdims=True)
    nodes = nodes * np.abs(nodes).sum(axis=1, keepdims=True) / np.where(radius > 0, radius, 1.0)
    return nodes, cells, outer, inner, inside


def sphere(points, k, radius, eps=None, mu=1.0, reach=1.0):
    """E and curl E of the wave x exp(i k z) at a sphere in empty space, perfectly conducting for ``eps`` None
    (C. F. Bohren and D. R. Huffman, "Absorption and Scattering of Light by Small Particles", chapter 4).
    Time dependence exp(-i w t). The field outside is carried on to ``reach`` times the radius."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    size, r = k * radius, np.linalg.norm(points, axis=1)
    far = max(size, k * r.max())
    n = np.arange(1, int(far + 4 * far ** (1 / 3) + 12))[:, None]
    half = (1j ** n * (2 * n + 1) / (n * (n + 1)))[:, 0]

    def radial(z, outgoing):
        """z_n and (x z_n)' / x."""
        f, d = spherical_jn(n, z), spherical_jn(n, z, True)
        if outgoing:
            f, d = f + 1j * spherical_yn(n, z), d + 1j * spherical_yn(n, z, True)
        return f, f / z + d

    def at(z, outgoing=False):
        f, d = radial(np.array([z]), outgoing)
        return z * f[:, 0], z * d[:, 0]
    (p, dp), (q, dq) = at(size), at(size, True)
    if eps is None:
        m, a, b = 1.0, dp / dq, p / q
    else:
        m = np.sqrt(complex(eps * mu))
        u, du = at(m * size)
        one, other = m * u * dq - mu * q * du, mu * u * dq - m * q * du
        a, b = (m * u * dp - mu * p * du) / one, (mu * u * dp - m * p * du) / other
        c, d = mu * m * (p * dq - q * dp) / other, mu * m * (p * dq - q * dp) / one

    cos, phi = points[:, 2] / r, np.arctan2(points[:, 1], points[:, 0])
    sin = np.sqrt(np.maximum(1 - cos ** 2, 0))
    pi, tau = np.zeros((2, len(n) + 1, len(r)))
    for i in range(1, len(n) + 1):
        pi[i] = 1.0 if i == 1 else ((2 * i - 1) * cos * pi[i - 1] - i * pi[i - 2]) / (i - 1)
        tau[i] = i * cos * pi[i] - (i + 1) * pi[i - 1]
    pi, tau = pi[1:], tau[1:]

    def waves(z, outgoing, even, odd):
        """The sum of half (odd M_odd + even N_even), and of half (even M_even + odd N_odd)."""
        f, d = radial(z, outgoing)
        zero, (C, S) = np.zeros_like(f), (np.cos(phi), np.sin(phi))
        m_odd = np.stack([zero, C * pi * f, -S * tau * f])
        m_even = np.stack([zero, -S * pi * f, -C * tau * f])
        along = n * (n + 1) * sin * pi * f / z
        n_even = np.stack([C * along, C * tau * d, -S * pi * d])
        n_odd = np.stack([S * along, S * tau * d, C * pi * d])
        odd, even = half * odd, half * even
        return (np.einsum("n,cnp->pc", odd, m_odd) + np.einsum("n,cnp->pc", even, n_even),
                np.einsum("n,cnp->pc", odd, n_odd) + np.einsum("n,cnp->pc", even, m_even))
    one = np.ones(len(n))
    with np.errstate(all="ignore"):
        fields = [x + y for x, y in zip(waves(k * r, False, -1j * one, one), waves(k * r, True, 1j * a, -b))]
        inside = ([np.zeros_like(x) for x in fields] if eps is None else
                  list(waves(k * m * r, False, -1j * d, c)))
    fields[1], inside[1] = k * fields[1], k * m * inside[1]
    outside = (r >= radius * reach)[:, None]
    C, S, zero = np.cos(phi), np.sin(phi), np.zeros_like(phi)
    turn = np.array([[sin * C, sin * S, cos], [cos * C, cos * S, -sin], [-S, C, zero]])
    return [np.einsum("pc,cxp->px", np.where(outside, x, y), turn) for x, y in zip(fields, inside)]


def grating(period, height, filling, eps, below, angle, electric_across, orders=30):
    """The powers that go back and through, each as ``{order: part of what arrives}``, of ridges of the
    permittivity ``eps`` on a half-space of ``below``, for a wave of wavelength 1 that arrives through empty
    space at ``angle`` in the plane across them. ``electric_across`` says whether the electric field lies in
    that plane or along the ridges.

    The fields are sums over the orders, and between the ridges the modes of such sums, which are found as
    eigenvectors (M. G. Moharam et al., J. Opt. Soc. Am. A 12, 1068 (1995)), with the rules for products of
    L. Li, ibid. 13, 1870 (1996).
    """
    from scipy.linalg import toeplitz
    k0, m = 2 * np.pi, np.arange(-orders, orders + 1)
    along = np.sin(angle) + m / period                                     # in units of k0
    above, under = (np.sqrt(e - along ** 2 + 0j) for e in (1, below))
    far = np.arange(1, 2 * orders + 1)
    steps = np.concatenate([[filling], np.sin(np.pi * far * filling) / (np.pi * far)])
    unit, kx = np.eye(len(m)), np.diag(along)

    def of(value):                                                         # a product with a function
        return unit + (value - 1) * toeplitz(steps)
    if electric_across:                                         # of the magnetic field, and its slope / eps
        slope = np.linalg.inv(of(1 / eps))
        square, under = slope @ (kx @ np.linalg.solve(of(eps), kx) - unit), under / below
    else:                                                       # of the electric one, and its slope
        slope, square = unit, kx @ kx - of(eps)
    q, w = np.linalg.eig(square)
    q = np.sqrt(q + 0j)
    v, decay = np.linalg.solve(slope, w * q), np.exp(-q * k0 * height)
    start = (m == 0) * 1.0
    # u and its slope are the same on both sides of the top and of the bottom of the ridges
    system = np.block([[w, w * decay, -unit, 0 * unit], [-v, v * decay, 1j * np.diag(above), 0 * unit],
                       [w * decay, w, 0 * unit, -unit], [-v * decay, v, 0 * unit, -1j * np.diag(under)]])
    one = above[orders]
    found = np.linalg.solve(system, np.concatenate([start, 1j * one * start, 0 * start, 0 * start]))
    back, through = found[2 * len(m):].reshape(2, -1)
    return [{int(n): float(abs(a) ** 2 * k.real / one.real) for n, a, k in zip(m, side, ks) if k.real > 0}
            for side, ks in ((back, above), (through, under))]
