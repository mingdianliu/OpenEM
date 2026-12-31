# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Groups of very many spheres, as in a disordered medium.

Whether a point lies in a group is asked of every member in turn, by Tidy3D as well as by
:mod:`openem.em`. With the 367,081 spheres of a slab of random scatterers one such question takes
minutes, and the search for the conducting field components asks twenty-four. In a group of
spheres of one radius, a point lies in the group when it lies in the sphere with the nearest
centre, which a tree of the centres finds at once. The last step is the test of the sphere
itself, so the answer is the one that asking all of them gives.
"""

from __future__ import annotations

import os

import numpy as np
from scipy.spatial import cKDTree

from openem.scene.kinds import name_of

#: A group of fewer spheres is asked member by member.
MANY = 1000

#: A group with more different radii than this is asked member by member too.
RADII = 16


def many(geometry) -> bool:
    """Whether ``geometry`` is a group of at least :data:`MANY` spheres of a few radii."""
    return (name_of(geometry) == "GeometryGroup" and len(geometry.geometries) >= MANY
            and all(name_of(g) == "Sphere" for g in geometry.geometries)
            and len({g.radius for g in geometry.geometries}) <= RADII)


def inside(geometry):
    """``inside(x, y, z)`` of a group that is :func:`many`, for points in any arrangement."""
    centers = np.array([g.center for g in geometry.geometries], dtype=float)
    radii = np.array([g.radius for g in geometry.geometries], dtype=float)
    groups = [(float(r), centers[radii == r]) for r in np.unique(radii)]
    trees = [(r, c, cKDTree(c)) for r, c in groups]
    workers = min(8, os.cpu_count() or 1)

    def test(x, y, z) -> np.ndarray:
        pts = np.stack([np.ravel(v) for v in np.broadcast_arrays(x, y, z)], axis=1).astype(float)
        out = np.zeros(len(pts), dtype=bool)
        for r, c, tree in trees:
            _, near = tree.query(pts, distance_upper_bound=r * (1 + 1e-9), workers=workers)
            hit = np.flatnonzero(near < len(c))
            away = np.abs(pts[hit] - c[near[hit]])
            out[hit] |= away[:, 0] ** 2 + away[:, 1] ** 2 + away[:, 2] ** 2 <= r ** 2
        return out.reshape(np.broadcast_shapes(np.shape(x), np.shape(y), np.shape(z)))

    return test
