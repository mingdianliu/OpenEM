# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Groups of very many spheres (:mod:`openem.scene.balls`): the quick test of a point gives what
asking every sphere gives, for points in any arrangement, for the conducting field components of
a slab of random conducting spheres that a later block partly covers, and for the conformal
treatment of the same slab."""

from __future__ import annotations

import numpy as np
import pytest

from openem import em
from openem.scene import balls, conformal, media
from openem.scene._util import COORD_KEYS

COUNT = 1200


def _library(name: str):
    return em if name == "own" else pytest.importorskip("tidy3d")


def _group(lib, radii=(0.05, 0.08)):
    rng = np.random.default_rng(3)
    centers = rng.uniform((-1, -1, -0.25), (1, 1, 0.25), size=(COUNT, 3))
    return lib.GeometryGroup(geometries=tuple(
        lib.Sphere(center=tuple(map(float, c)), radius=radii[i % len(radii)])
        for i, c in enumerate(centers)))


def _slab(lib):
    pulse = lib.GaussianPulse(freq0=4e14, fwidth=4e13)
    return lib.Simulation(
        size=(2, 2, 1), run_time=1e-14, grid_spec=lib.GridSpec.uniform(dl=0.05),
        structures=[lib.Structure(geometry=_group(lib), medium=lib.PECMedium()),
                    lib.Structure(geometry=lib.Box(center=(0.5, 0, 0), size=(0.7, 0.9, 0.4)),
                                  medium=lib.Medium(permittivity=2.0))],
        sources=[lib.PointDipole(center=(0, 0, 0.45), source_time=pulse, polarization="Ex")],
        boundary_spec=lib.BoundarySpec.all_sides(lib.PECBoundary()),
        subpixel=lib.SubpixelSpec(pec=lib.PECConformal()))


@pytest.mark.parametrize("name", ("own", "tidy3d"))
def test_a_point_is_in_the_group_when_it_is_in_a_sphere(name):
    group = _group(_library(name))
    assert balls.many(group)
    pts = np.random.default_rng(5).uniform((-1.2, -1.2, -0.4), (1.2, 1.2, 0.4), size=(20000, 3))
    x, y, z = (v.reshape(100, 200) for v in pts.T)
    one_by_one = np.any([g.inside(x, y, z) for g in group.geometries], axis=0)
    assert 0.2 < one_by_one.mean() < 0.8
    np.testing.assert_array_equal(balls.inside(group)(x, y, z), one_by_one)


def test_only_large_groups_of_spheres_are_taken_this_way():
    assert not balls.many(em.Sphere(radius=1))
    few = em.GeometryGroup(geometries=_group(em).geometries[:balls.MANY - 1])
    assert not balls.many(few)
    mixed = em.GeometryGroup(geometries=(*_group(em).geometries, em.Box(size=(1, 1, 1))))
    assert not balls.many(mixed)
    assert not balls.many(_group(em, radii=tuple(np.linspace(0.05, 0.06, balls.RADII + 1))))


@pytest.mark.parametrize("name", ("own", "tidy3d"))
def test_the_conducting_components_are_the_same(name, monkeypatch):
    sim = _slab(_library(name))
    copy = media.pec_point_sample_sim(sim)
    quick = {key: media.conducting(copy, key) for key in COORD_KEYS}
    owner = media.conductors_at(sim, {k: np.flatnonzero(v) for k, v in
                                      zip(media.E_KEYS, quick.values())})
    cut = conformal.Cut(sim)
    edges = media.conducting_edges(copy)
    monkeypatch.setattr(balls, "MANY", 10 ** 9)
    for value, slow in zip(edges, media.conducting_edges(copy)):
        np.testing.assert_array_equal(value, slow)
    for key, value in quick.items():
        slow = media.conducting(copy, key)
        assert 0.05 < slow.mean() < 0.9
        np.testing.assert_array_equal(value, slow)
    for key, value in media.conductors_at(sim, {k: np.flatnonzero(v) for k, v in
                                                zip(media.E_KEYS, quick.values())}).items():
        np.testing.assert_array_equal(owner[key], value)
        assert set(np.unique(value)) <= {0}
    one_by_one = conformal.Cut(sim)
    assert cut.n_cut == one_by_one.n_cut > 1000
    for a, b in zip(cut.windows, one_by_one.windows, strict=True):
        np.testing.assert_array_equal(a.solid, b.solid)
        for (cells, part), (cells_b, part_b) in zip(a.cuts, b.cuts, strict=True):
            np.testing.assert_equal(cells, cells_b)
            np.testing.assert_array_equal(part, part_b)
