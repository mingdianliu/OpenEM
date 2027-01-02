# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A source that is smaller than the cross section sends from its own rectangle only.

What a plane wave from a rectangle radiates is known: the rectangle carries the electric current n x H
and the magnetic current -n x E of the wave, and the field of both is an integral over the rectangle."""

from __future__ import annotations

import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

import openem
from openem import scene as scene_mod

F0 = td.C_0 / 1.0
SIDES = (0.5, 0.8)
PULSE = td.GaussianPulse(freq0=F0, fwidth=0.1 * F0)


@pytest.fixture(params=["cpu", "gpu"])
def engine(request, monkeypatch, tmp_path):
    if request.param == "gpu":
        pytest.importorskip("cupy")
    else:
        monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))
    return request.param


def _turn(v, normal):
    """(across, across, along) in the order of the axes x, y, z."""
    return tuple(np.roll(np.asarray(v, dtype=object), normal - 2))


def _sim(normal=2, size=SIDES, sides=None, kind=td.PlaneWave, at=(0.6, -0.6), **more):
    across, pml = [a for a in range(3) if a != normal], td.Boundary.pml(num_layers=12)
    source = kind(size=_turn((*size, 0), normal), source_time=PULSE, **{"direction": "+", **more})
    edges = [pml] * 3
    for a in across:
        if sides is not None:
            edges[a] = sides
        elif "angle_theta" in more:
            edges[a] = td.Boundary.bloch_from_source(source=source, domain_size=2.4, axis=a)
    planes = [td.FieldMonitor(center=_turn((0, 0, z), normal), size=_turn((2.0, 2.0, 0), normal), freqs=[F0],
                              name=f"at{i}") for i, z in enumerate(at)]
    return td.Simulation(size=_turn((2.4, 2.4, 1.8), normal), run_time=6e-14, monitors=planes,
                         sources=[source], grid_spec=td.GridSpec.uniform(dl=0.05),
                         boundary_spec=td.BoundarySpec(x=edges[0], y=edges[1], z=edges[2]))


def _of(data, name):
    """The places (n, 3) of a monitor and the sizes (n, 3) of Ex, Ey, Ez there."""
    field = data[name]
    lines = (np.asarray(field.Ex.coords[a].values, dtype=float) for a in "xyz")
    places = np.meshgrid(*lines, indexing="ij")
    return (np.stack([p.ravel() for p in places], axis=1),
            np.stack([np.abs(getattr(field, c).values[..., 0]).ravel() for c in ("Ex", "Ey", "Ez")], axis=1))


def _radiated(places, normal, direction, pol):
    """The sizes of Ex, Ey, Ez (V/um) at the places for one watt through the rectangle; exp(-i w t)."""
    unit = np.eye(3)
    first, second = (unit[a] for a in range(3) if a != normal)
    way = unit[normal] * (1 if direction == "+" else -1)
    e = np.sqrt(2 * td.ETA_0 / (SIDES[0] * SIDES[1])) * (np.cos(pol) * first + np.sin(pol) * second)
    current, magnetic = np.cross(way, np.cross(way, e)) / td.ETA_0, -np.cross(way, e)
    (u, du), (v, dv) = (((np.arange(40) + 0.5) / 40 * s - s / 2, s / 40) for s in SIDES)
    spots = (u[:, None, None] * first + v[None, :, None] * second).reshape(-1, 3)
    r = places[:, None] - spots[None]
    d = np.linalg.norm(r, axis=-1, keepdims=True)
    r, kd = r / d, 2 * np.pi * d                            # the wavelength is 1 um
    green = np.exp(1j * kd) / (4 * np.pi * d) * du * dv
    of_current = 2j * np.pi * td.ETA_0 * ((1 + 1j / kd - 1 / kd ** 2) * current
                                          + (-1 - 3j / kd + 3 / kd ** 2) * (r @ current)[..., None] * r)
    of_magnetic = -(2j * np.pi - 1 / d) * np.cross(r, magnetic)
    return np.abs(((of_current + of_magnetic) * green).sum(axis=1))


CASES = {"z": (2, "+", 0.0), "minus_z": (2, "-", np.pi / 2), "between": (2, "+", 0.4), "x": (0, "+", 0.0)}


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_rectangle_radiates_what_the_integral_says(engine, case):
    """In front of it and behind it. The strength is 6.5 % high with 20 cells a wavelength and 3 % with 40,
    because the rim of the rectangle lies in half cells; the shape is right with both."""
    normal, direction, pol = CASES[case]
    data = openem.run(_sim(normal, direction=direction, pol_angle=pol))
    ours, exact = [], []
    for name in ("at0", "at1"):
        places, sizes = _of(data, name)
        ours.append(sizes)
        parts = [_radiated(p, normal, direction, pol) for p in np.array_split(places, 8)]
        exact.append(np.concatenate(parts))
    ours, exact = np.stack(ours), np.stack(exact)
    scale = (ours * exact).sum() / (exact ** 2).sum()
    off = np.linalg.norm(ours / scale - exact) / np.linalg.norm(exact)
    print("aperture", engine, case, "strength", scale, "shape off by", off)
    assert abs(scale - 1) < 0.08
    assert off < 0.03


WIDE = dict(waist_radius=3.0)
SMALL = {
    "plane": (td.PlaneWave, {}),
    "plane_at_an_angle": (td.PlaneWave, dict(angle_theta=0.3)),
    "beam": (td.GaussianBeam, WIDE),
    "astigmatic": (td.AstigmaticGaussianBeam, dict(waist_sizes=(3.0, 3.0))),
}


@pytest.mark.parametrize("kind", sorted(SMALL))
@pytest.mark.parametrize("normal", [0, 2], ids="xz")
def test_beside_the_rectangle_it_is_dark(engine, kind, normal):
    """One cell behind the source there is little more than 0.25 um from its rim. A wave over the whole
    plane would be as strong there as within the rectangle."""
    make, more = SMALL[kind]
    places, sizes = _of(openem.run(_sim(normal, kind=make, at=(0.05,), **more)), "at0")
    strength = (sizes ** 2).sum(axis=1)
    across = [a for a in range(3) if a != normal]
    away = np.max([np.abs(places[:, a]) - s / 2 for a, s in zip(across, SIDES)], axis=0)
    rest = strength[away > 0.25].mean() / strength[away < -0.1].mean()
    print("beside", engine, kind, normal, rest)
    assert rest < 0.06


def test_only_a_wave_over_the_whole_plane_goes_through_the_auxiliary_grid():
    for sides in (None, td.Boundary.periodic()):
        for size, fills in (((td.inf, td.inf), True), ((2.4, 2.4), True), ((3.0, td.inf), True),
                            (SIDES, False), ((td.inf, 0.8), False)):
            sc = scene_mod.from_simulation(_sim(size=size, sides=sides))
            assert (len(sc.sources), len(sc.mode_sources)) == ((1, 0) if fills else (0, 1))


def test_a_small_wave_of_a_fixed_angle_is_refused():
    fixed = dict(angle_theta=0.3, angular_spec=td.FixedAngleSpec())
    with pytest.raises(NotImplementedError, match="whole cross section"):
        scene_mod.from_simulation(_sim(sides=td.Boundary.periodic(), **fixed))
