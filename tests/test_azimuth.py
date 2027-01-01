# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A plane wave of a description that is tilted towards any side: ``"towards"`` in degrees.

**In empty space** it goes where the two angles say. **On glass** it comes back with Fresnel's shares,
whatever the azimuth. **A model that is turned** together with the azimuth scatters the same: two balls in a
box, a block by a quarter turn, and a square lattice of rods, whose cell turned by 45 degrees holds two.
"""
import numpy as np
import pytest
from test_circular_waves import cell
from test_scattering import cross_sections

import openem
from openem import spec
from openem.nb import backend
from openem.scene import waves
from openem.ui import studio


@pytest.fixture(autouse=True, params=["gpu", "cpu"])
def engine(request, monkeypatch, tmp_path):
    """The solver a test runs on."""
    if request.param == "gpu":
        pytest.importorskip("cupy")
    monkeypatch.setenv("OPENEM_ENGINE", request.param)
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path / "work")
    return request.param


def way(axis: str, direction: str, angle: float, azimuth: float) -> np.ndarray:
    """The direction of travel."""
    out, (t, p) = np.zeros(3), np.radians([angle, azimuth])
    out[[d for d in range(3) if "xyz"[d] != axis]] = np.sin(t) * np.cos(p), np.sin(t) * np.sin(p)
    out["xyz".index(axis)] = np.cos(t) if direction == "+" else -np.cos(t)
    return out


@pytest.mark.parametrize("axis, direction, turn, angle, azimuth", [
    ("z", "+", "right", 35, 30), ("z", "-", "right", 35, 110), ("y", "+", "left", 35, 30),
    ("y", "-", "right", -35, 30), ("x", "+", "right", 35, 215), ("x", "-", "left", 35, -60)])
def test_a_wave_goes_and_turns_as_it_is_told(axis, direction, turn, angle, azimuth):
    built = spec.build(cell(axis, direction, turn, angle, azimuth))
    seen = openem.run(built.sim, verbose=False)["cut"]
    e = np.array([complex(getattr(seen, c).isel(f=0).sel(x=at[0], y=at[1], z=at[2], method="nearest"))
                  for at in [built.sim.monitors[0].center] for c in ("Ex", "Ey", "Ez")])
    turned = -np.imag(np.cross(e, np.conj(e))) / np.sum(np.abs(e) ** 2)
    sign = 1 if turn == "right" else -1
    assert np.allclose(turned, sign * way(axis, direction, angle, azimuth), atol=0.02)


@pytest.mark.parametrize("axis, direction, azimuth, polarization", [
    ("z", "-", 30.0, "p"), ("y", "+", 200.0, "s")])
def test_glass_sends_back_what_fresnel_says(axis, direction, azimuth, polarization, tmp_path):
    n, a = 1.5, np.radians(50.0)
    c, d = np.cos(a), np.sqrt(1 - (np.sin(a) / n) ** 2)
    back = ((n * c - d) / (n * c + d) if polarization == "p" else (c - n * d) / (c + n * d)) ** 2
    studio.run(cell(axis, direction, polarization, 50.0, azimuth, n ** 2, 24), tmp_path)
    res = studio.results(tmp_path)
    found = {m["monitor"]: np.sum(m["power"]) for m in res["diffraction"]}
    print("FRESNEL", polarization, back, found)
    assert found["back"] == pytest.approx(back, abs=3e-3)
    assert found["on"] == pytest.approx(1 - back, abs=3e-3)
    assert res["incidence"]["towards"] == azimuth


def body(objects, **wave) -> dict:
    """Things in open space, in a wave of 10 GHz."""
    return {"unit": "mm", "frequency": {"min": 9.9, "max": 10.1, "points": 3, "unit": "GHz"},
            "objects": objects,
            "sources": [{"type": "plane_wave", "axis": "z", "direction": "-", "box": "auto", **wave}],
            "monitors": [{"name": "far", "type": "far_field", "frequencies": [10.0]}],
            "mesh": {"cells_per_wavelength": 14}}


def areas(description: dict) -> np.ndarray:
    got = cross_sections(spec.build(description))
    return np.array([got[name] for name in ("scattering_m2", "radar_back_m2", "radar_forward_m2",
                                            "radar_largest_m2")])


@pytest.mark.parametrize("polarization", ["p", "right"])
def test_two_balls_that_are_turned(polarization):
    def balls(turn: float) -> list:
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        return [{"name": name, "shape": "sphere", "center": [x * c - y * s, x * s + y * c, z], "radius": r,
                 "material": {"permittivity": 3.0}} for name, x, y, z, r in
                (("one", 7.0, 1.0, 2.0, 5.0), ("two", -7.0, 0.0, -2.0, 4.0))]

    along = areas(body(balls(0.0), angle=40, towards="x", polarization=polarization))
    turned = areas(body(balls(30.0), angle=40, towards=30, polarization=polarization))
    beside = areas(body(balls(0.0), angle=40, towards=30, polarization=polarization))
    print("BALLS", polarization, turned / along - 1, "not turned", beside / along - 1)
    assert np.allclose(turned, along, rtol=0.03)
    assert np.max(np.abs(beside / along - 1)) > 0.1                               # it does matter


def test_a_block_that_is_turned_by_a_quarter():
    """The grid is the same one, so the two agree to rounding."""
    def block(size) -> list:
        return [{"name": "block", "shape": "box", "center": [0, 0, 0], "size": size,
                 "material": {"permittivity": 4.0}}]

    here = areas(body(block([14.0, 6.0, 8.0]), angle=35, towards=25, polarization="p"))
    there = areas(body(block([6.0, 14.0, 8.0]), angle=35, towards=115, polarization="p"))
    print("BLOCK", there / here - 1)
    assert np.allclose(there, here, rtol=1e-4)


@pytest.mark.parametrize("polarization", ["p", "s"])
def test_a_lattice_that_is_turned(polarization, tmp_path):
    """Rods of 4 mm of radius on a square lattice of 12 mm: one in its cell, in a wave towards 45 degrees, or
    two in the cell with its sides along the diagonals, in a wave towards x."""
    a = 12.0

    def lattice(side: float, rods: list, towards) -> dict:
        return {"unit": "mm", "frequency": {"min": 9.9, "max": 10.1, "points": 3, "unit": "GHz"},
                "domain": {"center": [0, 0, 0], "size": [side, side, 44]},
                "objects": [{"name": f"rod{i}", "shape": "cylinder", "axis": "z", "center": [x, y, 0],
                             "radius": 4, "length": 8, "material": {"permittivity": 6.0}}
                            for i, (x, y) in enumerate(rods)],
                "boundaries": {"x": "periodic", "y": "periodic", "z": "pml"},
                "sources": [{"type": "plane_wave", "axis": "z", "direction": "-", "position": 13,
                             "angle": 30, "towards": towards, "polarization": polarization}],
                "monitors": [{"name": "back", "type": "diffraction", "axis": "z", "position": 18,
                              "direction": "+"},
                             {"name": "on", "type": "diffraction", "axis": "z", "position": -18,
                              "direction": "-"}],
                "mesh": {"cells_per_wavelength": 20}}

    def shares(description: dict, folder) -> np.ndarray:
        folder.mkdir()
        studio.run(description, folder)
        return np.array([np.sum(m["power"], axis=0) for m in studio.results(folder)["diffraction"]])

    one = shares(lattice(a, [(0, 0)], 45), tmp_path / "one")
    b = a / np.sqrt(8)
    two = shares(lattice(a * np.sqrt(2), [(-b, -b), (b, b)], "x"), tmp_path / "two")
    beside = shares(lattice(a, [(0, 0)], "x"), tmp_path / "beside")
    print("LATTICE", polarization, *(v.round(5).tolist() for v in (one, two, beside)))
    assert np.allclose(one.sum(axis=0), 1, atol=2e-3) and np.allclose(two.sum(axis=0), 1, atol=2e-3)
    assert np.allclose(one, two, atol=5e-4) and np.min(np.abs(one - beside)) > 1e-3


def test_what_a_description_says_of_it():
    """In degrees along an axis it is the wave towards that axis, and "p" and "s" are names for the axes."""
    def built(**more) -> tuple:
        d = cell("z", "-", "x", 30.0, "x")
        d["sources"][0].update(more)
        out = spec.build(d)
        return out, out.sim.sources[0]

    for axis, azimuth, pol in (("x", 0, "p"), ("x", 360, "s"), ("y", 90, "p"), ("y", 90, "s")):
        named, by_name = built(towards=axis, polarization=pol)
        told, by_angle = built(towards=azimuth, polarization=pol)
        assert named.spec["sources"][0]["polarization"] == (axis if pol == "p" else "yx"["xy".index(axis)])
        assert np.allclose(waves.travel(by_name), waves.travel(by_angle))
        assert np.allclose(waves.polarization(by_name), waves.polarization(by_angle))
        for a in "xy":
            sides = [getattr(b.sim.boundary_spec, a).minus for b in (named, told)]
            assert type(sides[0]) is type(sides[1])
            assert getattr(sides[0], "bloch_vec", 0) == pytest.approx(getattr(sides[1], "bloch_vec", 0))
    sides = built(towards=30, polarization="p")[0].sim.boundary_spec
    assert sides.y.minus.bloch_vec / sides.x.minus.bloch_vec == pytest.approx(np.tan(np.pi / 6))
    for more, what in (({"towards": 30}, 'in degrees the polarization'),
                       ({"towards": True}, "must be a number"),
                       ({"towards": 30, "angle": 0, "polarization": "p"}, "without a tilt"),
                       ({"towards": "z"}, "across its own")):
        with pytest.raises(spec.SpecError, match=what):
            built(**more)
    d = cell("z", "-", "p")
    with pytest.raises(spec.SpecError, match='needs "towards"'):
        spec.build(d)
