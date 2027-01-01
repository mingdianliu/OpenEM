# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Circularly polarized plane waves in a description.

With the thumb of the right hand along the direction of travel, the electric field of a wave that turns to the
right turns as the fingers do. In fields ``exp(-i w t)`` it is ``u + i v`` with ``u x v`` along the direction
of travel, so ``Im(E x E*)`` points the other way.

**In empty space** the field is that, along every axis, whichever way the wave is tilted. **On glass** the
powers that turn to either side are ``|(r_s + r_p) / 2|^2`` and ``|(r_s - r_p) / 2|^2`` of Fresnel's
coefficients. **Around a ball** the cross-sections are those of a wave polarized along a line, since a ball
has no side.
"""
import json

import numpy as np
import pytest
from test_scattering import C0, ball, cross_sections, mie

import openem
from openem import spec
from openem.nb import backend
from openem.ui import studio


@pytest.fixture(autouse=True, params=["gpu", "cpu"])
def engine(request, monkeypatch, tmp_path):
    """The solver a test runs on."""
    if request.param == "gpu":
        pytest.importorskip("cupy")
    monkeypatch.setenv("OPENEM_ENGINE", request.param)
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path / "work")
    return request.param


def cell(axis="z", direction="-", turn="right", angle=0.0, towards="x", glass=1.0, cells=20) -> dict:
    """A cell of 8 mm by 8 mm and 60 mm along the axis at 10 GHz, with glass on the far side of its middle."""
    w, sign = "xyz".index(axis), 1.0 if direction == "+" else -1.0
    size, block, middle = [8.0] * 3, [8.0] * 3, [0.0] * 3
    size[w], block[w], middle[w] = 60.0, 60.0, 30.0 * sign
    cut, here = [8.0] * 3, [0.0] * 3
    cut[(w + 1) % 3], here[w] = 0.0, -8.0 * sign
    cut[w] = 2.0
    return {
        "unit": "mm", "frequency": {"min": 9.95, "max": 10.05, "points": 3, "unit": "GHz"},
        "domain": {"center": [0, 0, 0], "size": size},
        "objects": [{"name": "glass", "shape": "box", "center": middle, "size": block,
                     "material": {"permittivity": glass}}],
        "boundaries": {a: "pml" if a == axis else "periodic" for a in "xyz"},
        "sources": [{"type": "plane_wave", "axis": axis, "direction": direction, "position": -18 * sign,
                     "polarization": turn, **({"angle": angle, "towards": towards} if angle else {})}],
        "monitors": [{"name": "cut", "type": "field", "center": here, "size": cut, "frequencies": [10.0]},
                     {"name": "back", "type": "diffraction", "axis": axis, "position": -24 * sign,
                      "direction": "-+"[direction == "-"], "frequencies": [10.0]},
                     {"name": "on", "type": "diffraction", "axis": axis, "position": 20 * sign,
                      "direction": direction, "frequencies": [10.0]}],
        "mesh": {"cells_per_wavelength": cells}}


@pytest.mark.parametrize("axis, direction, turn, angle, towards", [
    ("z", "+", "right", 0, "x"), ("z", "-", "right", 0, "x"), ("x", "-", "left", 0, "y"),
    ("y", "+", "right", 0, "x"), ("z", "-", "right", 35, "x"), ("z", "+", "left", -35, "y"),
    ("x", "+", "right", 35, "z"), ("x", "-", "right", -35, "y"), ("y", "-", "left", 35, "z"),
    ("y", "+", "right", 35, "x")])
def test_the_field_turns_as_the_fingers_of_that_hand(axis, direction, turn, angle, towards):
    built = spec.build(cell(axis, direction, turn, angle, towards))
    assert any("twice the intensity" in note for note in built.notes)
    seen = openem.run(built.sim, verbose=False)["cut"]
    e = np.array([complex(getattr(seen, c).isel(f=0).sel(x=at[0], y=at[1], z=at[2], method="nearest"))
                  for at in [built.sim.monitors[0].center] for c in ("Ex", "Ey", "Ez")])
    sign = 1.0 if direction == "+" else -1.0
    way = np.zeros(3)
    way["xyz".index(axis)] = sign * np.cos(np.radians(angle))
    way["xyz".index(towards)] += np.sin(np.radians(angle))
    turned = -np.imag(np.cross(e, np.conj(e))) / np.sum(np.abs(e) ** 2)
    assert np.allclose(turned, way if turn == "right" else -way, atol=0.02)


@pytest.mark.parametrize("axis, direction, towards, angle", [
    ("z", "-", "x", 0.0), ("z", "-", "x", 45.0), ("z", "+", "y", 45.0), ("x", "-", "z", -60.0),
    ("y", "+", "z", 45.0)])
def test_glass_turns_a_part_of_the_wave_the_other_way(axis, direction, towards, angle, tmp_path):
    n, a = 1.5, np.radians(abs(angle))
    c, d = np.cos(a), np.sqrt(1 - (np.sin(a) / n) ** 2)
    power = 2 * np.sqrt(n * c * d)
    back = (c - n * d) / (c + n * d), (n * c - d) / (n * c + d)         # s, and p as seen along the wave
    on = power / (c + n * d), power / (d + n * c)
    d = cell(axis, direction, "right", angle, towards, n ** 2, 40)
    studio.run(d, tmp_path)
    found = {m["monitor"]: m for m in studio.results(tmp_path)["diffraction"]}
    json.dumps(found)
    for name, (s, p) in (("back", back), ("on", on)):
        right, total = float(np.sum(found[name]["right"])), float(np.sum(found[name]["power"]))
        assert right == pytest.approx((s + p) ** 2 / 4, abs=3e-3)
        assert total - right == pytest.approx((s - p) ** 2 / 4, abs=3e-3)
    told = studio.orders(tmp_path, "on")
    assert np.isclose(np.sum([row["power_right"] for row in told["orders"]]), right)


@pytest.mark.parametrize("tilt", [{}, {"angle": 40.0, "towards": "y"}])
def test_a_ball_has_the_cross_sections_of_any_polarization(tilt):
    k = 2 * np.pi * 1e10 / C0
    want = {name: v / k ** 2 for name, v in mie(k * 5e-3).items()}
    got = cross_sections(spec.build(ball("pec", polarization="left", **tilt)))
    for name in ("scattering_m2", "radar_back_m2", "radar_forward_m2"):
        assert got[name] == pytest.approx(want[name], rel=0.06)
    assert abs(got["absorption_m2"]) < 2e-3 * want["scattering_m2"]


def test_a_hand_is_right_or_left():
    d = cell()
    d["sources"][0]["polarization"] = "circular"
    with pytest.raises(spec.SpecError, match="polarization"):
        spec.build(d)
    dipole = cell()
    dipole["sources"] = [{"type": "dipole", "center": [0, 0, 0], "polarization": "right"}]
    with pytest.raises(spec.SpecError, match="polarization"):
        spec.build(dipole)
