# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A plane wave in a box around an object, by a description (``"box"`` of a ``plane_wave``): what the
object scatters and absorbs, against the exact series of a sphere, and where the box lies."""

import numpy as np
import pytest

import openem
from openem import farfield, spec

C0 = farfield.C0


@pytest.fixture(autouse=True)
def _on_the_processor(monkeypatch):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")


def mie(x: float, m: complex = None) -> dict:
    """The cross-sections of a sphere times ``k^2``, from its exact series (Bohren and Huffman, Absorption
    and Scattering of Light by Small Particles, 1983, chapter 4): ``x`` is ``k`` times the radius, ``m``
    the index of the sphere over that around it, and None a perfect conductor."""
    from scipy.special import spherical_jn, spherical_yn

    n = np.arange(1, int(x + 4 * x ** (1 / 3) + 10))

    def psi(z):                                     # z j(z) and its derivative
        j = spherical_jn(n, z)
        return z * j, j + z * spherical_jn(n, z, True)

    (p, dp), y = psi(x), spherical_yn(n, x)
    xi, dxi = p + 1j * x * y, dp + 1j * (y + x * spherical_yn(n, x, True))
    if m is None:
        a, b = dp / dxi, p / xi
    else:
        q, dq = psi(complex(m * x))
        a = (m * q * dp - p * dq) / (m * q * dxi - xi * dq)
        b = (q * dp - m * p * dq) / (q * dxi - m * xi * dq)
    w = 2 * n + 1
    scattering, extinction = (2 * np.pi * np.sum(w * v) for v in (abs(a) ** 2 + abs(b) ** 2, (a + b).real))
    return {"scattering_m2": scattering, "absorption_m2": extinction - scattering,
            "radar_back_m2": np.pi * abs(np.sum(w * (-1.0) ** n * (a - b))) ** 2,
            "radar_forward_m2": np.pi * abs(np.sum(w * (a + b))) ** 2}


def ball(material, background="air", **wave) -> dict:
    """A sphere of 5 mm radius off the origin, in a wave of 10 GHz that runs towards -x."""
    return {"unit": "mm", "frequency": {"min": 9.9, "max": 10.1, "points": 3, "unit": "GHz"},
            "background": background,
            "objects": [{"name": "ball", "shape": "sphere", "center": [1, 2, 3], "radius": 5,
                         "material": material}],
            "sources": [{"type": "plane_wave", "axis": "x", "direction": "-", "polarization": "z",
                         "box": "auto", **wave}],
            "monitors": [{"name": "far", "type": "far_field", "frequencies": [10.0]}],
            "mesh": {"cells_per_wavelength": 12, "conformal": material == "pec"}}


def cross_sections(built) -> dict:
    data = openem.run(built.sim, verbose=False)
    record, = built.far_fields
    pat, = farfield.from_data(data, record)
    return farfield.cross_sections(pat, record["wave"],
                                   float(data[record["wave"]["taken"]].flux.values.item()))


@pytest.mark.parametrize("material, outside, off", [
    ("pec", 1.0, 0.04), ({"permittivity": 2.0, "conductivity": 0.5}, 1.0, 0.06), ("pec", 1.5, 0.1)])
def test_a_sphere_scatters_what_the_exact_series_says(material, outside, off):
    built = spec.build(ball(material, {"permittivity": outside ** 2}))
    got = cross_sections(built)
    k = 2 * np.pi * 1e10 / C0 * outside
    m = None
    if material != "pec":
        m = np.sqrt(2.0 + 0.5j / (2 * np.pi * 1e10 * 8.8541878128e-12)) / outside
        # the series is written for fields that go with exp(-i w t): a loss is a positive imaginary part
    want = {name: value / k ** 2 for name, value in mie(k * 5e-3, m).items()}
    print({name: got[name] / want[name] for name in want if want[name] > 1e-12})
    for name, value in want.items():
        assert got[name] == pytest.approx(value, abs=off * max(value, 0.3 * want["scattering_m2"])), name
    assert got["extinction_m2"] == pytest.approx(got["scattering_m2"] + got["absorption_m2"])
    if material == "pec":                       # the closed surface around it loses nothing on the grid
        assert abs(got["absorption_m2"]) < 1e-4 * got["scattering_m2"]
    assert got["radar_largest_m2"] >= max(got["radar_back_m2"], got["radar_forward_m2"])


@pytest.mark.parametrize("polarization", ["y", "z"])
def test_a_wave_at_an_angle_finds_the_same_sphere(polarization):
    """A sphere looks the same from everywhere: at 40 degrees from the axis it scatters what the series
    says, and the strongest and the weakest direction turn with the wave."""
    built = spec.build(ball("pec", angle=40.0, towards="y", polarization=polarization))
    got = cross_sections(built)
    k = 2 * np.pi * 1e10 / C0
    want = {name: value / k ** 2 for name, value in mie(k * 5e-3).items()}
    for name in ("scattering_m2", "radar_back_m2", "radar_forward_m2"):
        assert got[name] == pytest.approx(want[name], abs=0.07 * max(want[name], 0.3 * want["scattering_m2"]))
    assert abs(got["absorption_m2"]) < 1e-4 * got["scattering_m2"]
    way, intensity = farfield.arrival(built.far_fields[0]["wave"], 1e10)
    assert way == pytest.approx([-np.cos(np.radians(40)), np.sin(np.radians(40)), 0], abs=1e-9)
    assert intensity == pytest.approx(spec.WAVE_INTENSITY / np.cos(np.radians(40)))
    low, _ = farfield.arrival(built.far_fields[0]["wave"], 9.9e9)
    assert low[1] == pytest.approx(np.sin(np.radians(40)) * 10 / 9.9)


@pytest.mark.parametrize("ground", ["pec", {"permittivity": 4.0, "conductivity": 0.3}])
def test_layers_alone_scatter_nothing(ground):
    """A description with nothing but layers: the box holds the wave with all that the layers send back
    and let through, on the grid that the description makes, and outside the box there is nothing."""
    d = ball("pec", axis="z", direction="-", polarization="x", angle=35.0, towards="x")
    d["domain"] = {"center": [0, 0, 0], "size": [50, 44, 40]}
    d["objects"] = [{"name": "ground", "shape": "box", "center": [0, 0, -30], "size": [90, 90, 50],
                     "material": ground},
                    {"name": "coating", "shape": "box", "center": [0, 0, -2], "size": [90, 90, 6],
                     "material": {"permittivity": 2.5}}]
    d["monitors"] = [{"name": "above", "type": "flux", "center": [0, 0, 16], "size": [40, 40, 0]},
                     {"name": "inside", "type": "flux", "center": [0, 0, 4], "size": [6, 6, 0]}]
    d["mesh"] = {"cells_per_wavelength": 12, "max_step": {"coating": [1.1, 1.6, 2.0]}}
    built = spec.build(d)
    cells = [np.diff(x) for x in built.sim.grid.boundaries.to_list]
    data = openem.run(built.sim, verbose=False)
    through = {name: np.abs(np.asarray(data[name].flux)).max() for name in ("above", "inside")}
    print(through, [round(float(c.max() / c.min()), 2) for c in cells])
    share = 1.0 if ground == "pec" else through["inside"] / (36e-6 * spec.WAVE_INTENSITY)
    assert through["above"] < 1e-9 * 1600e-6 * spec.WAVE_INTENSITY and 0.3 < share <= 1.0


def test_finite_elements_take_no_layer_that_the_wave_passes():
    """Theirs is the wave of a uniform medium, which a layer without end does not leave as it is."""
    d = ball("pec", axis="z", direction="-", polarization="x", angle=35.0, towards="x")
    d |= {"solver": "fem", "mesh": {"order": 2}, "domain": {"center": [0, 0, 0], "size": [50, 44, 40]}}
    d["objects"].append({"name": "ground", "shape": "box", "center": [0, 0, -30], "size": [90, 90, 50],
                         "material": {"permittivity": 2.25}})
    with pytest.raises(spec.SpecError, match='"fem" does not have a plane wave that passes.*ground'):
        spec.build(d)


def test_the_box_lies_between_the_objects_and_the_absorber():
    built = spec.build(ball("pec"))
    source, = built.sim.sources
    low, high = (np.asarray(b) * 1e-3 for b in source.bounds)
    half = 0.5 * C0 / 1e10 * 1e3                       # the air around a scatterer
    assert np.allclose(high - [6, 7, 8], half / 3) and np.allclose([-4, -3, -2] - low, half / 3)
    record, = built.far_fields
    assert np.all(np.asarray(record["high"]) * 1e-3 > high) and np.all(np.asarray(record["low"]) * 1e-3 < low)
    assert record["wave"]["axis"] == "x" and record["wave"]["direction"] == "-"
    mine = spec.build(ball("pec", box={"center": [1, 2, 3], "size": [24, 22, 20]})).sim.sources[0]
    assert np.allclose(mine.bounds, 1e3 * np.array([[-11, -9, -7], [13, 13, 13]]))


def test_a_layer_goes_through_the_box_and_a_body_does_not():
    """A particle on a substrate without end: the box is around the particle and holds the faces of the
    substrate across the wave. The far field is that beside the sheet; a sheet that ends in the absorber has
    none."""
    d = ball({"permittivity": 4.0}, axis="z", polarization="x")
    d["domain"] = {"center": [0, 0, 5], "size": [40, 40, 50]}
    d["objects"].append({"name": "sheet", "shape": "box", "center": [0, 0, -4], "size": [100, 100, 4],
                         "material": {"permittivity": 2.0}})
    assert np.allclose(spec.build(d).far_fields[0]["layers"]["edges"], [-6e3, -2e3])
    d["objects"][-1]["size"] = [40, 40, 4]
    with pytest.raises(spec.SpecError, match="no air between the objects and the absorber|goes? through"):
        spec.build(d)
    d["objects"][-1]["size"] = [100, 100, 4]
    d["monitors"] = []
    low, high = (np.asarray(b) * 1e-3 for b in spec.build(d).sim.sources[0].bounds)
    assert low[2] < -6 and high[2] > 8 and low[0] > -20 and high[0] < 20


def test_a_rod_without_end_takes_a_box_without_end():
    d = ball({"permittivity": 4.0})
    d["boundaries"] = {"x": "pml", "y": "pml", "z": "periodic"}
    d["domain"] = {"center": [0, 0, 1], "size": [40, 40, 2]}
    d["objects"] = [{"name": "rod", "shape": "cylinder", "axis": "z", "center": [0, 0, 1], "radius": 4,
                     "length": 10, "material": {"permittivity": 4.0}}]
    d["monitors"] = []
    low, high = spec.build(d).sim.sources[0].bounds
    assert low[2] == -np.inf and high[2] == np.inf and np.isfinite([*low[:2], *high[:2]]).all()


@pytest.mark.parametrize("change, message", [
    ({"position": 3.0}, 'takes either "position"'),
    ({"angle": 20.0}, 'needs "towards"'),
    ({"box": {"center": [1, 2, 3], "size": [9, 20, 20]}}, "has to hold the objects"),
    ({"box": {"center": [1, 2, 3], "size": [200, 20, 20]}}, "has to hold the objects"),
    ({"box": {"center": [1, 2, 3], "size": [39.8, 20, 20]}}, "lines between the objects"),
    ({"box": {"center": [1, 2, 3], "size": [0, 20, 20]}}, "greater than 0")])
def test_what_a_box_cannot_be(change, message):
    with pytest.raises(spec.SpecError, match=message):
        spec.build(ball("pec", **change))


def test_what_goes_with_a_box():
    d = ball("pec")
    d["sources"].append({"type": "dipole", "center": [20, 2, 3], "polarization": "z"})
    with pytest.raises(spec.SpecError, match="the only source"):
        spec.normalize(d)
    d = ball("pec")
    d["boundaries"] = {"x": "pml", "y": ["pec", "pml"], "z": "pml"}
    with pytest.raises(spec.SpecError, match="needs open space around it"):
        spec.normalize(d)
    d = ball("pec", {"permittivity": 2.0, "conductivity": 0.1})
    with pytest.raises(spec.SpecError, match="background that absorbs"):
        spec.build(d)
