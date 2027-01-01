# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The modes of a cross-section (openem.guide, "modes" in a description) against exact solutions."""

import json

import numpy as np
import pytest
from scipy.optimize import brentq

from openem import guide, spec

C = 299.792458                                                          # mm GHz


def _hollow(**more) -> dict:
    """A rectangular guide of 22.86 x 10.16 mm."""
    return {"unit": "mm", "frequency": {"min": 14, "max": 16, "points": 3},
            "objects": [{"shape": "box", "center": [0, 0, 0], "size": [22.86, 10.16, 50], "material": "air"}],
            "modes": {"axis": "z", "number": 3}, "boundaries": {"x": "pec", "y": "pec"}, **more}


def _solved(d: dict) -> guide.Guided:
    return guide.solve(spec.build(d))


def test_a_hollow_guide():
    found = _solved(_hollow(mesh={"cells_per_wavelength": 60}))
    exact = np.array([[np.sqrt(1 - (C / 2 / f * np.hypot(m / 22.86, n / 10.16)) ** 2 + 0j).real
                       for m, n in ((1, 0), (2, 0), (0, 1))] for f in (14, 15, 16)])
    exact = exact[:, exact[0] > 0]                       # the third one does not travel at 14 GHz
    assert found.index.shape == exact.shape == (3, 2)
    assert not [n for n in spec.build(_hollow()).notes if "run time" in n]      # nothing is stepped in time
    assert np.allclose(found.index ** 2, exact ** 2, rtol=0, atol=8e-4)     # the grid moves the cut-off
    assert np.allclose(found.group_index * found.index, 1, rtol=1e-3)       # of any hollow guide
    assert np.allclose(found.loss, 0, atol=1e-6) and found.impedance is None
    assert np.allclose(found.te, 0, atol=1e-6)                           # E along y
    # the field of TE10 is half a sine along x and the same along y
    x, y = found.lines
    size = found.field[..., 0]
    assert size.shape == (x.size, y.size)
    assert np.allclose(size / size.max(), np.cos(np.pi * x / 22860)[:, None], atol=6e-3)


@pytest.mark.parametrize("axis", "xyz")
def test_a_cable_loses_what_its_metal_and_its_filling_take(axis):
    def turned(v):                                       # a vector with the cable along z, along this axis
        return v[3 - "xyz".index(axis) - 1:] + v[:3 - "xyz".index(axis) - 1]

    filling = {"permittivity": 2.25, "loss_tangent": 1e-3}
    round_ = {"shape": "cylinder", "center": [0, 0, 0], "length": 9, "axis": axis}
    across = "xyz".replace(axis, "")
    found = _solved({
        "unit": "mm", "frequency": {"min": 10, "max": 10, "points": 1}, "background": {"permittivity": 2.25},
        "objects": [{"shape": "box", "center": [0, 0, 0], "size": turned([6, 6, 9]), "material": "pec"},
                    {**round_, "radius": 2.3, "material": filling},
                    {**round_, "radius": 1, "material": {"conductivity": 5.8e7}}],
        "modes": {"axis": axis, "number": 1}, "boundaries": {a: "pec" for a in across},
        "mesh": {"conformal": True, "cells_per_wavelength": 200}})
    z0 = 376.730313668 / (2 * np.pi * 1.5) * np.log(2.3)
    resistance = np.sqrt(np.pi * 10e9 * 4e-7 * np.pi / 5.8e7) / (2 * np.pi * 1e-3)
    loss = guide.DB * (resistance / (2 * z0) + np.pi * 10e9 * 1.5 / 299792458 * 1e-3)
    assert found.index[0, 0].real == pytest.approx(1.5, abs=1e-3)
    assert found.impedance[0, 0].real == pytest.approx(z0, rel=3e-3)
    assert found.loss[0, 0] == pytest.approx(loss, rel=5e-3)


def _slab(**more) -> dict:
    """A slab of glass, 0.3 um thick, in air: a guide of two dimensions."""
    return {"unit": "um", "wavelength": {"min": 1.55, "max": 1.55, "points": 1},
            "objects": [{"shape": "box", "center": [0, 0, 0], "size": [5, 1, 0.3],
                         "material": {"permittivity": 2.25}}],
            "modes": {"axis": "x", "number": 2}, "domain": {"center": [0, 0, 0], "size": [1, 0.1, 6]},
            "boundaries": {"y": "periodic", "z": "pml"},
            "mesh": {"one_cell": "y", "cells_per_wavelength": 40}, **more}


def _of_a_slab(polarization: str) -> float:
    k, factor = 2 * np.pi / 1.55, {"TE": 1.0, "TM": 2.25}[polarization]
    return brentq(lambda n: np.sqrt(2.25 - n * n) * np.tan(0.15 * k * np.sqrt(2.25 - n * n))
                  - factor * np.sqrt(n * n - 1), 1.0001, 1.4999)


def test_a_slab_between_open_sides():
    found = _solved(_slab())
    assert found.index[0].real == pytest.approx([_of_a_slab("TE"), _of_a_slab("TM")], abs=5e-4)
    assert found.te[0] == pytest.approx([1, 0], abs=1e-6)                # E along y, and along z
    tm = _solved(_slab(modes={"axis": "x", "number": 1, "near_index": 1.05}))
    assert tm.index[0, 0].real == pytest.approx(_of_a_slab("TM"), abs=5e-4)


def _film() -> dict:
    """12 nm of a metal between two layers of 4 nm of a dielectric in air, at 290 nm."""
    def layer(at, size, material):
        return {"shape": "box", "center": [0, at, 0], "size": [3000, size, 30], "material": material}

    return {"unit": "nm", "wavelength": {"min": 290, "max": 290, "points": 1},
            "objects": [layer(0, 20, {"permittivity": 4}),
                        layer(0, 12, {"permittivity": -11.2251, "permittivity_imag": 1.5705})],
            "modes": {"axis": "x", "number": 2, "near_index": 1.4},
            "domain": {"center": [0, 0, 0], "size": [3000, 800, 10]},
            "boundaries": {"y": "pec", "z": "periodic"}, "mesh": {"one_cell": "z", "min_cells": {}}}


def _of_the_film(even: bool, start: complex) -> complex:
    """The index of a wave bound to it, whose magnetic field is the same on both sides, or opposite."""
    k, e_film, e_side = 2 * np.pi / 290, -11.2251 + 1.5705j, 4.0

    def left(n):
        fade = [k * np.sqrt(n * n - e + 0j) for e in (e_film, e_side, 1.0)]
        here, slope = np.cosh(6 * fade[0]), fade[0] * np.sinh(6 * fade[0])
        here, slope = (here, slope) if even else (slope / fade[0], fade[0] * here)
        slope, turn = slope / e_film, 4 * fade[1]                        # both are continuous
        return (here * fade[1] / e_side * np.sinh(turn) + slope * np.cosh(turn)
                + fade[2] * (here * np.cosh(turn) + slope * e_side / fade[1] * np.sinh(turn)))

    a, b = start, start * 1.001
    for _ in range(50):
        if abs(b - a) < 1e-13:
            break
        a, b = b, b - left(b) * (b - a) / (left(b) - left(a))
    return b


def test_waves_bound_to_a_metal_film():
    found = _solved(_film()).index[0]
    exact = [_of_the_film(False, 1.4 + 0.1j), _of_the_film(True, 1.02 + 1e-3j)]
    assert exact[0] == pytest.approx(1.4207 + 0.1175j, abs=1e-3)
    assert found == pytest.approx(exact, abs=2.5e-3)


def test_fewer_modes_where_fewer_travel():
    d = _hollow(frequency={"min": 8, "max": 12, "points": 101}, modes={"axis": "z", "number": 5})
    found = _solved(d)
    assert found.index.shape == (guide.FREQUENCIES, 1)
    assert found.freqs[[0, -1]] == pytest.approx([8e9, 12e9])
    with pytest.raises(ValueError, match="propagate"):
        _solved(_hollow(frequency={"min": 5, "max": 6, "points": 2}))


@pytest.mark.parametrize("more, said", [
    ({"ports": [{"name": "p", "center": [0, 0, 0], "size": [1, 1, 0], "voltage_axis": "x"}]},
     "leave out ports"),
    ({"monitors": [{"name": "m", "type": "field", "center": [0, 0, 0], "size": [9, 9, 0]}]}, "leave out"),
    ({"resonances": {}}, "leave out resonances"),
    ({"solver": "fem"}, "does not have the modes of a cross-section"),
    ({"modes": {"axis": "z", "number": 0}}, "from 1 to 50"),
    ({"modes": {"number": 2}}, "axis"),
    ({"boundaries": {"x": ["pec", "pml"], "y": "pec"}}, "absorb alike"),
    ({"boundaries": {"x": "periodic", "y": "pec"}}, "one_cell"),
    ({"mesh": {"cells_per_wavelength": 2000}}, "is the most"),
])
def test_what_it_refuses(more, said):
    with pytest.raises(spec.SpecError, match=said):
        spec.build(_hollow(**more))


def test_the_results_of_a_run(tmp_path):
    from openem.ui import studio

    done = studio.run(_hollow(), tmp_path)
    assert done["time_steps"] == 0 and done["cells"] > 0
    got = studio.results(tmp_path)
    assert got["modes"]["freq"] == [14e9, 15e9, 16e9] and got["modes"]["axes"] == "xy"
    first = got["modes"]["modes"][0]
    assert first["index"][0] == pytest.approx(0.8832, abs=4e-3) and first["share_of_e_along_x"][0] < 1e-6
    # the effective area of a field that is half a sine along one side: 2/3 of the opening
    assert first["area"][0] == pytest.approx(22.86 * 10.16 * 2 / 3, rel=0.02)
    assert "impedance_ohm" not in first
    assert [(f["run"], f["normal"], f["position"]) for f in got["fields"]] == [
        ("mode 0", "z", 0), ("mode 1", "z", 0)]
    assert json.dumps(studio.overview(tmp_path)["modes"]) == json.dumps(got["modes"])
