# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Descriptions with what only periodic boundaries carry, from the description to what the page
shows of the run, on both solvers.

**A plane wave at an angle in an empty cell** goes one way only, whichever axis it travels
along, whichever way it is tilted and polarized: the monitors ahead of it find all of its power
at every frequency of the band, those behind it none.

**The same wave on a slab** reflects and passes as the formula of a slab says, at the angle the
wave has at each frequency (the cells keep one phase between them, so the angle follows the
frequency).

**One cell of a phased array**, driven through a port with a phase between the cells: no power
is lost, so the diffraction orders carry what the port does not get back, and the beam leaves
at the angle whose sine is ``phase / 360 * wavelength / period``.

Every test runs on the GPU solver where cupy is installed and on the numpy solver everywhere.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("tidy3d")

from openem.nb import backend  # noqa: E402
from openem.ui import studio  # noqa: E402

C0 = 299_792_458.0


@pytest.fixture(autouse=True, params=["gpu", "cpu"])
def engine(request, monkeypatch):
    """The solver a test runs on."""
    if request.param == "gpu":
        pytest.importorskip("cupy")
    monkeypatch.setenv("OPENEM_ENGINE", request.param)
    monkeypatch.setattr(backend, "WORK_DIR", backend.WORK_DIR)       # studio.run moves it
    return request.param


def _solve(description: dict, folder) -> dict:
    studio.run(description, folder)
    res = studio.results(folder)
    json.dumps(res)                       # everything the page gets is plain data
    return res


# ------------------------------------------------------------ a plane wave at an angle

def _cell(axis: str, direction: str, pol: str, angle: float, towards: str, band,
          slab: float | None = None) -> dict:
    """A cell of 12 by 8 mm across the wave and 60 mm along it. The wave starts 20 mm before
    the middle; a monitor of each kind lies 25 mm before the middle and 25 mm beyond it. With
    ``slab``, a relative permittivity, the 10 mm up to 20 mm beyond the middle are a slab of
    it; without, they are air like everything else."""
    w = "xyz".index(axis)
    sign = 1.0 if direction == "+" else -1.0
    size = [12.0, 12.0, 12.0]
    size[w] = 60.0
    size[[i for i in range(3) if i != w][1]] = 8.0

    def at(v: float) -> list:
        c = [0.0, 0.0, 0.0]
        c[w] = sign * v
        return c

    def across(thick: float) -> list:
        s = list(size)
        s[w] = thick
        return s

    back = "-" if direction == "+" else "+"
    return {
        "unit": "mm",
        "frequency": {"min": band[0], "max": band[1], "unit": "GHz", "points": 5},
        "materials": {"glass": {"permittivity": slab or 1.0}},
        "objects": [{"name": "slab", "shape": "box", "center": at(15.0), "size": across(10.0),
                     "material": "glass" if slab else "air"}],
        "sources": [{"type": "plane_wave", "axis": axis, "direction": direction,
                     "position": -sign * 20.0, "polarization": pol, "angle": angle,
                     "towards": towards}],
        "monitors": [
            {"name": "behind", "type": "flux", "center": at(-25.0), "size": across(0.0)},
            {"name": "beyond", "type": "flux", "center": at(25.0), "size": across(0.0)},
            {"name": "back", "type": "diffraction", "axis": axis, "position": -sign * 25.0,
             "direction": back},
            {"name": "on", "type": "diffraction", "axis": axis, "position": sign * 25.0,
             "direction": direction}],
        "domain": {"center": [0, 0, 0], "size": size},
        "boundaries": {a: ("pml" if a == axis else "periodic") for a in "xyz"},
        "mesh": {"cells_per_wavelength": 20}}


def _read(res: dict, sign: float = 1.0) -> dict:
    """Per monitor the power over the band: of the flux monitors towards the way the wave
    travels, of the diffraction monitors the orders as a dict."""
    out = {fl["monitor"]: sign * np.array(fl["value"]) for fl in res["flux"]}
    for dd in res["diffraction"]:
        assert dd["share_of"] == "wave"
        out[dd["monitor"]] = {tuple(o): (np.array(p), a)
                              for o, p, a in zip(dd["orders"], dd["power"], dd["angle"])}
    return out


@pytest.mark.parametrize("axis, direction, pol, angle, towards, band", [
    ("z", "+", "x", 30.0, "x", (9.0, 11.0)),          # p
    ("z", "-", "y", -30.0, "x", (9.0, 11.0)),         # s, downwards, towards -x
    ("z", "+", "x", 45.0, "y", (9.5, 10.5)),          # towards the second axis across the wave
    ("y", "+", "z", 40.0, "x", (9.6, 10.4)),
    ("x", "-", "z", 30.0, "z", (9.0, 11.0)),
    ("z", "+", "y", 75.0, "x", (9.9, 10.1)),
])
def test_a_plane_wave_at_an_angle_goes_one_way(axis, direction, pol, angle, towards, band,
                                               engine, tmp_path):
    res = _solve(_cell(axis, direction, pol, angle, towards, band), tmp_path)
    got = _read(res, 1.0 if direction == "+" else -1.0)
    inc = res["incidence"]
    assert inc["axis"] == axis and inc["towards"] == towards
    assert inc["angle"][2] == pytest.approx(angle, abs=1e-3)
    assert abs(inc["angle"][0]) > abs(angle) > abs(inc["angle"][-1])   # steeper at the low end
    forward = max(np.abs(got["beyond"] - 1).max(), np.abs(got["on"][0, 0][0] - 1).max())
    backward = max(np.abs(got["behind"]).max(), got["back"][0, 0][0].max())
    print(f"DESCRIPTIONS|{engine}|{axis}{direction} {angle:g} towards {towards} pol {pol}"
          f"|forward off by {forward:.1e}|backward {backward:.1e}")
    # close to grazing the pulse is long and its slow end is cut off by the end of the run
    assert forward < (5e-4 if abs(angle) > 60 else 5e-5) and backward < 5e-6
    assert list(got["on"]) == [(0, 0)] and list(got["back"]) == [(0, 0)]
    # the one order leaves at the angle the wave arrives at
    assert np.allclose(got["on"][0, 0][1], np.abs(inc["angle"]), atol=0.01)


def _slab(f, f0: float, angle: float, pol: str, eps: float, thick: float):
    """Power reflection and transmission of a slab in air at the frequencies ``f``, for a wave
    with the transverse wave number of ``angle`` (degrees) at ``f0``; ``pol`` "s" or "p"."""
    k0 = 2 * np.pi * np.asarray(f) / C0
    kt = 2 * np.pi * f0 / C0 * np.sin(np.radians(angle))
    k1, k2 = np.sqrt(k0 ** 2 - kt ** 2 + 0j), np.sqrt(eps * k0 ** 2 - kt ** 2 + 0j)
    r12 = (k1 - k2) / (k1 + k2) if pol == "s" else (eps * k1 - k2) / (eps * k1 + k2)
    turn = np.exp(2j * k2 * thick)
    r = r12 * (1 - turn) / (1 - r12 ** 2 * turn)
    t = (1 - r12 ** 2) * np.exp(1j * k2 * thick) / (1 - r12 ** 2 * turn)
    return np.abs(r) ** 2, np.abs(t) ** 2


@pytest.mark.parametrize("pol", ["s", "p"])
def test_a_slab_under_a_plane_wave_at_an_angle_follows_the_formula(pol, engine, tmp_path):
    """40 degrees at 10 GHz, which is 44.3 degrees at 9.2 GHz and 36.5 at 10.8, on a slab of
    relative permittivity 4, 10 mm thick, with 20 cells per wavelength."""
    d = _cell("z", "+", "y" if pol == "s" else "x", 40.0, "x", (9.2, 10.8), slab=4.0)
    res = _solve(d, tmp_path)
    got = _read(res)
    f = np.array(res["flux"][0]["freq"])
    want_r, want_t = _slab(f, 10e9, 40.0, pol, 4.0, 10e-3)
    r, t = -got["behind"], got["beyond"]
    print(f"DESCRIPTIONS|{engine}|slab {pol}|R off by {np.abs(r - want_r).max():.1e}"
          f"|T off by {np.abs(t - want_t).max():.1e}|R+T off by {np.abs(r + t - 1).max():.1e}")
    assert np.abs(r - want_r).max() < 0.006 and np.abs(t - want_t).max() < 0.006
    assert np.abs(r + t - 1).max() < 5e-4
    # the diffraction monitors say the same, each for the waves that travel its way
    assert np.abs(got["back"][0, 0][0] - r).max() < 5e-5
    assert np.abs(got["on"][0, 0][0] - t).max() < 5e-5
    assert np.allclose(got["on"][0, 0][1], res["incidence"]["angle"], atol=0.01)


# ------------------------------------------------------------ one cell of a phased array

def _array(phase: dict, period: float = 16.0) -> dict:
    """A patch 2 mm above a conducting floor, fed by a port to the floor, in a cell of
    ``period`` mm; ``phase`` is the phase between the cells in degrees per axis."""
    return {
        "unit": "mm", "frequency": {"min": 8, "max": 12, "unit": "GHz", "points": 9},
        "objects": [{"name": "patch", "shape": "box", "center": [0, 0, 2.0],
                     "size": [10.0, 8.0, 0.0], "material": "pec"}],
        "ports": [{"name": "feed", "center": [-3.0, 0, 1.0], "size": [0, 0, 2.0],
                   "voltage_axis": "z", "impedance": 50}],
        "monitors": [{"name": "up", "type": "diffraction", "axis": "z", "position": 12.0}],
        "domain": {"center": [0, 0, 8.0], "size": [period, period, 16.0]},
        "boundaries": {"x": "periodic", "y": "periodic", "z": ["pec", "pml"], "phase": phase},
        "mesh": {"cells_per_wavelength": 20}}


def test_a_cell_of_a_phased_array_radiates_what_its_port_does_not_get_back(engine, tmp_path):
    res = _solve(_array({"x": 60}), tmp_path)
    f = np.array(res["freq"])
    s11 = np.array(next(c for c in res["s"] if (c["out"], c["in"]) == ("feed", "feed"))["db"])
    kept = 1.0 - 10.0 ** (s11 / 10.0)
    up = res["diffraction"][0]
    assert up["share_of"] == "port" and up["axes"] == "xy" and up["freq"] == f.tolist()
    assert up["orders"] == [[0, 0]]                    # no grating lobe below 15.6 GHz
    off = np.abs(np.array(up["power"][0]) - kept).max()
    print(f"DESCRIPTIONS|{engine}|array|radiated {np.round(up['power'][0], 4).tolist()}"
          f"|off by {off:.1e}")
    assert 0.2 < kept.min() and off < 0.004
    # each cell is driven 60 degrees later than the one before it along x: the beam leans to +x
    want = np.degrees(np.arcsin(60.0 / 360.0 * (C0 / f) / 16e-3))
    assert np.allclose(up["angle"][0], want, atol=0.01)
    # the voltage records of such a cell are complex; the page gets the real part
    assert all(isinstance(v, float) for v in res["voltage"]["feed"]["v"][0])

    # the same numbers for the results chat
    told = studio.orders(tmp_path, points=3)
    assert told["frequency_hz"] == [8e9, 10e9, 12e9] and told["monitor"] == "up"
    assert told["orders"][0]["order"] == [0, 0]
    assert told["orders"][0]["power"] == pytest.approx(up["power"][0][::4], abs=1e-6)
    assert told["total"] == told["orders"][0]["power"]
    assert "power available from the driven port" in told["note"]
    with pytest.raises(ValueError, match="no diffraction monitor 'down'"):
        studio.orders(tmp_path, "down")
    with pytest.raises(ValueError, match="the monitor holds"):
        studio.orders(tmp_path, f_min=20e9)
