# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A Gaussian beam in a description, against what is known of such a beam.

**In open space** the field that the formula of a Gaussian beam gives in the plane where the beam starts goes
on as the sum of its plane waves, which is exact: there the beam is as wide, as far along and as strong.

**On glass** each of these plane waves is reflected by the formula of Fresnel.

The tests run on the numpy solver; lengths are in wavelengths of the frequency of the run.
"""
from __future__ import annotations

import numpy as np
import pytest

import openem
from openem import spec

#: Something to put into a model of open space.
AIR = {"name": "nothing", "shape": "box", "material": "air", "center": [0, 0, 0], "size": [1, 0.1, 1]}


@pytest.fixture(autouse=True)
def _on_the_cpu(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setenv("OPENEM_WORK_DIR", str(tmp_path))


def _in_a_plane(beam: dict, size, objects=(), monitors=(), **more) -> dict:
    """A model in the plane of x and z, in which nothing changes along y, in micrometres and at a wavelength
    of 1 um."""
    return {"unit": "um", "wavelength": {"min": 1.0, "max": 1.0, "points": 1},
            "materials": {"glass": {"permittivity": 2.25}}, "objects": [AIR, *objects],
            "sources": [{"type": "gaussian_beam", "axis": "z", "uniform": "y", **beam}],
            "domain": {"center": [0, 0, 0], "size": [size[0], 0.1, size[1]]},
            "boundaries": {"x": "pml", "y": "periodic", "z": "pml"},
            "mesh": {"cells_per_wavelength": 20, "one_cell": "y"}, "monitors": list(monitors), **more}


def _through(name: str, z: float, size: float) -> dict:
    return {"name": name, "type": "flux", "center": [0, 0, z], "size": [size, 0.1, 0]}


def _ran(description: dict):
    built = spec.build(description)
    return built, openem.run(built.sim)


X = (np.arange(8192) - 4096) * 0.02                                       # of the exact solution
ALONG = 2 * np.pi * np.fft.fftfreq(X.size, X[1] - X[0])                     # wave vector along x of its waves
UP = np.sqrt((2 * np.pi) ** 2 - ALONG ** 2 + 0j)                            # and along z, in air


def _sent(waist: float, focus: float, angle: float, field: str):
    """The plane waves that leave the sheet of currents at z = 0 from which a beam starts upwards: those
    that go up and those that go down, by the field that points along y, and their powers.

    The currents are made of the field of a beam in the plane z = 0, in which E and H stand in the ratio of
    a plane wave along the beam. So the waves beside that direction go a little to the other side as well.
    """
    lean, k = np.radians(angle), 2 * np.pi
    on, beside = X * np.sin(lean) - focus, X * np.cos(lean)
    q = on - 0.5j * k * waist ** 2
    wave = np.exp(1j * k * X * np.sin(lean)) * np.sqrt(1 / q) * np.exp(0.5j * k * beside ** 2 / q)
    ratio = np.cos(lean) if field == "y" else 1 / np.cos(lean)              # H over E across z, or E over H
    each = np.where(np.abs(ALONG) < k, UP / k if field == "y" else k / UP, 1.0)
    waves = np.fft.fft(wave / np.sqrt(np.sum(np.abs(wave) ** 2) * (1 / ratio if field == "x" else ratio)))
    if field == "x":                                       # H along y, and E across it is cos(lean) of that
        ratio, each = np.cos(lean), np.where(np.abs(ALONG) < k, UP / k, 1.0)
    far = np.abs(ALONG) < k
    strength = np.where(far, each.real, 0.0) / X.size
    return 0.5 * waves * (1 + ratio / each) * far, 0.5 * waves * (ratio / each - 1) * far, strength


def _ahead(waves, z: float) -> np.ndarray:
    """The field along x at the height ``z`` of waves that go up from z = 0."""
    return np.fft.ifft(waves * np.exp(1j * UP * z))


@pytest.mark.parametrize("direction", ["+", "-"])
@pytest.mark.parametrize("angle, focus, field", [(0, 0, "x"), (20, 3, "y"), (-20, 3, "x"), (0, -4, "y")])
def test_a_beam_goes_where_it_is_sent(direction, angle, focus, field):
    size, start, waist = (16.0, 9.0), 4.0, 1.5
    way = 1 if direction == "+" else -1
    cuts = [{"name": f"cut {i}", "type": "field", "center": [0, 0, way * z], "size": [size[0], 0.1, 0]}
            for i, z in enumerate((-3.0, 0.0, 3.0))]
    built, data = _ran(_in_a_plane(
        {"direction": direction, "center": [0.5, 0, -way * start], "waist": waist, "focus": focus,
         "polarization": field, **({"angle": angle, "towards": "x"} if angle else {})},
        size, monitors=[*cuts, _through("ahead", way * 3.5, size[0]),
                        _through("behind", -way * 4.3, size[0])]))
    assert not built.warnings
    up, down, strength = _sent(waist, focus, angle, field)
    assert way * float(data["ahead"].flux.values[0]) == pytest.approx(
        np.sum(np.abs(up) ** 2 * strength), abs=3e-3)
    assert -way * float(data["behind"].flux.values[0]) == pytest.approx(
        np.sum(np.abs(down) ** 2 * strength), abs=1e-4)
    for i, z in enumerate((-3.0, 0.0, 3.0)):
        found = data[f"cut {i}"].Ey if field == "y" else data[f"cut {i}"].Hy
        ours = np.abs(found.values[:, 0].squeeze())
        exact = np.interp(np.asarray(found.x), X + 0.5, np.abs(_ahead(up, z + start)))
        ours, exact = (v / np.linalg.norm(v) for v in (ours, exact))
        assert np.linalg.norm(ours - exact) < 0.02


@pytest.mark.parametrize("field, angle", [("y", 45), ("x", 45), ("x", 30)])
def test_a_beam_on_glass_reflects_as_its_plane_waves_do(field, angle):
    size, start, waist = (18.0, 7.0), 3.0, 2.0
    _, data = _ran(_in_a_plane(
        {"center": [-start * np.tan(np.radians(angle)), 0, -start], "waist": waist, "focus": start,
         "angle": angle, "towards": "x", "polarization": field}, size,
        objects=[{"name": "pane", "shape": "box", "material": "glass", "center": [0, 0, 5],
                  "size": [40, 1, 10]}],
        monitors=[_through("through", 2.5, size[0]), _through("back", -3.25, size[0])]))
    up, down, strength = _sent(waist, start, angle, field)
    inside = np.sqrt((3 * np.pi) ** 2 - ALONG ** 2 + 0j)
    a, b = (1, 1) if field == "y" else (1.5 ** 2, 1)
    r = (a * UP - b * inside) / (a * UP + b * inside)                       # of the field along y
    back = down + r * up * np.exp(2j * UP * start)
    assert -float(data["back"].flux.values[0]) == pytest.approx(np.sum(np.abs(back) ** 2 * strength), rel=0.05)
    assert float(data["through"].flux.values[0]) == pytest.approx(
        np.sum(np.abs(up) ** 2 * (1 - np.abs(r) ** 2) * strength), abs=3e-3)


def test_a_round_beam_widens_as_the_formula_says():
    """The widths come from the same sum of plane waves, in both directions across the beam."""
    cut = {"type": "field", "size": [6, 6, 0]}
    _, data = _ran({
        "unit": "um", "wavelength": {"min": 1.0, "max": 1.0, "points": 1}, "objects": [AIR],
        "sources": [{"type": "gaussian_beam", "axis": "z", "direction": "-", "center": [0.3, 0, 0.9],
                     "waist": 1.0, "polarization": "y"}],
        "domain": {"center": [0, 0, 0], "size": [6, 6, 2.5]}, "mesh": {"cells_per_wavelength": 10},
        "run": {"time": 1e-13},
        "monitors": [{**cut, "name": "far", "center": [0, 0, -0.9]},
                     {"name": "all", "type": "flux", "center": [0, 0, -0.9], "size": [6, 6, 0]}]})
    assert -float(data["all"].flux.values[0]) == pytest.approx(1.0, abs=0.01)
    field = data["far"].Ey
    values = np.abs(field.values.squeeze())
    for line, at, middle in ((values[:, values.shape[1] // 2], field.x, 0.3),
                             (values[values.shape[0] // 2], field.y, 0)):
        exact = np.interp(np.asarray(at), X + middle, np.abs(_ahead(_sent(1.0, 0, 0, "y")[0], 1.8)))
        line, exact = (v / np.linalg.norm(v) for v in (line, exact))
        assert np.linalg.norm(line - exact) < 0.02
