# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Ports of a description that are driven in one run, from the description to what the page is told.

Two flat dipoles cross each other at a right angle and are fed a quarter of a period apart. Without a
loss all the power the two sources deliver is radiated, and straight up and down the wave is
circularly polarized: two equal components a quarter of a period apart, which turn the way the
phase of the feed says.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from openem import farfield, rf, spec
from openem.nb import backend
from openem.ui import studio

ARM, GAP, WIDTH = 6.0, 1.0, 1.0                   # mm: half-wave dipoles at 10 GHz


@pytest.fixture(autouse=True, params=["gpu", "cpu"])
def engine(request, monkeypatch):
    """The solver a test runs on."""
    if request.param == "gpu":
        pytest.importorskip("cupy")
    monkeypatch.setenv("OPENEM_ENGINE", request.param)
    monkeypatch.setattr(backend, "WORK_DIR", backend.WORK_DIR)       # studio.run moves it


def _crossed(drive) -> dict:
    """One dipole along x at z = 0 and one along y, 2 mm above it."""
    def dipole(name, axis, z):
        def along(a, b):
            return [a, b, z] if axis == "x" else [b, a, z]
        arms = [{"name": f"{name}{side}", "shape": "box", "material": "pec",
                 "center": along(sign * (GAP + ARM) / 2, 0.0), "size": along(ARM, WIDTH)[:2] + [0.0]}
                for side, sign in (("low", -1), ("high", 1))]
        port = {"name": name, "center": along(0.0, 0.0), "size": along(GAP, WIDTH)[:2] + [0.0],
                "voltage_axis": axis, "impedance": 73}
        return arms, port

    (first, p), (second, q) = dipole("x", "x", 0.0), dipole("y", "y", 2.0)
    return {"unit": "mm", "frequency": {"min": 9, "max": 11, "unit": "GHz", "points": 11},
            "objects": first + second, "ports": [p, q], "drive": drive,
            "monitors": [{"name": "pattern", "type": "far_field", "frequencies": [10]}],
            "domain": {"padding": 10}, "mesh": {"cells_per_wavelength": 20}}


@pytest.mark.parametrize("phase, amplitude", [(-90, 1), (90, 2)])
def test_two_crossed_dipoles_radiate_a_circular_wave(tmp_path, phase, amplitude):
    """Only the amplitudes against each other count: twice as much from both is the same answer."""
    description = _crossed({"together": [{"port": "x", "amplitude": amplitude},
                                         {"port": "y", "amplitude": amplitude, "phase": phase}]})
    built = spec.build(description)
    report = studio.preview(description)["report"]
    assert report["runs"] == 1
    phases = []
    studio.run_built(built, tmp_path, progress=lambda *what: phases.append(what[0]))
    (tmp_path / "description.json").write_text(json.dumps(built.spec))
    assert "solving, ports x, y driven together" in phases
    assert not list(tmp_path.glob("result.s*"))                     # one run does not give the S-matrix

    res, told = studio.results(tmp_path), studio.overview(tmp_path)
    json.dumps(res), json.dumps(told)
    assert res["together"] and [(c["out"], c["in"]) for c in res["s"]] == [("x", "x"), ("y", "y")]
    assert list(res["voltage"]) == ["x, y"] and sorted(res["z_in"]) == ["x", "y"]
    assert "one run" in told["driven_together"] and "transmission_to" not in told["driven"]["x"]
    summary, = res["far_fields"][0]["summary"]
    assert res["far_fields"][0]["run"] == "together"
    assert summary["radiation_efficiency"] == pytest.approx(1.0, abs=0.03)
    assert summary["total_efficiency"] < summary["radiation_efficiency"]

    data = rf.load(tmp_path / "ports.npz")
    assert isinstance(data, rf.ActiveData) and data.driven == ["x", "y"]
    curve = studio.curve(tmp_path, "s_db", "y", points=11)
    np.testing.assert_allclose(curve["s_db"], 20 * np.log10(np.abs(data.active_reflection("y"))), atol=1e-3)


def test_the_two_hands_of_the_wave():
    """The field straight up: y lags x by a quarter of a period, or leads it."""
    for phase, hand in ((-90, -1j), (90, 1j)):
        built = spec.build(_crossed({"together": [{"port": "x"}, {"port": "y", "phase": phase}]}))
        data = rf.solve_together(built.sim, built.ports, built.freqs, drive=built.drive, verbose=False,
                                 **built.feeds)
        pattern, = farfield.from_data(data.sim_data, built.far_fields[0])
        e_x, e_y = pattern.e_theta[0, 0], pattern.e_phi[0, 0]          # at the zenith, phi = 0
        # the y dipole lies 2 mm nearer, which is 24 degrees at 10 GHz
        nearer = np.exp(2j * np.pi * 10e9 * 2e-3 / 299_792_458.0)
        # field data go with exp(-i w t), a feed with exp(+j w t)
        assert abs(np.conj(e_y / e_x) / (hand * nearer) - 1.0) < 0.1, (phase, e_y / e_x)
