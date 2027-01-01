# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Descriptions that ask for resonances, against closed forms."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest

from openem import resonance, spec
from openem.nb import backend
from openem.ui import studio

C = 299.792458                                               # mm GHz


@pytest.fixture
def cpu(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path / "work")
    return tmp_path


def cavity(size, low, high, material="air", **more):
    return {"unit": "mm", "frequency": {"min": low, "max": high, "points": 11},
            "objects": [{"shape": "box", "center": [0, 0, 0], "size": list(size), "material": material}],
            "domain": {"center": [0, 0, 0], "size": list(size)},
            "boundaries": {"x": "pec", "y": "pec", "z": "pec"}, "resonances": {}, **more}


def box_modes(size, high, index=1.0):
    """The resonances of a box with conducting walls; two of them where no number is zero."""
    out = []
    for n in itertools.product(range(8), repeat=3):
        if sum(x > 0 for x in n) >= 2:
            f = C / (2 * index) * np.linalg.norm(np.array(n) / size)
            out += [f] * (2 if all(n) else 1)
    return sorted(f for f in out if f < high)


def listed(folder):
    return [(r["frequency_hz"] / 1e9, r["quality_factor"]) for r in studio.results(folder)["rings"]]


def test_a_closed_box(cpu):
    size = (30.0, 23.0, 17.0)
    studio.run(cavity(size, 7.0, 14.0), cpu)
    found = np.array([f for f, _ in listed(cpu)])
    exact = box_modes(size, 14.0)
    assert len(exact) == 8 and len(found) == len(set(np.round(exact, 6))) == 7
    assert max(np.abs(found / f - 1).min() for f in exact) < 2e-3
    assert all(q is None or q > 1e5 for _, q in listed(cpu))
    told = studio.overview(cpu)
    assert len(told["resonances"]) == len(found) and "monitors" in told
    assert json.loads((cpu / "description.json").read_text())["resonances"]["at"] == "auto"


def test_the_quality_factor_of_a_lossy_filling(cpu):
    """Of a box full of a medium with a conductivity it is that of the medium, 2 pi f eps / sigma."""
    size, eps, sigma = (20.0, 16.0, 11.0), 2.25, 0.01
    studio.run(cavity(size, 7.0, 11.5, {"permittivity": eps, "conductivity": sigma}), cpu)
    found = listed(cpu)
    exact = box_modes(size, 11.5, 1.5)
    assert len(found) == len(exact) == 3
    for (f, q), one in zip(found, exact):
        assert f == pytest.approx(one, rel=3e-3)
        assert q == pytest.approx(2 * np.pi * f * 1e9 * eps * 8.8541878128e-12 / sigma, rel=0.01)


def test_waves_of_a_periodic_cell(cpu):
    """Air with a phase between its cells rings at c |k + G|."""
    d = cavity((20.0, 16.0, 1.5), 3.0, 19.9) | {
        "boundaries": {"x": "periodic", "y": "periodic", "z": "pec", "phase": {"x": 120}}}
    studio.run(d, cpu)
    exact = {round(C * np.hypot((m + 1 / 3) / 20, n / 16), 6) for m in range(-3, 4) for n in range(-2, 3)}
    exact = sorted(f for f in exact if 3.0 < f < 19.9)
    found = [f for f, _ in listed(cpu)]
    assert len(exact) == 3
    assert found == pytest.approx(exact, rel=5e-3)


def test_a_port_loads_the_cavity(cpu):
    """A resistor R across a flat box, d high and A wide, at the maximum of its TM110 mode: the energy is
    eps E^2 A d / 8 and the power E^2 d^2 / (2 R), so Q = 2 pi f eps A R / (4 d)."""
    size, ohm = (31.0, 27.0, 2.0), 3000.0
    d = cavity(size, 6.5, 8.5) | {"ports": [{
        "name": "load", "center": [0, 0, 0], "size": [0.6, 0, 2.0], "voltage_axis": "z", "impedance": ohm}]}
    studio.run(d, cpu)
    (f, q), = listed(cpu)
    assert f == pytest.approx(box_modes(size, 8.5)[0], rel=0.03)
    assert q == pytest.approx(2 * np.pi * f * 1e9 * 8.8541878128e-12 * 31e-3 * 27e-3 * ohm / (4 * 2e-3), rel=0.05)
    with pytest.raises(spec.SpecError, match="no port driven"):
        spec.normalize(d | {"drive": ["load"]})
    assert spec.normalize(spec.normalize(d))["drive"] == []


def test_places_keep_away_from_conductors():
    d = cavity((40.0, 40.0, 40.0), 7.0, 9.0) | {"objects": [
        {"shape": "box", "center": [0, 0, 0], "size": [40, 40, 40], "material": "pec"},
        {"shape": "cylinder", "axis": "z", "center": [5, 0, 0], "radius": 6, "length": 20,
         "material": "air"}]}
    sim = spec.build(d).sim
    at = np.array([s.center for s in sim.sources]) / 1e3
    assert len(at) == resonance.PLACES == len(sim.monitors)
    assert np.all(np.hypot(at[:, 0] - 5, at[:, 1]) < 6) and np.all(np.abs(at[:, 2]) < 10)
    assert len(np.unique(np.round(at, 9))) == at.size
    at = np.array([s.center for s in spec.build(cavity((30.0, 23.0, 17.0), 7.0, 9.0)).sim.sources]) / 1e3
    from_planes = np.abs(at / (30.0, 23.0, 17.0))[:, :, None] - (0.0, 1 / 6, 0.25, 1 / 3)
    assert np.abs(from_planes).min() > 2e-3                  # where a pattern of one to three waves is zero
    d["objects"] = d["objects"][:1]
    with pytest.raises(spec.SpecError, match="no room was found"):
        spec.build(d)


def test_what_does_not_go_with_resonances():
    d = cavity((30.0, 23.0, 17.0), 7.0, 14.0)
    for more, said in (
            ({"sources": [{"type": "dipole", "center": [0, 0, 0], "polarization": "z"}]}, "without sources"),
            ({"frequency": {"min": 7, "max": 7, "points": 1}}, "in a band"),
            ({"resonances": {"at": []}}, "1 to 32 places"),
            ({"resonances": {"weakest": 2}}, "below 1"),
            ({"monitors": [{"name": "p", "type": "far_field"}]}, "only field monitors")):
        with pytest.raises(spec.SpecError, match=said):
            spec.normalize(d | more)
    at = spec.build(d | {"resonances": {"at": [[1, 2, 3]]}}).sim.sources
    assert len(at) == 1 and at[0].center == pytest.approx((1e3, 2e3, 3e3))
    with pytest.raises(spec.SpecError, match="nothing drives"):
        spec.normalize({k: v for k, v in d.items() if k != "resonances"})
