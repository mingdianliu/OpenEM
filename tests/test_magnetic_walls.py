# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Half of a symmetric model with a magnetic wall in the plane of symmetry gives what the whole model
gives, with the wall at either end of the axis.

At the low end the wall is the first grid line, and the half model is the whole one cell by cell. At the
high end no E is known on the last line, so the wall stands in the middle of the last cell
(:func:`openem.em.grid.up_to_a_magnetic_wall`); the grid next to it is then another one, and the two
agree up to the error of the grid.
"""
import numpy as np
import pytest

import openem
from openem import em, resonance
from openem.em.grid import up_to_a_magnetic_wall

F0 = 2e14
SIDES = ("low", "high")


@pytest.fixture(autouse=True)
def on_the_processor(monkeypatch, tmp_path):
    from openem.nb import backend
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)


def _cut(side: str, width: float) -> tuple:
    """``(center, size, boundary)`` along x of the half of ``width`` that the wall ``side`` leaves, or of
    all of it, between conductors."""
    if side == "whole":
        return 0.0, width, em.Boundary.pec()
    if side == "low":
        return width / 4, width / 2, em.Boundary(minus=em.PMCBoundary(), plus=em.PECBoundary())
    return -width / 4, width / 2, em.Boundary(minus=em.PECBoundary(), plus=em.PMCBoundary())


@pytest.mark.parametrize("lines", [np.linspace(0, 1, 11), np.array([0, 0.3, 0.5, 0.9]), np.array([0, 0.4, 1.0])])
def test_the_wall_stands_in_the_middle_of_the_last_cell(lines):
    new = up_to_a_magnetic_wall(lines, 1.0)
    assert np.all(np.diff(new) > 0) and new[0] == lines[0]
    assert (new[-1] + new[-2]) / 2 == pytest.approx(1.0, abs=1e-6)
    assert np.diff(new).max() <= np.diff(lines).max() * (1 + 1e-6) or lines[-1] < 1
    np.testing.assert_allclose(up_to_a_magnetic_wall(new[:-1], 1.0), new, rtol=0, atol=1e-12)


@pytest.mark.parametrize("side", SIDES)
def test_half_of_a_closed_box_rings_like_the_whole(side):
    """The modes of a box of 3 x 2.3 x 1.7 um that are even across the cut, against the formula: as
    close with the wall at the high end as at the low one."""
    width, height, depth = 3.0, 2.3, 1.7
    at, size, x = _cut(side, width)
    inside = np.array([at, 0, 0]) + np.array([size, height, depth]) * (0.17, 0.11, 0.23)
    pulse = em.GaussianPulse(freq0=1e14, fwidth=3e13)
    sim = em.Simulation(
        center=(at, 0, 0), size=(size, height, depth), run_time=6e-12, shutoff=0,
        grid_spec=em.GridSpec.uniform(dl=0.15),
        sources=[em.PointDipole(center=tuple(inside), polarization=p, source_time=pulse) for p in ("Ey", "Ez")],
        monitors=[em.FieldTimeMonitor(center=tuple(-inside + (2 * at, 0, 0)), size=(0, 0, 0), name="ring",
                                      fields=["Ey", "Ez"])],
        boundary_spec=em.BoundarySpec(x=x, y=em.Boundary.pec(), z=em.Boundary.pec()))
    heard = openem.run(sim, verbose=False)["ring"]
    signals = np.array([heard.Ey.values.ravel(), heard.Ez.values.ravel()])
    t = heard.Ey.t.values
    free = t > 2.5e-13                                   # the pulse is over
    found = resonance.find(t[free], signals[:, free], (7e13, 1.3e14))
    exact = np.array([em.C_0 / 2 * np.sqrt((m / width) ** 2 + (n / height) ** 2 + (p / depth) ** 2)
                      for m in (1, 3) for n in range(3) for p in range(3) if n + p > 0])
    exact = np.sort(exact[(exact > 7.5e13) & (exact < 1.25e14)])
    for f in exact:
        assert np.min(np.abs(np.asarray(found.freq) / f - 1)) < 3e-3, f


def _two_dipoles(side: str):
    """Two equal dipoles over a slab between four conducting walls, open upwards and downwards."""
    at, size, x = _cut(side, 2.0)
    pulse = em.GaussianPulse(freq0=F0, fwidth=2e13)
    inside = [q for q in (-0.4, 0.4) if abs(q - at) < size / 2]
    sim = em.Simulation(
        center=(at, 0, 0), size=(size, 1.2, 2.4), run_time=2.5e-13, grid_spec=em.GridSpec.uniform(dl=0.1),
        structures=[em.Structure(geometry=em.Box(center=(at, 0, 0.1), size=(size, 1.2, 0.5)),
                                 medium=em.Medium(permittivity=2.5))],
        sources=[em.PointDipole(center=(q, 0.1, -0.5), polarization="Ey", source_time=pulse) for q in inside],
        monitors=[em.FluxMonitor(center=(at, 0, 0.8), size=(em.inf, em.inf, 0), freqs=[F0], name="power"),
                  em.FluxMonitor(center=(at, 0, 0.8), size=(size, 0.6, 0), freqs=[F0], name="part"),
                  em.FieldMonitor(center=(0, 0.1, 0.8), size=(em.inf, 0, 0), freqs=[F0], name="line")],
        boundary_spec=em.BoundarySpec(x=x, y=em.Boundary.pec(), z=em.Boundary.pml()))
    return openem.run(sim, verbose=False)


def test_power_and_fields_up_to_the_wall():
    whole = _two_dipoles("whole")
    # with the other grid the cut through the field at the ends of the part moves it more: 2.6 % here, and
    # .2 % with half the step
    for side, *close in (("low", 1e-5, 1e-5), ("high", 2e-3, 0.04)):
        half = _two_dipoles(side)
        for name, near in zip(("power", "part"), close):
            assert 2 * float(half[name].flux.values.ravel()[0]) == pytest.approx(
                float(whole[name].flux.values.ravel()[0]), rel=near)
        x = half["line"].Ey.x.values
        inside = np.abs(x) > (0.05 if side == "high" else -1)
        for name in ("Ey", "Hx", "Hz"):
            want = getattr(whole["line"], name)
            got, x = getattr(half["line"], name).values.ravel()[inside], getattr(half["line"], name).x.values[inside]
            want = np.interp(x, want.x.values, want.values.ravel())
            assert np.abs(got - want).max() < (1e-4 if side == "low" else 0.05) * np.abs(want).max(), (side, name)
    # E along a conductor is zero on it, at either end of the axis, and so is H along a magnetic wall
    edge = np.abs(whole["line"].Ey.values.ravel())
    assert edge[0] == edge[-1] == 0 < edge[1:-1].min()
    low = _two_dipoles("low")["line"]
    assert abs(low.Hz.values.ravel()[0]) < 1e-12 * np.abs(low.Hz.values).max() < np.abs(low.Ey.values.ravel()[0])


def test_a_sheet_of_current_goes_on_as_its_image():
    """A current over the whole cross-section, with the magnetic wall on one side: a plane wave, the same
    at the wall as elsewhere."""
    pulse = em.GaussianPulse(freq0=F0, fwidth=2e13)
    sim = em.Simulation(
        size=(0.8, 0.8, 1.6), run_time=1.5e-13, grid_spec=em.GridSpec.uniform(dl=0.1),
        sources=[em.UniformCurrentSource(center=(0, 0, -0.3), size=(0.8, 0.8, 0), polarization="Ey",
                                         source_time=pulse)],
        monitors=[em.FieldMonitor(center=(0, 0, 0.3), size=(em.inf, 0, 0), freqs=[F0], name="line")],
        boundary_spec=em.BoundarySpec(x=em.Boundary.pmc(), y=em.Boundary.pec(), z=em.Boundary.pml()))
    e = np.abs(openem.run(sim, verbose=False)["line"].Ey.values.ravel())
    assert np.ptp(e) < 1e-3 * e.max()


def _strip(side: str) -> dict:
    """A microstrip of 3 x 16 mm with a lumped port at either end, or half of it: twice the impedance."""
    share, at = {"whole": (1, 0), "low": (0.5, 0.5), "high": (0.5, -0.5)}[side]
    wide, strip, cells, center = 18 * share, 3 * share, int(10 * share), lambda w: at * w
    walls = {"whole": "pec", "low": ["pmc", "pec"], "high": ["pec", "pmc"]}[side]
    return {
        "unit": "mm", "frequency": {"min": 2, "max": 6, "points": 3, "unit": "GHz"},
        "materials": {"board": {"permittivity": 3.4}},
        "objects": [{"name": name, "shape": "box", "center": [center(w), 0, z], "size": [w, *size], "material": of}
                    for name, w, z, size, of in (("board", wide, 0.75, (24, 1.5), "board"),
                                                 ("ground", wide, 0, (24, 0), "pec"),
                                                 ("strip", strip, 1.5, (16, 0), "pec"))],
        "ports": [{"name": f"p{k}", "center": [center(strip), y, 0.75], "size": [strip, 0, 1.5], "voltage_axis": "z",
                   "impedance": 50 / share} for k, y in ((1, -8), (2, 8))],
        "drive": ["p1"], "domain": {"center": [center(wide), 0, 6], "size": [wide, 34, 12]},
        "boundaries": {"x": walls, "y": "pml", "z": ["pec", "pml"]},
        "mesh": {"cells_per_wavelength": 20, "min_cells": {"strip": [cells, 0, 0], "board": [0, 0, 3]}}}


def _guide(side: str) -> dict:
    """A rectangular guide with a slab across it and a wave port at either end, or half of it."""
    share, at = {"whole": (1, 0), "low": (0.5, 0.5), "high": (0.5, -0.5)}[side]
    wide, x = 22.86 * share, 22.86 * share * at
    walls = {"whole": "pec", "low": ["pmc", "pec"], "high": ["pec", "pmc"]}[side]
    return {
        "unit": "mm", "frequency": {"min": 9, "max": 11, "points": 3, "unit": "GHz"},
        "materials": {"glass": {"permittivity": 4}},
        "objects": [{"name": "slab", "shape": "box", "center": [x, 0, 0], "size": [wide, 10, 8], "material": "glass"}],
        "ports": [{"name": n, "type": "wave", "center": [x, 0, z], "size": [wide, 10, 0], "direction": way}
                  for n, z, way in (("in", -20, "+"), ("out", 20, "-"))],
        "drive": ["in"], "domain": {"center": [x, 0, 0], "size": [wide, 10, 60]},
        "boundaries": {"x": walls, "y": "pec", "z": "pml"}, "mesh": {"cells_per_wavelength": 20}}


def _complex(record: dict) -> np.ndarray:
    return 10 ** (np.array(record["db"]) / 20) * np.exp(1j * np.radians(record["phase"]))


@pytest.mark.parametrize("model, near", [(_strip, 0.01), (_guide, 0.005)], ids=["lumped", "wave"])
def test_ports_cut_by_the_wall(model, near, tmp_path):
    from openem.ui import studio

    def scattering(side):
        (tmp_path / side).mkdir()
        studio.run(model(side), tmp_path / side)
        return np.array([_complex(s) for s in studio.results(tmp_path / side)["s"]])

    whole = scattering("whole")
    assert np.abs(scattering("low") - whole).max() < 2e-3
    assert np.abs(scattering("high") - whole).max() < near
