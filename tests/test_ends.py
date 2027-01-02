# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Lumped elements and other bodies that end just before an absorbing layer."""

from __future__ import annotations

import re
import warnings

import numpy as np
import pytest

import openem.em as em
from openem import rf, spec
from openem.scene import build, ends

U = 1000.0                                                   # um, the size of a cell


@pytest.fixture(autouse=True)
def a_solver(monkeypatch, tmp_path):
    """The solver on the processor where there is no CuPy, and the raw files of the runs out of the way."""
    from openem.nb import backend
    try:
        import cupy  # noqa: F401
    except ImportError:
        monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)


SIDES = {"pml": (em.PML(num_layers=5), em.PML(num_layers=5)), "periodic": (em.Periodic(), em.Periodic()),
         "magnetic": (em.PMCBoundary(), em.PML(num_layers=5)),
         "absorber": (em.Absorber(num_layers=5), em.Absorber(num_layers=5))}


def simulation(*structures, x="pml", elements=(), **more):
    """A box of 20 cells each way, from -10 to 10, with absorbing layers of five cells."""
    layers = em.Boundary(minus=em.PML(num_layers=5), plus=em.PML(num_layers=5))
    return em.Simulation(
        size=(20 * U,) * 3, grid_spec=em.GridSpec.uniform(dl=U), run_time=1e-9, structures=structures,
        lumped_elements=elements,
        boundary_spec=em.BoundarySpec(x=em.Boundary(minus=SIDES[x][0], plus=SIDES[x][1]), y=layers, z=layers),
        sources=[em.PointDipole(center=(0, 5 * U, 5 * U), polarization="Ez",
                                source_time=em.GaussianPulse(freq0=2e9, fwidth=1e9))], **more)


def body(name, low, high, medium=em.Medium(permittivity=4.0)):
    """A box between two corners, in cells."""
    low, high = np.array(low, dtype=float) * U, np.array(high, dtype=float) * U
    return em.Structure(geometry=em.Box(center=(low + high) / 2, size=high - low), medium=medium, name=name)


def scene(sim):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build.from_simulation(sim)


def lines_with(sim, values) -> dict:
    """``{x in cells: number of cells}`` of the lines across x on which something is not 0."""
    x = np.asarray(sim.grid.boundaries.x) / U
    count = (np.asarray(values) != 0).sum(axis=(1, 2))
    return {round(float(x[i])): int(count[i]) for i in np.flatnonzero(count)}


@pytest.mark.parametrize("at", (-10, -9, -8, -7, 0, 7, 8, 9))
@pytest.mark.parametrize("x", ("pml", "periodic", "magnetic"))
def test_an_element_stays_where_it_is_drawn(x, at):
    """On its line only, with all its cells and its whole conductance, however close the layer or the wall is.
    Only half a cell belongs to a line on a magnetic wall, so the conductivity there is twice as high."""
    kind = dict(center=(at * U, 0, 0), size=(0, 2 * U, 2 * U), voltage_axis=2, name="load")
    sim = simulation(x=x, elements=[em.LumpedResistor(resistance=50.0, **kind)])
    sigma = np.asarray(scene(sim).sigma_ez)
    assert lines_with(sim, sigma) == {at: 6}
    middle = simulation(x=x, elements=[em.LumpedResistor(resistance=50.0, **{**kind, "center": (0, 0, 0)})])
    cells = 2 if x == "magnetic" and at == -10 else 1
    assert sigma.max() == pytest.approx(cells * np.asarray(scene(middle).sigma_ez).max(), rel=1e-12)
    store = em.LinearLumpedElement(network=em.RLCNetwork(capacitance=1e-12), **kind)
    sim = simulation(x=x, elements=[store])
    assert lines_with(sim, np.asarray(scene(sim).eps_ez) - 1) == {at: 6}


def test_what_is_left_out_and_what_is_continued():
    """The grid does what the warning says, and not any more once there is the room it asks for."""
    film = em.Medium2D(ss=em.Medium(conductivity=0.02), tt=em.Medium(conductivity=0.02))
    for room, plate, bar in ((1, 0, 4), (3, 4, 0)):
        at = 10 - room
        sim = simulation(body("plate", (at - 0.5, -2, -2), (at + 0.5, 2, 2)))
        assert np.asarray(scene(sim).eps_ez).max() == pytest.approx(4 if plate else 1)
        sim = simulation(body("film", (at, -2, -2), (at, 2, 2), film))
        assert (np.asarray(scene(sim).sigma_ez).max() > 0 if plate else scene(sim).sigma_ez is None)
        sim = simulation(body("bar", (-4, -2, -2), (at, 2, 2)))
        assert np.asarray(scene(sim).eps_ez)[-1].max() == pytest.approx(4 if bar else 1)


def test_which_bodies_are_named():
    film = em.Medium2D(ss=em.Medium(conductivity=0.02), tt=em.Medium(conductivity=0.02))
    named = [body("plate", (8.5, -2, -2), (9.5, 2, 2)), body("film", (-9, -2, -2), (-9, 2, 2), film),
             body("bar", (-4, -2, -2), (8, 2, 2)), body("film that ends", (-4, 0, 0), (4, 0, 9), film)]
    silent = [body("room", (-4, -2, -2), (7, 2, 2)), body("guide", (-10, -2, -2), (10, 2, 2)),
              body("board", (-50, -50, -4), (50, 50, -2)), body("outside", (11, -2, -2), (14, 2, 2)),
              body("air", (8.5, 4, 4), (9.5, 5, 5), em.Medium()),
              body("patch", (9, -2, -2), (9, 2, 2), em.PEC), body("strip", (-4, 0, 0), (9, 1, 0), em.PEC),
              body("copper", (9, -2, -2), (9, 2, 2),
                   em.LossyMetalMedium(conductivity=58.0, frequency_range=(1e9, 3e9)))]
    sim = simulation(*silent, *named)
    found = [(sim.structures[t.index].name, "xyz"[t.axis], t.side, round(t.cells, 6), round(t.room / U, 6),
              t.gone) for t in ends.near(sim)]
    assert found == [("plate", "x", 1, 0.5, 2.5, True), ("film", "x", 0, 1, 2, True),
                     ("bar", "x", 1, 2, 1, False), ("film that ends", "z", 1, 1, 2, False)]
    for sim in (simulation(*silent), simulation(*named[:3], x="absorber")):
        assert ends.near(sim) == [] and ends.say(sim) == ""
    with pytest.warns(UserWarning, match="plate: it lies 0.5 cells from the absorbing layer on the high x "
                                         "side and is left out.*at least three cells of room behind"):
        build.from_simulation(simulation(named[0]))
    many = ends.say(simulation(*(body(f"plate {n}", (9, n, 0), (9.5, n + 0.5, 1)) for n in range(8))))
    assert many.count(" is left out") == ends.NAMED and many.endswith("; and 3 more")


def test_elements_that_the_client_of_tidy3d_moves(monkeypatch):
    """They are named where the client averages, and on the edge of the domain in any case."""
    td = pytest.importorskip("tidy3d")

    def found(averaging, *at, **more):
        monkeypatch.setattr(ends.subpixel, "averaging", lambda: averaging)
        loads = [td.LumpedResistor(center=(x * U, 0, 0), size=(0, 2 * U, 2 * U), voltage_axis=2,
                                   resistance=50.0, name=f"load {x}") for x in at]
        sim = td.Simulation(
            size=(20 * U,) * 3, grid_spec=td.GridSpec.uniform(dl=U), run_time=1e-9, lumped_elements=loads,
            boundary_spec=td.BoundarySpec.all_sides(td.PML(num_layers=5)), **more)
        return ends.say(sim), [(at[t.index], t.side, round(t.cells, 6), t.gone) for t in ends.elements(sim)]

    every = (-10, -9, -8, -7, 0, 7, 8, 9, 10)
    said, names = found("extras", *every)
    assert names == [(-10, 0, 0, True), (-9, 0, 1, True), (-8, 0, 2, False), (8, 1, 2, False),
                     (9, 1, 1, True), (10, 1, 0, True)]
    assert ("load -9: it lies 1 cell from the absorbing layer on the low x side. "
            "Tidy3D's client leaves it out") in said
    assert found("extras", 8)[0].endswith("move the edge of the domain out by 1e+03 um or more")
    assert found("extras", -7, 7) == ("", [])
    edge = [(-10, 0, 0, True), (10, 1, 0, True)]
    assert found("native", *every)[1] == edge and found("extras", *every, subpixel=False)[1] == edge
    given = em.LumpedResistor(center=(9 * U, 0, 0), size=(0, 2 * U, 2 * U), voltage_axis=2, resistance=50.0,
                              name="own")
    assert ends.say(simulation(elements=[given])) == ""


def board(load: dict, room: float) -> dict:
    """A 50 ohm line of 40 mm from a port to a circuit that stands ``room`` mm before the absorbing layer."""
    return {"title": "Line with a circuit at its end", "unit": "mm",
            "frequency": {"min": 0.3, "max": 1, "points": 4}, "materials": {"fr4": {"permittivity": 4.3}},
            "objects": [
                {"name": "board", "shape": "box", "center": [0, 0, 0.8], "size": [500, 500, 1.6],
                 "material": "fr4"},
                {"name": "strip", "shape": "box", "center": [0, 0, 1.6], "size": [40, 3, 0],
                 "material": "pec"}],
            "ports": [{"name": "in", "center": [-20, 0, 0.8], "size": [0, 3, 1.6], "voltage_axis": "z",
                       "impedance": 50}],
            "elements": [{"name": "load", "center": [20, 0, 0.8], "size": [0, 3, 1.6], "voltage_axis": "z",
                          **load}],
            "domain": {"center": [(room - 20) / 2, 0, 7], "size": [60 + room, 46, 14]},
            "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]},
            "mesh": {"cells_per_wavelength": 30, "min_cells": {"strip": [1, 4, 1], "board": [1, 1, 3]}}}


def test_a_load_one_cell_before_the_layer():
    """Little comes back from a 50 ohm resistor at the end of the line, which would be open without it. And S
    is a bilinear function of the impedance at the end, so three resistors tell what it has to be with a
    capacitor in the same cells, whatever the line and its ends are like on this grid."""
    def reflection(**load):
        built = spec.build(board(load, 4.0))
        x = np.asarray(built.sim.grid.boundaries.x)
        assert len(x) - 1 - built.sim.num_pml_layers[0][1] - int(np.argmin(np.abs(x - 2e4))) == 1
        assert not built.warnings
        data = rf.solve(built.sim, built.ports, built.freqs, verbose=False)
        return np.asarray(built.freqs), data.s[:, 0, 0]

    known = {r: reflection(resistance=r)[1] for r in (10.0, 50.0, 400.0)}
    assert np.abs(known[50.0]).max() < 0.03
    for i, (f, s) in enumerate(zip(*reflection(capacitance=2e-12))):
        rows = np.array([[r, 1, -r * v[i]] for r, v in known.items()])            # s (c z + 1) = a z + b
        a, b, c = np.linalg.solve(rows, [v[i] for v in known.values()])
        z = 1 / (2j * np.pi * f * 2e-12)
        assert abs(s - (a * z + b) / (c * z + 1)) < 4e-3


def test_a_description_names_what_ends_there():
    """And with the room that it asks for it is silent."""
    d = board({"resistance": 50.0}, 20.0)
    d["materials"]["film"] = {"sheet_resistance": 100}
    d["objects"] += [
        {"name": "window", "shape": "box", "center": [39, 0, 7], "size": [0, 10, 4], "material": "film"},
        {"name": "rod", "shape": "box", "center": [19, 15, 7], "size": [38, 2, 2], "material": "fr4"}]
    said = [w for w in spec.build(d).warnings if "absorbing layer" in w]
    assert len(said) == 2 and "window: " in said[0] and "is left out" in said[0]
    assert "rod: " in said[1] and "is continued through the layer" in said[1]
    room = max(float(re.search(r"at least three cells of room behind it: move .* out by (\S+) mm", w)[1])
               for w in said)
    d["domain"] = {"center": [room / 2, 0, 7], "size": [80 + room, 46, 14]}
    assert not spec.build(d).warnings


@pytest.mark.parametrize("end, strips", [(9, 2), (8, 2), (7.9, 2), (5.25, 4)])
def test_a_film_that_runs_on_through_a_layer_has_no_edge_there(end, strips):
    """It is as strong in the layer as elsewhere, and what is said of its edges in the log has its name."""
    film = em.Medium2D(ss=em.Medium(conductivity=0.01), tt=em.Medium(conductivity=0.01))
    sim = simulation(body("film", (-end, -3.25, 0), (end, 3.25, 0), film),
                     body("above", (-2, -2, 3), (2, 2, 5)))
    found = spec._edges_of_films(sim)
    assert [s.name for s in found.structures] == ["film"] * (1 + strips) + ["above"]
    assert ends.say(found) == ends.say(sim) and ends.say(sim).count("film:") == (2 if end >= 8 else 0)
    sigma = np.asarray(scene(found).sigma_ey)                # of the current along the edge in question
    y, z = (int(np.argmin(abs(np.asarray(sim.grid.boundaries.to_dict[a])))) for a in "yz")
    row = sigma[1:-2, y, z]
    assert row[12] > 0 and row[[0, -1]] == pytest.approx(row[12] * (end >= 8), rel=1e-6)
