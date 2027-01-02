# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Layers that are thinner than the cells across them: what the grid makes of them, and who is told."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import openem.em as em
from openem import spec
from openem.scene import build, thin

DL = 100.0                                                   # um


def simulation(*structures, **more):
    """A box of ten cells each way with structures in it."""
    return em.Simulation(
        size=(10 * DL,) * 3, grid_spec=em.GridSpec.uniform(dl=DL), structures=structures, run_time=1e-13,
        boundary_spec=em.BoundarySpec.pec(x=True, y=True, z=True),
        sources=[em.PointDipole(center=(0, 0, 3 * DL), polarization="Ex",
                                source_time=em.GaussianPulse(freq0=1e13, fwidth=1e12))], **more)


def layer(thick, at=0.0, medium=None, name="film"):
    """A layer across z, ``thick`` cells thick and ``at`` cells above a grid line."""
    return em.Structure(geometry=em.Box(center=(0, 0, at * DL), size=(em.inf, em.inf, thick * DL)), name=name,
                        medium=medium or em.Medium(permittivity=4.0))


def scene(sim):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build.from_simulation(sim)


@pytest.mark.parametrize("thick, at", ((0.02, 0.0), (0.02, 0.2), (0.02, 0.4), (0.25, 0.1), (0.5, 0.2)))
def test_what_the_grid_holds_of_a_thin_layer(thick, at):
    """The two rules of the module, for the permittivity and the conductivity."""
    sc = scene(simulation(layer(thick, at)))
    along = (np.asarray(sc.eps_ex)[4, 4] - 1).sum() / (3 * thick)
    across = (1 - 1 / np.asarray(sc.eps_ez)[4, 4]).sum() / (0.75 * thick)
    lossy = scene(simulation(layer(thick, at, em.Medium(conductivity=1e-6))))         # 1 S/m
    assert along == pytest.approx(1.5 * (1 - 4 * at**2 - thick**2 / 3), abs=2e-3)
    assert np.asarray(lossy.sigma_ex)[4, 4].sum() / thick == pytest.approx(along, abs=2e-3)
    assert across == pytest.approx(12 * at**2 + thick**2, abs=5e-3)


@pytest.mark.parametrize("at", (0.0, 0.2, 0.5))
def test_a_layer_as_thick_as_a_cell_is_held_rightly(at):
    sim = simulation(layer(1.0, at))
    sc = scene(sim)
    assert (np.asarray(sc.eps_ex)[4, 4] - 1).sum() / 3 == pytest.approx(1, abs=2e-3)
    assert (1 - 1 / np.asarray(sc.eps_ez)[4, 4]).sum() / 0.75 == pytest.approx(1, abs=2e-3)
    assert thin.layers(sim) == [] and thin.say(sim) == ""


def test_who_is_told():
    box = em.Structure(geometry=em.Box(size=(4 * DL,) * 3), medium=em.Medium(permittivity=2.0), name="box")
    sim = simulation(box, layer(0.2), layer(0.3, 2.0, em.Medium(), "gap in the box"),
                     layer(0.3, 4.0, em.Medium()),
                     layer(0.1, 1.0, em.PECMedium()),
                     layer(0.1, 1.0, em.LossyMetalMedium(conductivity=58.0, frequency_range=(1e12, 2e13))),
                     em.Structure(geometry=em.GeometryGroup(geometries=(
                         em.Box(size=(3 * DL, 3 * DL, 2 * DL)),
                         em.Box(center=(0, 0, 2 * DL), size=(0.4 * DL, 3 * DL, 0.5 * DL)))),
                         medium=em.Medium(permittivity=3.0)))
    assert [(t.index, t.axis, round(t.thickness, 6), round(t.cell, 6)) for t in thin.layers(sim)] == [
        (1, 2, 20, 100), (2, 2, 30, 100), (6, 0, 40, 100)]
    with pytest.warns(UserWarning, match=r"film \(20 um along z, in cells of 100 um\), gap in the box .*, "
                                         r"structure 4 .* 1.5 times and not at all"):
        build.from_simulation(simulation(*sim.structures[:4], sim.structures[6]))
    assert "whole cells or none" in thin.say(simulation(layer(0.2), subpixel=False))
    many = thin.say(simulation(*(layer(0.1, 0.5 * n) for n in range(8))))
    assert many.count("film (") == thin.NAMED and "and 3 more" in many


def test_a_description_says_it_and_its_advice_helps():
    """After the advice the grid holds the film of 377 ohm per square with its own conductance."""
    d = {"unit": "mm", "frequency": {"min": 9, "max": 11, "points": 3},
         "materials": {"film": {"conductivity": 1 / (377 * 0.1e-3)}},
         "objects": [{"name": "film", "shape": "box", "center": [0, 0, 14.3], "size": [22.86, 10.16, 0.1],
                      "material": "film"}],
         "resonances": {"at": [[1, 1, 3]]}, "domain": {"center": [0, 0, 15], "size": [22.86, 10.16, 30]},
         "boundaries": {"x": "pec", "y": "pec", "z": "pec"}, "mesh": {"cells_per_wavelength": 8}}

    def held(built):
        at = np.asarray(built.sim.grid.boundaries.z) * 1e-6
        cell = np.diff(at)
        dual = np.concatenate([cell[:1] / 2, (cell[1:] + cell[:-1]) / 2])
        return 377 * (np.asarray(scene(built.sim).sigma_ex)[1, 1] * dual).sum()

    built = spec.build(d)
    (said,) = [w for w in built.warnings if "thinner than its cell" in w]
    assert said.startswith("film: it is 0.1 mm thick along z, in cells of") and held(built) > 1.4
    assert '"min_cells": {"film": [0, 0, 1]}' in said
    d["mesh"]["min_cells"] = {"film": [0, 0, 1]}
    built = spec.build(d)
    assert not any("thinner than its cell" in w for w in built.warnings)
    assert held(built) == pytest.approx(1, abs=2e-3)


def _body(seed: int):
    """A box, a round plate or wire along any axis, or a ball, of 0.1 to 4 cells, anywhere near the middle."""
    rng = np.random.default_rng(seed)
    at, size = rng.uniform(-DL, DL, 3), DL * np.exp(rng.uniform(np.log(0.1), np.log(4.0), 3))
    kind = seed % 3
    if kind == 0:
        return em.Box(center=tuple(at), size=tuple(size))
    if kind == 1:
        return em.Cylinder(center=tuple(at), axis=int(rng.integers(3)), radius=size[0] / 2, length=size[1])
    return em.Sphere(center=tuple(at), radius=size[0] / 2)


@pytest.mark.parametrize("seed", range(45))
def test_a_conductor_that_the_grid_does_not_hold_is_named(seed):
    """What :func:`thin.lost` names is what the masks of the solver are without: a body has an edge of the
    grid along every axis along which it is a cell long or more, a smaller one any edge, or it is named."""
    shape = _body(seed)
    sim = simulation(em.Structure(geometry=shape, medium=em.PECMedium(), name="body"))
    sc = scene(sim)
    held = [a for a in "xyz" if (edges := getattr(sc, f"pec_e{a}")) is not None and len(edges)]
    long = [a for a, low, high in zip("xyz", *shape.bounds) if high - low >= DL]
    lacks = "".join(a for a in long if a not in held)
    assert [t.along for t in thin.lost(sim)] == ([lacks] if lacks else [] if long or held else [""])


def test_which_conductors_are_named():
    """One on top of another or within it is carried by that one, and what the grid does not show of a body
    because another covers it is not missing. Where a body is named, so is what gives it an edge."""
    def found(*bodies):
        pec = em.PECMedium()
        sim = simulation(*(em.Structure(geometry=g, medium=m or pec, name="body") for g, m in bodies))
        return [(t.index, t.along, t.across, round(t.thickness, 3), round(t.cell, 3), t.cure)
                for t in thin.lost(sim)]

    def box(center, size):
        return em.Box(center=tuple(DL * v for v in center), size=tuple(DL * v for v in size))

    plate, block = box((0.3, 0.2, 0.5), (6, 6, 0.4)), box((0, 0, 0), (8, 8, 8))
    assert found((plate, None)) == [(0, "xy", "z", 40, 100, ("min_cells", (0, 0, 2)))]
    assert found((plate, em.Medium(permittivity=4.0))) == found((block, None), (plate, None)) == []
    assert found((plate, None), (block, em.Medium())) == []                         # nothing is left of it
    pixels = em.CustomMedium(permittivity=em.SpatialDataArray(
        np.full((2, 2, 2), 4.0), coords=dict.fromkeys("xyz", [-DL, DL])))           # without a conductivity
    assert [t[1:] for t in found((block, pixels), (plate, None))] == [t[1:] for t in found((plate, None))]
    coat = box((0, 0, 0.45), (8, 8, 0.4))
    assert found((box((0, 0, -2), (8, 8, 4.5)), None), (coat, None)) == []
    wire = em.Cylinder(center=(0.5 * DL, 0.5 * DL, 0), axis=2, radius=0.3 * DL, length=8 * DL)
    assert found((wire, None)) == [(0, "z", "xy", 60, 100, ("min_cells", (2, 2, 0)))]
    slanted = wire.rotated(0.7, 0)                                   # no line along an axis lies in it
    (_, along, _, thick, _, (key, step)), = found((slanted, None))
    assert along and key == "max_step" and thick == pytest.approx(60, rel=0.1) and max(step) < DL
    with pytest.warns(UserWarning, match="no current on the grid: body .no edge of the grid along x or y "
                                         "lies in it: it is 40 um thick and lies between two lines 100 um"):
        build.from_simulation(simulation(em.Structure(geometry=plate, medium=em.PECMedium(), name="body")))


def _with(body: dict, **mesh):
    """A board and another conductor above it."""
    return spec.build({
        "title": "wire", "unit": "mm", "frequency": {"min": 2, "max": 4, "unit": "GHz", "points": 3},
        "objects": [{"name": "board", "shape": "box", "center": [0, 0, 0], "size": [40, 40, 2],
                     "material": "pec"}, {**body, "material": "pec"}],
        "ports": [{"name": "in", "center": [10.3, 0, 3], "size": [0, 0, 4], "voltage_axis": "z"}],
        "domain": {"center": [0, 0, 0], "size": [80, 80, 80]},
        "mesh": {"cells_per_wavelength": 20, **mesh}})


@pytest.mark.parametrize("body", (
    {"shape": "cylinder", "axis": "z", "center": [-7.37, 5.21, 9], "radius": 1, "length": 10},
    {"shape": "sphere", "center": [-7.37, 5.21, 9.3], "radius": 1.5}), ids=("wire", "ball"))
def test_a_round_conductor_has_a_line_in_its_middle(body):
    """The mesh puts lines at the ends of a body, and a round one that is a single cell across has nothing of
    the grid in it then: it gets two cells. One that is given three keeps them, and the grid is that of a
    description that asks for the two."""
    built = _with({**body, "name": "wire"})
    assert [n for n in built.notes if n.startswith("mesh: two cells across wire: ")]
    assert not [w for w in built.warnings if "no current" in w.lower()]
    assert [n for n in _with(body).notes if "two cells across objects[1]" in n]          # without a name
    along = body["shape"] == "cylinder"
    for cells in ([2, 2, 0 if along else 2], [3, 3, 3]):
        asked = _with({**body, "name": "wire"}, min_cells={"wire": cells})
        assert not [n for n in asked.notes if "two cells across" in n]
        assert (asked.sim.grid.num_cells == built.sim.grid.num_cells) == (cells[0] == 2)


@pytest.mark.parametrize("ends, said", (
    ([[0, 0], [9, 9], [8.8, 9.2], [-0.2, 0.2]], "wire: no edge of the grid along "),
    ([[-16, -10], [-15, -12], [15, 1], [14, 3]], "wire: on the grid it is not in one piece")),
    ids=("narrow", "wide"))
def test_a_description_says_that_a_strip_is_not_held(ends, said):
    """A slanted strip that is far narrower than a cell, and one of two thirds of a cell: the entry of the
    mesh that the warning names cures it."""
    strip = {"name": "wire", "shape": "polygon", "axis": "z", "range": [9.3, 9.3], "vertices": ends}
    warning, = [w for w in _with(strip).warnings if "no current" in w.lower()]
    assert warning.startswith(said)
    advice = json.loads(warning.split('"mesh": ')[1])
    assert not [w for w in _with(strip, **advice).warnings if "no current" in w.lower()]


def _all_pieces(sim) -> np.ndarray:
    """For every node of the grid the piece that it belongs to, by the masks of the solver."""
    size, ends = [len(getattr(sim.grid.boundaries, a)) for a in "xyz"], []
    for axis, a in enumerate("xyz"):
        at = np.unravel_index(np.asarray(getattr(scene(sim), f"pec_e{a}")), sim.grid.num_cells)
        ends.append([np.ravel_multi_index([v + far * (d == axis) for d, v in enumerate(at)], size)
                     for far in (0, 1)])
    one, two = np.concatenate(ends, axis=1)
    links = coo_matrix((np.ones(one.size), (one, two)), shape=(np.prod(size),) * 2)
    return connected_components(links, directed=False)[1].reshape(size)


@pytest.mark.parametrize("seed", range(40))
def test_a_wire_that_breaks_up_is_named(seed):
    """A slanted wire, or a strip with and without a thickness, of .6 to 2 cells, from one plate to another:
    it is named where the solver has no way along conducting edges from plate to plate, and only there. In
    cells of the size that the finding gives there is one."""
    rng = np.random.default_rng(seed)
    thick, low, high = rng.uniform(0.6, 2.0), np.append(rng.uniform(-4, 4, 2), -6), np.append(
        rng.uniform(-4, 4, 2), 6)
    if seed % 2:
        way = high - low
        long = np.linalg.norm(way)
        shape = em.Cylinder(axis=2, radius=thick / 2 * DL, length=(long + 1) * DL).rotated(
            np.arccos(way[2] / long), 1).rotated(np.arctan2(way[1], way[0]), 2).translated(
            *(DL * (low + high) / 2))
    else:
        way = (high - low)[1:]
        side = np.array([-way[1], way[0]]) / np.linalg.norm(way) * thick / 2
        ends = low[1:] - 0.05 * way, high[1:] + 0.05 * way
        shape = em.PolySlab(axis=0, slab_bounds=(0, thick * DL * (seed % 4 > 0)), vertices=[
            tuple(DL * (ends[n] + s * side)) for n, s in ((0, 1), (0, -1), (1, -1), (1, 1))])
    plates = [em.Box(center=(0, 0, s * 7 * DL), size=(14 * DL, 14 * DL, 2 * DL)) for s in (-1, 1)]

    def on(cell):
        sim = em.Simulation(
            size=(16 * DL,) * 3, grid_spec=em.GridSpec.uniform(dl=cell), run_time=1e-13,
            structures=[em.Structure(geometry=g, medium=em.PECMedium()) for g in (*plates, shape)],
            sources=[em.PointDipole(center=(0, 0, 0), polarization="Ex",
                                    source_time=em.GaussianPulse(freq0=1e12, fwidth=1e11))],
            boundary_spec=em.BoundarySpec.pec(x=True, y=True, z=True))
        piece, middle = _all_pieces(sim), len(sim.grid.boundaries.x) // 2
        last = int(np.searchsorted(sim.grid.boundaries.z, 6.5 * DL))
        first = int(np.searchsorted(sim.grid.boundaries.z, -6.5 * DL))
        return piece[middle, middle, first] == piece[middle, middle, last], thin.broken(sim)

    joined, found = on(DL)
    assert [t.index for t in found] == ([] if joined else [2])
    if found:
        assert found[0].cell == pytest.approx(DL) and found[0].thickness == pytest.approx(thick * DL, rel=0.1)
        assert on(DL / np.ceil(DL / min(found[0].step))) == (True, [])          # with a line at every old one


def test_the_answer_is_kept_for_the_run(monkeypatch):
    """A description is looked at when it is built, and its runs, with other sources and monitors, take the
    answer from there. Another grid, shape or medium is looked at anew."""
    def strip(shift=0.0, medium=em.PECMedium()):
        return em.Structure(medium=medium, geometry=em.PolySlab(axis=2, slab_bounds=(0, 0), vertices=[
            (DL * (x + shift), DL * y) for x, y in ((-4, -4), (4, 3.2), (4, 4), (-4, -3.2))]))

    looked, look = [], thin._broken
    monkeypatch.setattr(thin, "_broken", lambda sim: looked.append(sim) or look(sim))
    first = simulation(strip())
    found = thin.broken(first)
    assert found and thin.broken(first.updated_copy(sources=[], run_time=2e-12)) == found and len(looked) == 1
    finer = first.updated_copy(grid_spec=em.GridSpec.uniform(dl=DL / 4))
    for n, other in enumerate((finer, simulation(strip(0.1)), first)):
        assert thin.broken(other) == look(other) and len(looked) == 2 + n
    assert thin.broken(simulation(strip(0.1, em.Medium()))) == [] and len(looked) == 4


def test_what_does_not_break_up():
    """Two patches that are one structure, with a narrow gap between them, are two pieces as drawn. A sharp
    end that runs out between the lines of the grid is a piece of its own and too short to matter."""
    def found(*shapes):
        return thin.broken(simulation(*(em.Structure(geometry=g, medium=m, name="body") for g, m in shapes)))

    def slab(*corners):
        return em.PolySlab(axis=2, slab_bounds=(0, 0.5 * DL), vertices=[(DL * x, DL * y) for x, y in corners])

    pec = em.PECMedium()
    pair = em.GeometryGroup(geometries=(slab((-4, -4), (4, -4), (4, 0.2), (-4, -1.2)),
                                        slab((-4, -1.05), (4, 0.35), (4, 4), (-4, 4))))
    assert found((pair, pec)) == []
    assert found((slab((-4, -2.1), (4, 0.3), (-4, 2.4)), pec)) == []
    ring = [(em.Cylinder(axis=2, radius=r * DL, length=3 * DL), m)
            for r, m in ((4.0, pec), (3.3, em.Medium()))]
    assert len(found(*ring)) == 1 and found(ring[0]) == []
    beyond = slab((-9, -4), (9, -3), (9, 3), (-9, 4))                          # the domain ends at 5
    assert found((beyond, pec)) == []
    strip = slab((-4, -4), (4, 3.2), (3.2, 4), (-4.8, -3.2))
    assert found((strip, em.Medium(permittivity=3.0))) == []
    with pytest.warns(UserWarning, match=r"break up on the grid: body \(broken near \(.*\) um, where it is "
                                         r".* um thick in cells of 100 um; whole in cells of .* um\)"):
        build.from_simulation(simulation(*(em.Structure(geometry=g, medium=m, name="body") for g, m in ring)))
