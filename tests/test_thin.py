# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Layers that are thinner than the cells across them: what the grid makes of them, and who is told."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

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


@pytest.mark.parametrize("wire", (
    {"shape": "cylinder", "axis": "z", "center": [-7.37, 5.21, 9], "radius": 1, "length": 10},
    {"shape": "sphere", "center": [-7.37, 5.21, 9.3], "radius": 1.5},
    {"shape": "polygon", "axis": "z", "range": [9.3, 9.3],
     "vertices": [[0, 0], [9, 9], [8.8, 9.2], [-0.2, 0.2]]}), ids=("wire", "ball", "strip"))
def test_a_description_says_that_a_wire_is_not_held(wire):
    """The mesh puts lines at the ends of a body. A round one that is a single cell across has nothing of the
    grid in it then, and the entry of the mesh that the warning names cures it."""
    def built(**mesh):
        return spec.build({
            "title": "wire", "unit": "mm", "frequency": {"min": 2, "max": 4, "unit": "GHz", "points": 3},
            "objects": [{"name": "board", "shape": "box", "center": [0, 0, 0], "size": [40, 40, 2],
                         "material": "pec"}, {**wire, "name": "wire", "material": "pec"}],
            "ports": [{"name": "in", "center": [10.3, 0, 3], "size": [0, 0, 4], "voltage_axis": "z"}],
            "domain": {"center": [0, 0, 0], "size": [80, 80, 80]},
            "mesh": {"cells_per_wavelength": 20, **mesh}})

    said, = [w for w in built().warnings if "no current" in w]
    assert said.startswith("wire: no edge of the grid along ")
    advice = json.loads(said.split('"mesh": ')[1])
    assert not [w for w in built(**advice).warnings if "no current" in w]
