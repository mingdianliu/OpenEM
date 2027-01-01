# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Layers that are thinner than the cells across them: what the grid makes of them, and who is told."""

from __future__ import annotations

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
