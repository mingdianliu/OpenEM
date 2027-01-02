# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""OPENEM_AVERAGING=tensor on whole simulations (openem/scene/tensors.py)."""

import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

from openem import cpu_solver, gradient
from openem import scene as scene_mod

GLASS, SILICON = td.Medium(permittivity=2.1), td.Medium(permittivity=12.0)


@pytest.fixture(autouse=True)
def _own_averaging(monkeypatch):
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")


def _sim(*structures, edge=None, **changes):
    edge = edge or td.Boundary.pml(num_layers=6)
    pulse = td.GaussianPulse(freq0=3e14, fwidth=5e13)
    options = dict(size=(1.2, 1.2, 1.2), run_time=6e-14, grid_spec=td.GridSpec.uniform(dl=0.06), shutoff=0,
                   boundary_spec=td.BoundarySpec(x=edge, y=edge, z=edge), structures=structures,
                   sources=[td.PointDipole(center=(0.3, 0.1, 0), source_time=pulse, polarization="Ez")],
                   monitors=[td.FieldMonitor(size=(0, 1, 1), freqs=[3e14], name="f")])
    return td.Simulation(**{**options, **changes})


def _ball(medium=SILICON, **where):
    return td.Structure(geometry=td.Sphere(center=(0.02, -0.03, 0.01), radius=0.31), medium=medium)


def _scene(monkeypatch, sim, averaging="tensor"):
    monkeypatch.setenv("OPENEM_AVERAGING", averaging)
    return scene_mod.from_simulation(sim)


def test_off_unless_asked_for(monkeypatch):
    plain = scene_mod.from_simulation(_sim(_ball()))
    same = _scene(monkeypatch, _sim(_ball()), "diagonal")
    assert plain.tensor is None and same.tensor is None
    np.testing.assert_array_equal(plain.eps_ex, same.eps_ex)
    with pytest.raises(ValueError, match="AVERAGING"):
        _scene(monkeypatch, _sim(_ball()), "whole")


def test_surfaces_along_the_grid_couple_nothing(monkeypatch):
    """A guide on a substrate, upright walls: the update stays as it is. On grid lines nothing changes at all;
    off them the permittivity does, in the cells on the surface."""
    slab = td.Structure(geometry=td.Box.from_bounds((-9, -9, -9), (9, 9, 0)), medium=GLASS)
    for y0, y1 in ((-0.18, 0.18), (-0.2, 0.17)):
        guide = td.Structure(geometry=td.Box.from_bounds((-9, y0, 0), (9, y1, 0.24)), medium=SILICON)
        sim = _sim(slab, guide)
        plain, asked = (_scene(monkeypatch, sim, a) for a in ("diagonal", "tensor"))
        assert asked.tensor is None
        if y0 == -0.18:
            for name in ("eps_ex", "eps_ey", "eps_ez"):
                np.testing.assert_allclose(getattr(plain, name), getattr(asked, name), rtol=1e-6)
            continue
        other = np.argwhere(np.abs(plain.eps_ey - asked.eps_ey) > 1e-6)
        y = np.asarray(sim.grid["Ey"].y)[other[:, 1]]
        assert len(other) and np.all(np.minimum(np.abs(y - y0), np.abs(y - y1)) < 0.031)


@pytest.mark.parametrize("edge", [None, td.Boundary.periodic(), td.Boundary.absorber(num_layers=8)])
def test_a_rod_through_the_boundary_runs_and_dies_out(monkeypatch, edge):
    """A turned plate that goes through the edge of the domain: no growth, and no couplings in a layer of an
    adiabatic absorber."""
    plate = td.Structure(geometry=td.PolySlab(
        vertices=[(-5, -2.6), (5, 2.4), (5, 2.8), (-5, -2.2)], axis=2, slab_bounds=(-0.2, 9)), medium=SILICON)
    slab = td.Structure(geometry=td.Box.from_bounds((-9, -9, -9), (9, 9, -0.2)), medium=GLASS)
    sc = _scene(monkeypatch, _sim(slab, plate, edge=edge, run_time=4.5e-13))
    assert sc.tensor is not None and np.any(sc.tensor.near)
    if edge is not None and edge.plus.type == "Absorber":
        at = np.stack(np.unravel_index(sc.tensor.cell, sc.shape), axis=1)
        assert at.min() >= 8 and np.all(at < np.array(sc.shape) - 8)
    short, long = (cpu_solver.run(sc, num_steps=n, use_shutoff=False, verbose=False, return_fields=True)
                   for n in (1200, 3600))
    size = [max(np.abs(r.fields[c]).max() for c in ("Ex", "Ey", "Ez")) for r in (short, long)]
    assert size[1] < 1.5 * size[0]


def test_lossy_and_dispersive_media_keep_the_diagonal_rule(monkeypatch):
    for medium in (td.Medium(permittivity=4, conductivity=0.02), td.PoleResidue(
            eps_inf=2, poles=[(-1e14 + 1e15j, 1e15j)]), td.PECMedium()):
        assert _scene(monkeypatch, _sim(_ball(medium))).tensor is None


def test_what_does_not_go_together(monkeypatch):
    tensor = td.FullyAnisotropicMedium(permittivity=[[2, 0.1, 0], [0.1, 2, 0], [0, 0, 2]])
    with pytest.raises(NotImplementedError, match="fully anisotropic"):
        _scene(monkeypatch, _sim(_ball(tensor)))
    with pytest.raises(NotImplementedError, match="gradients"):
        gradient.sensitivity(_sim(_ball()), lambda data: 0.0)
