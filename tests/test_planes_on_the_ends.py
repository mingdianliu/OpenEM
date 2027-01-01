# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Every index stays within the arrays: flux planes and source planes that lie on the first or the last
grid line of the domain, and a tool that checks all accesses of all kernels.

The H on a plane at an end is the mean of two cells of which one lies beyond the end, so it has to come
from where the update of E takes it: one period away on a periodic axis, with the phase between two
periods if there is one, or the image in a wall. An index that is not in the array would return the
number of another cell, or end a run on a GPU. Three statements need no reference:

* in a periodic cell everything can be moved along, source and plane alike, without a change, so
  a plane on the end reads what the same plane reads in the middle;
* the last grid line is the first one a period on;
* no power passes through a wall.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import itertools
import pathlib
import types

import numpy as np
import pytest

from openem import cpu_solver, em, plane_time
from openem import flux as flux_mod
from openem import scene as scene_mod
from openem.model import FluxTimeMonitor, OneWay

F0, DL, N = 3.0e14, 0.0625, 12                  # a step that is a power of two: the ends are exact
L = N * DL
STEPS = 260


def _line(k: int) -> float:
    """Grid line ``k``. A source or a monitor on the boundary itself counts as outside, one that is a
    hair inside it is brought to the first or the last line."""
    return float(np.clip(k * DL - L / 2, -L / 2 + 1e-7 * DL, L / 2 - 1e-7 * DL))


def _sim(axis: int, at: dict, source: float, ends: em.Boundary, **fields) -> em.Simulation:
    """A cell of ``N`` x ``N`` x ``N`` with a tilted dipole ``source`` cells up from its lower end along
    ``axis``, and a flux plane at each of the grid lines ``at`` (name -> index)."""
    def spot(along, other=0.0):
        return tuple(along if a == axis else other for a in range(3))

    pulse = em.GaussianPulse(freq0=F0, fwidth=0.3 * F0)
    dipoles = [em.PointDipole(center=spot(_line(source), 0.11), polarization=p, source_time=pulse)
               for p in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")]
    planes = [em.FluxMonitor(center=spot(_line(k)), size=spot(0, em.inf), freqs=[F0, 1.2 * F0],
                             name=name) for name, k in at.items()]
    side = em.Boundary.periodic()
    return em.Simulation(
        size=(L, L, L), grid_spec=em.GridSpec.uniform(dl=DL), run_time=1e-12,
        sources=dipoles, monitors=planes,
        boundary_spec=em.BoundarySpec(**{"xyz"[a]: ends if a == axis else side for a in range(3)}), **fields)


def _run(sim, engine="cpu", steps=STEPS) -> tuple[dict, dict]:
    """``{name: phasors}`` and ``{name: power}`` of the flux planes."""
    sc = scene_mod.from_simulation(sim)
    # a magnetic wall at the upper end stands in the middle of a cell of its own
    assert sc.shape == tuple(N + (x.boundary_hi == "PMCBoundary") for x in sc.grid.axes)
    kw = dict(num_steps=steps, use_shutoff=False, verbose=False)
    if engine == "cpu":
        res = cpu_solver.run(sc, **kw)
    else:
        from openem import solver
        from openem.device import Kernels
        res = solver.run(sc, kernels=Kernels(), **kw)
    data = {m.name: np.asarray(res.phasors[m.name].data) for m in sc.flux_monitors}
    return data, {m.name: flux_mod.monitor_flux(data[m.name], sc.grid, m) for m in sc.flux_monitors}


def _has_cupy() -> bool:
    try:
        import cupy  # noqa: F401
    except ImportError:
        return False
    return True


CPU_AND_GPU = ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(not _has_cupy(), reason="needs a GPU"))]


@pytest.mark.parametrize("engine", CPU_AND_GPU)
@pytest.mark.parametrize("turns", [0.0, 0.3], ids=["periodic", "phase"])
@pytest.mark.parametrize("axis", [0, 1, 2], ids="xyz")
def test_a_plane_on_the_end_of_a_period_reads_what_it_reads_in_the_middle(axis, turns, engine):
    ends = em.Boundary.bloch(turns) if turns else em.Boundary.periodic()
    half = N // 2
    ours, power = _run(_sim(axis, {"first": 0, "last": N, "up": half}, 2.5, ends), engine)
    moved, want = _run(_sim(axis, {"first": half, "up": N}, 2.5 + half, ends), engine)
    assert np.abs(want["first"]).min() > 0
    small = 1e-5 * max(np.abs(moved["first"]).max(), np.abs(moved["up"]).max())
    np.testing.assert_allclose(ours["first"], moved["first"], atol=small)
    np.testing.assert_allclose(ours["last"], ours["first"] * np.exp(2j * np.pi * turns), atol=small)
    np.testing.assert_allclose(moved["up"], ours["up"], atol=small)
    for got, right in ((power["first"], want["first"]), (power["last"], want["first"]),
                       (want["up"], power["up"])):
        np.testing.assert_allclose(got, right, rtol=1e-3)


@pytest.mark.parametrize("engine", CPU_AND_GPU)
@pytest.mark.parametrize("wall", ["pec", "pmc"])
@pytest.mark.parametrize("axis", [0, 1, 2], ids="xyz")
def test_no_power_passes_through_a_wall(axis, wall, engine):
    """The H that runs along a conductor is that of the first cell, and along a magnetic wall it is
    zero, where E is not."""
    ends = getattr(em.Boundary, wall)()
    data, power = _run(_sim(axis, {"first": 0, "last": N, "up": 6}, 2.5, ends), engine)
    assert np.all(power["first"] == 0) and np.all(power["last"] == 0) and np.all(power["up"] != 0)
    e, h = np.abs(data["first"][:2]).max(), np.abs(data["first"][2:]).max()
    assert (e == 0 < h) if wall == "pec" else (h == 0 < e)


def test_a_plane_on_an_open_end_is_refused():
    """The cell beyond an end that lets waves of one direction out does not exist."""
    at, flat = (0, 0), ((0, N), (0, N))
    sc = dataclasses.replace(
        scene_mod.from_simulation(_sim(2, {"first": 0, "up": 1}, 2.5, em.Boundary.pec())),
        one_way=[OneWay(axis=2, node=0, way=-1, comps=(0, 1), ranges=(flat, flat), a=at, b=at)])
    first, up = sc.flux_monitors
    assert flux_mod.cells_beside(sc, up) == (1, 0, 1.0, 1.0)
    with pytest.raises(NotImplementedError, match="first lies on an open end.*inwards"):
        flux_mod.cells_beside(sc, first)
    # in time a plane between two lines takes the fields from both
    on_it = FluxTimeMonitor("first", axis=2, plane_index=0, normal_dir=1, step_begin=0, step_end=9,
                            interval=1, num_slots=9, t_bounds=((-L, L), (-L, L)), frac=0.3, in_place=True)
    plane_time.buffers(dataclasses.replace(
        sc, flux_time_monitors=[dataclasses.replace(on_it, plane_index=1)]))
    with pytest.raises(NotImplementedError, match="first lies on an open end.*inwards"):
        plane_time.buffers(dataclasses.replace(sc, flux_time_monitors=[on_it]))


@pytest.mark.parametrize("axis", [0, 1, 2], ids="xyz")
def test_every_plane_takes_its_fields_from_cells_of_the_domain(axis):
    for name in ("periodic", "pec", "pmc", "pml"):
        sc = scene_mod.from_simulation(_sim(axis, {str(k): k for k in range(N + 1)}, 2.5,
                                            getattr(em.Boundary, name)()))
        n = sc.shape[axis]
        for m in sc.flux_monitors:
            cells = flux_mod.cells_beside(sc, m)
            if cells is None:
                assert m.plane_index == n and name != "periodic"
                continue
            at, below, factor, turn = cells
            assert 0 <= at < n and 0 <= below < n and turn == 1
            if 0 < m.plane_index < n:
                assert (at, below, factor) == (m.plane_index, m.plane_index - 1, 1)


@pytest.mark.parametrize("where, way", [(0, "+"), (N, "+"), (N, "-")])
def test_a_source_plane_without_a_cell_on_either_side_is_refused(where, way):
    """It drives the E on its plane and the H in the cell upstream of it."""
    def sim(k):
        return em.Simulation(
            size=(L, L, L), grid_spec=em.GridSpec.uniform(dl=DL), run_time=1e-13,
            boundary_spec=em.BoundarySpec.all_sides(em.Periodic()),
            sources=[em.PlaneWave(center=(0, 0, _line(k)), size=(em.inf, em.inf, 0), direction=way,
                                  source_time=em.GaussianPulse(freq0=F0, fwidth=0.1 * F0))])

    with pytest.raises(ValueError, match="end of the domain at z.*inwards by one cell"):
        scene_mod.from_simulation(sim(where))
    assert scene_mod.from_simulation(sim(1 if where == 0 else N - 1)).sources


def test_a_grid_that_the_index_of_a_kernel_cannot_count_is_refused():
    pytest.importorskip("cupy")
    from openem.pitch import Dims

    assert Dims.of(types.SimpleNamespace(shape=(1024, 1024, 1024))).ncell == 2 ** 30
    with pytest.raises(ValueError, match="2,147,483,648 cells.*32 bits"):
        Dims.of(types.SimpleNamespace(shape=(2048, 1024, 1023)))


def _tool():
    path = pathlib.Path(__file__).resolve().parents[1] / "tools" / "check_bounds.py"
    spec = importlib.util.spec_from_file_location("check_bounds", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_checking_tool_knows_every_pointer_of_every_kernel():
    """tools/check_bounds.py rewrites the sources: no kernel and no array may be left out."""
    tool = _tool()
    for path in sorted((pathlib.Path(flux_mod.__file__).parent / "kernels").glob("*.cu")):
        text = path.read_text(encoding="utf-8")
        code, kernels = tool.checked(text)
        assert len(kernels) == text.count('extern "C" __global__'), path.name
        slots = [p["slot"] for known in kernels.values() for p in known if p["type"]]
        assert sorted(slots) == list(range(1, len(slots) + 1))
        body = code[len(tool.PRELUDE):]
        for name, known in kernels.items():
            head = body[body.index(f"{name}("):]
            head = head[:head.index("{")]
            assert head.count("__p,") + head.endswith("__p)") == sum(p["type"] is not None for p in known)


def test_no_kernel_leaves_its_arrays():
    """Everything at once at the ends of a small domain, on the GPU, with every access checked."""
    pytest.importorskip("cupy")
    from openem import solver

    tool = _tool()
    everywhere = [em.FieldMonitor(size=(em.inf,) * 3, freqs=[F0], name="all"),
                  em.FieldTimeMonitor(size=(em.inf,) * 3, interval=40, name="time"),
                  em.FluxTimeMonitor(size=(0.4, 0.4, 0), interval=40, name="through")]
    ends = {name: getattr(em.Boundary, name)() for name in ("periodic", "pec", "pmc", "pml")}
    ends["phase"] = em.Boundary.bloch(0.3)
    for (name, end), axis, source in itertools.product(ends.items(), range(3), (0.5, N - 1)):
        sim = _sim(axis, {"first": 0, "second": 1, "last": N}, source, end)
        sc = scene_mod.from_simulation(sim.updated_copy(monitors=[*sim.monitors, *everywhere]))
        with tool.checking() as found:
            solver.run(sc, num_steps=90, use_shutoff=False, verbose=False)
        assert not found.problems, (name, "xyz"[axis], source, found.report())


def test_the_checking_tool_finds_a_plane_below_the_first_cell(monkeypatch):
    """It has to see the fault it was written for: the cell below the first one."""
    pytest.importorskip("cupy")
    from openem import monitors_setup, solver

    monkeypatch.setattr(monitors_setup, "cells_beside",
                        lambda sc, m: (m.plane_index, m.plane_index - 1, 1.0, 1.0))
    sc = scene_mod.from_simulation(_sim(2, {"first": 0}, 2.5, em.Boundary.pec()))
    with _tool().checking() as found:
        solver.run(sc, num_steps=40, use_shutoff=False, verbose=False)
    assert len(found.problems) == 2 and all("indices -1 to -1" in p for p in found.problems)
