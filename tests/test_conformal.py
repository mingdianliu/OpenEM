# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Perfect conductors whose surfaces do not follow the grid (:mod:`openem.scene.conformal`).

1. **Only where it is asked for.** A simulation gets the treatment through the mark a description
   with ``mesh.conformal`` sets (or through ``OPENEM_PEC=conformal``); every other simulation,
   and a conductor whose faces lie on grid planes, is the staircase it was, bit for bit.
2. **The tables measure the conductor.** Along every grid line through a sphere, the conducting
   edges and the inside parts of the cut ones add up to the chord; in every grid plane, the
   conducting faces and the inside parts of the cut ones add up to the circle.
3. **It is what it is for.** The lowest resonance of a spherical cavity (exact: ka = 2.7437) at
   eight cells per radius is within half a percent, where the staircase is several percent off,
   and the field in the closed cavity does not grow.
4. The two solvers give the same fields on such a scene (needs cupy), and a saved scene comes
   back with its tables.
"""

from __future__ import annotations

import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

from openem import cpu_solver, rf, serialize  # noqa: E402
from openem import spec as sp  # noqa: E402
from openem.ports import ATTRS_KEY, CONFORMAL  # noqa: E402
from openem.scene import build, conformal, corners  # noqa: E402

C0 = 299792458.0
A = 1000.0                                  # radius, um
#: ka of the lowest mode of a spherical cavity (TM, the first zero of d/dx [x j1(x)])
KA_LOWEST = 2.743707


def _mark(on: bool) -> dict:
    return {"attrs": {ATTRS_KEY: {CONFORMAL: True}}} if on else {}


def _sphere(n: int = 6, mark: bool = True, pec=None, cavity: bool = False,
            steps: float = 20.0) -> "td.Simulation":
    """A conducting sphere of ``n`` cells per radius in a box with conducting walls, or with
    ``cavity`` the same sphere as a hollow in a block of conductor. The centre is off the grid
    nodes in all three directions."""
    cell = A / n
    centre = (0.13 * cell, -0.21 * cell, 0.37 * cell)
    f0 = 3.3 * C0 / (2 * np.pi * A * 1e-6)
    pulse = td.GaussianPulse(freq0=f0, fwidth=0.45 * f0)
    ball = td.Sphere(radius=A, center=centre)
    if cavity:
        structures = [td.Structure(geometry=td.Box(size=(td.inf,) * 3), medium=td.PECMedium()),
                      td.Structure(geometry=ball, medium=td.Medium())]
        dipole, probe = (0.31 * A, 0.17 * A, 0.23 * A), (-0.27 * A, 0.33 * A, -0.19 * A)
    else:
        structures = [td.Structure(geometry=ball, medium=td.PECMedium())]
        dipole, probe = (1.4 * A, 0.2 * A, 0.3 * A), (-1.4 * A, 0.3 * A, -0.2 * A)
    size = (2 * A + 6 * cell if cavity else 4 * A,) * 3
    return td.Simulation(
        size=size, run_time=steps / f0, structures=structures,
        sources=[td.PointDipole(center=dipole, source_time=pulse, polarization="Ez")],
        monitors=[td.FieldTimeMonitor(center=probe, size=(0, 0, 0), fields=["Ex", "Ez"],
                                      name="probe", interval=1)],
        boundary_spec=td.BoundarySpec.all_sides(td.PECBoundary()),
        grid_spec=td.GridSpec.uniform(dl=cell), shutoff=0.0,
        subpixel=td.SubpixelSpec(pec=pec if pec is not None else td.PECConformal()),
        **_mark(mark))


# ------------------------------------------------------------ 1. only where it is asked for

def test_only_a_simulation_that_asks_gets_it(monkeypatch):
    monkeypatch.delenv("OPENEM_PEC", raising=False)
    assert build.from_simulation(_sphere(mark=True)).conformal is not None
    assert build.from_simulation(_sphere(mark=False)).conformal is None
    # the mark alone is not enough: the time step has to be the shorter one
    assert not conformal.wanted(_sphere(mark=True, pec=td.Staircasing()))
    monkeypatch.setenv("OPENEM_PEC", "staircase")
    assert build.from_simulation(_sphere(mark=True)).conformal is None
    monkeypatch.setenv("OPENEM_PEC", "conformal")
    assert build.from_simulation(_sphere(mark=False)).conformal is not None


def test_without_it_the_scene_is_the_staircase_it_was(monkeypatch):
    """The mark changes nothing but the edges the surface cuts: with the switch on staircase the
    marked simulation gives the masks of the unmarked one, and with the treatment the conducting
    edges are a subset of the staircase's (an edge that is partly outside is no longer one)."""
    monkeypatch.delenv("OPENEM_PEC", raising=False)
    plain = build.from_simulation(_sphere(mark=False))
    with_it = build.from_simulation(_sphere(mark=True))
    monkeypatch.setenv("OPENEM_PEC", "staircase")
    off = build.from_simulation(_sphere(mark=True))
    for name in ("pec_ex", "pec_ey", "pec_ez"):
        assert np.array_equal(getattr(plain, name), getattr(off, name)), name
        assert np.isin(getattr(with_it, name), getattr(plain, name)).all(), name
    for name in ("eps_ex", "eps_ey", "eps_ez"):
        assert np.array_equal(getattr(plain, name), getattr(off, name)), name


def test_a_conductor_on_the_grid_is_left_alone():
    """Faces on grid planes cut no edge: no table, and the masks of the staircase."""
    cell = 100.0
    box = td.Structure(geometry=td.Box(size=(4 * cell, 6 * cell, 2 * cell)),
                       medium=td.PECMedium())
    sims = [_sphere(mark=mark).updated_copy(structures=[box], size=(16 * cell,) * 3,
                                            grid_spec=td.GridSpec.uniform(dl=cell),
                                            sources=[_sphere().sources[0].updated_copy(
                                                center=(5 * cell, 0, 0))],
                                            monitors=[])
            for mark in (True, False)]
    marked, plain = (build.from_simulation(s) for s in sims)
    assert marked.conformal is None
    for name in ("pec_ex", "pec_ey", "pec_ez"):
        assert np.array_equal(getattr(marked, name), getattr(plain, name)), name


def test_a_description_asks_for_it():
    def description(**mesh) -> dict:
        return {"unit": "mm", "frequency": {"min": 60, "max": 120, "unit": "MHz"},
                "objects": [{"name": "ball", "shape": "sphere", "center": [0, 0, 0],
                             "radius": 1000, "material": "pec"}],
                "sources": [{"type": "plane_wave", "axis": "x", "direction": "+",
                             "position": -1800, "polarization": "z"}],
                "domain": {"center": [0, 0, 0], "size": [6000, 6000, 6000]},
                "mesh": {"cells_per_wavelength": 10, **mesh}}

    sim = sp.build(description(conformal=True)).sim
    assert type(sim.subpixel.pec).__name__ == "PECConformal" and conformal.wanted(sim)
    plain = sp.build(description()).sim
    assert type(plain.subpixel.pec).__name__ == "Staircasing" and not conformal.wanted(plain)
    assert np.isclose(sim.dt / plain.dt, 0.7)
    with pytest.raises(sp.SpecError, match="conformal"):
        sp.build(description(conformal="yes"))
    edges = sp.build(description(conformal=True, corners=True)).sim
    assert corners.wanted(edges) and not corners.wanted(sim) and edges.dt == sim.dt
    for wrong, what in (({"conformal": True, "corners": 1}, "mesh.corners must be"),
                        ({"corners": True}, "needs mesh.conformal")):
        with pytest.raises(sp.SpecError, match=what):
            sp.build(description(**wrong))


# ------------------------------------------------------------ 2. the tables measure the sphere

def _cells(sc, name: str) -> np.ndarray:
    """A bool array over the grid: the cells of one mask of conducting E components."""
    shape = sc.eps_ex.shape
    out = np.zeros(shape, bool)
    flat = getattr(sc, name)
    if flat is not None and len(flat):
        out.reshape(-1)[np.asarray(flat)] = True
    return out


def _inside_parts(sc, comps, cells, parts, c: int) -> np.ndarray:
    """Over the grid, the part inside the conductor of the cut edges or faces of component c."""
    out = np.zeros(sc.eps_ex.shape)
    pick = comps == c
    out.reshape(-1)[cells[pick]] = 1.0 - parts[pick]
    return out


def test_the_cut_edges_add_up_to_the_chords():
    n = 6
    sim = _sphere(n)
    sc = build.from_simulation(sim)
    tab = sc.conformal
    assert tab.n_edge > 0 and tab.n_face > 0
    assert np.all((tab.edge_part > 0) & (tab.edge_part < 1))
    assert np.all((tab.face_part > 0) & (tab.face_part < 1))
    cell = A / n
    centre = np.array(sim.structures[0].geometry.center)
    lines = [np.asarray(b) for b in sim.grid.boundaries.to_list]
    for c, name in enumerate(("pec_ex", "pec_ey", "pec_ez")):
        blocked = cell * (_cells(sc, name)
                          + _inside_parts(sc, tab.edge_comp, tab.edge_cell, tab.edge_part, c))
        a, b = (c + 1) % 3, (c + 2) % 3
        grid = np.meshgrid(lines[a][:-1] - centre[a], lines[b][:-1] - centre[b], indexing="ij")
        rho2 = grid[0] ** 2 + grid[1] ** 2
        chord = 2.0 * np.sqrt(np.maximum(A ** 2 - rho2, 0.0))
        got = np.moveaxis(blocked, c, 0).sum(axis=0)
        if c == 1:                      # the two other axes are (z, x) there
            got = got.T
        # a chord shorter than a cell can lie between two nodes, where nothing is cut
        check = (chord == 0) | (chord > cell)
        assert check.sum() > 100
        worst = np.abs(got - chord)[check].max()
        assert worst < 2 * (conformal.SNAP + conformal.STEP) * cell, (name, worst / cell)


def test_the_cut_faces_add_up_to_the_circles():
    n = 6
    sim = _sphere(n)
    sc = build.from_simulation(sim)
    tab = sc.conformal
    cell = A / n
    centre = np.array(sim.structures[0].geometry.center)
    lines = [np.asarray(b) for b in sim.grid.boundaries.to_list]
    masks = [_cells(sc, name) for name in ("pec_ex", "pec_ey", "pec_ez")]
    for c in range(3):
        a, b = (c + 1) % 3, (c + 2) % 3
        # a face is in the conductor when its four edges are: E_a at both ends along b and
        # E_b at both ends along a
        whole = (masks[a] & np.roll(masks[a], -1, axis=b)
                 & masks[b] & np.roll(masks[b], -1, axis=a))
        blocked = cell ** 2 * (whole + _inside_parts(sc, tab.face_comp, tab.face_cell,
                                                     tab.face_part, c))
        got = np.moveaxis(blocked, c, 0).reshape(blocked.shape[c], -1).sum(axis=1)
        height = lines[c][:-1] - centre[c]
        circle = np.pi * np.maximum(A ** 2 - height ** 2, 0.0)
        inner = np.abs(height) < 0.6 * A
        assert inner.sum() >= 6
        # the surface is a straight line across a face, and small faces are raised for the
        # time step: a few percent at six cells per radius
        ratio = got[inner] / circle[inner]
        assert np.abs(ratio - 1.0).max() < 0.04, (c, ratio)
        assert np.all(got[np.abs(height) > A + cell] == 0.0)


# ------------------------------------------------------------ 3. what it is for

def _lowest_resonance(sim) -> tuple[float, np.ndarray]:
    """ka of the strongest peak near the lowest mode in the spectrum at the probe, and the
    signal."""
    sc = build.from_simulation(sim)
    res = cpu_solver.run(sc, use_shutoff=False, verbose=False)
    samples = np.asarray(res.time_samples["probe"])          # (components, time, cells)
    v = np.moveaxis(samples, 1, 0).reshape(samples.shape[1], -1).sum(axis=1)
    n = v.size
    spec = np.abs(np.fft.rfft((v - v.mean()) * np.hanning(n), 16 * n))
    ka = 2 * np.pi * np.fft.rfftfreq(16 * n, sc.dt) * A * 1e-6 / C0
    near = np.flatnonzero((ka > 2.3) & (ka < 3.1))
    i = near[np.argmax(spec[near])]
    lo, mid, hi = np.log(spec[i - 1:i + 2])
    return ka[i] + 0.5 * (lo - hi) / (lo - 2 * mid + hi) * (ka[1] - ka[0]), v


def test_a_round_cavity_resonates_where_it_should():
    got, v = _lowest_resonance(_sphere(8, cavity=True, steps=130.0))
    stairs, _ = _lowest_resonance(_sphere(8, cavity=True, steps=130.0, pec=td.Staircasing(),
                                          mark=False))
    error, before = abs(got / KA_LOWEST - 1.0), abs(stairs / KA_LOWEST - 1.0)
    assert error < 5e-3, (got, error)
    assert before > 4 * error, (stairs, before, error)
    # nothing leaves a closed cavity, and nothing may be added: the field keeps its size
    half = v.size // 2
    assert np.abs(v[half:]).max() < 1.5 * np.abs(v[:half]).max()


def test_very_small_faces_do_not_grow():
    """A port in the middle of a hollow sphere, in cells of a third of a millimetre that make the time step
    short. The round wall leaves faces of a millionth of a cell, which a short step does not raise; the
    rounding on them made the field grow to 1e19 within these steps."""
    def box(name, size, material):
        return {"name": name, "shape": "box", "center": [0, 0, 0], "size": size, "material": material}

    b = sp.build({
        "unit": "mm", "frequency": {"min": 2, "max": 5, "unit": "GHz", "points": 8},
        "objects": [box("block", [120] * 3, "pec"),
                    {"name": "cavity", "shape": "sphere", "center": [0.3, -0.9, -0.51], "radius": 14.94,
                     "material": "air"}, box("thin", [8, 8, 0.4], "air")],
        "ports": [{"name": "p", "center": [0, 0, 0], "size": [3, 3, 0], "voltage_axis": "x"}],
        "domain": {"center": [0, 0, 0], "size": [40] * 3}, "boundaries": dict.fromkeys("xyz", "pec"),
        "mesh": {"cells_per_wavelength": 20, "conformal": True,
                 "max_step": {"cavity": 2.7, "thin": [2.7, 2.7, 0.1]}}})
    sim = rf.attach(b.sim, b.ports, "p", rf.default_source_time(b.freqs, ports=b.ports))
    sc = build.from_simulation(sim)
    assert sc.conformal.face_part.min() >= conformal.LEAST
    fields = cpu_solver.run(sc, num_steps=10_000, use_shutoff=False, verbose=False, return_fields=True).fields
    assert max(np.abs(np.asarray(fields[k])).max() for k in ("Ex", "Ey", "Ez")) < 10.0


def test_a_round_pipe_one_cell_deep():
    """The cross-section of a round pipe, one cell deep: the modes with the electric field along it and with
    the magnetic field along it, at the zeros of J0 and of J1'. The cut edges are those of one layer of a
    longer piece."""
    def pipe(deep, polarization):
        cell = A / 8
        f0 = 2.2 * C0 / (2 * np.pi * A * 1e-6)
        return td.Simulation(
            size=(2 * A + 6 * cell, 2 * A + 6 * cell, deep * cell), run_time=150 / f0, shutoff=0.0,
            structures=[td.Structure(geometry=td.Box(size=(td.inf,) * 3), medium=td.PECMedium()),
                        td.Structure(geometry=td.Cylinder(center=(0.13 * cell, -0.21 * cell, 0), radius=A,
                                                          length=td.inf, axis=2), medium=td.Medium())],
            sources=[td.PointDipole(center=(0.31 * A, 0.17 * A, 0), polarization=polarization,
                                    source_time=td.GaussianPulse(freq0=f0, fwidth=0.35 * f0))],
            monitors=[td.FieldTimeMonitor(center=(-0.27 * A, 0.33 * A, 0), size=(0, 0, 0), name="probe",
                                          fields=[polarization], interval=1)],
            boundary_spec=td.BoundarySpec(x=td.Boundary.pec(), y=td.Boundary.pec(),
                                          z=td.Boundary.periodic()),
            grid_spec=td.GridSpec.uniform(dl=cell), subpixel=td.SubpixelSpec(pec=td.PECConformal()),
            **_mark(True))

    for polarization, zero in (("Ez", 2.404826), ("Ex", 1.841184)):
        sc = build.from_simulation(pipe(1, polarization))
        samples = np.asarray(cpu_solver.run(sc, use_shutoff=False, verbose=False).time_samples["probe"])
        v = np.moveaxis(samples, 1, 0).reshape(samples.shape[1], -1).sum(axis=1)
        spectrum = np.abs(np.fft.rfft(v * np.hanning(v.size), 16 * v.size))
        ka = 2 * np.pi * np.fft.rfftfreq(16 * v.size, sc.dt) * A * 1e-6 / C0
        near = np.flatnonzero(np.abs(ka / zero - 1) < 0.15)
        assert abs(ka[near[np.argmax(spectrum[near])]] / zero - 1) < 5e-3, polarization
        assert np.abs(v[v.size // 2:]).max() < 1.5 * np.abs(v[:v.size // 2]).max()
    rows = []
    for deep in (1, 4):                 # the faces differ, for the longer piece has a shorter time step
        sc = build.from_simulation(pipe(deep, "Ez"))
        i, j, k = np.unravel_index(sc.conformal.edge_cell, sc.grid.shape)
        here = k == (deep - 1) // 2
        row = np.stack([sc.conformal.edge_comp, i, j, sc.conformal.edge_part])[:, here]
        rows.append(row[:, np.lexsort(row[2::-1])])
    assert rows[0].shape[1] > 20 and np.allclose(*rows, atol=1e-9)


# ------------------------------------------------------------ 4. both solvers, and saving

def test_same_answer_as_the_gpu_solver():
    pytest.importorskip("cupy")
    from openem import solver
    from openem.device import Kernels
    sc = build.from_simulation(_sphere(6, cavity=True, steps=12.0))
    assert sc.conformal.n_face > 0
    steps = 300                           # inside the run time the source was sampled for
    gpu = solver.run(sc, num_steps=steps, use_shutoff=False, kernels=Kernels(), verbose=False,
                     return_fields=True)
    cpu = cpu_solver.run(sc, num_steps=steps, use_shutoff=False, verbose=False,
                         return_fields=True)
    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        a, b = np.asarray(gpu.fields[name]), np.asarray(cpu.fields[name])
        assert np.linalg.norm(a) > 0, name
        assert np.linalg.norm(a - b) < 1e-4 * np.linalg.norm(a), name
    a, b = np.asarray(gpu.time_samples["probe"]), np.asarray(cpu.time_samples["probe"])
    assert np.linalg.norm(a - b) < 1e-4 * np.linalg.norm(a)


def test_a_saved_scene_comes_back_with_its_tables(tmp_path):
    sc = build.from_simulation(_sphere(5))
    back = serialize.load(serialize.save(sc, tmp_path / "s.npz"))
    for name in ("edge_comp", "edge_cell", "edge_part", "face_comp", "face_cell", "face_part"):
        assert np.array_equal(getattr(sc.conformal, name), getattr(back.conformal, name)), name
    assert back.conformal.limited == sc.conformal.limited
