# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The loss of conductors whose surface cuts the cells (:mod:`openem.scene.cut_loss`).

1. **The table measures the wall.** The magnetic conductivities add up to the area of a wall on a
   grid line (to rounding), of a round wall, and of the flat ends at an inner and an outer corner; a
   round rod that touches grid lines has the loss of its current.
2. **Closed forms.** Frequency and quality factor of a cylindrical and a spherical cavity and of a
   shorted coaxial section, with the losses at one frequency and over a band. The reactance of the
   wall lowers a resonance by ``1 / (2 Q)``. Two rods with a gap of one cell resonate as without a
   loss.
3. Conductors on the grid keep the table they had; a wall across a periodic side is that of the
   same wall elsewhere; the two solvers agree (needs cupy), and a saved scene comes back whole.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from openem import cpu_solver, em, resonance, serialize
from openem import spec as sp
from openem.ports import ATTRS_KEY, CONFORMAL
from openem.scene import build
from openem.scene.wideband import BAND

C0, MU0 = 299792458.0, 4e-7 * math.pi
ETA0 = MU0 * C0
RADIUS = 10e3                       # um
RS = 0.5                            # ohm per square, at the resonance
WALL = em.Box(size=(em.inf,) * 3)
CUT = em.SubpixelSpec(pec=em.PECConformal(), lossy_metal=em.SurfaceImpedance(timestep_reduction=0.3))


def _metal(f0: float, rs: float = RS):
    """A metal with the surface resistance ``rs`` at ``f0``; 0 for a perfect conductor."""
    if not rs:
        return em.PECMedium()
    return em.LossyMetalMedium(conductivity=math.pi * f0 * MU0 / rs ** 2 * 1e-6,
                               frequency_range=(0.8 * f0, 1.2 * f0))


def _simulation(shapes: list, f0: float, cell: float, size: tuple, dipole: tuple, probe: tuple, pol: str,
                periods: float = 64.0, band: bool = False, **more) -> em.Simulation:
    """``shapes`` as ``(geometry, medium)`` in closed walls, a pulse at ``dipole``, the field at ``probe``."""
    attrs = {CONFORMAL: True, **({BAND: [0.8 * f0, 1.2 * f0]} if band else {})}
    return em.Simulation(**{**dict(
        size=size, run_time=periods / f0, shutoff=0.0,
        structures=[em.Structure(geometry=g, medium=m) for g, m in shapes],
        sources=[em.PointDipole(center=dipole, polarization=pol,
                                source_time=em.GaussianPulse(freq0=f0, fwidth=0.1 * f0))],
        monitors=[em.FieldTimeMonitor(center=probe, size=(0, 0, 0), fields=[pol], name="probe", interval=1)],
        grid_spec=em.GridSpec.uniform(dl=cell), subpixel=CUT, attrs={ATTRS_KEY: attrs},
        boundary_spec=em.BoundarySpec.all_sides(em.PECBoundary())), **more})


def _resonance(sim: em.Simulation, f0: float) -> tuple[float, float]:
    """Frequency and quality factor of the resonance nearest to ``f0``."""
    sc = build.from_simulation(sim)
    samples = np.asarray(cpu_solver.run(sc, use_shutoff=False, verbose=False).time_samples["probe"])
    field = np.moveaxis(samples, 1, 0).reshape(samples.shape[1], -1).sum(axis=1)
    time = sc.dt * np.arange(field.size)
    late = time > 8.0 / f0                                       # the pulse is over
    found = resonance.find(time[late], field[late], (0.88 * f0, 1.12 * f0), weakest=1e-2)
    i = int(np.argmin(np.abs(found.freq - f0)))
    return float(found.freq[i]), float(found.q[i])


def _cylinder(n: int, rs: float = RS, band: bool = False) -> tuple:
    """The TM010 mode of a cylindrical cavity as long as it is wide, ``n`` cells across."""
    cell, length = 2 * RADIUS / n, 2 * RADIUS
    f0 = 2.404825557695773 * C0 / (2 * math.pi * RADIUS * 1e-6)
    q = ETA0 * 2.404825557695773 / (2 * RS * (1 + RADIUS / length))
    at = (0.13 * cell, 0.37 * cell, 0)
    hole = em.Cylinder(center=at, axis=2, radius=RADIUS, length=length)
    sim = _simulation([(WALL, _metal(f0, rs)), (hole, em.Medium())], f0, cell, (length + 6 * cell,) * 3,
                      (0.15 * RADIUS, 0.1 * RADIUS, 0), (-0.2 * RADIUS, 0.15 * RADIUS, 0), "Ez", band=band)
    return sim, f0, q


def _sphere(n: int) -> tuple:
    """The lowest mode of a spherical cavity: ``Q = w mu0 int H^2 dV / (Rs oint H^2 dA)`` with H the
    spherical Bessel function of the first order."""
    cell, ka = 2 * RADIUS / n, 2.743707269992265
    f0 = ka * C0 / (2 * math.pi * RADIUS * 1e-6)
    x = (np.arange(20_000) + 0.5) * ka / 20_000
    h = np.sin(x) / x - np.cos(x)                                # x j1(x)
    q = ETA0 / RS * float(np.sum(h ** 2)) * ka / 20_000 / (math.sin(ka) / ka - math.cos(ka)) ** 2
    at = (0.13 * cell, 0.37 * cell, 0.21 * cell)
    sim = _simulation([(WALL, _metal(f0)), (em.Sphere(center=at, radius=RADIUS), em.Medium())], f0, cell,
                      (2 * RADIUS + 6 * cell,) * 3, (0.15 * RADIUS, 0.1 * RADIUS, 0),
                      (-0.2 * RADIUS, 0.15 * RADIUS, 0), "Ez")
    return sim, f0, q


def _coax(n: int, band: bool = False) -> tuple:
    """A section of a coaxial air line, half a wave long between two walls of the domain without loss:
    ``Q = beta / (2 alpha)``."""
    cell, length, inner = 2 * RADIUS / n, 2 * RADIUS, RADIUS / 2.3
    f0 = C0 / (2 * length * 1e-6)
    q = math.pi / length * ETA0 * math.log(2.3) / (RS * (1 / inner + 1 / RADIUS))
    at, metal = (0.13 * cell, 0.37 * cell, 0), _metal(f0)
    tube = [em.Cylinder(center=at, axis=2, radius=r, length=em.inf) for r in (RADIUS, inner)]
    sim = _simulation([(WALL, metal), (tube[0], em.Medium()), (tube[1], metal)], f0, cell,
                      (2 * RADIUS + 6 * cell,) * 2 + (length,), (0.7 * RADIUS, 0, 0.1 * length),
                      (-0.7 * RADIUS, 0, -0.1 * length), "Ex", band=band)
    return sim, f0, q


# ------------------------------------------------------------ 1. the table measures the wall

def _whole(sc, comp: int) -> np.ndarray:
    """The magnetic conductivity over the whole face of every H along ``comp`` in ohm/m, as an array."""
    loss, out = sc.surface_loss, np.zeros(int(np.prod(sc.shape)))
    mine = loss.comp == comp
    out[loss.cell[mine]] = (loss.sigma * loss.part)[mine]
    return out.reshape(sc.shape)


def _ends(hollow: bool) -> tuple:
    """A tube with a flat end on a grid plane, hollow in metal or a rod in air: the scene, the layer
    of cells in front of the end, the size of a cell in metres and the distances of the nodes."""
    n = 24
    cell, f0 = 2 * RADIUS / n, 2e10
    at, metal = (0.13 * cell, 0.37 * cell, 6 * RADIUS), _metal(f0)
    tube = em.Cylinder(center=at, axis=2, radius=RADIUS, length=12 * RADIUS)        # its end is at z = 0
    shapes = [(WALL, metal), (tube, em.Medium())] if hollow else [(tube, metal)]
    inside = (0, 0, 2 * cell if hollow else -3 * cell)
    sim = _simulation(shapes, f0, cell, ((n + 6) * cell, (n + 6) * cell, 12 * cell), inside, inside, "Ez")
    sc = build.from_simulation(sim)
    nodes = [1e-6 * (np.asarray(getattr(sim.grid.boundaries, a)) - c) for a, c in zip("xy", at)]
    return sc, (6 if hollow else 5), 1e-6 * cell, nodes


@pytest.mark.parametrize("hollow", (True, False), ids=("inner corner", "outer corner"))
def test_the_flat_end_of_a_round_wall_has_its_area(hollow):
    sc, layer, d, (x, y) = _ends(hollow)
    hx = _whole(sc, 0) * d * d / RS                              # lengths along y, per node of x
    end = hx[:, :, layer] - (hx[:, :, layer + 1] if hollow else 0.0)
    chord = 2 * np.sqrt(np.clip((1e-6 * RADIUS) ** 2 - x[:-1] ** 2, 0, None))
    np.testing.assert_allclose(end.sum(axis=1), chord, atol=2e-3 * d)
    # in the middle of the end, a wall on a grid plane: Rs / d
    middle = _whole(sc, 0)[15, 15, layer], _whole(sc, 1)[15, 15, layer]
    np.testing.assert_allclose(middle, RS / d, rtol=1e-5)


def test_a_round_wall_has_its_area():
    sc, layer, d, (x, y) = _ends(True)
    r, around = 1e-6 * RADIUS, 2e-6 * math.pi * RADIUS
    lengths = [_whole(sc, c)[:, :, layer + 2] * d * d / RS for c in range(3)]
    # an H along the axis is the same everywhere on the wall
    assert lengths[2].sum() == pytest.approx(around, rel=3e-3)
    # an H around the axis is (-y, x) / r there
    for c, at in ((0, x), (1, y)):
        across = lengths[c].sum(axis=1 - c) * (1 - np.clip(at[:-1] / r, -1, 1) ** 2)
        assert across.sum() == pytest.approx(0.5 * around, rel=0.01)


@pytest.mark.parametrize("cells", (5.0, 10.0, 10.01))
def test_a_rod_that_touches_the_lines_of_the_grid(cells):
    """A rod centred on a node with a whole number of cells for its radius touches grid lines and passes
    through nodes. With the H of a current along it, ``1 / (2 pi r)``, it loses ``Rs / (2 pi R)`` per
    length."""
    cell, f0 = 1000.0, 2e10
    size = (2 * round(cells) + 8) * cell
    rod = em.Cylinder(center=(0, 0, 0), axis=2, radius=cells * cell, length=em.inf)
    off = (0.5 * size - cell, 0, 0)
    sim = _simulation([(rod, _metal(f0))], f0, cell, (size, size, 4 * cell), off, off, "Ez")
    sc = build.from_simulation(sim)
    half = sc.shape[0] // 2
    node = np.arange(sc.shape[0]) - half                          # in cells
    x, y = np.meshgrid(node, node + 0.5, indexing="ij")           # where Hx is; Hy is at (y, x)
    h2 = (y / (x ** 2 + y ** 2)) ** 2 / (2 * math.pi) ** 2
    loss = 1e-6 * cell * sum((_whole(sc, c)[:, :, 2] * h).sum() for c, h in ((0, h2), (1, h2.T)))
    assert loss == pytest.approx(RS / (2 * math.pi * cells), rel=0.02)


# ------------------------------------------------------------ 2. closed forms

@pytest.mark.parametrize("model, off_f, off_q",
                         ((_cylinder, 1.5e-3, 5e-3), (_sphere, 1.5e-3, 0.01), (_coax, 1.5e-3, 0.015)))
def test_frequency_and_quality_factor(model, off_f, off_q):
    sim, f0, exact = model(24)
    f, q = _resonance(sim, f0)
    assert f == pytest.approx(f0 * (1 - 0.5 / exact), rel=off_f)
    assert q == pytest.approx(exact, rel=off_q)


@pytest.mark.parametrize("model", (_cylinder, _coax))
def test_over_a_band_it_is_the_same_at_its_middle(model):
    one, over = (_resonance(*model(12, band=band)[:2]) for band in (False, True))
    assert over[0] == pytest.approx(one[0], rel=2e-4)
    assert over[1] == pytest.approx(one[1], rel=0.01)


def test_the_wall_has_a_reactance():
    sim, f0, q = _cylinder(12)
    with_loss, perfect = _resonance(sim, f0)[0], _resonance(_cylinder(12, rs=0.05)[0], f0)[0]
    # a tenth of the resistance has a tenth of the shift
    assert with_loss / perfect - 1 == pytest.approx(-0.9 * 0.5 / q, rel=0.05)


def _rods(f0: float, metal, cell: float = 1e3) -> em.Simulation:
    """Two round rods in a tube with one cell between their flat ends. Each passes 2e-3 cells inside a
    grid node, so the cut edges on its end are all but covered."""
    ends = [em.Cylinder(center=(0, 0, s * 10.5 * cell), axis=2, radius=2.998 * cell, length=20 * cell) for s in (-1, 1)]
    tube = em.Cylinder(axis=2, radius=6.7 * cell, length=em.inf)
    return _simulation([(WALL, metal), (tube, em.Medium()), *((end, metal) for end in ends)], f0, cell,
                       (18 * cell, 18 * cell, 21 * cell), (4.5 * cell, 0, 4 * cell), (-4.5 * cell, 0, -4 * cell),
                       "Ex", periods=160.0)


def test_a_gap_of_one_cell_between_round_rods():
    """The faces across the gap at its rim are open, for the two ends lie on grid lines. They used to count as
    covered like the edges on the ends, which for a metal with a loss made the gap a capacitor some hundred
    times too large. Without a loss the two rods resonate at 3.874 GHz as a staircase."""
    f0, found = 3.87e9, {}
    for name, metal in (("perfect", em.PECMedium()), ("lossy", _metal(f0, 0.05))):
        sim = _rods(f0, metal)
        table = build.from_simulation(sim).conformal
        i, j, k = np.unravel_index(table.face_cell, (18, 18, 21))
        rod = np.hypot(i - 8.5, j - 8.5) < 5
        assert np.any(rod & (k == 9) & (table.face_comp != 2))
        assert not np.any(rod & (k == 10) & (table.face_comp != 2))
        found[name], q = _resonance(sim, f0)
        assert q < 0 or q > 500
    assert found["perfect"] == pytest.approx(3.874e9, rel=5e-3)
    assert found["lossy"] == pytest.approx(found["perfect"], rel=6e-3)


# ------------------------------------------------------------ 3. everything around it

def test_conductors_on_the_grid_keep_their_table():
    cell, f0 = 500.0, 2e10
    shapes = [(WALL, _metal(f0)), (em.Box(size=(5e3, 6e3, 7e3)), em.Medium())]
    size = ((20 * cell, 20 * cell, 20 * cell), (0, 0, 0), (1e3, 0, 0), "Ez")
    cut = build.from_simulation(_simulation(shapes, f0, cell, *size))
    plain = build.from_simulation(_simulation(shapes, f0, cell, *size, attrs={}))
    assert cut.conformal is None and cut.surface_loss.part.size == 0
    for name in ("comp", "cell", "sigma"):
        np.testing.assert_array_equal(getattr(cut.surface_loss, name), getattr(plain.surface_loss, name))


@pytest.mark.parametrize("order", [1, -1])
def test_a_via_under_its_pad(order):
    """A sheet that lies on a round via covers its rim: no edge of the grid in the sheet leaves the via for
    the air, whether the via has a loss or not, and whichever of the two is listed first."""
    step, f0 = 100.0, 10e9
    pad = em.Box(center=(0, 0, 500), size=(1200, 1200, 0))
    via = em.Cylinder(center=(13, 21, 0), radius=310, length=1000, axis=2)

    def cut(metal) -> set:
        conf = build.from_simulation(_simulation(
            [(via, metal), (pad, em.PECMedium())][::order], f0, step, (2000, 2000, 1600), (600, 0, 0),
            (0, 600, 0), "Ez", periods=1)).conformal
        return set(zip(conf.edge_comp.tolist(), conf.edge_cell.tolist()))

    perfect, lossy = cut(em.PECMedium()), cut(_metal(f0))
    assert perfect and lossy == perfect


def test_a_rod_across_a_periodic_side():
    cell, f0 = 1e3, 2e10
    tables = []
    for shift in (0, 8):
        centres = [((0.13 + shift - 16 * k) * cell, 0.37 * cell, 0) for k in (0, 1)]
        rods = [(em.Cylinder(center=at, axis=2, radius=4.2 * cell, length=em.inf), _metal(f0))
                for at in centres]
        sim = _simulation(rods, f0, cell, (16 * cell, 16 * cell, 0), (0, 7 * cell, 0), (0, 7 * cell, 0), "Ez",
                          boundary_spec=em.BoundarySpec.all_sides(em.Periodic()))
        sc = build.from_simulation(sim)
        tables.append([np.roll(_whole(sc, c), -shift, axis=0) for c in range(3)])
    assert np.count_nonzero(tables[0][2]) > 20
    np.testing.assert_allclose(*tables, rtol=1e-6, atol=1e-3)


@pytest.mark.parametrize("rs", (0.0, 20.0), ids=("perfect", "lossy"))
def test_a_phase_between_periods(rs):
    """A period with a phase of half a turn, and two periods whose sources have opposite signs: the same
    field. The rod lies across the periodic side."""
    cell, f0, n = 1e3, 2e10, 12
    period, probe = n * cell, (-3.5 * cell, -2.0 * cell, 0)

    def signal(cells: int, along_x) -> np.ndarray:
        middle = 0.5 * (cells - 1) * period
        centres = [((0.5 * n + 0.13 + n * k) * cell, 0.37 * cell, 0) for k in range(-1, cells)]
        rods = [(em.Cylinder(center=at, axis=2, radius=3.2 * cell, length=em.inf), _metal(f0, rs))
                for at in centres]
        pulses = [em.PointDipole(center=(k * period, 4 * cell, 0), polarization="Ez",
                                 source_time=em.GaussianPulse(freq0=f0, fwidth=0.3 * f0, phase=math.pi * k))
                  for k in range(cells)]
        sim = _simulation(rods, f0, cell, (cells * period, n * cell, 0), (0, 0, 0), probe, "Ez", periods=12,
                          center=(middle, 0, 0), sources=pulses,
                          boundary_spec=em.BoundarySpec(x=along_x, y=em.Boundary.pec(),
                                                        z=em.Boundary.periodic()))
        sc = build.from_simulation(sim)
        assert sc.conformal.n_face
        samples = cpu_solver.run(sc, use_shutoff=False, verbose=False).time_samples["probe"]
        return np.asarray(samples).sum(axis=(0, 2))

    one, two = signal(1, em.Boundary.bloch(0.5)), signal(2, em.Boundary.periodic())
    assert np.abs(two).max() > 0
    np.testing.assert_allclose(one.real, two.real, atol=2e-4 * np.abs(two).max())


def test_a_description_asks_for_it():
    description = {
        "unit": "mm", "frequency": {"min": 9, "max": 11, "unit": "GHz", "points": 3},
        "objects": [{"name": "block", "shape": "box", "center": [0, 0, 0], "size": [40, 40, 40],
                     "material": {"conductivity": 1e5}},
                    {"name": "hole", "shape": "cylinder", "center": [0, 0, 0], "radius": 11.5, "length": 10,
                     "axis": "z", "material": "air"}],
        "sources": [{"type": "dipole", "center": [0, 0, 0], "polarization": "z"}],
        "domain": {"center": [0, 0, 0], "size": [30, 30, 16]}, "boundaries": dict.fromkeys("xyz", "pec"),
        "mesh": {"cells_per_wavelength": 15, "conformal": True}}
    sc = build.from_simulation(sp.build(description).sim)
    assert sc.conformal.n_face and sc.surface_loss.part.size
    description["mesh"]["conformal"] = False
    sc = build.from_simulation(sp.build(description).sim)
    assert sc.conformal is None and not sc.surface_loss.part.size


def test_a_saved_scene_comes_back_with_its_parts(tmp_path):
    sc = build.from_simulation(_cylinder(12)[0])
    back = serialize.load(serialize.save(sc, tmp_path / "s.npz"))
    np.testing.assert_array_equal(back.surface_loss.part, sc.surface_loss.part)
    assert back.surface_loss.after_curl(sc.dt)


@pytest.mark.parametrize("band", (False, True), ids=("one frequency", "band"))
def test_same_answer_as_the_gpu_solver(band):
    pytest.importorskip("cupy")
    from openem import solver
    from openem.device import Kernels
    sc = build.from_simulation(_cylinder(12, band=band)[0])
    how = {"num_steps": 600, "use_shutoff": False, "verbose": False, "return_fields": True}
    gpu, cpu = solver.run(sc, kernels=Kernels(), **how), cpu_solver.run(sc, **how)
    # Ex, Ey and Hz of this mode are next to nothing, so a difference is set beside the whole field
    for field in "EH":
        one, other = ([np.asarray(run.fields[field + axis]) for axis in "xyz"] for run in (gpu, cpu))
        size = max(np.linalg.norm(a) for a in one)
        assert size > 0
        for axis, a, b in zip("xyz", one, other):
            assert np.linalg.norm(a - b) < 1e-5 * size, field + axis
