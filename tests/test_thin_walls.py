# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Walls of a conductor that are thin and lie across the grid: from which thickness on they are tight, in
steps and with the conformal treatment, and who is told that one is not (:func:`openem.scene.thin.walls`).

The reference is exact: behind a wall that closes off a part of a closed box there is no field."""
import math

import numpy as np
import pytest

from openem import cpu_solver, em, resonance, spec
from openem.scene import build, conformal, thin

CELL, N = 100.0, 20                                          # um, and so many cells across the box
C0 = 299_792_458.0
NORMALS = {"30 degrees": (0.5, 0.0, math.sqrt(0.75)), "45 degrees": (1.02, 0.0, 1.0),
           "three ways": (2.0, 1.0, 3.0)}


def _wall(normal, thick: float, at: float = 0.31, half: float = 60.0) -> em.TriangleMesh:
    """A plate ``thick`` cells thick, its middle ``at`` cells from the centre of the box."""
    n = np.array(normal, dtype=float) / np.linalg.norm(normal)
    u = np.cross(n, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    corners = [at * n + half * (a * u + b * v) + s * thick / 2 * n
               for s in (-1, 1) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
             (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    p = np.array(corners)
    if np.dot(np.cross(p[2] - p[0], p[1] - p[0]), n) > 0:            # the faces look outwards
        faces = [f[::-1] for f in faces]
    return em.TriangleMesh.from_vertices_faces(CELL * p, np.array(faces))


def _box(*structures, cut: bool = False, **more) -> em.Simulation:
    return em.Simulation(**{**dict(
        size=(N * CELL,) * 3, grid_spec=em.GridSpec.uniform(dl=CELL), run_time=3e-11, shutoff=0.0,
        structures=[em.Structure(geometry=g, medium=m) for g, m in structures],
        boundary_spec=em.BoundarySpec.all_sides(em.PECBoundary()),
        attrs={"openem": {"conformal": True}} if cut else {}), **more})


PEC, AIR = em.PECMedium(), em.Medium()


def _behind(normal, thick: float, cut: bool, at: float = 0.31) -> float:
    """The energy of E behind the wall over that in front of it, without the cells at the wall."""
    n = np.array(normal) / np.linalg.norm(normal)
    sim = _box((_wall(normal, thick, at), PEC), cut=cut, sources=[em.PointDipole(
        center=tuple(-5 * CELL * n), polarization=p, source_time=em.GaussianPulse(freq0=3e11, fwidth=1.5e11))
        for p in ("Ex", "Ey", "Ez")], monitors=[em.FieldTimeMonitor(
            center=(0, 0, 0), size=(em.inf,) * 3, fields=["Ex", "Ey", "Ez"], name="all", interval=40)])
    samples = cpu_solver.run(build.from_simulation(sim), use_shutoff=False, verbose=False).time_samples["all"]
    energy = (np.asarray(samples, dtype=float) ** 2).sum(axis=1)                       # (3, N, N, N)
    there = np.zeros(2)
    for axis in range(3):
        places = np.meshgrid(*(np.arange(N) - N / 2 + 0.5 * (d == axis) for d in range(3)), indexing="ij")
        off = sum(x * y for x, y in zip(n, places)) - at
        there += [energy[axis][off < -thick / 2 - 1].sum(), energy[axis][off > thick / 2 + 1].sum()]
    return there[1] / there[0]


@pytest.mark.parametrize("cut", (False, True), ids=("steps", "conformal"))
@pytest.mark.parametrize("normal", NORMALS.values(), ids=NORMALS)
def test_a_wall_is_tight_from_its_largest_component_on(normal, cut):
    """Two edges of a face of the grid are, by their middles, at most the largest of |nx|, |ny|, |nz| apart
    across the wall, so a wall of that thickness has no face with a free edge on either side. Before the
    parts of a face behind a wall were closed, the conformal treatment let a part of 0.01 to 0.3 through."""
    need = np.max(np.abs(normal)) / np.linalg.norm(normal)
    for thick in (1.01 * need, 1.3 * need):
        assert _behind(normal, thick, cut) == 0.0
        assert thin.walls(_box((_wall(normal, thick), PEC), cut=cut)) == []
    thick = 0.6 * need
    assert _behind(normal, thick, cut) > 1e-3
    found, = thin.walls(_box((_wall(normal, thick), PEC), cut=cut))
    assert found.index == 0 and found.cells == pytest.approx(thick, rel=0.03)
    assert found.need == pytest.approx(need, rel=0.03)
    assert found.thickness == pytest.approx(CELL * thick, rel=0.03)
    assert found.step == pytest.approx(CELL * thick / need, rel=0.03)


def test_a_wall_that_two_bodies_make():
    """What is left of a body when another one is cut out of it, and between two that are cut out."""
    tube = (em.Cylinder(axis=1, radius=8 * CELL, length=em.inf), PEC)
    for left, told in ((0.5, True), (1.2, False)):
        found = thin.walls(_box(tube, (em.Cylinder(axis=1, radius=(8 - left) * CELL, length=em.inf), AIR)))
        assert [w.index for w in found] == [0] * told
        assert not told or found[0].cells == pytest.approx(left, rel=0.05)

    def between(low: float, high: float):
        """Of a block, what is left at low < x + z < high, in cells."""
        holes = [em.PolySlab(axis=1, slab_bounds=(-7 * CELL, 7 * CELL),
                             vertices=[(u * CELL, v * CELL) for u, v in ((c, c), (at - c, c), (c, at - c))])
                 for c, at in ((-8, low), (8, high))]
        return thin.walls(_box((em.Box(size=(18 * CELL,) * 3), PEC), *((h, AIR) for h in holes), cut=True))

    assert between(-0.7, 0.7) == []                          # 1.4 / sqrt(2) cells, and 0.71 are needed
    found, = between(-0.45, 0.25)                            # no edge has its middle there, but at halves
    assert found.index == 0 and found.cells == pytest.approx(0.7 / math.sqrt(2), rel=0.05)
    assert between(-0.7, 0.0) == []                          # as thin, and every edge at -0.5 is in it


@pytest.mark.parametrize("cut", (False, True), ids=("steps", "conformal"))
@pytest.mark.parametrize("cells", (0.5, 1.0, 2.0))
def test_a_shallow_cup(cells, cut):
    """A cup of sheet metal, 6 cells of 100 um across and 2 high, on that grid, a coarser and a finer one.
    What a wall is does not depend on the grid: on the coarse one the cup is a single cell high."""
    def cup(thick):
        return ((em.Cylinder(axis=2, radius=3 * CELL, length=2 * CELL), PEC),
                (em.Cylinder(axis=2, center=(0, 0, thick), radius=3 * CELL - thick, length=2 * CELL), AIR))

    grid = em.GridSpec.uniform(dl=CELL / cells)
    found, = thin.walls(_box(*cup(0.3 * CELL), cut=cut, grid_spec=grid))
    assert found.index == 0 and found.thickness == pytest.approx(0.3 * CELL, rel=0.1)
    assert found.cells == pytest.approx(0.3 * cells, rel=0.1) and 0.9 < found.need <= 1
    assert thin.walls(_box(*cup(1.05 * CELL / cells), cut=cut, grid_spec=grid)) == []


def _slab(points, low, high, axis=1):
    return em.PolySlab(axis=axis, slab_bounds=(low * CELL, high * CELL),
                       vertices=[(u * CELL, v * CELL) for u, v in points])


QUIET = {
    "a straight wall on grid lines": em.Box(size=(em.inf, em.inf, 0.1 * CELL)),
    "a sheet": em.Box(size=(9 * CELL, 9 * CELL, 0)),
    "a turned strip of a foil": _slab([(-8, -6), (7, 2), (6, 4), (-9, -4)], 0, 0.05, axis=2),
    "a wedge of 15 degrees": _slab([(-8, -1.3), (8, -1.3), (8, 2.99)], -7, 7),
    "a wedge of 7 degrees": _slab([(-8, -1.3), (8, -1.3), (8, 0.67)], -7, 7),
    "a wedge of 45 degrees": _slab([(-8, -7.3), (8, -7.3), (8, 8.7)], -7, 7),
    "two triangles that touch": em.GeometryGroup(geometries=(
        _slab([(0, 0), (4, 7), (-4, 7)], -2, 2), _slab([(0, -7), (4, 0), (-4, 0)], -2, 2))),
    "a ball": em.Sphere(radius=6.3 * CELL),
    "a wire": em.Cylinder(axis=1, radius=0.8 * CELL, length=16 * CELL),
}


@pytest.mark.parametrize("cut", (False, True), ids=("steps", "conformal"))
@pytest.mark.parametrize("shape", QUIET.values(), ids=QUIET)
def test_no_false_alarm(shape, cut):
    assert thin.walls(_box((shape, PEC), cut=cut)) == []


def test_which_media_need_it():
    """A metal with a surface resistance is a wall like a perfect conductor. One that is solved inside is
    spread over the cells beside it and lets nothing through, and a dielectric is no wall."""
    wall = _wall((1, 0, 2), 0.4)
    metal = em.LossyMetalMedium(conductivity=58.0, frequency_range=(1e11, 5e11))
    assert len(thin.walls(_box((wall, metal)))) == 1
    assert thin.walls(_box((wall, em.Medium(conductivity=58.0)))) == []
    assert thin.walls(_box((wall, em.Medium(permittivity=4)))) == []
    # a perfect one on a thick one that is solved inside is closed by it
    behind = _wall((1, 0, 2), 4.0, at=-1.5)
    assert thin.walls(_box((behind, em.Medium(conductivity=58.0)), (wall, PEC))) == []


def test_what_is_no_wall_stays_open():
    """A face with two opposite corners in conductors is the same for a wall from one to the other, for a gap
    between two bodies that the other two corners look through, and for the side of a thick wire that a plane
    of the grid cuts off: only at the wall are edges closed."""
    def faces(*structures):
        windows = conformal.Cut(_box(*structures, cut=True)).windows
        return [sum(int(x.sum()) for w in windows for x in getattr(w, kind)) for kind in ("wall", "closed")]

    apart = 3 / math.sqrt(2)                                 # of the axes, so that the gap is 0.6 cells wide
    rods = [(em.Cylinder(axis=1, center=(s * apart / 2 * CELL, 0, s * apart / 2 * CELL), radius=1.2 * CELL,
                         length=em.inf), PEC) for s in (-1, 1)]
    assert conformal.Cut(_box(*rods, cut=True)).n_cut > 0 and faces(*rods) == [0, 0]
    crossed, closed = faces((_wall((1, 0, 1), 0.9, at=0.05), PEC))   # one node of every face in it, or two
    assert crossed > 0 and closed == 2 * crossed
    # the planes at y = 3 cells cut a strip of 0.69 cells off a wire whose radius is 3.02
    wire = em.Cylinder(axis=2, radius=3.02 * CELL, length=8 * CELL).rotated(math.pi / 4, 1)
    crossed, closed = faces((wire, PEC))
    assert crossed > 0 and closed == 0


@pytest.mark.parametrize("lossy", (False, True), ids=("perfect", "lossy"))
@pytest.mark.parametrize("degrees", (45.0, 20.0))
def test_the_field_in_a_tube_with_a_thin_wall(degrees, lossy):
    """The mode TE11 of a square tube with walls of 1.05 cells, turned on the grid, in an empty box of metal:
    its resonance is that of a tube in solid metal (tests/test_corners.py), for which the conformal
    treatment is good to 0.4 %, and the reactance of the lossy wall adds 1 / (2 Q), 0.05 %. A part of a face
    that is closed is less than half a cell, and a wall moved by a quarter of a cell on either side moves the
    resonance of 24 cells by 2 %: the limit of 0.5 % says that the wall is where it was."""
    n, side = 24, 20e3
    cell, angle = side / n, math.radians(degrees)
    f0 = C0 / (math.sqrt(2.0) * side * 1e-6)
    metal = em.LossyMetalMedium(conductivity=1.0, frequency_range=(0.8 * f0, 1.2 * f0)) if lossy else PEC
    turn = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    dipole, probe = ((*(turn @ at * side + 0.5 * cell), 0.0) for at in ((-0.3, -0.28), (0.33, 0.31)))
    square = [em.Box(size=(w, w, 10 * side)).rotated(angle, 2).translated(0.5 * cell, 0.5 * cell, 0.0)
              for w in (side + 2.1 * cell, side)]
    sim = em.Simulation(
        size=(44 * cell, 44 * cell, 0), run_time=64.0 / f0, shutoff=0.0,
        structures=[em.Structure(geometry=g, medium=m) for g, m in zip(square, (metal, AIR))],
        sources=[em.PointDipole(center=dipole, polarization="Hz",
                                source_time=em.GaussianPulse(freq0=f0, fwidth=0.1 * f0))],
        monitors=[em.FieldTimeMonitor(center=probe, size=(0, 0, 0), fields=["Hz"], name="probe", interval=1)],
        grid_spec=em.GridSpec.uniform(dl=cell),
        boundary_spec=em.BoundarySpec(x=em.Boundary.pec(), y=em.Boundary.pec(), z=em.Boundary.periodic()),
        subpixel=em.SubpixelSpec(pec=em.PECConformal(),
                                 lossy_metal=em.SurfaceImpedance(timestep_reduction=0.3)),
        attrs={"openem": {"conformal": True}})
    sc = build.from_simulation(sim)
    samples = np.asarray(cpu_solver.run(sc, use_shutoff=False, verbose=False).time_samples["probe"])
    field = np.moveaxis(samples, 1, 0).reshape(samples.shape[1], -1).sum(axis=1)
    late = (time := sc.dt * np.arange(field.size)) > 8.0 / f0
    found = resonance.find(time[late], field[late], (0.88 * f0, 1.12 * f0), weakest=1e-2)
    ringing = found.freq[~(np.abs(found.q) < 50)]                     # what is not the rest of the pulse
    assert len(ringing) == 1 and abs(ringing[0] / f0 - 1.0) < 5e-3    # and nothing of the box outside


def test_the_builder_names_the_wall_and_the_cells():
    """The warning says which body it is, and with the setting it names it is gone."""
    def tube(**mesh):
        return spec.build({
            "title": "tube", "unit": "mm", "frequency": {"min": 2, "max": 4, "unit": "GHz", "points": 3},
            "objects": [
                {"name": name, "shape": "cylinder", "axis": "z", "center": [0, 0, 0], "radius": r,
                 "length": 30, "material": m} for name, r, m in (("shield", 20, "pec"), ("bore", 19, "air"))],
            "ports": [{"name": "in", "center": [0, 0, 20], "size": [0, 0, 4], "voltage_axis": "z"}],
            "domain": {"center": [0, 0, 0], "size": [60, 60, 60]},
            "mesh": {"cells_per_wavelength": 20, **mesh}})

    said, = [w for w in tube(max_step={"shield": [2, 2, 2]}).warnings if "openings on the grid" in w]
    assert said.startswith("shield: its wall is 1 mm thick") and '"max_step": {"shield": [' in said
    step = float(said.split('"max_step": {"shield": [')[1].split(",")[0])
    assert 1.0 <= step < 1.5                                          # one cell of 1 mm is always enough
    assert not [w for w in tube(max_step={"shield": [step] * 3}).warnings if "openings on the grid" in w]
