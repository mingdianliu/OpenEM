# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""openem.fem on the objects of a simulation: meshes, ports, plane waves, monitors and resonances.

The mesh needs Gmsh; the tests that make one are skipped without it.
"""

import math
from dataclasses import replace

import numpy as np
import pytest
from fem_exact import full_box, grating, sphere
from fem_exact import missed as _missed

from openem import em, fem
from openem.fem import mesh, solve
from openem.ports import LumpedPort
from openem.waveports import WavePort

AIR, BOARD = em.Medium(), em.Medium(permittivity=3.0, conductivity=2e-6)
COPPER = em.LossyMetalMedium(conductivity=58, frequency_range=(1e9, 2e10))
PEC_WALLS = em.BoundarySpec.all_sides(em.PECBoundary())


def _sim(size, structures=(), **more):
    more.setdefault("grid_spec", em.GridSpec.uniform(dl=max(size) / 20))
    return em.Simulation(size=size, structures=structures, run_time=1e-12, **more)


def _gmsh():
    try:
        return mesh.library()
    except ImportError as err:
        pytest.skip(str(err))


def _volumes(nodes, tets):
    p = nodes[tets[:, :4]]
    return np.abs(np.linalg.det(p[:, 1:] - p[:, :1])) / 6


# --- without Gmsh --------------------------------------------------------------------------------

def _stack():
    """Two layers of a cube of 2 x 2 x 2 cells, each cell cut into six tetrahedra."""
    n = np.arange(27).reshape(3, 3, 3)
    nodes = np.stack(np.meshgrid(*[np.arange(3.0)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    tets = []
    for i, j, k in np.ndindex(2, 2, 2):
        for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
            at, corner = [i, j, k], [n[i, j, k]]
            for axis in order:
                at[axis] += 1
                corner.append(n[tuple(at)])
            tets.append(corner)
    tets = np.array(tets)
    middle = []                                          # the faces at z = 1
    for t in tets:
        on = [v for v in t if nodes[v, 2] == 1.0]
        if len(on) == 3:
            middle.append(tuple(sorted(on)))
    return nodes, tets, np.array(sorted(set(middle)))


def test_a_mesh_opens_along_a_sheet_and_stays_closed_at_its_rim():
    nodes, tets, middle = _stack()
    part = nodes[middle].mean(axis=1)[:, 0] < 1          # the half x < 1 of the plane z = 1
    new, moved, faces, source = mesh.open_along(nodes, tets, middle, part)
    # nine nodes lie on the plane, six of them on the sheet; the three at its rim x = 1 stay one
    assert len(new) == len(nodes) + 3
    assert np.allclose(new[len(nodes):, [0, 2]], [0.0, 1.0])
    assert np.allclose(new[moved], nodes[tets])          # no element moved
    assert len(faces) == len(middle) + part.sum()        # the sheet has two sides now
    assert np.allclose(np.sort(new[faces], axis=1), np.sort(nodes[middle[source]], axis=1))
    first, second = faces[:len(middle)][part], faces[len(middle):]
    inner = new[first][..., 0] < 0.5
    assert np.all((first != second) == inner)
    above = nodes[tets].mean(axis=1)[:, 2] > 1
    left = np.nonzero((new[:, 0] == 0) & (new[:, 2] == 1))[0]
    assert not set(moved[above].ravel()) & set(moved[~above].ravel()) & set(left)


def test_a_sheet_over_the_whole_section_parts_the_mesh():
    nodes, tets, middle = _stack()
    new, moved, faces, _ = mesh.open_along(nodes, tets, middle, np.ones(len(middle), dtype=bool))
    above = nodes[tets].mean(axis=1)[:, 2] > 1
    assert len(new) == len(nodes) + 9 and len(faces) == 2 * len(middle)
    assert not set(moved[above].ravel()) & set(moved[~above].ravel())


def test_points_below_a_plane_of_symmetry_are_mirrored():
    sim = _sim((4, 4, 4), symmetry=(1, -1, 0))
    samples = solve._Samples(sim)
    at, shape = samples.grid(np.array([-1.0, 1.0]), np.array([-1.0, 1.0]), np.array([-0.5]))
    points, signs = samples.folded()
    assert shape == (2, 2, 1) and np.array_equal(points, [[1, 1, -0.5]] * 4)
    # even along x: Ey, Ez and Hx stay; odd along y: Ey, Hx and Hz stay
    x, y = np.array([-1, 1, 1, 1, -1, -1]), np.array([-1, 1, -1, 1, -1, 1])
    assert np.array_equal(signs[at], [x * y, x, y, np.ones(6)])


def test_what_is_refused_says_what_to_do():
    mode = em.Boundary(minus=em.PML(), plus=em.ModeABCBoundary(plane=em.Box(size=(1, 1, 0))))
    with pytest.raises(NotImplementedError, match="takes absorbing and periodic sides"):
        mesh.Frame(_sim((1, 1, 1), boundary_spec=em.BoundarySpec(z=mode)), 1.0)
    with pytest.raises(NotImplementedError, match="no extent along z and a symmetry there"):
        mesh.Frame(_sim((1, 1, 0), symmetry=(0, 0, 1)), 1.0)
    with pytest.raises(NotImplementedError, match="one source"):
        solve.run(_sim((1, 1, 1)), freqs=[1e14])
    dipole = em.PointDipole(source_time=em.GaussianPulse(freq0=1e14, fwidth=1e13), polarization="Ez")
    with pytest.raises(NotImplementedError, match="PlaneWave or a TFSF"):
        solve.run(_sim((1, 1, 1), sources=[dipole]), freqs=[1e14])
    with pytest.raises(ValueError, match="no ports"):
        solve.run(_sim((1, 1, 1)), [LumpedPort("a", (0, 0, 0), (1, 0, 1), 2)], [1e14], drive="b")
    with pytest.raises(NotImplementedError, match="takes lumped and wave ports, and a CoaxialPort"):
        solve.run(_sim((1, 1, 1)), [em.PEC.updated_copy(name="a")], [1e14])
    with pytest.raises(ValueError, match="give freqs"):
        solve.run(_sim((1, 1, 1)))
    ferrite = em.Medium(permeability=em.Ferrite(saturation=0.1, bias=(0, 0, 0.1)))
    with pytest.raises(NotImplementedError, match="not the tensor of a Ferrite"):
        solve.modes(_sim((1, 1, 1), medium=ferrite), near=1e14)


@pytest.mark.parametrize("geometry, message", [
    (em.Box(size=(em.inf, 0.5, 0)), "in a matched layer"),
    (em.Box(center=(0, 0, 0.1), size=(0.5, 0.5, 0)), "lies on port 'a'")], ids=["layer", "port"])
def test_a_film_ends_inside_the_domain(geometry, message):
    _gmsh()
    film = em.Medium2D(ss=em.Medium(conductivity=1), tt=em.Medium(conductivity=1))
    sim = _sim((2, 2, 2), [em.Structure(geometry=geometry, medium=film)],
               boundary_spec=em.BoundarySpec.all_sides(em.PML()))
    with pytest.raises(NotImplementedError, match=message):
        fem.run(sim, [LumpedPort("a", (0, 0, 0.1), (0.2, 0.2, 0), 0)], [1e13], density=0.5)


def test_the_strength_and_phase_of_a_plane_wave():
    """A TFSF has 1 W/um^2 along its axis, a PlaneWave 1 W through the plane of the grid."""
    freq, pulse = em.C_0 / 2, em.GaussianPulse(freq0=em.C_0 / 2, fwidth=1e13)
    grid = em.GridSpec.uniform(dl=0.1)
    box = em.TFSF(center=(0.5, 0, 0), size=(1, 1, 1), injection_axis=0, direction="+", source_time=pulse)
    sim = _sim((4, 4, 4), sources=[box], medium=em.Medium(permittivity=4), grid_spec=grid)
    wave = solve._wave(sim, [freq])
    assert wave.index == pytest.approx(2)
    # it enters at x = 0, the centre of the domain, without a phase
    assert wave.strength[freq] == pytest.approx(math.sqrt(2 * em.ETA_0 / 2))
    plane = em.PlaneWave(center=(-1, 0, 0), size=(0, em.inf, em.inf), direction="+", source_time=pulse)
    sim = _sim((4, 4, 4), sources=[plane], grid_spec=grid)
    wave = solve._wave(sim, [freq])
    side = 4 + 0.1 * 2 * sim.num_pml_layers[1][0]
    assert wave.strength[freq] == pytest.approx(math.sqrt(2 * em.ETA_0) / side * np.exp(1j * math.pi))
    with pytest.raises(NotImplementedError, match="whole domain"):
        solve._wave(sim.updated_copy(sources=[plane.updated_copy(size=(0, 2, 2))]), [freq])


def _made(ports, drive):
    """What becomes of the answers of lumped ports, without a mesh."""
    out = object.__new__(solve._Ports)
    out.ports, out.guides, out.lumped, out.lines = ports, np.empty(0, dtype=int), np.arange(len(ports)), {}
    out.feeds = None
    out.resistances = np.array([p.impedance for p in ports])
    out.driven = np.array([[float(p.name == n) for n in drive] for p in ports])
    return out


def test_a_sweep_finds_a_narrow_resonance():
    """Of 401 frequencies it solves a few, and the curve is right between them, in the resonance as well."""
    port, freqs, answers = LumpedPort("a", (0, 0, 0), (1, 0, 1), 2), np.linspace(1e9, 2e9, 401), {}

    def load(f):                   # a line of 2 GHz with a series resonance of Q = 500 behind it
        x = f / 1.3e9
        z = 20 + 20j * 500 * (x - 1 / x)
        t = np.tan(np.pi * f / 4e9)
        return 75 * (z + 75j * t) / (75 + 1j * z * t)

    def solve_at(f):
        z = load(f)
        answers[f] = (np.array([[z / (z + 50)]]), np.empty((0, 1)))
    ports = _made([port], ["a"])
    moved = solve._sweep(solve_at, answers, ports, freqs, 1e-4)
    got = solve._port_data(ports, ["a"], freqs, answers, lambda case: None)
    assert moved < 1e-4 and len(answers) < 30
    exact = (load(freqs) - 50) / (load(freqs) + 50)
    assert np.abs(got.s[:, 0, 0] - exact).max() < 1e-3
    assert np.allclose(got.z_in("a"), load(freqs), rtol=1e-2)


def test_port_data_from_voltages():
    """A source of 1 V behind 50 ohm at a load of 25 ohm, and 10 ohm at the second port."""
    ports = [LumpedPort("a", (0, 0, 0), (1, 0, 1), 2), LumpedPort("b", (5, 0, 0), (1, 0, 1), 2, impedance=10)]
    answers = {1e9: (np.array([[1 / 3], [0.1 - 0.2j]]), np.empty((0, 1)))}
    got = solve._port_data(_made(ports, ["a"]), ["a"], [1e9], answers, lambda case: None)
    assert got.s[0, 0, 0] == pytest.approx((25 - 50) / (25 + 50))
    assert got.s[0, 1, 0] == pytest.approx(2 * (0.1 - 0.2j) * math.sqrt(5))
    assert np.isnan(got.s[0, 0, 1]) and got.z_in("a")[0] == pytest.approx(25)


def test_points_without_an_element_are_reported():
    """Zero is right in a metal and next to its surface; elsewhere it would pass for a result."""
    sim = _sim((4, 4, 4), [em.Structure(geometry=em.Box(size=(2, 2, 2)), medium=em.PEC),
                           em.Structure(geometry=em.Box(size=(1, 1, 1)), medium=em.Medium())])
    nodes, cells, triangles = full_box(2, (4.0, 4.0, 4.0))
    m = mesh.Mesh(unit=1.0, centre=np.zeros(3), nodes=nodes - 2, cells=cells,
                  bodies=np.zeros(len(cells), int), triangles=triangles,
                  sides=np.zeros(len(triangles), int), volumes=[(AIR, False)],
                  faces=["wall"], low=np.full(3, -2.0), high=np.full(3, 2.0), depth=0.0)
    points = np.array([[0.7, 0, 0], [1.004, 0, 0], [1.5, 0, 0], [0.2, 0, 0]])
    with pytest.warns(UserWarning, match="at 2 points .* the first of them .1.5, 0.0, 0.0.") as told:
        solve._check_points(sim, m, points, np.array([True] * 4))
    solve._check_points(sim, m, points, np.array([True, True, False, False]))
    assert len(told) == 1


# --- with Gmsh -----------------------------------------------------------------------------------

def _edges_of(structures) -> tuple:
    """The sharp edges of conductors, what :func:`openem.fem.mesh._clearance` says of them, and the unit."""
    sim = _sim((4, 4, 4), structures, boundary_spec=PEC_WALLS)
    with mesh._drawn(sim, [em.C_0], (), 1.0) as (gmsh, frame, pieces):
        edges = mesh._sharp_edges(gmsh.model, pieces)
        return edges, mesh._clearance(gmsh.model, edges, pieces), frame.unit


def test_which_edges_are_sharp():
    """All edges of a block and those around the hole in it but for the corners of the hole, where the metal
    fills three quarters; the rims of a prism, and the edges along it if the field has 210 degrees there
    or more: 180 + 360 / n of n sides. A sheet is sharp at its rim, and where it is bent if the turn is as
    large."""
    _gmsh()
    block = em.ClipOperation(operation="difference", geometry_a=em.Box(size=(2, 2, 1)),
                             geometry_b=em.Box(size=(1, 1, 2)))
    assert len(_edges_of([em.Structure(geometry=block, medium=em.PEC)])[0]) == 12 + 8
    for n, along in ((8, 8), (16, 0)):
        turn = 2 * np.pi * np.arange(n) / n
        prism = em.PolySlab(vertices=np.stack([np.cos(turn), np.sin(turn)], axis=1), axis=2,
                            slab_bounds=(-1, 1))
        edges, _, _ = _edges_of([em.Structure(geometry=prism, medium=em.PEC)])
        assert len(edges) == 2 * n + along
        assert sum(abs(points[2, 2]) < 1e-6 for _, points, _ in edges) == along
    for turn, bent in ((90, 1), (20, 0)):
        other = em.Box(center=(0.5, 0, 0), size=(1, 1, 0)).rotated(np.radians(turn), 1)
        edges = _edges_of([em.Structure(geometry=g, medium=em.PEC) for g in (
            em.Box(center=(-0.5, 0, 0), size=(1, 1, 0)), other)])[0]
        assert len(edges) == 6 + bent


def _strip_edges(near) -> list:
    """The clearances in um of the edges at y = -0.5 and 0.5 of a strip of 2 x 1 um in the plane z = 0."""
    strip = em.Structure(geometry=em.Box(size=(2, 1, 0)), medium=em.PEC)
    edges, found, unit = _edges_of([strip, em.Structure(geometry=near, medium=em.PEC)])
    middle = np.array([points[2] for _, points, _ in edges]) * unit
    return [found[int(np.argmin(np.linalg.norm(middle - [0, y, 0], axis=1)))] * unit
            for y in (-0.5, 0.5)]


def test_the_clearance_of_an_edge_to_conductors_of_any_shape():
    _gmsh()
    # a plane that is not along the axes: 0.6 below the middle of the strip, turned by 30 degrees
    tilted = em.Box(size=(3, 3, 0)).rotated(np.pi / 6, 0).translated(0, 0, -0.6)
    middle = 0.6 * np.cos(np.pi / 6)
    assert sorted(_strip_edges(tilted)) == pytest.approx([middle - 0.25, middle + 0.25], rel=1e-6)
    # a round post along the strip, 0.7 from its edge to the axis
    post = em.Cylinder(axis=0, radius=0.3, length=1.5, center=(0, 1.2, 0))
    assert _strip_edges(post) == pytest.approx([1.0, 0.4], rel=1e-6)
    # a plane 0.2 below with an opening under the strip: what counts is the rim of the opening
    hole = em.ClipOperation(
        operation="difference", geometry_a=em.Box(center=(0, 0, -0.2), size=(3.8, 3.8, 0)),
        geometry_b=em.Box(center=(0, 0, -0.2), size=(3.4, 2.4, 1)))
    assert _strip_edges(hole) == pytest.approx([np.hypot(0.7, 0.2)] * 2, rel=1e-6)


def _solid(structures, size=(4, 4, 4), freq=em.C_0 / 3, **more):
    """A mesh, the volume (um^3) of each of its groups and the area of each of its walls."""
    options = {k: more.pop(k) for k in ("density", "ports", "edges", "finest", "sizes")
               if k in more}
    sim = _sim(size, structures, **{"boundary_spec": PEC_WALLS, **more})
    m = mesh.make(sim, freq, **options)
    volume = _volumes(m.nodes, m.cells) * m.unit ** 3
    p = m.nodes[m.triangles[:, :3]]
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2 * m.unit ** 2
    return (m, {k: volume[m.bodies == n].sum() for n, k in enumerate(m.volumes)},
            {k: area[m.sides == n].sum() for n, k in enumerate(m.faces)})


@pytest.mark.parametrize("shape, volume", [
    (em.Box(size=(1, 2, em.inf)), 8.0),
    (em.PolySlab(vertices=[(-1, -1), (1, -1), (1, 0), (0, 0), (0, 1), (-1, 1)],
                 slab_bounds=(-0.5, 0.5), axis=1), 3.0),
    (em.ClipOperation(operation="difference", geometry_a=em.Box(size=(2, 2, 1)),
                      geometry_b=em.Box(size=(1, 1, 2))), 3.0),
    (em.ClipOperation(operation="symmetric_difference", geometry_a=em.Box(size=(1, 1, 1)),
                      geometry_b=em.Box(size=(1, 1, 1), center=(0.5, 0, 0))), 1.0),
    (em.GeometryGroup(geometries=[em.Box(size=(1, 1, 1)), em.Box(size=(1, 1, 1), center=(0.5, 0, 0))]), 1.5),
    (em.Transformed(geometry=em.Box(size=(1, 1, 1)), transform=em.Transformed.translation(0.2, 0, 0.1)
                    @ em.Transformed.rotation(0.4, (1, 2, 3))), 1.0),
])
def test_shapes_keep_their_volume(shape, volume):
    _gmsh()
    m, volumes, _ = _solid([em.Structure(geometry=shape, medium=BOARD)])
    assert volumes[BOARD, False] == pytest.approx(volume, rel=1e-6)
    assert sum(volumes.values()) == pytest.approx(64, rel=1e-6)


def test_a_body_that_the_kernel_loses_is_named():
    """A dimple as deep as the body: Gmsh takes the body for one outside the domain where planes of symmetry
    run through the tip. With a small flat face in place of the tip it is there."""
    _gmsh()

    def foot(medium, tip):
        slope = math.atan(0.5 - tip)
        return em.Structure(name="foot", medium=medium, geometry=em.ClipOperation(
            operation="difference", geometry_a=em.Cylinder(radius=1, length=1, axis=2),
            geometry_b=em.Cylinder(radius=(0.5 + tip) / 2, length=1, axis=2, sidewall_angle=slope)))

    for medium in (BOARD, em.PEC):
        with pytest.raises(ValueError, match="'foot' is not in the mesh .* lost 100 % of a ClipOperation"):
            _solid([foot(medium, 0)], symmetry=(1, -1, 0))
    tip = 0.05
    m = _solid([foot(BOARD, tip)], symmetry=(1, -1, 0))[0]
    made = mesh._extents(m.nodes, m.cells)[m.bodies == list(m.volumes).index((BOARD, False))].sum()
    # twelve curved sides to a turn of the radius r leave it by 1.5e-4 r, and the volume by twice that part
    exact = math.pi * (1 - (0.5 ** 2 + 0.5 * tip + tip ** 2) / 3) / 4
    assert made * m.unit ** 3 == pytest.approx(exact, rel=6e-4)


@pytest.mark.parametrize("symmetry", [(0, 0, 0), (1, 0, 0), (1, -1, 0)])
def test_a_body_that_the_kernel_loses_in_pieces_is_drawn_as_one(symmetry):
    """A flat hollow up to the lid on it: with planes of symmetry through the tip, Gmsh loses the lower one of
    the two pieces. It does not when they are one body."""
    _gmsh()
    deep, tip = 0.03, 0.2
    hollow = em.ClipOperation(
        operation="difference", geometry_a=em.Cylinder(radius=1, length=deep, axis=2),
        geometry_b=em.Cylinder(radius=0.25, length=deep, axis=2, sidewall_angle=math.atan(0.5 / deep)),
        ).translated(0, 0, tip - deep / 2)
    lid = em.Cylinder(radius=1, length=0.5, axis=2, center=(0, 0, tip + 0.25))
    for whole in (em.GeometryGroup(geometries=[hollow, lid]),
                  em.ClipOperation(operation="union", geometry_a=lid, geometry_b=hollow)):
        sim = _sim((4, 4, 4), [em.Structure(geometry=whole, medium=BOARD)], symmetry=symmetry,
                   boundary_spec=PEC_WALLS)
        m = mesh.make(sim, em.C_0 / 3)
        made = mesh._extents(m.nodes, m.cells)[m.bodies == list(m.volumes).index((BOARD, False))].sum()
        # twelve curved sides to a turn leave the volume of a round body by 3e-4 of it
        exact = math.pi * (0.5 + deep - 0.25 * deep / 3) / 2 ** sum(map(bool, symmetry))
        assert made * m.unit ** 3 == pytest.approx(exact, rel=6e-4)
        assert mesh.count(sim, em.C_0 / 3)[0] == pytest.approx(len(m.cells), rel=0.5)


def test_every_shape_is_looked_for():
    """Without one of the shapes, a part of a body, a round one, one of metal or a sheet, it is named."""
    _gmsh()
    posts = [em.Box(size=(0.3, 0.3, 1), center=(x, 0, 0)) for x in (-1, 0, 1)]
    sheet, ball = em.Box(size=(2, 1, 0)), em.Sphere(radius=0.4, center=(0, 1.3, 0))
    wire = em.Cylinder(radius=0.02, length=2, axis=0, center=(0, -1.3, 0)).rotated(0.2, 2)
    bodies = {"post": (em.GeometryGroup(geometries=posts), BOARD), "ball": (ball, BOARD),
              "strip": (sheet.translated(0, 0, 1), em.PEC),
              "turned": (sheet.rotated(0.3, 0).translated(0, 0, -1.2), em.PEC),
              "pin": (ball.updated_copy(center=(1.5, 1.5, 0), radius=0.1), em.PEC), "wire": (wire, COPPER)}
    bodies = [em.Structure(geometry=shape, medium=medium, name=name)
              for name, (shape, medium) in bodies.items()]
    whole = _sim((4, 4, 4), bodies, boundary_spec=PEC_WALLS)
    for density in (0.5, 1.0):
        mesh.make(whole, em.C_0 / 3, density=density)
    for n, body in enumerate(bodies):
        fewer = ([body.updated_copy(geometry=em.GeometryGroup(geometries=posts[:2]))] if n == 0 else [])
        made = mesh.make(whole.updated_copy(structures=bodies[:n] + fewer + bodies[n + 1:]), em.C_0 / 3)
        with pytest.raises(ValueError, match=f"'{body.name}' is not in the mesh .*: Gmsh lost 100 %"):
            mesh._look_for(whole, made)


def test_a_body_hidden_by_another_is_not_missed():
    """What later bodies cover, one or two together, all of it or a part, is not in the mesh, and rightly so;
    a sheet on the face of a later body is."""
    _gmsh()
    ball, strip = em.Sphere(radius=0.4), em.Box(size=(0.6, 0.6, 0))
    left, right = (em.Box(size=(1, 2, 1), center=(x, 0, 0)) for x in (-0.5, 0.5))
    for medium in (em.Medium(permittivity=9), COPPER, em.PEC):
        for hidden in (ball, strip, strip.rotated(0.3, 0), *(ball.translated(*to, 0) for to in (
                (0.9, 0), (0, 0.9)))):
            first = em.Structure(geometry=hidden, medium=medium, name="first")
            for cover in (BOARD, em.PEC):
                over = [em.Structure(geometry=half, medium=cover) for half in (left, right)]
                _solid([first, *over])
    on_it = em.Structure(geometry=strip.translated(0, 0, 0.5), medium=em.PEC)
    walls = _solid([on_it, *(em.Structure(geometry=half, medium=BOARD) for half in (left, right))])[2]
    assert walls["pec"] == pytest.approx(0.36, rel=1e-6)


def test_elements_fill_what_was_drawn(monkeypatch):
    """Balls in few elements pass, for a curved one leaves a ball by no more than the limit says; with one
    element less the body is named."""
    _gmsh()
    ball = em.Structure(geometry=em.Sphere(radius=1), medium=BOARD, name="ball")
    for density in (0.4, 1.0):
        _solid([ball], density=density)
    generate = mesh._generate

    def without_one(gmsh, frame):
        generate(gmsh, frame)
        inside = next(n for _, n in gmsh.model.getEntities(3) if gmsh.model.isInside(3, n, [0.1, 0.1, 0.1]))
        gmsh.model.mesh.removeElements(3, inside, gmsh.model.mesh.getElements(3, inside)[1][0][:1])
    monkeypatch.setattr(mesh, "_generate", without_one)
    with pytest.raises(RuntimeError, match="the elements of 'ball' do not fill what was drawn"):
        _solid([ball])


def test_a_cone_ends_at_its_tip():
    """A cone that is a millionth longer, as where one body runs a little into the next, is the same cone. The
    corners lie on its wall: between n of them on a turn flat sides miss (2 pi / n)^2 / 6 of the volume. The
    elements at the tip are no smaller than :data:`AT_TIPS` says, else some would be folded over."""
    _gmsh()
    for density in (1.0, 1.5):
        short = (2 * math.pi / mesh.PER_TURN / density) ** 2 / 6
        for length in (1.0, 1 + 1e-6):
            cone = em.Cylinder(radius=0.5, length=length, axis=2, sidewall_angle=math.pi / 4)
            _, volumes, _ = _solid([em.Structure(geometry=cone, medium=BOARD)], density=density)
            assert math.pi / 3 * (1 - 1.1 * short) < volumes[BOARD, False] < math.pi / 3
    with pytest.raises(NotImplementedError, match="ends in a tip"):
        _solid([em.Structure(geometry=cone.updated_copy(length=1.1), medium=BOARD)])


@pytest.mark.parametrize("radii", [(1.17, 1.06, 1.13, 0.75, 1.08, 1.29),
                                   (1.27, 1.11, 0.82, 1.03, 1.26, 1.17)])
def test_elements_that_fold_are_made_smaller(radii, monkeypatch):
    """A body of revolution out of five cones. Between rings that meet at a flat angle some curved elements
    are folded over, and no moving of their nodes helps: the mesh is made again with smaller ones there.
    Without that there is an error, if this release of Gmsh folds them too."""
    _gmsh()
    z = np.linspace(-0.5, 0.5, len(radii))
    body = em.GeometryGroup(geometries=[em.Cylinder(
        radius=(a + b) / 2, length=0.2, axis=2, center=(0, 0, (low + high) / 2),
        sidewall_angle=math.atan2(a - b, 0.2)) for a, b, low, high in zip(radii, radii[1:], z, z[1:])])
    exact = sum(math.pi * 0.2 / 3 * (a * a + a * b + b * b) for a, b in zip(radii, radii[1:])) / 4
    made, halve = [], mesh._halve

    def solid():
        made.clear()
        return _solid([em.Structure(geometry=body, medium=BOARD)], size=(3.2, 3.2, 2), symmetry=(1, 1, 0),
                      freq=em.C_0 / 8, boundary_spec=em.BoundarySpec.all_sides(em.PML()))[1]
    monkeypatch.setattr(mesh, "_halve", lambda model, cells: made.append(len(cells)) or halve(model, cells))
    # the corners lie on the walls: between n of them on a turn flat sides miss (2 pi / n)^2 / 6
    assert solid()[BOARD, False] == pytest.approx(exact, rel=(2 * math.pi / mesh.PER_TURN) ** 2 / 6)
    assert len(made) <= mesh.AGAIN
    if made:
        monkeypatch.setattr(mesh, "AGAIN", 0)
        with pytest.raises(RuntimeError, match="folded over"):
            solid()


def test_the_field_at_the_tip_of_a_cone():
    """A round cavity with a cone of metal up to its centre. At the distance r from the tip the field goes as
    r^(n - 1), n = 0.463 being the degree of the Legendre function that is zero on the cone. Elements of h
    radii there move the resonance by about h^(2 n + 1), so that the tip needs small ones: with the size that
    does for the ball alone it is off by 1 %."""
    from scipy.optimize import brentq
    from scipy.special import eval_legendre, jv, jvp
    _gmsh()
    n = brentq(lambda n: eval_legendre(n, math.cos(0.75 * math.pi)), 0.3, 0.6)
    ka = brentq(lambda x: jv(n + 0.5, x) / 2 + x * jvp(n + 0.5, x), 1.5, 2.5)
    cone = em.Cylinder(radius=0.75, length=1.5, axis=2, center=(0, 0, -0.75), sidewall_angle=math.pi / 4)
    sim = _sim((3.2, 3.2, 3.2), [em.Structure(geometry=em.Box(size=(em.inf,) * 3), medium=em.PEC),
                                 em.Structure(geometry=em.Sphere(radius=1), medium=em.Medium()),
                                 em.Structure(geometry=cone, medium=em.PEC)], boundary_spec=PEC_WALLS)
    exact = ka * em.C_0 / (2 * math.pi)
    found = fem.modes(sim, near=exact)
    assert found.freqs[0] == pytest.approx(exact, rel=1e-3)


def test_the_later_structure_holds_and_metals_are_left_out():
    _gmsh()
    box = em.Box(size=(2, 2, 2))
    _, volumes, areas = _solid([
        em.Structure(geometry=box, medium=BOARD),
        em.Structure(geometry=box.updated_copy(size=(1, 1, 1)), medium=em.PEC),
        em.Structure(geometry=box.updated_copy(size=(1, 1, 0.5), center=(0, 0, 0.25)), medium=AIR)])
    assert volumes[BOARD, False] == pytest.approx(7.0)
    assert volumes[AIR, False] == pytest.approx(64 - 8 + 0.5)
    assert areas["pec"] == pytest.approx(1 + 1 + 4 * 0.5)
    assert areas["wall"] == pytest.approx(6 * 16)


def test_a_lossy_sheet_has_two_sides_and_a_perfect_one_is_a_face():
    _gmsh()
    strip = em.Box(size=(2, 1, 0))
    for medium, key, area in ((em.PEC, "pec", 2.0), (COPPER, ("metal", COPPER), 4.0)):
        _, _, areas = _solid([em.Structure(geometry=strip, medium=medium)], freq=em.C_0 / 8)
        assert areas[key] == pytest.approx(area)


def test_a_symmetry_halves_the_mesh():
    _gmsh()
    m, volumes, areas = _solid([em.Structure(geometry=em.Box(size=(2, 2, 2)), medium=BOARD)],
                               symmetry=(1, -1, 0))
    assert volumes[BOARD, False] == pytest.approx(2.0) and m.planes == (1, -1, 0)
    assert areas["pmc"] == pytest.approx(2 * 4) and areas["wall"] == pytest.approx(16 + 2 * 4 + 2 * 4)


def test_objects_at_an_open_side_go_on_through_the_shell():
    _gmsh()
    m, volumes, areas = _solid([em.Structure(geometry=em.Box(size=(4, 4, 1)), medium=BOARD)],
                               boundary_spec=em.BoundarySpec.all_sides(em.PML()))
    outer = 4 + 2 * 1.5                                  # half a wavelength of 3 um on each side
    assert volumes[BOARD, False] == pytest.approx(16)
    assert volumes[BOARD, True] == pytest.approx(outer ** 2 - 16)
    assert areas == {"behind": pytest.approx(6 * outer ** 2)}


def _line(medium=em.PEC, **port):
    board = em.Structure(geometry=em.Box(size=(em.inf, em.inf, 1), center=(0, 0, -1.5)), medium=BOARD)
    strip = em.Structure(geometry=em.Box(size=(3, 1, 0), center=(0, 0, -1)), medium=medium, name="strip")
    at = dict(center=(-1.5, 0, -1.5), size=(0, 1, 1), voltage_axis=2)
    return [board, strip], [LumpedPort("in", **{**at, **port})]


def test_a_port_must_span_a_gap():
    _gmsh()
    structures, ports = _line()
    _, _, areas = _solid(structures, ports=ports, freq=em.C_0 / 8)
    assert areas["port", "in"] == pytest.approx(1.0)
    for change, match in ((dict(center=(-1.5, 0, -1.6), size=(0, 1, 0.8)), "does not lie along a conductor"),
                          (dict(center=(0, 1.2, -1.5)), "upper end"),
                          (dict(size=(0, 0, 1)), "flat rectangle")):
        structures, ports = _line(**change)
        with pytest.raises((ValueError, NotImplementedError), match=match):
            _solid(structures, ports=ports, freq=em.C_0 / 8)


def test_what_a_port_may_end_on():
    """A metal that is meshed inside, and a round one, into which the port reaches; with more than a few
    percent of it in the metal or off its end a port is refused."""
    _gmsh()
    line, ports = _line(medium=em.Medium(conductivity=58))
    line[1] = line[1].updated_copy(geometry=em.Box(size=(3, 1, 0.1), center=(0, 0, -0.95)))
    assert _solid(line, ports=ports, freq=em.C_0 / 8, density=0.5)[2]["port", "in"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="upper end"):           # water is no conductor
        _solid([line[0], line[1].updated_copy(medium=em.Medium(permittivity=80, conductivity=1e-5))],
               ports=ports, freq=em.C_0 / 8)

    def pin(width):
        """A port from a wall to the side of a pin of radius 1, whose axis is z."""
        rod = em.Structure(geometry=em.Cylinder(radius=1, length=em.inf, axis=2), medium=em.PEC)
        reach = 1 - math.sqrt(1 - width ** 2 / 4)                # of the middle of its end over the corners
        port = LumpedPort("in", center=((reach - 3) / 2, 0, 0), size=(1 + reach, width, 0), voltage_axis=0)
        return _solid([rod], ports=[port], freq=em.C_0 / 8)[2]["port", "in"], width, reach

    # in the metal is a cap of the circle, 2/3 of its rectangle, or less where the circle has corners
    area, width, reach = pin(0.3)
    assert width * (1 + reach / 3) * (1 - 1e-6) < area < width * (1 + reach)
    with pytest.raises(ValueError, match="lies on a conductor"):                # a cap of 8 %
        pin(1.0)


def test_a_line_gets_a_width():
    """A port drawn as a line is a strip along the wider one of its conductors, and no wider than they are."""
    structures, (port,) = _line(size=(0, 0, 1))
    sim = _sim((8, 8, 4), structures)
    assert mesh.with_width(port, sim).size == (0, 0.25, 1)
    pin = em.Cylinder(radius=0.07, length=0.5, center=(2, 0, 0.25), axis=2)
    low = em.Structure(geometry=em.Box(size=(1, 1, 1), center=(2, 0, -1.5)), medium=em.PEC)
    sim = _sim((8, 8, 4), [low, em.Structure(geometry=pin, medium=em.PEC)])
    at = dict(center=(2, 0, -0.5), size=(0, 0, 1), voltage_axis=2)
    assert mesh.with_width(LumpedPort("in", **at), sim).size == (0.125, 0, 1)
    assert mesh.with_width(em.LumpedResistor(name="r", resistance=5, **at), sim).size == (0.125, 0, 1)
    assert mesh.with_width(replace(port, size=(0, 1, 1)), sim).size == (0, 1, 1)


def test_a_turned_port():
    """The port at the end of a line that runs at 30 degrees to the grid."""
    _gmsh()
    (board, strip), _ = _line()
    strip = strip.updated_copy(geometry=strip.geometry.rotated(math.radians(30), 2))
    end = (-1.5 * math.cos(math.radians(30)), -1.5 * math.sin(math.radians(30)), -1.5)
    port = LumpedPort("in", end, (0, 1, 1), 2, turn=30)
    _, _, areas = _solid([board, strip], ports=[port], freq=em.C_0 / 8)
    assert areas["port", "in"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="upper end"):
        _solid([board, strip], ports=[replace(port, turn=0)], freq=em.C_0 / 8)
    with pytest.raises(NotImplementedError, match="symmetry"):
        _solid([board, strip], ports=[port], freq=em.C_0 / 8, symmetry=(0, 1, 0))


def test_elements_shrink_at_the_edges_of_metals():
    _gmsh()
    structures, _ = _line()
    plain, rough, fine = (_solid(structures, freq=em.C_0 / 8, edges=n)[0] for n in (0, 2, 4))
    assert len(plain.cells) < len(rough.cells) < len(fine.cells)
    assert fine.edge_lengths()[0] < 0.4 < plain.edge_lengths()[1]
    bounded = _solid(structures, freq=em.C_0 / 8, edges=4, finest=0.5)[0]
    assert len(bounded.cells) < len(rough.cells)         # 2 elements across the board are 0.5 um, too
    named = _solid(structures, freq=em.C_0 / 8, edges=0, sizes={"strip": 0.2})[0]
    assert len(named.cells) > len(plain.cells)
    with pytest.raises(ValueError, match="no structure is called"):
        _solid(structures, sizes={"strap": 0.2})
    with pytest.raises(ValueError, match="more than max_elements"):
        mesh.make(_sim((4, 4, 4)), em.C_0 / 0.01)
    sim = _sim((4, 4, 4), structures, boundary_spec=PEC_WALLS)
    limit = (len(plain.cells) + len(fine.cells)) // 2    # enough for the wavelength, too few for the edges
    assert len(mesh.make(sim, em.C_0 / 8, edges=0, max_elements=limit).cells) == len(plain.cells)
    with pytest.raises(ValueError, match=r'more than max_elements .* smaller "edges" \(now 4\)'):
        mesh.make(sim, em.C_0 / 8, edges=4, max_elements=limit)
    with pytest.raises(ValueError, match="small details"):
        mesh.make(sim, em.C_0 / 8, edges=0, sizes={"strip": 0.2}, max_elements=len(plain.cells) + 1)


def test_a_description_sets_the_elements_at_edges(monkeypatch):
    """They reach the mesh of a run, of the search for resonances and of the estimate, in um."""
    _gmsh()
    class Asked(Exception):
        pass

    def make(sim, freqs, **options):
        raise Asked({name: options[name] for name in ("edges", "finest")})
    strip = {"name": "strip", "shape": "box", "center": [0, 0, 0], "size": [10, 4, 0], "material": "pec"}
    board = {"name": "board", "shape": "box", "center": [0, 0, -5], "size": [20, 20, 10], "material": "board"}
    d = {"unit": "mm", "solver": "fem", "frequency": {"min": 5, "max": 6, "points": 2},
         "materials": {"board": {"permittivity": 2}}, "objects": [board, strip],
         "domain": {"center": [0, 0, 0], "size": [20, 20, 20]},
         "ports": [{"name": "a", "center": [0, 0, -5], "size": [0, 4, 10], "voltage_axis": "z"}],
         "boundaries": dict.fromkeys("xyz", "pec")}
    chosen = {"edges": 1, "finest": 0.5}
    counted = [fem.estimate({**d, "mesh": m}).cells for m in ({"edges": 0}, chosen, {})]
    assert counted[0] < counted[1] < counted[2]
    monkeypatch.setattr(mesh, "make", make)
    for more, solved in (({}, fem.run), ({"resonances": {}}, fem.modes)):
        for asked, got in (({}, {"edges": 2.0, "finest": 0.0}), (chosen, {"edges": 1.0, "finest": 500.0})):
            with pytest.raises(Asked) as seen:
                solved({**d, **more, "mesh": asked})
            assert seen.value.args[0] == got
        with pytest.raises(Asked) as seen:                     # what is given beside it goes before
            solved({**d, **more, "mesh": chosen}, edges=3, finest=0)
        assert seen.value.args[0] == {"edges": 3, "finest": 0}


def test_a_mesh_too_coarse_for_a_round_layer_says_what_helps(monkeypatch):
    """Large elements cannot follow both circles of a coat of 0.1 um around a rod of 1 um: smaller ones are
    made there. When the tries are used up, the error says what helps; Gmsh itself says only that its
    optimization failed."""
    _gmsh()
    rods = [em.Structure(geometry=em.Cylinder(radius=r, length=0.5, axis=2), medium=medium)
            for r, medium in ((1.1, em.Medium(permittivity=4.0)), (1.0, em.PECMedium()))]
    sim = _sim((4, 4, 2), rods, boundary_spec=PEC_WALLS)
    for density in (0.25, 0.5):
        m = mesh.make(sim, em.C_0 / 8, density=density)
        coat = _volumes(m.nodes, m.cells)[m.bodies == list(m.volumes).index((rods[0].medium, False))]
        assert coat.sum() * m.unit ** 3 == pytest.approx(math.pi * (1.1 ** 2 - 1) / 2, rel=0.01)
    monkeypatch.setattr(mesh, "AGAIN", 0)
    with pytest.raises(RuntimeError, match="folded over: raise the density"):
        mesh.make(sim, em.C_0 / 8, density=0.25)


def test_a_mesh_that_fails_does_not_spoil_the_next_one():
    """A disk of 28 sides almost as large as the ball of glass around it: with elements this large the flat
    triangles on the ball cut through the disk. Gmsh then refused every later mesh of the process with the
    same words."""
    _gmsh()
    around = 4.8 * np.exp(2j * np.pi * (np.arange(28) + 0.5) / 28)
    glass = em.Structure(geometry=em.Sphere(radius=5), medium=em.Medium(permittivity=9.5))
    disk = em.Structure(geometry=em.PolySlab(vertices=np.stack([around.real, around.imag], axis=1), axis=2,
                                             slab_bounds=(0, 0)), medium=em.PEC)
    ball, both = (_sim((32, 32, 32), s, boundary_spec=PEC_WALLS) for s in ([glass], [glass, disk]))
    before = len(mesh.make(ball, em.C_0 / 8, density=0.5).cells)
    with pytest.raises(RuntimeError, match="Gmsh could not make the mesh: .*Another density"):
        mesh.make(both, em.C_0 / 8, density=0.12, edges=0)
    assert len(mesh.make(ball, em.C_0 / 8, density=0.5).cells) == before > 500


def _cable(length=10e3):
    """A coaxial line along x through a block of metal, and a ring port at either end."""
    structures = [em.Structure(geometry=em.Box(size=(em.inf, em.inf, em.inf)), medium=em.PEC),
                  em.Structure(geometry=em.Cylinder(radius=2000, length=em.inf, axis=0), medium=em.Medium(
                      permittivity=2.1)),
                  em.Structure(geometry=em.Cylinder(radius=600, length=em.inf, axis=0), medium=em.PEC)]
    ports = [fem.CoaxialPort(n, (x * length / 2, 0, 0), 1200, 4000, 0) for n, x in (("a", -1), ("b", 1))]
    return (length, 5e3, 5e3), structures, ports


def test_a_ring_port_lies_between_two_circles():
    _gmsh()
    size, structures, ports = _cable()
    _, _, areas = _solid(structures, size, 3e9, ports=ports)
    # straight sides in the place of the arcs
    assert areas["port", "a"] == pytest.approx(math.pi * (2000 ** 2 - 600 ** 2), rel=3e-2)
    loose = fem.CoaxialPort("a", (0, 0, 0), 1200, 3000, 0)
    with pytest.raises(ValueError, match="does not end at conductors"):
        _solid(structures, size, 3e9, ports=[loose])
    aside = fem.CoaxialPort("a", (-5e3, 100, 0), 1200, 4000, 0)
    with pytest.raises(ValueError, match="without being symmetric"):
        _solid(structures, size, 3e9, ports=[aside], symmetry=(0, 1, 0))
    with pytest.raises(ValueError, match="outer one larger"):
        fem.CoaxialPort("a", (0, 0, 0), 4000, 1200, 0)


def _cell(shift=0.0, **more):
    """A block in a cell that repeats along x, and its neighbours on both sides."""
    blocks = [em.Structure(geometry=em.Box(center=(x + shift, 0.5, 0), size=(3, 3, 2)),
                           medium=em.Medium(permittivity=12)) for x in (-8, 0, 8)]
    sides = em.BoundarySpec(x=em.Boundary.periodic(), y=em.Boundary.pmc(), z=em.Boundary.pec())
    return _sim((8, 6, 20), more.get("structures", blocks), boundary_spec=sides)


def test_periodic_sides_have_the_same_mesh():
    _gmsh()
    for shift in (0.0, 3.0):                             # at 3 um the block goes on across the side
        m = mesh.make(_cell(shift), em.C_0 / 16)
        side = m.nodes[np.unique(m.side(("periodic", 0)))]
        low, high = (side[np.sign(side[:, 0]) == s][:, 1:] for s in (-1, 1))
        assert len(low) == len(high) > 20
        assert all(np.abs(high - p).sum(axis=1).min() < 1e-9 for p in low)
    block = em.Structure(geometry=em.Box(center=(4, 0, 0), size=(2, 2, 2)), medium=em.PEC)
    with pytest.raises(ValueError, match="differ"):
        mesh.make(_cell(structures=[block]), em.C_0 / 16)
    with pytest.raises(NotImplementedError, match="a symmetry along x"):
        mesh.make(_cell().updated_copy(symmetry=(1, 0, 0)), em.C_0 / 16)


# --- solutions --------------------------------------------------------------------------------------

def test_a_cavity_with_lossy_walls():
    """TE101 of a brick of 20 x 10 x 30 mm of copper (Pozar, Microwave Engineering, section 6.3)."""
    _gmsh()
    a, b, d = 20e-3, 10e-3, 30e-3
    sim = _sim((24e3, 14e3, 34e3), [
        em.Structure(geometry=em.Box(size=(em.inf,) * 3), medium=COPPER),
        em.Structure(geometry=em.Box(size=(20e3, 10e3, 30e3)), medium=AIR)],
        boundary_spec=PEC_WALLS, monitors=[em.FieldMonitor(size=(0, 0, 0), freqs=[9e9], name="middle")])
    k = math.pi * math.hypot(1 / a, 1 / d)
    f = k * 299792458.0 / 2 / math.pi
    rs = math.sqrt(k * em.ETA_0 / (2 * 5.8e7))
    q = (k * a * d) ** 3 * b * em.ETA_0 / (2 * math.pi ** 2 * rs) / (
        2 * a ** 3 * b + 2 * b * d ** 3 + a ** 3 * d + a * d ** 3)
    got = fem.modes(sim, near=f, order=3, density=1.5)
    # the power lost goes with the square of the field on the walls, and is off by the square of its error
    resonance, field = _missed(3, 1.5 * mesh.PER_WAVELENGTH[3])        # 5e-6 and 1e-2
    assert got.freqs[0] == pytest.approx(f * (1 - 0.5 / q), rel=resonance)
    assert got.q[0] == pytest.approx(q, rel=field ** 2)
    middle = got.data[0]["middle"]
    assert abs(middle.Ey.values).max() > 0.9 > 0.1 > abs(middle.Ex.values).max()


def test_the_resonance_of_a_ball_in_the_open():
    """The magnetic dipole of a ball with a refractive index of 6, which loses energy by radiation alone; the
    planes of symmetry leave the one along z of its three directions. Inside, the field goes with the first
    solution of Bessel's equation, psi, and outside with the other, xi. They meet where psi(6x) xi'(x) =
    6 xi(x) psi'(6x) with x = k a (C. F. Bohren and D. R. Huffman, "Absorption and Scattering of Light by
    Small Particles", section 4.3). The layers that absorb have resonances there as well, which must not
    appear."""
    _gmsh()
    x = 0.5120396315708651 - 0.005930695002766813j
    inside = 6 * x
    psi, slope = np.sin(inside) / inside - np.cos(inside), (
        np.cos(inside) / inside - np.sin(inside) / inside ** 2 + np.sin(inside))
    xi, falls = -np.exp(1j * x) * (1 + 1j / x), np.exp(1j * x) * (1j / x ** 2 - 1j * (1 + 1j / x))
    assert abs(psi * falls - 6 * xi * slope) < 1e-12 * abs(psi * falls)
    unit = em.C_0 / (2 * math.pi)
    sim = _sim((5, 5, 5), [em.Structure(geometry=em.Sphere(radius=1), medium=em.Medium(permittivity=36))],
               symmetry=(-1, -1, 1), boundary_spec=em.BoundarySpec.all_sides(em.PML()))
    found = fem.modes(sim, near=(0.46 * unit, 0.58 * unit))
    # the frequency follows from the energy, and is off by the square of the error of the field: 2.3e-3; so is
    # the energy that leaves, and with it the quality factor by twice as much
    missed = _missed(2, mesh.PER_WAVELENGTH[2])[1] ** 2
    assert found.freqs / unit == pytest.approx([x.real], rel=missed)
    assert found.q == pytest.approx([-x.real / 2 / x.imag], rel=2 * missed)


def test_a_line_between_two_ports():
    """Two plates 20 mm wide and 5 mm apart with magnetic walls beside them: a line without error."""
    _gmsh()
    w, h, length, eps, freqs = 20e3, 5e3, 50e3, 2.25, np.array([1e3, 1e9, 3e9])
    sides = em.BoundarySpec(x=em.Boundary.pmc(), y=em.Boundary.pmc(), z=em.Boundary.pec())
    sim = _sim((length, w, h), medium=em.Medium(permittivity=eps), boundary_spec=sides, monitors=[
        em.FluxMonitor(size=(0, em.inf, em.inf), freqs=list(freqs), name="through"),
        em.FieldMonitor(size=(0, 0, 0), freqs=list(freqs), name="middle")])
    zc, r = em.ETA_0 / math.sqrt(eps) * h / w, np.diag([50.0, 20.0])
    ports = [LumpedPort(n, (x * length / 2, 0, 0), (0, w, h), 2, z)
             for n, x, z in (("a", -1, 50), ("b", 1, 20))]
    for symmetry in ((0, 0, 0), (0, 1, 0), (0, 1, -1)):  # the last one halves the voltage as well
        got = fem.run(sim.updated_copy(symmetry=symmetry), ports, freqs, order=3)
        for n, f in enumerate(freqs):
            t = 2 * math.pi * f / 299792458.0 * math.sqrt(eps) * length * 1e-6
            z = np.array([[math.cos(t), 1], [1, math.cos(t)]]) * zc / (1j * math.sin(t))
            g = np.diag(np.diag(r) ** -0.5)
            exact = g @ (z - r) @ np.linalg.inv(z + r) @ np.linalg.inv(g)
            assert np.allclose(got.s[n], exact, atol=1e-5)
            data = got.sim_data["a"]
            assert float(data["through"].flux[n]) == pytest.approx(got.power_accepted("a")[n], rel=1e-4)
            # V(x) = (Va sin(k(L/2-x)) + Vb sin(k(L/2+x))) / sin(kL), and E = -V / h towards +z
            v = got.v["a"][:, n].sum() * math.sin(t / 2) / math.sin(t)
            field = complex(data["middle"].Ez.isel(f=n).values.ravel()[0]) * 1e6
            assert field == pytest.approx(np.conj(-v / (h * 1e-6)), rel=2e-3)


def _cascade(freqs, layers, width, height, loads) -> np.ndarray:
    """S-parameters ``(frequencies, 2, 2)`` of layers ``(permittivity, length)`` between two plates, one
    behind the other, from the products of their chain matrices."""
    chain = np.tile(np.eye(2, dtype=complex), (len(freqs), 1, 1))
    for eps, length in layers:
        n = math.sqrt(eps)
        z, t = em.ETA_0 / n * height / width, 2 * np.pi * freqs / em.C_0 * n * length
        chain = chain @ np.array([[np.cos(t), 1j * z * np.sin(t)], [1j * np.sin(t) / z, np.cos(t)]]
                                 ).transpose(2, 0, 1)
    (a, b), (c, d) = chain.transpose(1, 2, 0)
    first, last = loads
    back, forth = a * last + b, first * (c * last + d)
    out = np.empty((len(freqs), 2, 2), dtype=complex)
    out[:, 0, 0], out[:, 1, 1] = back - forth, b + d * first - a * last - c * first * last
    out[:, 0, 1] = out[:, 1, 0] = 2 * math.sqrt(first * last)
    return out / (back + forth)[:, None, None]


def test_a_turned_port_on_a_plane_of_symmetry():
    """A flat dipole that is turned about its axis: the half above the plane through its gap gives what the
    whole gives, also where the sizes name the sheet, a part of which lies beyond the plane."""
    _gmsh()
    arms = [em.Structure(geometry=em.Box(size=(0, 2e3, 20e3)).rotated(math.radians(30), 2).translated(
        0, 0, z), medium=em.PECMedium(), name="arms") for z in (11e3, -11e3)]
    sim = _sim((60e3, 60e3, 90e3), arms, boundary_spec=em.BoundarySpec.all_sides(em.PML()))
    port = LumpedPort("feed", (0, 0, 0), (0, 2e3, 2e3), 2, turn=30)
    whole, half = (fem.run(sim.updated_copy(symmetry=s), [port], [3e9], order=3, sizes={"arms": 2e3})
                   for s in ((0, 0, 0), (0, 0, -1)))
    assert abs(whole.s[0, 0, 0]) < 0.95
    assert half.s[0, 0, 0] == pytest.approx(whole.s[0, 0, 0], abs=2e-3)


@pytest.mark.parametrize("waves", [False, True], ids=["lumped ports", "wave ports"])
@pytest.mark.parametrize("layers", [[(2.25, 180e3)], [
    (2.25, 15e3), (3600, 363), (2.25, 29e3), (3600, 363), (2.25, 15e3)]], ids=["line", "resonator"])
def test_a_band_from_a_few_solutions(layers, waves):
    """A line of 5.5 wavelengths with the wrong impedance at both ends, and two mirrors with a resonance
    between them, whose quality factor is 4,600 with the lumped ports and 1,300 with the others. The first
    solutions are ten of its widths away or more, and say nothing of it. What is between the solutions is what
    a solution there gives, as closely as ``sweep`` asks for. The reflection of the line turns eleven times
    over the band, for which a curve takes two samples a turn at least: half of these have to do."""
    _gmsh()
    w, h, asked = 4e3, 2e3, 1e-3
    loads = [em.ETA_0 / 1.5 * h / w] * 2 if waves else [50.0, 20.0]
    length, at, things = sum(d for _, d in layers), 0.0, []
    for eps, d in layers:
        box = em.Box(size=(d, em.inf, em.inf), center=(at + (d - length) / 2, 0, 0))
        things.append(em.Structure(geometry=box, medium=em.Medium(permittivity=eps)))
        at += d
    f, peak = np.linspace(1e9, 6.1e9, 511), 3e9
    if len(layers) > 1:
        fine = np.linspace(3.4e9, 3.5e9, 100_001)
        peak = fine[np.argmax(np.abs(_cascade(fine, layers, w, h, loads)[:, 1, 0]))]
        f = np.union1d(np.linspace(2.4e9, 4.4e9, 201), peak + np.arange(-2, 3) * 0.5e6)
    sides = em.BoundarySpec(x=em.Boundary.pml() if waves else em.Boundary.pmc(), y=em.Boundary.pmc(),
                            z=em.Boundary.pec())
    sim = _sim((length, w, h), things, medium=em.Medium(permittivity=2.25), boundary_spec=sides)
    ports = [LumpedPort(n, (x * length / 2, 0, 0), (0, w, h), 2, z) for n, x, z in zip("ab", (-1, 1), loads)]
    if waves:
        ports = [WavePort(p.name, p.center, p.size, "+-"[n]) for n, p in enumerate(ports)]
    solved, info = [], {}
    got = fem.run(sim, ports, f, order=3, sweep=asked, info=info,
                  progress=lambda n, at: solved.append(at)).s
    assert info["solutions"] == len(solved) <= 11
    # where the exact solution has its peak, beside it, and between the solutions
    between = np.searchsorted(f, (np.sort(solved)[1:] + np.sort(solved)[:-1]) / 2)
    unseen = np.unique([0, *between, *np.searchsorted(f, peak) + np.arange(-2, 3), len(f) - 1])
    there = fem.run(sim, ports, f[unseen], order=3, sweep=0).s
    assert np.abs(got[unseen] - there).max() < asked
    # the theory says the same of the amounts, at a frequency that is off by as much as that of a resonance
    off = _missed(3, mesh.PER_WAVELENGTH[3])[0] * np.linspace(-1, 1, 21)
    exact = np.abs([_cascade(f[unseen] * (1 + x), layers, w, h, loads) for x in off])
    assert np.all((np.abs(there) > exact.min(axis=0) - asked) & (np.abs(there) < exact.max(axis=0) + asked))


def test_a_coaxial_line_between_ring_ports():
    """Matched at one end, 20 ohm at the other, solved whole and as a quarter."""
    _gmsh()
    size, structures, _ = _cable()
    zc, f = em.ETA_0 / math.sqrt(2.1) * math.log(2000 / 600) / (2 * math.pi), 6e9
    ports = [fem.CoaxialPort(n, (x * 5e3, 0, 0), 1200, 4000, 0, z)
             for n, x, z in (("a", -1, zc), ("b", 1, 20))]
    t, g = 2 * math.pi * f / em.C_0 * math.sqrt(2.1) * size[0], (20 - zc) / (20 + zc)
    through = math.sqrt(1 - g * g) * np.exp(-1j * t)
    for symmetry in ((0, 0, 0), (0, 1, 1)):
        got = fem.run(_sim(size, structures, boundary_spec=PEC_WALLS, symmetry=symmetry), ports, [f], order=3)
        assert np.abs(got.s[0] - [[g * np.exp(-2j * t), through], [through, -g]]).max() < 2e-3


def test_a_slab_in_a_guide_between_wave_ports():
    """S-parameters of the first mode with their phases, whole and as a quarter of the guide."""
    _gmsh()
    a, b, thick, eps, f = 22860.0, 10160.0, 8000.0, 4.0, np.array([8e9, 12e9])
    slab = em.Structure(geometry=em.Box(size=(em.inf, em.inf, thick)), medium=em.Medium(permittivity=eps))
    sides = em.BoundarySpec(x=em.Boundary.pec(), y=em.Boundary.pec(), z=em.Boundary.pml())
    sim = _sim((a, b, 40e3), [slab], boundary_spec=sides,
               monitors=[em.FluxMonitor(size=(em.inf, em.inf, 0), freqs=list(f), name="power")])
    ports = [WavePort("in", (0, 0, -12e3), (a, b, 0)), WavePort("out", (0, 0, 12e3), (a, b, 0), "-")]
    k = 2 * np.pi * f / em.C_0
    outside, within = (np.sqrt(e * k * k - (np.pi / a) ** 2) for e in (1.0, eps))
    r, turn = (outside - within) / (outside + within), np.exp(-2j * within * thick)
    way = np.exp(-2j * outside * (12e3 - thick / 2)) / (1 - r * r * turn)
    back, through = r * (1 - turn) * way, (1 - r * r) * np.sqrt(turn + 0j) * way
    through *= np.sign((through / np.exp(-1j * (within * thick + 2 * outside * 8e3))).real)
    for symmetry in ((0, 0, 0), (1, -1, 0)):
        got = fem.run(sim.updated_copy(symmetry=symmetry), ports, f, order=3)
        assert np.abs(got.s - np.array([[back, through], [through, back]]).transpose(2, 0, 1)).max() < 1e-3
        assert np.allclose(got.sim_data["in"]["power"].flux, np.abs(through) ** 2, atol=1e-3)
    with pytest.raises(ValueError, match="does not propagate"):
        fem.run(sim, ports, [5e9], order=1)


@pytest.mark.parametrize("symmetry", [(0, 0, 0), (1, -1, 0)])
def test_what_a_lossy_block_takes(symmetry):
    """The fields and the permittivity on the grid give the power that a block loses, as they do after a run
    in time: what goes in at the ports and does not come back. Its faces lie on the lines of the grid, where
    the field along them belongs to half a cell of the block. The sum over cells of the length d is off by up
    to (2 k d)^2 / 12 of it, as the power of a standing wave has half its period: here 4e-3."""
    from openem import sar
    _gmsh()
    a, b, f = 22860.0, 10160.0, 10e9
    block = em.Structure(geometry=em.Box(size=(a / 2, b / 2, 8e3)), medium=em.Medium(
        permittivity=4, conductivity=2 * math.pi * f * em.EPSILON_0 * 2))
    where = dict(size=(a * 0.75, b, 12e3), freqs=[f])
    sim = _sim((a, b, 40e3), [block], symmetry=symmetry, monitors=[
        em.FieldMonitor(name="e", fields=("Ex", "Ey", "Ez"), colocate=False, **where),
        em.PermittivityMonitor(name="eps", **where)], grid_spec=em.GridSpec(
            grid_x=em.UniformGrid(dl=a / 32), grid_y=em.UniformGrid(dl=b / 16),
            grid_z=em.UniformGrid(dl=250.0)),
        boundary_spec=em.BoundarySpec(x=em.Boundary.pec(), y=em.Boundary.pec(), z=em.Boundary.pml()))
    ports = [WavePort("in", (0, 0, -12e3), (a, b, 0)), WavePort("out", (0, 0, 12e3), (a, b, 0), "-")]
    got = fem.run(sim, ports, [f], drive="in")
    data = got.sim_data["in"]
    assert data["eps"].eps_yy.sel(x=0, y=0, z=0, method="nearest").values == pytest.approx(4 + 2j)
    density, edges = sar.absorbed(data["e"], data["eps"], data.simulation.grid)
    lost = np.einsum("ijk,i,j,k", density, *(1e-6 * np.diff(e) for e in edges))
    assert lost == pytest.approx(1 - np.sum(np.abs(got.s[0, :, 0]) ** 2), rel=0.01)


def test_a_mode_source_is_a_wave_port():
    """A wave of 1 W in a guide with a step in its height, from a source with an absorber and a plate behind
    it: what mode monitors in front and behind it read, and the same from a wave port."""
    _gmsh()
    a, b, f = 22860.0, 10160.0, [9e9, 11e9]
    step = em.Structure(geometry=em.Box(center=(0, b / 2, 50e3), size=(em.inf, b, 100e3)), medium=em.PEC)
    plate = em.Structure(geometry=em.Box(center=(0, 0, -16e3), size=(em.inf, em.inf, 2e3)), medium=em.PEC)
    plane, spec = {"size": (em.inf, em.inf, 0)}, em.ModeSpec(num_modes=1)
    source = em.ModeSource(center=(0, 0, -10e3), direction="+", mode_spec=spec, **plane,
                           source_time=em.GaussianPulse(freq0=1e10, fwidth=2e9))
    behind = em.InternalAbsorber(center=(0, 0, -14e3), direction="-", **plane, boundary_spec=em.ABCBoundary())
    monitors = [em.ModeMonitor(center=(0, 0, z), freqs=f, mode_spec=spec, name=name, **plane)
                for name, z in (("ahead", -6e3), ("here", -10e3), ("behind", -12e3))]
    sides = em.BoundarySpec(x=em.Boundary.pec(), y=em.Boundary.pec(), z=em.Boundary.pml())
    sim = _sim((a, b, 40e3), [step, plate], boundary_spec=sides)
    sent = sim.updated_copy(sources=[source], internal_absorbers=[behind], monitors=[
        *monitors, em.FluxMonitor(size=(em.inf, em.inf, 0), center=(0, 0, 5e3), freqs=f, name="power")])
    got = fem.run(sent, order=3, density=1.5)
    port = fem.run(sim, [WavePort("in", (0, 0, -10e3), (a, b, 0))], f, order=3, density=1.5)
    along = np.sqrt((2 * np.pi * np.array(f) / em.C_0) ** 2 - (np.pi / a) ** 2)
    back, ends = np.conj(port.s[:, 0, 0]), {}
    assert np.abs(back).min() > 0.1
    for name, far, sends in (("ahead", 4e3, 1), ("here", 0, 1), ("behind", -2e3, 0)):
        for way, exact in (("+", sends * np.exp(1j * along * far)), ("-", back * np.exp(-1j * along * far))):
            ends[name, way] = got[name].amps.sel(direction=way).values[:, 0]
            assert ends[name, way] == pytest.approx(exact, abs=1e-4)
    assert got["here"].n_complex.values[:, 0] == pytest.approx(along * em.C_0 / 2 / np.pi / f, rel=1e-4)
    # without TM11, which has the index of TE11, the port would take up 4e-3 of the fields beside the step
    assert got["power"].flux.values == pytest.approx(1 - np.abs(back) ** 2, abs=5e-4)
    assert got.simulation == sent
    for change, said in (
            (dict(monitors=[monitors[0].updated_copy(center=(0, 0, 4e3))]), "the guide changes"),
            (dict(monitors=[monitors[0].updated_copy(size=(a / 2, b, 0))]), "the guide of the mode source"),
            (dict(internal_absorbers=[behind.updated_copy(center=(0, 0, -6e3))]), "behind a ModeSource only"),
            (dict(sources=[source, source]), "the only source"),
            (dict(sources=[source.updated_copy(mode_spec=em.ModeSpec(num_modes=2, filter_pol="te"))]),
             "without other settings")):
        with pytest.raises(NotImplementedError, match=said):
            fem.run(sent.updated_copy(**change))


@pytest.mark.parametrize("how", ["port", "source"])
def test_what_is_outside_a_cable_that_ends_at_its_port(how):
    """A cone of 200 mm over a disk, fed from below by 100 mm of cable that ends in the open: the current on
    the disk runs down the outside of the cable and has to stop at its end. The reflections are those of the
    body of revolution, solved for the field around the axis in a half plane, with triangles of second order
    that shrink towards every edge; they hold to 2e-4. Metal behind the port as far as the wall moves the
    first by 0.05."""
    _gmsh()
    exact, freqs = np.array([0.0499 + 0.6465j, 0.3501 - 0.2224j]), [0.2e9, 0.3e9]
    metal, mm = em.PEC, 1e3

    def rod(radius, low, high, medium, **more):
        return em.Structure(medium=medium, geometry=em.Cylinder(
            radius=radius * mm, center=(0, 0, (low + high) / 2 * mm), length=(high - low) * mm, axis=2,
            **more))
    b, a, ends = 4.916, 1.5, -100.0
    structures = [rod(282, -10, 0, metal), rod(b + 3, ends, 0, metal),
                  rod(b, ends, 0, em.Medium(permittivity=2.07)), rod(a, ends, a, metal),
                  rod((200 + a) / 2, a, 200, metal, sidewall_angle=-math.pi / 4)]
    plane = {"center": (0, 0, ends * mm), "size": (10 * mm, 10 * mm, 0)}
    sim = _sim((800 * mm, 800 * mm, 540 * mm), structures, center=(0, 0, 50 * mm), symmetry=(1, 1, 0))
    if how == "port":
        got = fem.run(sim, [WavePort("in", closed=True, **plane)], freqs).s[:, 0, 0]
    else:
        spec, pulse = em.ModeSpec(num_modes=1), em.GaussianPulse(freq0=3e8, fwidth=1e8)
        behind = em.InternalAbsorber(direction="-", boundary_spec=em.ABCBoundary(), **plane)
        data = fem.run(sim.updated_copy(
            sources=[em.ModeSource(direction="+", mode_spec=spec, source_time=pulse, **plane)],
            internal_absorbers=[behind.updated_copy(center=(0, 0, (ends - 1) * mm))],
            monitors=[em.ModeMonitor(freqs=freqs, mode_spec=spec, name="in", **plane)]))
        ahead, back = (data["in"].amps.sel(direction=d).values[:, 0] for d in "+-")
        got = np.conj(back / ahead)
    # a cross-section of twelve flat sides would be off by 1 % in the impedance of the cable; the sides are
    # curved, and what the edges of the disk and the cone leave is smaller
    assert np.max(np.abs(got - exact)) < 0.01


def test_a_coaxial_line_from_a_wave_port_to_a_ring_port():
    """The wave of the guide becomes a voltage of a matched ring, and the other way round."""
    _gmsh()
    size, structures, _ = _cable()
    zc, f = em.ETA_0 / math.sqrt(2.1) * math.log(2000 / 600) / (2 * math.pi), 6e9
    ports = [WavePort("wave", (-3e3, 0, 0), (0, 5e3, 5e3)),
             fem.CoaxialPort("ring", (5e3, 0, 0), 1200, 4000, 0, zc)]
    for symmetry in ((0, 0, 0), (0, 1, 1)):
        got = fem.run(_sim(size, structures, boundary_spec=PEC_WALLS, symmetry=symmetry), ports, [f], order=3)
        # the field of the mode points along +y where y is least in the meshed part: to the inner conductor,
        # as with -1 V, or away from it in the quarter with y > 0
        through = (1 if any(symmetry) else -1) * np.exp(-2j * math.pi * f / em.C_0 * math.sqrt(2.1) * 8e3)
        assert np.abs(got.s[0] - [[0, through], [through, 0]]).max() < 2e-3
        assert got.incident["wave"][0] == 1 and "wave" not in got.v and np.isnan(got.v["ring"][0, 0])
        assert got.line["wave"][0] == pytest.approx(zc, rel=1e-3) and "ring" not in got.line
    # both at once, 2 W and 3 V: what leaves is the sum of what leaves of either
    feeds, delay = {"wave": math.sqrt(2), "ring": 3j}, 2e-11
    both = fem.run(_sim(size, structures, boundary_spec=PEC_WALLS, symmetry=(0, 1, 1)), ports, [f], order=3,
                   feeds=feeds, delays={"ring": delay})
    enters = np.array([math.sqrt(2), 3j * np.exp(-2j * math.pi * f * delay) / math.sqrt(8 * zc)])
    leaves = got.s[0] @ enters
    for n, name in enumerate(both.names):               # as parts of the source of the first one
        assert both.entering(name)[0] * math.sqrt(2) == pytest.approx(enters[n], rel=1e-9)
        assert both.leaving(name)[0] * math.sqrt(2) == pytest.approx(leaves[n], rel=1e-6)
        assert both.reflection[n, 0] == pytest.approx(leaves[n] / enters[n], rel=1e-6)
    assert np.isnan(both.v[0, 0]) and both.driven == ["wave", "ring"]


def test_ports_that_share_a_pair_of_modes():
    """TE11 of a round guide (Pozar, Microwave Engineering, section 3.4) at 1.3 times its cut-off, with two
    ports at either end whose fields point along x and y, and along directions 30 degrees from there."""
    _gmsh()
    radius, length, turn = 12e3, 24e3, math.radians(30)
    cut = 1.8411838 / radius
    k = 1.3 * cut
    f = k * em.C_0 / (2 * math.pi)
    block = [em.Structure(geometry=em.Box(size=(em.inf,) * 3), medium=em.PEC),
             em.Structure(geometry=em.Cylinder(radius=radius, length=em.inf, axis=2), medium=AIR)]
    ports = [WavePort(f"{way}{angle}", (0, 0, z), (25e3, 25e3, 0), way, polarization=angle)
             for way, z, angles in (("+", -length / 2, (0, 90)), ("-", length / 2, (30, 120)))
             for angle in angles]
    sim = _sim((25e3, 25e3, length), block, boundary_spec=PEC_WALLS)
    got, missed = fem.run(sim, ports, [f], order=3, density=1.5), _missed(3, 1.5 * mesh.PER_WAVELENGTH[3])[1]
    way = np.exp(-1j * math.sqrt(k * k - cut * cut) * length)
    turned = way * np.array([[math.cos(turn), math.sin(turn)], [-math.sin(turn), math.cos(turn)]])
    exact = np.block([[np.zeros((2, 2)), turned.T], [turned, np.zeros((2, 2))]])
    assert np.abs(got.s[0] - exact).max() < missed                       # 3e-3
    # a quarter of a period apart they make a wave that turns, half of which goes into each port
    wave = fem.run(sim, ports, [f], order=3, density=1.5, drive=["+0", "+90"], feeds={"+90": -1j})
    assert [wave.leaving(p.name)[0] for p in ports[2:]] == pytest.approx(
        [way * np.exp(-1j * turn), -1j * way * np.exp(-1j * turn)], abs=missed)
    from test_turned_modes import guide

    from openem import spec
    d = guide(drive={"together": [{"port": "1"}, {"port": "2", "phase": -90}]})
    said = fem.run(spec.build({**d, "solver": "fem", "mesh": {"order": 3}}))
    assert said.leaving("4") / said.leaving("3") == pytest.approx(np.full(3, -1j), abs=2e-2)
    with pytest.raises(ValueError, match="no pair that can be turned"):
        fem.run(sim, [replace(p, mode_index=1) for p in ports[:1]], [2.2 * f / 1.3])
    with pytest.raises(NotImplementedError, match="share a part of their planes"):
        fem.run(sim, [ports[0], replace(ports[1], size=(25e3, 20e3, 0))], [f])


def test_a_port_near_an_index():
    """The wave along the surface of a metal with the permittivity e goes with the index sqrt(e / (1 + e)) (H.
    Raether, Surface Plasmons, 1988, section 2.1), above those of both media, and there is but one."""
    _gmsh()
    f, length = em.C_0, 0.5
    metal = em.medium_from_nk(0.01, 1.2, f)
    eps = complex(metal.eps_model(f))
    index = np.sqrt(eps / (1 + eps))
    sides = em.BoundarySpec(x=em.Boundary.pec(), y=em.Boundary.pmc(), z=em.Boundary.pec())
    sim = _sim((length, 0.2, 2.4), [em.Structure(geometry=em.Box(
        size=(em.inf, em.inf, 10), center=(0, 0, -5)), medium=metal)], boundary_spec=sides)
    ports = [WavePort(way, (x, 0, 0), (0, 0.2, 2.4), way, near_index=index.real)
             for way, x in (("+", -length / 2), ("-", length / 2))]
    got = fem.run(sim, ports, [f], order=3, density=1.5)
    through = np.conj(np.exp(2j * math.pi * index * length))
    assert np.abs(np.abs(got.s[0]) - np.abs([[0, through], [through, 0]])).max() < 3e-3
    assert got.s[0, 1, 0] / got.s[0, 0, 1] == pytest.approx(1, abs=1e-6)
    assert min(abs(got.s[0, 1, 0] - sign * through) for sign in (1, -1)) < 3e-3


@pytest.mark.parametrize("height, limit, gain", [(0, 2e-2, 2), (2e3, 2e-3, 5)], ids=["sheet", "square"])
def test_the_field_at_a_sharp_edge(height, limit, gain, monkeypatch):
    """The impedance of a strip without thickness between two plates and of a square bar in a square tube,
    both known from conformal maps.

    Polynomials of any order miss the energy near the edge by a part that falls only with the first power of
    the element size at a sheet, and with the power 4/3 at a right angle. Elements whose middle nodes are
    drawn to the edge have the root of the distance among their functions, and all that is left at a sheet is
    how the field turns around the edge."""
    from scipy.special import ellipk
    _gmsh()
    width, gap, wide = (2e3, 4e3, 4e3) if height else (4e3, 4e3, 16e3)
    way = math.tanh(math.pi * width / 2 / gap) ** 2
    exact = em.ETA_0 / (10.2341 if height else 4 * ellipk(way) / ellipk(1 - way))
    sides = em.BoundarySpec(x=em.Boundary.pec() if height else em.Boundary.pmc(), y=em.Boundary.pec(),
                            z=em.Boundary.pml())
    bar = em.Structure(geometry=em.Box(size=(width, height, em.inf)), medium=em.PEC)
    off = []
    for _ in range(2):
        got = fem.run(_sim((wide, gap, 2e3), [bar], boundary_spec=sides),
                      [WavePort("in", (0, 0, -1e3), (wide, gap, 0))], [2e9])
        off.append(abs(got.line["in"][0] / exact - 1))
        monkeypatch.setattr(mesh, "drawn_to", lambda nodes, *_: nodes)
    assert off[0] < limit and off[0] < off[1] / gain


def test_what_a_disc_scatters():
    """A disc without thickness and much smaller than the wave, by the series of C. J. Bouwkamp (Philips Res.
    Rep. 5, 401 (1950)). Nearly all of its field is at the rim. The matched layers, a tenth of a wavelength
    away, leave about a percent."""
    _gmsh()
    radius, ka = 0.25, 0.3
    freq = em.C_0 * ka / (2 * math.pi * radius)
    source = em.TFSF(size=(1, 1, 1), injection_axis=2, direction="+",
                     source_time=em.GaussianPulse(freq0=freq, fwidth=freq / 5))
    got = fem.run(_sim((1.6, 1.6, 1.6), [em.Structure(geometry=em.Cylinder(radius=radius, length=0, axis=2),
                                                      medium=em.PEC)], sources=[source], symmetry=(-1, 1, 0),
                       boundary_spec=em.BoundarySpec.all_sides(em.PML()),
                       monitors=[em.FluxMonitor(size=(1.3, 1.3, 1.3), freqs=[freq], name="scattered")]))
    exact = 128 / (27 * math.pi) * radius ** 2 * ka ** 4 * (1 + 22 / 25 * ka ** 2 + 7312 / 18375 * ka ** 4)
    assert float(got["scattered"].flux[0]) == pytest.approx(exact, rel=0.03)


def test_lumped_elements_across_a_line():
    """A resistor and a series of a resistor and a capacitor across the middle of two plates."""
    _gmsh()
    w, h, length, f = 20e3, 5e3, 50e3, 2e9
    sides = em.BoundarySpec(x=em.Boundary.pmc(), y=em.Boundary.pmc(), z=em.Boundary.pec())
    zc, place = em.ETA_0 * h / w, dict(size=(0, w, h), voltage_axis=2, name="across")
    ports = [LumpedPort(n, (x * length / 2, 0, 0), (0, w, h), 2, zc) for n, x in (("a", -1), ("b", 1))]
    network = em.RLCNetwork(resistance=30, capacitance=1e-12, network_topology="series")
    for element, z in ((em.LumpedResistor(resistance=70, **place), 70),
                       (em.LinearLumpedElement(network=network, **place),
                        30 - 1j / (2 * math.pi * f * 1e-12))):           # exp(i w t), as S has it
        sim = _sim((length, w, h), boundary_spec=sides, lumped_elements=[element])
        got = fem.run(sim, ports, [f], drive="a", order=3).s[0, :, 0]
        way = np.exp(-2j * math.pi * f / em.C_0 * length)
        assert np.allclose(got, [-zc / (2 * z + zc) * way, 2 * z / (2 * z + zc) * way], atol=1e-4)


@pytest.mark.parametrize("medium, eps, symmetry", [
    (em.Medium(permittivity=4.0), 4.0, (-1, 1, 0)), (em.PEC, None, (0, 0, 0))],
    ids=["dielectric", "conductor"])
def test_a_sphere_in_a_plane_wave(medium, eps, symmetry, recwarn):
    """A sphere in open space, with matched layers around it: the field near it, and the power it scatters."""
    _gmsh()
    radius, k = 1.0, 2.0
    freq = k * em.C_0 / (2 * math.pi)
    source = em.TFSF(size=(3, 3, 3), injection_axis=2, direction="+",
                     source_time=em.GaussianPulse(freq0=freq, fwidth=freq / 5))
    sim = _sim((4, 4, 4), [em.Structure(geometry=em.Sphere(radius=radius), medium=medium)], sources=[source],
               symmetry=symmetry, boundary_spec=em.BoundarySpec.all_sides(em.PML()), monitors=[
                   em.FieldMonitor(size=(2.9, 0, 2.9), freqs=[freq], name="near"),
                   em.FluxMonitor(size=(3.6, 3.6, 3.6), freqs=[freq], name="scattered")])
    data = fem.run(sim, order=3)
    near = data["near"]
    coords = near.Ex.coords
    points = np.stack(np.meshgrid(*(coords[c].values for c in "xyz"), indexing="ij"), axis=-1).reshape(-1, 3)
    distance = np.linalg.norm(points, axis=1)
    # a monitor has one sample beyond its end, and outside the box of the source only what is scattered
    use = (np.abs(distance - radius) > 0.05) & (distance > 1e-6) & (np.abs(points).max(axis=1) < 1.5)
    got = np.stack([getattr(near, c).values.ravel() for c in solve.COMPONENTS], axis=1)[use]
    electric, curl = sphere(points[use], k, radius, eps)
    exact = np.concatenate([electric, curl / (1j * k * em.ETA_0)], axis=1)
    amplitude = math.sqrt(2 * em.ETA_0)                  # 1 W/um^2, without a phase where the box begins
    # next to the ball the field changes over its radius as well as over the wave: as a wave of both lengths
    limit = _missed(3, mesh.PER_WAVELENGTH[3] / math.hypot(1, 1 / (k * radius)))[1]                  # 0.047
    for part in (slice(0, 3), slice(3, 6)):
        a, b = got[:, part], exact[:, part] * amplitude * np.exp(1.5j * k)
        assert np.linalg.norm(a - b) < limit * np.linalg.norm(b)
    assert not [w for w in recwarn if "no element" in str(w.message)]
    # scattered power from the series: the far field of the sphere, integrated over all directions
    x, w = np.polynomial.legendre.leggauss(12)
    turn = np.arange(24) * 2 * math.pi / 24
    way = np.stack([np.outer(np.sqrt(1 - x * x), np.cos(turn)), np.outer(np.sqrt(1 - x * x), np.sin(turn)),
                    np.outer(x, np.ones(24))], axis=-1).reshape(-1, 3) * 1.8
    electric, curl = sphere(way, k, radius, eps)
    wave = np.exp(1j * k * way[:, 2])[:, None]
    electric, curl = electric - wave * [1, 0, 0], curl - 1j * k * wave * [0, 1, 0]
    power = np.sum(np.cross(electric, np.conj(curl / (1j * k))).real * way / 1.8, axis=1).reshape(12, 24)
    exact = np.sum(w[:, None] * power) * 2 * math.pi / 24 * 1.8 ** 2
    assert float(data["scattered"].flux[0]) == pytest.approx(exact, rel=0.02)


@pytest.mark.parametrize("polarization, towards, azimuth", [("y", "y", 0), ("s", 120, 120)])
def test_a_wave_at_an_angle_turns_with_the_frequency(polarization, towards, azimuth):
    """A conducting sphere in a description with a tilted wave, whose wave vector across the axis is the same
    at all frequencies: at each of them it travels where :func:`openem.farfield.arrival` says, and there and
    back the sphere scatters what its series says."""
    from test_scattering import mie

    from openem import farfield, spec
    _gmsh()
    d = {"unit": "mm", "solver": "fem", "frequency": {"min": 8, "max": 12, "points": 3},
         "objects": [{"name": "ball", "shape": "sphere", "center": [1, 2, 3], "radius": 5,
                      "material": "pec"}],
         "sources": [{"type": "plane_wave", "axis": "x", "direction": "-", "polarization": polarization,
                      "box": "auto", "angle": 30, "towards": towards}],
         "monitors": [{"name": "far", "type": "far_field", "frequencies": [8, 10, 12]}], "mesh": {"order": 3}}
    built = spec.build(d)
    data, (record,) = fem.run(built), built.far_fields
    for pat, freq in zip(farfield.from_data(data, record), record["freqs"]):
        got = farfield.cross_sections(pat, record["wave"], freq=freq)
        k = 2 * np.pi * freq / farfield.C0
        for name in ("scattering_m2", "radar_back_m2", "radar_forward_m2"):
            assert got[name] == pytest.approx(mie(k * 5e-3)[name] / k ** 2, rel=0.03), (freq, name)
    way = [farfield.arrival(record["wave"], f)[0][1:] for f in record["freqs"]]
    across = np.array([np.cos(np.radians(azimuth)), np.sin(np.radians(azimuth))])
    assert np.allclose(way, [0.5 * 10 / f * across for f in (8, 10, 12)])


def _through(sim, freq, **more):
    """The parts of a plane wave along -z that come back above its plane and leave below the objects. The
    wave has 1 W in the plane of the cells of FDTD, which reach a little beyond a magnetic wall."""
    sim = sim.updated_copy(monitors=[em.FluxMonitor(center=(0, 0, z), size=(em.inf, em.inf, 0), freqs=[freq],
                                                    name=name) for name, z in (("back", 1.4), ("on", -1.2))])
    data, lines = fem.run(sim, **more), sim.grid.boundaries
    sent = sim.size[0] * sim.size[1] / np.ptp(lines.x) / np.ptp(lines.y)
    return float(data["back"].flux[0]) / sent, -float(data["on"].flux[0]) / sent


def _lit(structures, freq, size, x=em.Boundary.periodic(), y=em.Boundary.periodic(), **more):
    wave = em.PlaneWave(center=(0, 0, 1), size=(em.inf, em.inf, 0), direction="-", pol_angle=0,
                        source_time=em.GaussianPulse(freq0=freq, fwidth=freq / 5))
    return _sim((*size, 3.2), structures, sources=[wave],
                boundary_spec=em.BoundarySpec(x=x, y=y, z=em.Boundary.pml()), **more)


def test_a_plane_wave_through_a_layer():
    """Two layers of a dielectric without an end, against the matrices of the layers: between periodic sides,
    and between an electric and a magnetic wall."""
    _gmsh()
    freq, k = em.C_0 / 1.7, 2 * math.pi / 1.7
    layers = [em.Structure(geometry=em.Box(size=(em.inf, em.inf, d), center=(0, 0, z)),
                           medium=em.Medium(permittivity=eps))
              for d, z, eps in ((0.3, 0.15, 4), (0.5, -0.25, 2))]
    whole = np.eye(2, dtype=complex)
    for d, eps in ((0.3, 4), (0.5, 2)):
        n, turn = math.sqrt(eps), k * d * math.sqrt(eps)
        whole = whole @ np.array([[math.cos(turn), -1j * math.sin(turn) / n],
                                  [-1j * n * math.sin(turn), math.cos(turn)]])
    (a, b), (c, d) = whole
    back = abs((a + b - c - d) / (a + b + c + d)) ** 2
    missed = 2 * _missed(3, mesh.PER_WAVELENGTH[3])[1] ** 2             # by the squares for E and H: 2.3e-3
    for sides in ({}, dict(x=em.Boundary.pec(), y=em.Boundary.pmc())):
        got = _through(_lit(layers, freq, (1.2, 1), **sides), freq, order=3)
        assert got == pytest.approx((back, 1 - back), abs=missed)


def test_a_grid_of_patches():
    """Conducting patches that touch the sides of their cells: nothing changes when the cell is shifted by
    half of its size, and as much goes through as comes back less than there was."""
    _gmsh()
    freq, out = em.C_0 / 1.7, []
    missed = 2 * _missed(3, mesh.PER_WAVELENGTH[3])[1] ** 2             # of a power, as above, and twice
    for shift in (0, 0.6):                                              # between two powers
        patches = [em.Structure(geometry=em.Box(size=(0.8, 0.5, 0), center=(x, 0, 0)), medium=em.PEC)
                   for x in (shift - 1.2, shift)]
        out.append(_through(_lit(patches, freq, (1.2, 1)), freq, order=3))
        assert sum(out[-1]) == pytest.approx(1, abs=missed)
    assert out[0][0] > 0.05 and out[0] == pytest.approx(out[1], abs=2 * missed)


def _tilted(structures, freqs, size, angles, kept=True):
    """A cell on a half-space under a plane wave at the angles ``(theta, phi, polarization)`` in radians, and
    what goes back and through: as fluxes, and as the amplitudes of the orders. Away from the middle of
    ``freqs`` the wave has the same wave vector along the cell (``kept``), or the same angle."""
    theta, phi, turned = angles
    wave = em.PlaneWave(center=(0, 0, 1), size=(em.inf, em.inf, 0), direction="-", angle_theta=theta,
                        angle_phi=phi, pol_angle=turned, source_time=em.GaussianPulse(
                            freq0=freqs[len(freqs) // 2], fwidth=freqs[0] / 5),
                        angular_spec=em.FixedInPlaneKSpec() if kept else em.FixedAngleSpec())
    sides = [em.Boundary.bloch_from_source(source=wave, domain_size=s, axis=a, medium=AIR)
             if kept and s else em.Boundary.periodic() for a, s in enumerate(size)]
    planes = [dict(center=(0, 0, z), size=(em.inf, em.inf, 0), freqs=freqs, normal_dir=way)
              for z, way in ((1.2, "+"), (-1.2, "-"))]
    sim = _sim((*size, 2.8), structures, sources=[wave], monitors=[
        kind(**plane, name=name + what) for kind, what in ((em.FluxMonitor, ""), (em.DiffractionMonitor, "s"))
        for name, plane in zip(("back", "through"), planes)],
        boundary_spec=em.BoundarySpec(x=sides[0], y=sides[1], z=em.Boundary.pml()))
    data = fem.run(sim, order=3)
    return [(data[name].flux.values, data[name + "s"]) for name in ("back", "through")]


@pytest.mark.parametrize("kept, layer, film", [
    (True, {"permittivity": 4}, None), (False, {"permittivity": 4}, None),
    (True, {"permittivity": 1.5, "permeability": 2.5, "magnetic_conductivity": 200}, None),
    (True, {"permittivity": 4}, {"permittivity": 1.2, "conductivity": 2e-3})],
    ids=["wave vector", "angle", "magnetic", "film"])
def test_a_plane_wave_at_an_angle(kept, layer, film):
    """A layer on a half-space, which goes on into the absorbing layer, against Fresnel's formulas for both
    polarizations: the wave has both, and its plane is turned out of those of the sides. With a film on the
    layer, a current along the surface is added to the magnetic field."""
    _gmsh()
    freqs, d = em.C_0 / 1.7 * np.array([0.9, 1.0]), 0.3
    theta, phi, turned = np.radians([50, 30, 40])
    media = [AIR, em.Medium(**layer), em.Medium(permittivity=2.25)]
    layers = [em.Structure(geometry=em.Box(size=(em.inf, em.inf, s), center=(0, 0, z)), medium=m)
              for s, z, m in zip((d, 20), (d / 2, -10), media[1:])]
    if film:
        film = em.Medium(**film)
        layers.append(em.Structure(geometry=em.Box(size=(em.inf, em.inf, 0), center=(0, 0, d)),
                                   medium=em.Medium2D(ss=film, tt=film)))
    (back, orders), (through, others) = _tilted(layers, freqs, (1.2, 1), (theta, phi, turned), kept)
    missed = 2 * _missed(3, mesh.PER_WAVELENGTH[3])[1] ** 2             # of a power: 2.3e-3
    for n, f in enumerate(freqs):
        along = np.sin(theta) * (freqs[1] / f if kept else 1)           # in units of the wave number
        eps, mu = np.array([m.eps_model(f) for m in media]), np.array([m.mu_diagonal(f)[0] for m in media])
        across = np.sqrt(eps * mu - along ** 2)
        power, passed = [], 0
        for share, y in ((np.sin(turned) ** 2, across / mu), (np.cos(turned) ** 2, eps / across)):
            turn = 2 * np.pi * f / em.C_0 * d * across[1]               # the field along the layer, and not
            u, v = np.cos(turn) - 1j * np.sin(turn) * y[2] / y[1], y[2] * np.cos(turn) - 1j * np.sin(
                turn) * y[1]
            if film:                                                    # (eps - 1) times its thickness in um
                v = v - 2j * np.pi * f / em.C_0 * (film.eps_model(f) - 1) * u
            power.append(share * abs((y[0] * u - v) / (y[0] * u + v)) ** 2)
            passed += share * y[2].real / y[0].real * abs(2 * y[0] / (y[0] * u + v)) ** 2
        assert back[n] == pytest.approx(sum(power), abs=missed)
        assert through[n] == pytest.approx(passed, abs=missed)
        found = np.abs(orders.amps.sel(f=f, orders_x=0, orders_y=0).values) ** 2
        assert found == pytest.approx(power, abs=missed)
        assert np.sin(orders.angles[0].sel(f=f, orders_x=0, orders_y=0)) == pytest.approx(along)
        assert float(others.power.sel(f=f).sum()) == pytest.approx(through[n], abs=missed / 10)


def test_a_cell_may_begin_anywhere():
    """Balls of metal under a tilted wave, from a cell with a whole one and from one with a quarter at each
    corner. Both have the error of the field at most, which enters a power with its square."""
    _gmsh()
    balls = [[em.Structure(geometry=em.Sphere(center=(x, y, 0), radius=0.25), medium=em.PEC) for x, y in at]
             for at in ([(0, 0)], [(x, y) for x in (-0.45, 0.45) for y in (-0.4, 0.4)])]
    whole, parts = (_tilted(each, [em.C_0], (0.9, 0.8), np.radians([35, 20, 50])) for each in balls)
    missed = 2 * _missed(3, mesh.PER_WAVELENGTH[3])[1] ** 2
    for (flux, orders), (other, others) in zip(whole, parts):
        assert abs(flux[0]) > 0.05 and other[0] == pytest.approx(flux[0], abs=missed)
        assert np.allclose(others.power.values, orders.power.values, atol=missed)


def test_a_film_with_two_resistances():
    """A resistance r along the field lets 1 / (1 + Z0 / 2r) of it through, and sends the rest back."""
    _gmsh()
    along, turned = np.array([em.ETA_0 / 2, 400.0]), np.radians(30)     # ohm, along x and along y
    film = em.Medium2D(**{key: em.Medium(conductivity=1 / r) for key, r in zip(("ss", "tt"), along)})
    sheet = em.Structure(geometry=em.Box(size=(em.inf, em.inf, 0)), medium=film)
    (back, _), (through, _) = _tilted([sheet], [em.C_0], (0.8, 0.8), (0, 0, turned))
    left, share = 1 / (1 + em.ETA_0 / 2 / along), np.array([np.cos(turned), np.sin(turned)]) ** 2
    missed = 2 * _missed(3, mesh.PER_WAVELENGTH[3])[1] ** 2             # of a power, as above
    assert through[0] == pytest.approx(share @ left ** 2, abs=missed)
    assert back[0] == pytest.approx(share @ (1 - left) ** 2, abs=missed)


@pytest.mark.parametrize("solver", ["fdtd", "fem"])
def test_a_film_whose_charges_are_slow_to_follow(solver, tmp_path, monkeypatch):
    """A description with a resistance and an inductance per square, as of graphene: the impedance
    z = R + i w L across a line of 377 ohm lets |2z / (2z + 377)|^2 through and sends |377 / (2z + 377)|^2
    back, by either solver. The share that gets through is 0.18 at the one frequency and 0.31 at the other."""
    from openem.ui import studio
    if solver == "fem":
        _gmsh()
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    ohm, henry, f = 100.0, 2e-9, np.array([6e9, 12e9])
    d = {"unit": "mm", "solver": solver, "frequency": {"min": 6, "max": 12, "points": 2, "unit": "GHz"},
         "materials": {"film": {"sheet_resistance": ohm, "sheet_inductance": henry}},
         "objects": [{"name": "film", "shape": "box", "center": [0, 0, 0], "size": [9, 9, 0],
                      "material": "film"}],
         "sources": [{"type": "plane_wave", "axis": "z", "direction": "-", "position": 6,
                      "polarization": "x"}],
         "monitors": [{"name": name, "type": "flux", "center": [0, 0, z], "size": [9, 9, 0]}
                      for name, z in (("through", -6), ("back", 8))],
         "domain": {"center": [0, 0, 0], "size": [3, 3, 24]},
         "boundaries": {"x": "periodic", "y": "periodic", "z": "pml"},
         "mesh": {"order": 3} if solver == "fem" else {"cells_per_wavelength": 40}}
    studio.run(d, tmp_path)
    found = {m["monitor"]: np.abs(m["value"]) for m in studio.results(tmp_path)["flux"]}
    z = ohm + 2j * np.pi * f * henry
    missed = 2 * _missed(3, mesh.PER_WAVELENGTH[3])[1] ** 2 if solver == "fem" else 3e-3
    assert found["through"] == pytest.approx(np.abs(2 * z / (2 * z + em.ETA_0)) ** 2, abs=missed)
    assert found["back"] == pytest.approx(np.abs(em.ETA_0 / (2 * z + em.ETA_0)) ** 2, abs=missed)


def test_a_strip_dipole_by_both_solvers(tmp_path, monkeypatch):
    """A dipole of strips 2 mm wide, 141 mm long, on the grid as it comes: it resonates within 0.7 % of finite
    elements and has the same resistance there. With cells of 7 mm beside the strips it was 1.7 % low."""
    _gmsh()
    pytest.importorskip("cupy")
    from openem import rf, spec
    from openem.nb import backend
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    gap, arm = 2.0, 69.45
    d = {"unit": "mm", "frequency": {"min": 0.9, "max": 1.1, "points": 41, "unit": "GHz"},
         "objects": [{"name": name, "shape": "box", "center": [0, 0, s * (arm + gap) / 2], "size": [2, 0, arm],
                      "material": "pec"} for name, s in (("upper", 1), ("lower", -1))],
         "ports": [{"name": "feed", "center": [0, 0, 0], "size": [2, 0, gap], "voltage_axis": "z",
                    "impedance": 73}],
         "domain": {"padding": 90}}
    found = []
    for solver in ("fdtd", "fem"):
        b = spec.build({**d, "solver": solver,
                        "mesh": {} if solver == "fem" else {"cells_per_wavelength": 30}})
        run = fem.run(b.sim, b.ports, b.freqs, edges=4.0) if solver == "fem" else rf.solve(
            b.sim, b.ports, b.freqs, verbose=False)
        z, f = run.z_in("feed"), np.asarray(b.freqs)
        assert np.all(np.diff(z.imag) > 0)
        zero = np.interp(0.0, z.imag, f)
        found.append((zero, np.interp(zero, f, z.real)))
    (f_grid, r_grid), (f_fem, r_fem) = found
    assert f_grid == pytest.approx(f_fem, rel=7e-3) and r_grid == pytest.approx(r_fem, rel=0.01)


@pytest.mark.parametrize("across, wide", [(True, 0.5), (False, 0.5), (True, 0)],
                         ids=["across", "along", "flat"])
def test_the_orders_of_a_grating(across, wide):
    """Ridges on a half-space against the series of their modes, also in a domain without extent along them.
    One of the orders just does not travel in the air and reaches the matched layers."""
    _gmsh()
    blocks = [em.Structure(geometry=em.Box(size=s, center=(0, 0, z)), medium=em.Medium(permittivity=e))
              for s, z, e in (((0.75, em.inf, 0.4), 0.2, 4), ((em.inf, em.inf, 20), -10, 2.25))]
    angle, missed = np.radians(20), 2 * _missed(3, mesh.PER_WAVELENGTH[3])[1] ** 2
    if not wide:               # no elements along the grooves, whose errors would even out in the amplitudes
        missed *= math.sqrt(mesh.PER_PERIOD)
    found = _tilted(blocks, [em.C_0], (1.5, wide), (angle, 0, 0 if across else np.pi / 2))
    for (flux, orders), exact in zip(found, grating(1.5, 0.4, 0.5, 4, 2.25, angle, across)):
        got = orders.power.isel(f=0)
        # the wave comes from the side towards which its angle is counted, and goes the other way
        assert sorted(got.orders_x.values) == sorted(-n for n in exact) and list(got.orders_y) == [0]
        powers = [float(got.sel(orders_x=-n)[0]) for n in exact]
        assert powers == pytest.approx(list(exact.values()), abs=missed)
        assert flux[0] == pytest.approx(sum(exact.values()), abs=missed)


def _cylinder(points, k: float, radius: float, index: float | None, along: bool) -> np.ndarray:
    """The field along the axis of a cylinder in the wave exp(i k x) of size 1, at points ``(n, 2)`` outside
    it: the electric one or, if not ``along``, the magnetic one. ``index`` None is a perfect conductor."""
    from scipy.special import h1vp, hankel1, jv, jvp
    r, turn, out = np.hypot(*points.T), np.arctan2(*points.T[::-1]), np.zeros(len(points), dtype=complex)
    for m in range(-12, 13):
        a, b = k * radius, k * radius * (index or 1.0)
        if index is None:
            c = -jv(m, a) / hankel1(m, a) if along else -jvp(m, a) / h1vp(m, a)
        else:
            q = index if along else 1 / index
            c = (q * jv(m, a) * jvp(m, b) - jvp(m, a) * jv(m, b)) / (
                h1vp(m, a) * jv(m, b) - q * hankel1(m, a) * jvp(m, b))
        out += 1j ** m * (jv(m, k * r) + c * hankel1(m, k * r)) * np.exp(1j * m * turn)
    return out


@pytest.mark.parametrize("turned", [90, 0, 45], ids=["along", "across", "both"])
@pytest.mark.parametrize("index", [2.0, None], ids=["glass", "metal"])
def test_a_cylinder_in_a_flat_domain(index, turned, monkeypatch):
    """A cylinder one wavelength across in a plane wave of 1 W/um^2 whose electric field is along it, across
    it or both, in a domain without extent along it. How thick the mesh is there does not matter."""
    _gmsh()
    wave = em.TFSF(size=(2, 2, em.inf), injection_axis=0, direction="+", pol_angle=math.radians(turned),
                   source_time=em.GaussianPulse(freq0=em.C_0, fwidth=em.C_0 / 10))
    rod = em.Structure(geometry=em.Cylinder(radius=0.5, length=em.inf, axis=2),
                       medium=em.Medium(permittivity=index ** 2) if index else em.PEC)
    sim = _sim((3, 3, 0), [rod], sources=[wave], boundary_spec=em.BoundarySpec(
        x=em.Boundary.pml(), y=em.Boundary.pml(), z=em.Boundary.periodic()), monitors=[
            em.FieldMonitor(size=(1.8, 1.8, 0), freqs=[em.C_0], name="near", colocate=True)])
    # next to the rod the field changes over its radius as well as over the wave
    k, size = 2 * math.pi, math.sqrt(2 * em.ETA_0)
    limit = _missed(2, mesh.PER_WAVELENGTH[2] / math.hypot(1, 1 / (k * 0.5)))[1]                        # 0.05
    found = {}
    for layer in (1.0, 0.1):
        monkeypatch.setattr(mesh, "LAYER", layer)
        near = fem.run(sim)["near"]
        points = np.stack(np.meshgrid(near.Ez.x, near.Ez.y, indexing="ij"), axis=-1).reshape(-1, 2)
        out = (np.hypot(*points.T) > 0.52) & (np.abs(points).max(axis=1) < 1)      # in the box of the source
        for name, share, unit in (("Ez", math.sin(wave.pol_angle), 1),
                                  ("Hz", math.cos(wave.pol_angle), em.ETA_0)):
            got = getattr(near, name).values.ravel()[out] * unit
            # without a phase where the box of the source begins
            exact = _cylinder(points[out], k, 0.5, index, name == "Ez") * np.exp(1j * k) * size * share
            exact *= np.sign((np.conj(exact) @ got).real)
            assert np.linalg.norm(got - exact) < limit * size * math.sqrt(out.sum()), name
            found[name, layer] = got
    for name in ("Ez", "Hz"):
        moved = np.linalg.norm(found[name, 1.0] - found[name, 0.1])
        assert moved < limit / 4 * size * math.sqrt(out.sum())


def test_layers_in_a_domain_that_is_a_line():
    """Three layers, one with loss, in a domain without extent along x and y, against the product of their
    matrices."""
    _gmsh()
    eps, thick, f = [4.0, 2.0 + 0.5j, 9.0], [0.3, 0.5, 0.2], [0.8 * em.C_0, em.C_0]
    media = [em.Medium(permittivity=4), em.Medium(
        permittivity=2, conductivity=2 * math.pi * em.C_0 * 0.5 * em.EPSILON_0), em.Medium(permittivity=9)]
    ends = np.cumsum([-0.5, *thick])
    layers = [em.Structure(geometry=em.Box.from_bounds((-em.inf, -em.inf, a), (em.inf, em.inf, b)), medium=m)
              for a, b, m in zip(ends, ends[1:], media)]
    wave = em.PlaneWave(size=(em.inf, em.inf, 0), center=(0, 0, -1), direction="+", pol_angle=0.3,
                        source_time=em.GaussianPulse(freq0=em.C_0, fwidth=em.C_0 / 5))
    sides = em.BoundarySpec(x=em.Boundary.periodic(), y=em.Boundary.periodic(), z=em.Boundary.pml())
    sim = _sim((0, 0, 3), layers, sources=[wave], boundary_spec=sides, monitors=[
        em.FluxMonitor(size=(em.inf, em.inf, 0), center=(0, 0, z), freqs=f, name=name)
        for name, z in (("back", -1.2), ("on", 1))])
    data = fem.run(sim)
    # a monitor is a point here: its error is that of the two fields there                            # 6e-3
    missed = 2 * _missed(2, mesh.ON_A_LINE * mesh.PER_WAVELENGTH[2])[1]
    for n, freq in enumerate(f):
        k, chain = 2 * math.pi * freq / em.C_0, np.eye(2)
        for e, d in zip(eps, thick):
            e = e.real + 1j * e.imag * em.C_0 / freq if isinstance(e, complex) else e
            root = np.sqrt(complex(e))
            turn = k * root * d
            chain = chain @ [[np.cos(turn), -1j * np.sin(turn) / root],
                             [-1j * root * np.sin(turn), np.cos(turn)]]
        (a, b), (c, d) = chain
        through, back = 2 / (a + b + c + d), (a + b - c - d) / (a + b + c + d)
        assert float(data["on"].flux[n]) == pytest.approx(abs(through) ** 2, abs=missed)
        assert float(data["back"].flux[n]) == pytest.approx(-abs(back) ** 2, abs=missed)


@pytest.mark.parametrize("number", [0, 1], ids=["along", "across"])
def test_a_mode_in_a_flat_domain_by_both_solvers(number, tmp_path, monkeypatch):
    """A slab with a gap, in which the first mode has its electric field along the axis without extent and
    the second one across it: 1 W for each um of the axis goes in, and the two solvers agree on what comes
    back, on what goes on and on the field there."""
    _gmsh()
    pytest.importorskip("cupy")
    from openem.nb import backend
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    f, across, spec = em.C_0 / 1.55, {"size": (0, 5, em.inf)}, em.ModeSpec(num_modes=2)
    core = em.Medium(permittivity=2.5 ** 2)
    parts = [em.Structure(geometry=em.Box(center=(s * 25.3, 0, 0), size=(50, 0.5, em.inf)), medium=core)
             for s in (-1, 1)]
    source = em.ModeSource(center=(-3, 0, 0), direction="+", mode_index=number, mode_spec=spec, **across,
                           source_time=em.GaussianPulse(freq0=f, fwidth=f / 10))
    sim = em.Simulation(
        size=(8, 6, 0), medium=em.Medium(permittivity=1.45 ** 2), structures=parts, sources=[source],
        run_time=2e-12, grid_spec=em.GridSpec.uniform(dl=0.02), boundary_spec=em.BoundarySpec(
            x=em.Boundary.pml(), y=em.Boundary.pml(), z=em.Boundary.periodic()), monitors=[
                em.ModeMonitor(center=(-2, 0, 0), freqs=[f], mode_spec=spec, name="modes", **across),
                em.FluxMonitor(center=(3, 0, 0), freqs=[f], name="power", **across),
                em.FieldMonitor(center=(3, 0, 0), size=(0, 2, 0), freqs=[f], name="field", colocate=True)])
    found = []
    for data in (fem.run(sim), backend.run(sim, verbose=False)):
        amps = data["modes"].amps.isel(f=0)
        assert np.abs(amps.sel(direction="+").values) == pytest.approx(np.eye(2)[number], abs=1e-3)
        field = getattr(data["field"], "Ey" if number else "Ez")
        found.append([np.abs(amps.sel(direction="-", mode_index=number).item()) ** 2,
                      float(data["power"].flux[0]), float(np.abs(field.sel(y=0, method="nearest")).item())])
    ours, steps = found
    assert ours[0] == pytest.approx(steps[0], rel=0.02) and ours[1:] == pytest.approx(steps[1:], rel=0.02)


def test_what_a_flat_domain_refuses():
    """Waves and ports that make no sense there, and a medium through which the phase runs backwards."""
    _gmsh()
    sides = em.BoundarySpec(x=em.Boundary.pml(), y=em.Boundary.pml(), z=em.Boundary.periodic())
    pulse = em.GaussianPulse(freq0=em.C_0, fwidth=em.C_0 / 10)
    wave = em.TFSF(size=(2, 2, em.inf), injection_axis=0, direction="+", source_time=pulse)
    flat = _sim((3, 3, 0), sources=[wave], boundary_spec=sides, monitors=[
        em.FluxMonitor(size=(0, 2, em.inf), freqs=[em.C_0], name="power")])
    tilted = wave.updated_copy(angle_theta=0.3, angle_phi=math.pi / 2)
    with pytest.raises(ValueError, match="no extent along z, and the plane wave travels along it"):
        fem.run(flat.updated_copy(sources=[tilted]))
    with pytest.raises(NotImplementedError, match="wave ports and mode sources only"):
        fem.run(flat.updated_copy(sources=()), [LumpedPort("in", (0, 0, 0), (0, 1, 1), 1)], [em.C_0])
    charges = {"coeffs": [(math.sqrt(2) * em.C_0, 1e-5 * em.C_0)]}
    backwards = em.Drude(**charges, permeability=em.Drude(**charges))
    half = em.Structure(geometry=em.Box(center=(0, 0, 5), size=(em.inf, em.inf, 10)), medium=backwards)
    ahead = em.PlaneWave(size=(em.inf, em.inf, 0), center=(0, 0, -1), direction="+", source_time=pulse)
    sides = em.BoundarySpec(x=em.Boundary.periodic(), y=em.Boundary.periodic(), z=em.Boundary.pml())
    with pytest.raises(NotImplementedError, match="the phase of a wave there runs against its power"):
        fem.run(_sim((0, 0, 3), [half], sources=[ahead], boundary_spec=sides), freqs=[em.C_0])



@pytest.mark.parametrize("across", [False, True], ids=["along", "across"])
@pytest.mark.parametrize("shape", ["sine", "rods"])
def test_the_orders_of_published_gratings(shape, across):
    """D. Maystre and E. Popov, "Integral Method for Gratings", in Gratings: Theory and Numeric Applications,
    2nd edition (2014), tables 4.1 and 4.6: a conductor with a sinusoidal surface, and elliptic rods.

    The facets are laid so that what counts most is as in the smooth shape: the first harmonic of a cosine
    drawn with n straight pieces to a period is smaller by sinc(1/n)^2, and an ellipse with n corners by
    sinc(2/n) in its area."""
    _gmsh()
    n = 24
    if shape == "sine":                                     # the order -1 that returns
        x, height = np.linspace(-0.6, 0.6, 2 * n + 1), 0.18 / 2 / np.sinc(1 / n) ** 2
        outline = [*zip(x, height * np.cos(2 * np.pi * x / 0.6)), (0.6, -0.3), (-0.6, -0.3)]
        period, angle, medium, side, order, printed = 0.6, 30, em.PEC, 0, 1, (0.4659, 0.9579)
    else:                                                   # what goes straight on
        turn, grown = 2 * np.pi * (np.arange(n) + 0.5) / n, np.sinc(2 / n) ** -0.5
        outline = [*zip(0.3 * grown * np.cos(turn), 0.2 * grown * np.sin(turn))]
        period, angle, side, order, printed = 0.8, 20, 1, 0, (0.2070, 0.8187)
        medium = em.Medium(permittivity=1.4 ** 2)
    body = em.Structure(geometry=em.PolySlab(vertices=outline, axis=1, slab_bounds=(-em.inf, em.inf)),
                        medium=medium)
    turned = 0 if across else np.pi / 2
    found = _tilted([body], [em.C_0 / 0.6], (period, 0.2), (np.radians(angle), 0, turned))
    missed = 2 * _missed(3, mesh.PER_WAVELENGTH[3])[1] ** 2
    power = found[side][1].power.isel(f=0).sel(orders_x=order)
    assert float(power.sum()) == pytest.approx(printed[across], abs=missed + 5e-5)   # with four digits
    assert sum(float(o.power.sum()) for _, o in found) == pytest.approx(1, abs=missed)


# --- descriptions ---------------------------------------------------------------------------------

def _plates(**more):
    """Two plates 20 mm wide and 5 mm apart with a lossy filling, and a port at either end."""
    return {"unit": "mm", "solver": "fem", "frequency": {"min": 0.5, "max": 3, "points": 101},
            "objects": [{"name": "filling", "shape": "box", "center": [0, 0, 0], "size": [60, 30, 10],
                         "material": {"permittivity": 2.25, "loss_tangent": 0.02}}],
            "ports": [{"name": n, "center": [x, 0, 0], "size": [0, 20, 5], "voltage_axis": "z",
                       "impedance": z} for n, x, z in (("a", -25, 50), ("b", 25, 20))], "drive": "all",
            "monitors": [{"name": "through", "type": "flux", "center": [0, 0, 0], "size": [0, 20, 5]},
                         {"name": "cut", "type": "field", "center": [0, 0, 0], "size": [50, 0, 5]}],
            "domain": {"center": [0, 0, 0], "size": [50, 20, 5]}, "mesh": {"order": 3},
            "boundaries": {"x": "pmc", "y": "pmc", "z": "pec"}, **more}


def _of_plates(freqs):
    """The impedances (ohm) between the two ports of :func:`_plates`, ``(frequencies, 2, 2)``."""
    index = np.sqrt(2.25 * (1 - 0.02j))                                # as exp(+i w t) has it
    t = 2 * np.pi * freqs / 299792458.0 * index * 0.05
    both = np.array([[np.cos(t), np.ones_like(t)], [np.ones_like(t), np.cos(t)]])
    return np.moveaxis(both * em.ETA_0 / index * 5 / 20 / (1j * np.sin(t)), -1, 0)


def test_a_description_runs_with_finite_elements(tmp_path):
    """The same files as from FDTD, and the exact curve from a few solutions."""
    from openem import rf
    from openem.ui import studio
    _gmsh()
    said, d = [], _plates(monitors=_plates()["monitors"][1:])
    expected = studio.preview(d)["report"]["expected"]
    info = studio.run(d, tmp_path, lambda text: said.append(text))
    # the mesh is the one that was counted, and only the unknowns at the rims of conductors are guessed
    assert expected["tetrahedra"] == info["cells"]
    assert expected["unknowns"] == pytest.approx(info["unknowns"], rel=0.05)
    got, z = rf.load(tmp_path / "ports.npz"), _of_plates(np.linspace(0.5e9, 3e9, 101))
    r, g = np.diag([50.0, 20.0]), np.diag([50 ** -0.5, 20 ** -0.5])
    exact = g @ (z - r) @ np.linalg.inv(z + r) @ np.linalg.inv(g)
    assert np.abs(got.s - exact).max() < 1e-3
    assert info["time_steps"] == 0 and info["cells"] > 10 and info["solutions"] < 30
    assert sum("GHz" in text for text in said) == info["solutions"]
    shown = studio.results(tmp_path)
    assert [f["monitor"] for f in shown["fields"]] == ["cut", "cut"] and shown["driven"] == ["a", "b"]
    assert np.max(shown["fields"][0]["abs"]) > 0


def test_one_cell_of_an_array_that_steers_its_beam():
    """What comes back at a strip with a port in it when all its neighbours along x are driven 70 degrees
    later, one after the other: from a cell with this phase between its sides, and from one of two strips and
    140 degrees in which both are driven by themselves."""
    _gmsh()

    def driven(number, phase):
        at = [10.0 * (n - (number - 1) / 2) for n in range(number)]
        half = [{"name": f"half {x:g} {s}", "shape": "box", "center": [x, 3.5 * s, 0], "size": [1, 6, 0],
                 "material": "pec"} for x in at for s in (-1, 1)]
        d = {"unit": "mm", "solver": "fem", "frequency": {"min": 9, "max": 10, "points": 2, "unit": "GHz"},
             "objects": half, "ports": [{"name": f"p{n}", "center": [x, 0, 0], "size": [1, 1, 0],
                                         "voltage_axis": "y", "impedance": 70} for n, x in enumerate(at)],
             "drive": "all", "domain": {"center": [0, 0, 0], "size": [10 * number, 16, 10]},
             "mesh": {"order": 3}, "boundaries": {"x": "periodic", "y": "periodic", "phase": {"x": phase}}}
        return fem.run(d).s
    one, two = driven(1, 70)[:, 0, 0], driven(2, 140)
    # both are twice as good as the field, whose error is that of a wave and of the ends of the strips
    assert np.abs(one - two[:, 0, 0] - two[:, 0, 1] * np.exp(-1j * np.radians(70))).max() < 0.01
    assert np.abs(two[:, 0, 1]).min() > 0.1


def test_a_description_of_a_wave_at_an_angle(tmp_path):
    """A plate under a wave whose electric field lies along it: what comes back of it, as the order 0, and the
    angles over the band."""
    from openem.ui import studio
    _gmsh()
    f0, angle, d, eps = 10e9, np.radians(40), 6e-3, 3.0
    plate = {"unit": "mm", "solver": "fem", "frequency": {"min": 9, "max": 11, "points": 3, "unit": "GHz"},
             "objects": [{"name": "plate", "shape": "box", "center": [0, 0, 0], "size": [12, 12, 1e3 * d],
                          "material": {"permittivity": eps}}],
             "sources": [{"type": "plane_wave", "axis": "z", "direction": "-", "position": 18,
                          "polarization": "y", "angle": 40, "towards": "x"}],
             "monitors": [{"name": "back", "type": "diffraction", "axis": "z", "position": 22,
                           "direction": "+"}],
             "domain": {"center": [0, 0, 0], "size": [12, 12, 50]}, "mesh": {"order": 3},
             "boundaries": {"x": "periodic", "y": "periodic"}}
    studio.run(plate, tmp_path)
    (found,), f = studio.results(tmp_path)["diffraction"], np.array([9e9, f0, 11e9])
    along = np.sin(angle) * f0 / f
    y0, y1 = np.sqrt(1 - along ** 2), np.sqrt(eps - along ** 2)
    turn = 2 * np.pi * f / 299792458.0 * d * y1
    back = 1 / (1 + (2 * y0 * y1 / ((y0 ** 2 - y1 ** 2) * np.sin(turn))) ** 2)
    missed = 2 * _missed(3, mesh.PER_WAVELENGTH[3])[1] ** 2             # of a power, as above
    assert found["orders"] == [[0, 0]] and found["power"][0] == pytest.approx(list(back), abs=missed)
    assert found["angle"][0] == pytest.approx(list(np.degrees(np.arcsin(along))), abs=0.01)


def test_a_wave_that_turns_on_glass(tmp_path):
    """Of a wave that turns to the right |(r_s + r_p) / 2|^2 goes on turning so and |(r_s - r_p) / 2|^2 turns
    the other way, with Fresnel's coefficients (M. Born and E. Wolf, Principles of Optics, section 1.5)."""
    from test_circular_waves import cell

    from openem.ui import studio
    _gmsh()
    n, angle = 1.5, math.radians(45)
    studio.run({**cell("z", "-", "right", 45, "x", n * n), "solver": "fem", "mesh": {"order": 3}}, tmp_path)
    c, d = math.cos(angle), math.sqrt(1 - (math.sin(angle) / n) ** 2)
    power, missed = 2 * math.sqrt(n * c * d), 2 * _missed(3, mesh.PER_WAVELENGTH[3])[1] ** 2
    for name, s, p in (("back", (c - n * d) / (c + n * d), (n * c - d) / (n * c + d)),
                       ("on", power / (c + n * d), power / (d + n * c))):
        found, = (m for m in studio.results(tmp_path)["diffraction"] if m["monitor"] == name)
        right, whole = np.sum(found["right"]), np.sum(found["power"])
        assert right == pytest.approx((s + p) ** 2 / 4, abs=missed)
        assert whole - right == pytest.approx((s - p) ** 2 / 4, abs=missed)


def test_a_large_mesh_is_counted_on_a_coarser_one(monkeypatch):
    """Elements half as long are eight times as many. Those at a surface lie less densely, and the coarser the
    mesh, the more of all they are: the count is too high, by a share that falls with the element size."""
    _gmsh()
    sim = _sim((3, 3, 3), [em.Structure(geometry=em.Sphere(radius=1), medium=BOARD)], boundary_spec=PEC_WALLS)
    exact = np.array(mesh.count(sim, [em.C_0 / 2], density=2)[:2])
    assert 2e4 < exact[0] < mesh.COUNTED
    over = []
    for part in (20, 3):
        monkeypatch.setattr(mesh, "COUNTED", exact[0] / part)
        over.append(np.array(mesh.count(sim, [em.C_0 / 2], density=2)[:2]) / exact - 1)
    assert np.all(np.abs(over[1]) < 0.25) and np.all(np.abs(over[1]) < np.abs(over[0]))
    with pytest.raises(ValueError, match="density"):
        mesh.count(sim, [em.C_0 / 2], max_elements=100)


def test_ports_driven_together():
    """As the sum of the solutions with one port driven, here the exact ones."""
    _gmsh()
    drive = {"together": [{"port": "a"}, {"port": "b", "amplitude": 0.5, "phase": 90, "delay": 1e-10}]}
    got = fem.run(_plates(drive=drive, frequency={"min": 0.5, "max": 3, "points": 6}))
    f = np.linspace(0.5e9, 3e9, 6)
    source = np.array([np.ones(6), 0.5j * np.exp(-2j * np.pi * f * 1e-10)]).T
    z, r = _of_plates(f), np.diag([50.0, 20.0])
    current = np.linalg.solve(z + r, source[..., None])
    volts = (z @ current)[..., 0].T
    assert np.allclose(got.source, source.T) and np.allclose(got.v, volts, atol=1e-4)
    assert np.allclose(got.reflection, 2 * volts / source.T - 1, atol=1e-3)
    through = np.ravel(got.sim_data["through"].flux.values)
    here = 0.5 * np.real(got.v[0] * np.conj(got.i[0]))
    there = -0.5 * np.real(got.v[1] * np.conj(got.i[1]))
    assert np.all((through < here) & (through > there))             # the filling takes the rest


def test_all_resonances_of_a_band(tmp_path):
    """A box with a lossy, magnetic filling and two sides of one length: pairs of modes at one frequency are
    found."""
    from openem.ui import studio
    _gmsh()
    size, eps, mu = np.array([30.0, 20.0, 20.0]), 1.25, 1.6
    d = {"unit": "mm", "solver": "fem", "frequency": {"min": 4, "max": 9.5, "points": 3}, "resonances": {},
         "objects": [{"shape": "box", "center": [0, 0, 0], "size": [40, 40, 40],
                      "material": {"permittivity": eps, "permeability": mu, "loss_tangent": 0.01}}],
         "domain": {"center": [0, 0, 0], "size": size.tolist()}, "mesh": {"order": 3},
         "boundaries": {"x": "pec", "y": "pec", "z": "pec"},
         "monitors": [{"name": "cut", "type": "field", "center": [0, 0, 1], "size": [30, 20, 0]}]}
    exact = []
    for m in np.ndindex(7, 7, 7):
        kinds = 2 - m.count(0) if m.count(0) < 2 else 0              # of both kinds, if no number is zero
        exact += [299792458.0 / 2 * np.linalg.norm(m / size) * 1e3 / math.sqrt(eps * mu)] * kinds
    exact = np.array(sorted(f for f in exact if 4e9 < f < 9.5e9))
    studio.run(d, tmp_path)
    shown = studio.results(tmp_path)
    got = np.array([[r["frequency_hz"], r["quality_factor"], r["strength"]] for r in shown["rings"]]).T
    assert len(exact) > 6 and np.sum(np.diff(exact) < 1) >= 2
    assert np.allclose(got[0], exact, rtol=1e-3) and np.allclose(got[1], 100, rtol=1e-3)
    assert got[2].max() == 1 and got[2].min() > 1e-3
    assert [f["run"] for f in shown["fields"]] == [f"{f / 1e9:.6g} GHz" for f in got[0]]
