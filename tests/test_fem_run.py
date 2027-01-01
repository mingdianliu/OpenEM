# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""openem.fem on the objects of a simulation: meshes, ports, plane waves, monitors and resonances.

The mesh needs Gmsh; the tests that make one are skipped without it.
"""

import math
from dataclasses import replace

import numpy as np
import pytest
from fem_exact import full_box, sphere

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
    bloch = em.Boundary(minus=em.BlochBoundary(bloch_vec=0.1), plus=em.BlochBoundary(bloch_vec=0.1))
    with pytest.raises(NotImplementedError, match="periodic sides without a phase"):
        mesh.Frame(_sim((1, 1, 1), boundary_spec=em.BoundarySpec(x=bloch)), 1.0)
    with pytest.raises(NotImplementedError, match="three-dimensional"):
        mesh.Frame(_sim((1, 1, 0)), 1.0)
    with pytest.raises(NotImplementedError, match="give the layer its thickness"):
        mesh.kind(em.Medium2D(ss=AIR, tt=AIR))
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
    with pytest.raises(NotImplementedError, match="permeability"):
        solve.modes(_sim((1, 1, 1), medium=em.Medium(permeability=2)), near=1e14)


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

def _strip_edges(near) -> list:
    """The clearances in um of the edges at y = -0.5 and 0.5 of a strip of 2 x 1 um in the plane z = 0."""
    strip = em.Structure(geometry=em.Box(size=(2, 1, 0)), medium=em.PEC)
    sim = _sim((4, 4, 4), [strip, em.Structure(geometry=near, medium=em.PEC)], boundary_spec=PEC_WALLS)
    gmsh = mesh.library()
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        frame = mesh.Frame(sim, 1.0)
        pieces = mesh._cut(gmsh, sim, frame, ())
        edges = mesh._sharp_edges(gmsh.model, pieces)
        found = mesh._clearance(gmsh.model, edges, pieces)
    finally:
        gmsh.finalize()
    middle = np.array([points[2] for _, points, _ in edges]) * frame.unit
    return [found[int(np.argmin(np.linalg.norm(middle - [0, y, 0], axis=1)))] * frame.unit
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
        _solid([board, strip], ports=[port], freq=em.C_0 / 8, symmetry=(0, 0, 1))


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
    got = fem.modes(sim, near=f, order=3, density=2)
    assert got.freqs[0] == pytest.approx(f * (1 - 0.5 / q), rel=3e-6)
    assert got.q[0] == pytest.approx(q, rel=3e-4)
    middle = got.data[0]["middle"]
    assert abs(middle.Ey.values).max() > 0.9 > 0.1 > abs(middle.Ex.values).max()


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
    data = fem.run(sim, order=3, density=1.3)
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
    for part in (slice(0, 3), slice(3, 6)):
        a, b = got[:, part], exact[:, part] * amplitude * np.exp(1.5j * k)
        assert np.linalg.norm(a - b) < 0.02 * np.linalg.norm(b)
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
