# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""PECMedium, a perfect electric conductor: a staircased implementation where E is identically 0 on
the masked cells.

Two criteria with no free parameters:

1. A PEC slab in vacuum reflects everything: ``|R| = 1`` to within 1e-3, and the field behind the
   slab is 0 (below 1e-6 relative, though it should be exactly 0, since once the slab spans the
   cross section no difference path can get around it).
2. A scene with no PEC is bitwise unchanged: an empty mask modifies no coefficient, and two runs of
   the same scene are bitwise identical.

The mask convention (tidy3d's eps sampling returns ``pec_val = -1e8`` for PEC) is locked by a
separate test: the mask must be exactly "the Yee sample point of that component lies inside the PEC
geometry".
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

td = pytest.importorskip("tidy3d")

from openem import scene as scene_mod
from openem.scene import media

F0 = 2.0e14
DL = 0.05
#: z extent of the slab; 0.35 lands exactly on a primal boundary of the 0.05 grid
SLAB_LO, SLAB_HI = 0.35, 0.65


def _slab_sim(pec: bool) -> "td.Simulation":
    """Vacuum plus a slab spanning the cross section; with ``pec=False`` the slab becomes vacuum, as
    the reference scene.
    """
    med = td.PECMedium() if pec else td.Medium(permittivity=1.0)
    zc, zs = 0.5 * (SLAB_LO + SLAB_HI), SLAB_HI - SLAB_LO
    freqs = [0.8 * F0, F0, 1.2 * F0]
    return td.Simulation(
        size=(8 * DL, 8 * DL, 4.0), run_time=1.5e-13,
        grid_spec=td.GridSpec.uniform(dl=DL),
        structures=[td.Structure(
            geometry=td.Box(center=(0, 0, zc), size=(td.inf, td.inf, zs)),
            medium=med)],
        sources=[td.PlaneWave(
            center=(0, 0, -0.9), size=(td.inf, td.inf, 0), direction="+",
            pol_angle=0.0,
            source_time=td.GaussianPulse(freq0=F0, fwidth=0.25 * F0))],
        monitors=[
            td.FluxMonitor(center=(0, 0, -1.3), size=(td.inf, td.inf, 0),
                           freqs=freqs, name="back"),
            td.FluxMonitor(center=(0, 0, -0.4), size=(td.inf, td.inf, 0),
                           freqs=freqs, name="net"),
            td.FluxMonitor(center=(0, 0, 1.2), size=(td.inf, td.inf, 0),
                           freqs=freqs, name="trans"),
        ],
        boundary_spec=td.BoundarySpec(
            x=td.Boundary.periodic(), y=td.Boundary.periodic(),
            z=td.Boundary.pml()),
        subpixel=False)


def test_pec_scene_builds_with_mask_and_sane_eps():
    """A PEC structure is accepted, the eps arrays are cleaned (no pec_val remains), and the mask is
    non-empty on all three components.
    """
    sc = scene_mod.from_simulation(_slab_sim(pec=True))
    assert sc.any_pec
    for eps in (sc.eps_ex, sc.eps_ey, sc.eps_ez):
        np.testing.assert_array_equal(eps, 1.0)     # vacuum plus the cleaned slab
    for idx in (sc.pec_ex, sc.pec_ey, sc.pec_ez):
        assert idx.size > 0
    # The slab is 6 cells thick and spans the cross section: Ez, sampled at cell centers, has one
    # layer fewer than Ex and Ey, which are sampled on edges
    nx, ny, _ = sc.shape
    assert sc.pec_ex.size % (nx * ny) == 0


def test_pec_slab_reflects_everything_and_blocks_everything():
    """Criterion 1: |R| = 1 to within 1e-3, and everything behind the slab, both the monitor and the
    final field, is 0.
    """
    pytest.importorskip("cupy")
    from openem import flux as flux_mod
    from openem import solver
    from openem.device import Kernels

    sc = scene_mod.from_simulation(_slab_sim(pec=True))
    res = solver.run(sc, use_shutoff=False, kernels=Kernels(), verbose=False,
                     return_fields=True)

    back = flux_mod.plane_flux(res.phasors["back"].data, sc.grid)   # reflection, travelling -z
    net = flux_mod.plane_flux(res.phasors["net"].data, sc.grid)     # incident minus reflected
    trans = flux_mod.plane_flux(res.phasors["trans"].data, sc.grid)
    p_in = net + np.abs(back)              # back travels -z, so take its absolute value
    r_amp = np.sqrt(np.abs(back) / p_in)
    assert np.all(np.abs(r_amp - 1.0) < 1e-3), f"|R| = {r_amp}"
    # Flux behind the slab: the field is identically 0, so the DFT is too, exactly. Far stronger than
    # the 1e-6 criterion.
    assert np.all(np.abs(trans) <= 1e-12 * p_in), f"transmission {trans / p_in}"

    # Final field: E is exactly 0 on the PEC cells, and every component is exactly 0 in the region
    # behind the slab, with a two-cell margin
    for comp, idx in (("Ex", sc.pec_ex), ("Ey", sc.pec_ey), ("Ez", sc.pec_ez)):
        vals = res.fields[comp].ravel()[idx]
        assert np.all(vals == 0.0), f"{comp} is non-zero on a PEC cell: max {np.abs(vals).max()}"
    k_hi = int(np.searchsorted(sc.grid.z.edges, SLAB_HI * 1e-6 * 1.0000001)) + 2
    peak = max(float(np.abs(res.fields[c]).max()) for c in res.fields)
    behind = max(float(np.abs(res.fields[c][:, :, k_hi:]).max()) for c in res.fields)
    assert behind <= 1e-6 * peak, f"residual behind the slab {behind:.3e} against a peak of {peak:.3e}"


def test_no_pec_scene_is_bitwise_unchanged():
    """Criterion 2: a scene with no PEC (a None mask) is bitwise identical to one with empty mask
    arrays, i.e. a single code path.
    """
    pytest.importorskip("cupy")
    from openem import solver
    from openem.device import Kernels

    sc = scene_mod.from_simulation(_slab_sim(pec=False))
    assert not sc.any_pec and sc.pec_ex is None
    empty = np.zeros(0, dtype=np.int64)
    sc2 = replace(sc, pec_ex=empty, pec_ey=empty.copy(), pec_ez=empty.copy())
    k = Kernels()
    r1 = solver.run(sc, use_shutoff=False, kernels=k, verbose=False)
    r2 = solver.run(sc2, use_shutoff=False, kernels=k, verbose=False)
    for name in r1.phasors:
        np.testing.assert_array_equal(r1.phasors[name].data, r2.phasors[name].data)


def test_pec_mask_is_yee_point_sampling():
    """The mask equals "the Yee sample point of that component lies inside the PEC geometry",
    exactly, component by component.
    """
    r = 0.2371                        # deliberately a radius that never ties with a sample point
    sim = td.Simulation(
        size=(1, 1, 1), run_time=1e-13, grid_spec=td.GridSpec.uniform(dl=DL),
        structures=[td.Structure(geometry=td.Sphere(center=(0, 0, 0), radius=r),
                                 medium=td.PECMedium())],
        sources=[td.PointDipole(center=(0, 0, 0.4), polarization="Ex",
                                source_time=td.GaussianPulse(freq0=F0,
                                                             fwidth=0.25 * F0))],
        boundary_spec=td.BoundarySpec.all_sides(boundary=td.Periodic()),
        subpixel=False)
    sc = scene_mod.from_simulation(sim)
    for comp, idx in _marked(sim):
        g = sim.grid.yee.grid_dict[comp]
        x, y, z = (np.asarray(getattr(g, ax), dtype=np.float64)[: n]
                   for ax, n in zip("xyz", sc.shape))
        inside = (x[:, None, None] ** 2 + y[None, :, None] ** 2
                  + z[None, None, :] ** 2) < r ** 2
        np.testing.assert_array_equal(idx, np.flatnonzero(inside.ravel()),
                                      err_msg=f"the {comp} mask disagrees with the point-sampling convention")


def test_pec_background_fails_closed():
    sim = _slab_sim(pec=False).updated_copy(medium=td.PECMedium())
    with pytest.raises(NotImplementedError, match="background"):
        media.refuse_unsupported(sim)


def test_serialize_roundtrip_keeps_pec_and_projection():
    from openem import serialize
    from openem.model import ProjectionMonitor
    import tempfile, pathlib

    sc = scene_mod.from_simulation(_slab_sim(pec=True))
    sc = replace(sc, projection_monitors=[ProjectionMonitor(
        name="ff", surface_names=("ff__n2f_x-", "ff__n2f_x+"),
        normal_dirs=("-", "+"))])
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "scene.npz"
        serialize.save(sc, p)
        back = serialize.load(p)
    for f in ("pec_ex", "pec_ey", "pec_ez"):
        np.testing.assert_array_equal(getattr(back, f), getattr(sc, f))
    assert back.projection_monitors == sc.projection_monitors


# ---------------------------------------------------------------------------------------------
# A face of a conductor on a grid line
# ---------------------------------------------------------------------------------------------

#: Half the side of a post and its centre along y. Tidy3D keeps a box as centre and size and
#: takes a point as inside when its distance from the centre is at most half the size; with
#: these numbers that leaves out the grid lines of both faces of the box across y, by the last
#: bit.
POST_HALF, POST_Y = 129.153 / 2, 2032.0
POST_LO = (1148.1235, POST_Y - POST_HALF, -101.6)
POST_HI = (1277.2765, POST_Y + POST_HALF, 0.0)


def _post_sim(geometry, media_of=None, corners=(POST_LO, POST_HI)) -> "td.Simulation":
    """Conductors in air on a grid that has six cells across the post between ``corners`` along
    every axis and six more on each side, with lines on the faces."""
    lo, hi = (np.array(b) for b in td.Box.from_bounds(*corners).bounds)
    lines = []
    for d in range(3):
        step = (hi[d] - lo[d]) / 6
        lines.append(np.concatenate([lo[d] - step * np.arange(6, 0, -1),
                                     np.linspace(lo[d], hi[d], 7),
                                     hi[d] + step * np.arange(1, 7)]))
    geometries = geometry if isinstance(geometry, (list, tuple)) else [geometry]
    media_of = media_of or [td.PECMedium()] * len(geometries)
    sim = td.Simulation(
        center=tuple(0.5 * (x[0] + x[-1]) for x in lines),
        size=tuple(x[-1] - x[0] for x in lines), run_time=1e-13,
        grid_spec=td.GridSpec(**{f"grid_{name}": td.CustomGridBoundaries(coords=x)
                                 for name, x in zip("xyz", lines)}),
        structures=[td.Structure(geometry=g, medium=m) for g, m in zip(geometries, media_of)],
        sources=[td.PointDipole(center=(lines[0][2], lines[1][2], lines[2][2]),
                                polarization="Ex",
                                source_time=td.GaussianPulse(freq0=5e9, fwidth=1e9))],
        boundary_spec=td.BoundarySpec.all_sides(boundary=td.Periodic()))
    for d, name in enumerate("xyz"):          # the faces of the post are grid lines, to the bit
        assert lo[d] in np.asarray(sim.grid.boundaries.to_dict[name])
        assert hi[d] in np.asarray(sim.grid.boundaries.to_dict[name])
    return sim


def _marked(sim):
    """The components that are conducting by what lies at their places, before the steps of a round
    surface are closed."""
    from openem.scene import media

    copy = media.pec_point_sample_sim(sim)
    return [(comp, np.flatnonzero(media.conducting(copy, key).ravel()))
            for comp, key in zip(("Ex", "Ey", "Ez"), media.COORD_KEYS)]


def _positions(sim, sc, comp):
    g = sim.grid.yee.grid_dict[comp]
    return [np.asarray(getattr(g, ax), dtype=np.float64)[:n] for ax, n in zip("xyz", sc.shape)]


def _within(p, lo, hi):
    return (p >= lo - 1e-6) & (p <= hi + 1e-6)


def test_the_components_on_the_faces_of_a_conducting_box_are_conducting():
    """A box whose faces are grid lines holds every field component that lies in it or on its
    faces: seven lines by seven lines by six cells for each of the three components. Asked only
    at the place of each component, this post lacked the two lines of its faces across y and
    stood two cells narrower than drawn."""
    sim = _post_sim(td.Box.from_bounds(POST_LO, POST_HI))
    sc = scene_mod.from_simulation(sim)
    lo, hi = (np.array(b) for b in sim.structures[0].geometry.bounds)
    for comp, idx in (("Ex", sc.pec_ex), ("Ey", sc.pec_ey), ("Ez", sc.pec_ez)):
        x, y, z = _positions(sim, sc, comp)
        inside = (_within(x, lo[0], hi[0])[:, None, None]
                  & _within(y, lo[1], hi[1])[None, :, None]
                  & _within(z, lo[2], hi[2])[None, None, :])
        assert int(inside.sum()) == 6 * 7 * 7
        np.testing.assert_array_equal(idx, np.flatnonzero(inside.ravel()),
                                      err_msg=f"{comp} of the post")


@pytest.mark.parametrize("shape", ["cylinder", "polygon"])
def test_the_components_on_the_ends_of_a_round_or_polygonal_conductor_are_conducting(shape):
    """The two ends of a cylinder and of a polygon slab are flat faces as well. With its axis
    along y the conductor ends on the same two grid lines as the post, and the components that
    lie on those planes within its section belong to it."""
    c = (0.5 * (POST_LO[0] + POST_HI[0]), POST_Y, 0.5 * (POST_LO[2] + POST_HI[2]))
    r = 40.37                             # a radius and corners that no sample point ties with
    if shape == "cylinder":
        geometry = td.Cylinder(center=c, radius=r, length=2 * POST_HALF, axis=1)

        def section(x, z):
            return (x - c[0]) ** 2 + (z - c[2]) ** 2 < r ** 2
    else:
        geometry = td.PolySlab(vertices=[(c[0] - r, c[2] - r), (c[0] + r, c[2] - r),
                                         (c[0] + r, c[2] + r), (c[0] - r, c[2] + r)],
                               axis=1, slab_bounds=(POST_Y - POST_HALF, POST_Y + POST_HALF))

        def section(x, z):
            return (np.abs(x - c[0]) < r) & (np.abs(z - c[2]) < r)
    sim = _post_sim(geometry)
    sc = scene_mod.from_simulation(sim)
    lo, hi = POST_Y - POST_HALF, POST_Y + POST_HALF
    for comp, idx in _marked(sim):
        x, y, z = _positions(sim, sc, comp)
        inside = (section(x[:, None, None], z[None, None, :])
                  & _within(y, lo, hi)[None, :, None])
        on_ends = inside & ((np.abs(y - lo) < 1e-6) | (np.abs(y - hi) < 1e-6))[None, :, None]
        assert comp == "Ey" or on_ends.any()      # the components across y lie between the planes
        np.testing.assert_array_equal(idx, np.flatnonzero(inside.ravel()),
                                      err_msg=f"{comp} of the {shape}")


@pytest.mark.parametrize("y0", [2032.0, 1524.0])
def test_a_round_conductor_holds_the_lines_where_it_touches_the_grid_lines_around_it(y0):
    """A cylinder as wide as the post touches the four grid lines of its bounding box, each
    along a line through its axis. The components on those lines lie on its curved surface, at
    the radius to the last bit, and belong to it wherever it stands: 29 lines along the axis
    through each of the six cells. Asked only at the place of each component, the cylinder at
    the first place had 25 of them and the one at the second 27."""
    lo, hi = (POST_LO[0], y0 - POST_HALF, POST_LO[2]), (POST_HI[0], y0 + POST_HALF, POST_HI[2])
    c = (0.5 * (lo[0] + hi[0]), y0, 0.5 * (lo[2] + hi[2]))
    sim = _post_sim(td.Cylinder(center=c, radius=POST_HALF, length=hi[2] - lo[2], axis=2),
                    corners=(lo, hi))
    sc = scene_mod.from_simulation(sim)
    counts = {}
    for comp, idx in _marked(sim):
        x, y, z = _positions(sim, sc, comp)
        from_axis = (x - c[0])[:, None] ** 2 + (y - c[1])[None, :] ** 2
        inside = ((from_axis <= (POST_HALF + 1e-6) ** 2)[:, :, None]
                  & _within(z, lo[2], hi[2])[None, None, :])
        np.testing.assert_array_equal(idx, np.flatnonzero(inside.ravel()),
                                      err_msg=f"{comp} of the cylinder")
        counts[comp] = int(idx.size)
    assert counts == {"Ex": 26 * 7, "Ey": 26 * 7, "Ez": 29 * 6}


@pytest.mark.parametrize("y0", [2032.0, 1524.0])
def test_a_round_opening_holds_the_lines_where_it_touches_the_grid_lines_around_it(y0):
    """The same cylinder as an opening: of air, listed after a conducting block that reaches a
    cell past it on every side. The points on a round surface belong to the round shape, so the
    opening takes out of the block exactly what the round conductor of the test above holds,
    the lines where it touches the grid lines with them, wherever it stands. Its two ends lie
    inside the block: they are flat walls, and conducting all over."""
    lo, hi = (POST_LO[0], y0 - POST_HALF, POST_LO[2]), (POST_HI[0], y0 + POST_HALF, POST_HI[2])
    c = (0.5 * (lo[0] + hi[0]), y0, 0.5 * (lo[2] + hi[2]))
    step = [(hi[d] - lo[d]) / 6 for d in range(3)]
    block = td.Box.from_bounds(tuple(lo[d] - step[d] for d in range(3)),
                               tuple(hi[d] + step[d] for d in range(3)))
    opening = td.Cylinder(center=c, radius=POST_HALF, length=hi[2] - lo[2], axis=2)
    sim = _post_sim([block, opening], [td.PECMedium(), td.Medium()], corners=(lo, hi))
    sc = scene_mod.from_simulation(sim)
    free = {}
    for comp, idx in _marked(sim):
        x, y, z = _positions(sim, sc, comp)
        in_block = (_within(x, lo[0] - step[0], hi[0] + step[0])[:, None, None]
                    & _within(y, lo[1] - step[1], hi[1] + step[1])[None, :, None]
                    & _within(z, lo[2] - step[2], hi[2] + step[2])[None, None, :])
        in_circle = ((x - c[0])[:, None] ** 2 + (y - c[1])[None, :] ** 2
                     <= (POST_HALF + 1e-6) ** 2)[:, :, None]
        between = (z > lo[2] + 1e-6) & (z < hi[2] - 1e-6)       # the two ends are walls
        taken = in_circle & between[None, None, :]
        np.testing.assert_array_equal(idx, np.flatnonzero((in_block & ~taken).ravel()),
                                      err_msg=f"{comp} around the opening")
        free[comp] = int((in_block & taken).sum())
    assert free == {"Ex": 26 * 5, "Ey": 26 * 5, "Ez": 29 * 6}


@pytest.mark.parametrize("axis", [1, 2])
def test_the_components_on_the_side_walls_of_a_polygon_are_conducting(axis):
    """A polygon slab with the section of the post, along y and along z, holds what the box
    holds: the components on its two ends and on its side walls with those inside."""
    across = [d for d in range(3) if d != axis]
    lo, hi = (np.array(b) for b in td.Box.from_bounds(POST_LO, POST_HI).bounds)
    (u0, v0), (u1, v1) = lo[across], hi[across]
    polygon = td.PolySlab(vertices=[(u0, v0), (u1, v0), (u1, v1), (u0, v1)], axis=axis,
                          slab_bounds=(POST_LO[axis], POST_HI[axis]))
    as_polygon = scene_mod.from_simulation(_post_sim(polygon))
    as_box = scene_mod.from_simulation(_post_sim(td.Box.from_bounds(POST_LO, POST_HI)))
    for key in ("pec_ex", "pec_ey", "pec_ez"):
        assert getattr(as_box, key).size == 6 * 7 * 7
        np.testing.assert_array_equal(getattr(as_polygon, key), getattr(as_box, key), err_msg=key)


def test_a_sheet_whose_plane_is_a_grid_plane_but_for_the_last_bits_lies_on_it():
    """A sheet has no thickness, so only a grid plane at its very height holds its components.
    A ground plane drawn at -101.6 on the lower wall of a domain whose centre and size put that
    wall at -101.60000000000002 was therefore no conductor at all, and a ground of copper lost
    nothing. Asked a little to either side of each component, the sheet holds the plane two
    bits away, and the lines of its four edges with it."""
    lo, hi = (np.array(b) for b in td.Box.from_bounds(POST_LO, POST_HI).bounds)
    height = np.nextafter(np.nextafter(lo[2], 0.0), 0.0)
    assert height != lo[2] and abs(height - lo[2]) < 1e-12
    sheet = td.Box.from_bounds((lo[0], lo[1], height), (hi[0], hi[1], height))
    sim = _post_sim(sheet)
    sc = scene_mod.from_simulation(sim)
    assert sc.pec_ez.size == 0
    for comp, idx in (("Ex", sc.pec_ex), ("Ey", sc.pec_ey)):
        x, y, z = _positions(sim, sc, comp)
        inside = (_within(x, lo[0], hi[0])[:, None, None]
                  & _within(y, lo[1], hi[1])[None, :, None]
                  & (np.abs(z - lo[2]) < 1e-6)[None, None, :])
        assert int(inside.sum()) == 6 * 7
        np.testing.assert_array_equal(idx, np.flatnonzero(inside.ravel()),
                                      err_msg=f"{comp} of the sheet")


def _plate_with_a_hole(cutter: str):
    """A conducting plate across y, two cells thick, whose lower face is the lower face of the
    post, and an opening that a later structure of air cuts through it: a box or a cylinder
    along y that begins on the plane of that face and ends above the plate. Returns the
    simulation, the two faces of the plate and a function that says where the section of the
    opening is, its wall left out."""
    lo, hi = (np.array(b) for b in td.Box.from_bounds(POST_LO, POST_HI).bounds)
    x, y, z = (np.linspace(lo[d], hi[d], 7) for d in range(3))
    plate = td.Box.from_bounds((-td.inf, lo[1], -td.inf), (td.inf, y[2], td.inf))
    if cutter == "box":
        opening = td.Box.from_bounds((x[2], lo[1], z[1]), (x[4], hi[1], z[4]))

        def section(u, w):
            return (u > x[2] + 1e-6) & (u < x[4] - 1e-6) & (w > z[1] + 1e-6) & (w < z[4] - 1e-6)
    else:
        c, r = (0.5 * (lo[0] + hi[0]), POST_Y, 0.5 * (lo[2] + hi[2])), 40.37

        def section(u, w):
            return (u - c[0]) ** 2 + (w - c[2]) ** 2 < r ** 2
        opening = td.Cylinder(center=c, radius=r, length=2 * POST_HALF, axis=1)
    sim = _post_sim([plate, opening], [td.PECMedium(), td.Medium()])
    return sim, (lo[1], y[2]), section


@pytest.mark.parametrize("cutter", ["box", "cylinder"])
def test_an_opening_that_a_later_structure_cuts_into_a_conductor_is_open(cutter):
    """A later structure takes what it covers away from a conductor, so an opening is as wide
    and as deep as it is drawn: the components inside its section are free on every plane of the
    plate, also on the face where the opening begins on the very plane of the face, and the
    components on its wall and on the rest of the two faces are conducting. With the faces of
    the conductors alone moved out for the sampling, the plane of that face was conducting
    right across the opening, and nothing went through."""
    sim, (low, high), section = _plate_with_a_hole(cutter)
    sc = scene_mod.from_simulation(sim)
    for comp, idx in _marked(sim):
        x, y, z = _positions(sim, sc, comp)
        in_plate = np.broadcast_to(_within(y, low, high)[None, :, None], sc.shape)
        free = np.broadcast_to(section(x[:, None, None], z[None, None, :]), sc.shape)
        on_low_face = np.broadcast_to((np.abs(y - low) < 1e-6)[None, :, None], sc.shape)
        mask = np.zeros(sc.shape, dtype=bool).ravel()
        mask[idx] = True
        mask = mask.reshape(sc.shape)
        if comp != "Ey":                       # the components across y lie between the planes
            assert (free & on_low_face).any() and not mask[free & on_low_face].any(), comp
        np.testing.assert_array_equal(mask, in_plate & ~free, err_msg=f"{comp}, {cutter}")


def _sheet_across_y(lo, hi):
    """A sheet on the lower face of the post across y, as wide as the post."""
    return td.Box.from_bounds((lo[0], lo[1], lo[2]), (hi[0], lo[1], hi[2]))


def test_a_sheet_on_the_face_of_a_later_dielectric_stays_and_one_inside_it_does_not():
    """A sheet that lies on a face of a dielectric keeps its components whichever of the two is
    listed first: the dielectric covers one side of it only. Listed before a dielectric that
    holds it in its inside, it is covered, the later structure winning as everywhere."""
    lo, hi = (np.array(b) for b in td.Box.from_bounds(POST_LO, POST_HI).bounds)
    step = (hi[1] - lo[1]) / 6
    glass = td.Medium(permittivity=4.0)
    on_face = _post_sim([_sheet_across_y(lo, hi), td.Box.from_bounds(POST_LO, POST_HI)],
                        [td.PECMedium(), glass])
    alone = _post_sim(_sheet_across_y(lo, hi))
    inside = _post_sim([_sheet_across_y(lo, hi),
                        td.Box.from_bounds((lo[0], lo[1] - step, lo[2]), tuple(hi))],
                       [td.PECMedium(), glass])
    kept, free, covered = (scene_mod.from_simulation(sim) for sim in (on_face, alone, inside))
    assert free.pec_ex.size == 6 * 7 and free.pec_ez.size == 7 * 6 and free.pec_ey.size == 0
    for key in ("pec_ex", "pec_ey", "pec_ez"):
        np.testing.assert_array_equal(getattr(kept, key), getattr(free, key), err_msg=key)
        assert getattr(covered, key) is None or getattr(covered, key).size == 0, key


def test_a_slot_in_a_sheet_is_cut_by_a_later_sheet_in_its_plane():
    """A later sheet of air in the plane of a conducting sheet takes its inside out of it: the
    slot is as wide as it is drawn, with the lines of its edges still conducting."""
    lo, hi = (np.array(b) for b in td.Box.from_bounds(POST_LO, POST_HI).bounds)
    x, z = np.linspace(lo[0], hi[0], 7), np.linspace(lo[2], hi[2], 7)
    slot = td.Box.from_bounds((x[2], lo[1], z[1]), (x[4], lo[1], z[5]))
    sim = _post_sim([_sheet_across_y(lo, hi), slot], [td.PECMedium(), td.Medium()])
    sc = scene_mod.from_simulation(sim)
    assert sc.pec_ey.size == 0
    for comp, idx in (("Ex", sc.pec_ex), ("Ez", sc.pec_ez)):
        px, py, pz = _positions(sim, sc, comp)
        sheet = (_within(px, lo[0], hi[0])[:, None, None]
                 & (np.abs(py - lo[1]) < 1e-6)[None, :, None]
                 & _within(pz, lo[2], hi[2])[None, None, :])
        in_slot = (((px > x[2] + 1e-6) & (px < x[4] - 1e-6))[:, None, None]
                   & ((pz > z[1] + 1e-6) & (pz < z[5] - 1e-6))[None, None, :])
        assert (sheet & in_slot).any()
        np.testing.assert_array_equal(idx, np.flatnonzero((sheet & ~in_slot).ravel()),
                                      err_msg=f"{comp} of the sheet with its slot")


def test_every_component_on_the_faces_of_two_lossy_metals_has_its_metal():
    """Two posts of different lossy metals side by side: every conducting component, those on
    the faces included, belongs to one of the two metals, so that it gets the surface loss of
    that metal and not the none of a perfect conductor."""
    from openem.scene import surface

    copper = td.LossyMetalMedium(conductivity=58.0, frequency_range=(4e9, 6e9))
    brass = td.LossyMetalMedium(conductivity=15.0, frequency_range=(4e9, 6e9))
    side = 2 * POST_HALF
    first = td.Box.from_bounds(POST_LO, POST_HI)
    second = td.Box.from_bounds((POST_LO[0] - side, POST_LO[1], POST_LO[2]),
                                (POST_LO[0] - side / 3, POST_HI[1], POST_HI[2]))
    sim = _post_sim([first, second], [copper, brass])
    sc = scene_mod.from_simulation(sim)
    pec = {"ex": sc.pec_ex, "ey": sc.pec_ey, "ez": sc.pec_ez}
    kinds, owner = surface._owners(sim, pec)
    assert len(kinds) == 2
    for key in ("ex", "ey", "ez"):
        assert pec[key].size > 6 * 7 * 7
        assert set(np.unique(owner[key])) == {0, 1}, key


def _hollow_guide(hole, cell: float, inner=()):
    """An opening through a block of metal, 12 mm long and up to 6 mm wide, on cubes of ``cell`` mm."""
    from openem import em

    metal = em.PECMedium()
    return em.Simulation(
        size=(6e3, 6e3, 12e3), grid_spec=em.GridSpec.uniform(dl=cell * 1e3), run_time=1e-12,
        structures=[em.Structure(geometry=em.Box(center=(0, 0, 0), size=(1e6, 1e6, 1e6)), medium=metal),
                    em.Structure(geometry=hole, medium=em.Medium()),
                    *(em.Structure(geometry=g, medium=metal) for g in inner)])


@pytest.mark.parametrize("cell", [0.35, 0.2, 0.1])
def test_a_wave_in_a_round_coaxial_line_has_the_speed_of_light(cell):
    """The mode without a cut-off has the index 1 in vacuum for conductors of every form, also in
    steps, unless edges stick out of the conductors that no current can leave."""
    from openem import em, waveguide
    from openem.scene import boundaries, guided

    def rod(radius):
        return em.Cylinder(center=(0, 0, 0), radius=radius * 1e3, length=1e6, axis=2)

    sim = _hollow_guide(rod(2.0), cell, [rod(0.86)])
    cut = guided.cut(sim, boundaries.build_grid(sim), em.Box(center=(0, 0, 0), size=(6e3, 6e3, 0)))
    modes = waveguide.solve(*cut.lines, cut.eps(5e9), 5e9, num_modes=1, pec=cut.pec, target_index=1.0)
    assert modes.n_eff[0] == pytest.approx(1.0, abs=1e-6)


def test_closing_a_wall_in_steps_leaves_a_slit_as_long_as_it_is():
    """A slit of one cell that ends between two grid lines along it, and a blind one that ends on a
    line: the conducting edges are those at their middles, and no edge across the slit closes it."""
    from openem import em
    from openem.scene import media

    sim = _hollow_guide(em.Box(center=(0, 0.1e3, 0), size=(4e3, 0.2e3, 1e6)), 0.2)
    copy = media.pec_point_sample_sim(sim)
    marked = [media.conducting(copy, key) for key in media.COORD_KEYS]
    for closed, plain in zip(media.conducting_edges(copy), marked):
        np.testing.assert_array_equal(closed, plain)


def test_steps_are_closed_across_a_periodic_side():
    """A rod on the side of a periodic cell, drawn from both sides, has the conducting edges of a rod
    in the middle of the cell."""
    from openem import em
    from openem.scene import media

    def edges(*places):
        sim = em.Simulation(
            size=(4, 4, 1), grid_spec=em.GridSpec.uniform(dl=0.25), run_time=1e-12,
            boundary_spec=em.BoundarySpec.all_sides(boundary=em.Periodic()),
            structures=[em.Structure(geometry=em.Cylinder(center=(x, 0, 0), radius=1.3, length=9, axis=2),
                                     medium=em.PECMedium()) for x in places])
        copy = media.pec_point_sample_sim(sim)
        plain = sum(int(media.conducting(copy, key).sum()) for key in media.COORD_KEYS)
        return media.conducting_edges(copy), plain

    (middle, plain), (side, _) = edges(0), edges(-2, 2)
    assert sum(int(m.sum()) for m in middle) > plain
    for one, other in zip(middle, side):
        np.testing.assert_array_equal(np.roll(one, 8, axis=0), other)


@pytest.mark.parametrize("kind", ["pec", "pmc", "pml"])
def test_steps_are_closed_up_to_the_sides_of_the_domain(kind):
    """Each half of a rod beside a side of the domain, and the whole rod in the layers at its ends, have
    the conducting edges of a rod in the middle of the domain."""
    from openem import em
    from openem.scene import media

    def edges(x):
        side = getattr(em.Boundary, kind)()
        sim = em.Simulation(
            size=(4, 4, 1), grid_spec=em.GridSpec.uniform(dl=0.25), run_time=1e-12,
            boundary_spec=em.BoundarySpec(x=side, y=side, z=side),
            structures=[em.Structure(geometry=em.Cylinder(center=(x, 0, 0), radius=1.3, length=99, axis=2),
                                     medium=em.PECMedium())])
        first = np.searchsorted(np.asarray(sim.grid.boundaries.x), -2 - 1e-9)         # behind the absorber
        return [m[first:first + 16] for m in media.conducting_edges(media.pec_point_sample_sim(sim))]

    for a, (whole, low, high) in enumerate(zip(edges(0), edges(-2), edges(2))):
        ends, side = (0 if a == 2 else 1), (0 if a == 0 else 1)          # the edges in a wall need no closing
        layers = whole.shape[2]
        np.testing.assert_array_equal(whole[:, :, ends:], np.repeat(whole[:, :, 2:3], layers - ends, axis=2))
        np.testing.assert_array_equal(whole[8 + side:, :, ends:], low[side:8, :, ends:])
        np.testing.assert_array_equal(whole[:8, :, ends:], high[8:, :, ends:])


def test_a_gap_of_one_cell_before_a_conducting_wall_stays_open():
    """A block that ends one cell before the walls of the domain, with a groove in it that is as long."""
    from openem import em
    from openem.scene import media

    block = em.Box(center=(0, 0, 0), size=(3.5, 3.5, 0.5))
    groove = em.Box(center=(0.125, 0, 0), size=(0.25, 9, 9))
    sim = em.Simulation(
        size=(4, 4, 1), grid_spec=em.GridSpec.uniform(dl=0.25), run_time=1e-12,
        boundary_spec=em.BoundarySpec.all_sides(boundary=em.PECBoundary()),
        structures=[em.Structure(geometry=block, medium=em.PECMedium()),
                    em.Structure(geometry=groove, medium=em.Medium())])
    copy = media.pec_point_sample_sim(sim)
    for closed, key in zip(media.conducting_edges(copy), media.COORD_KEYS):
        np.testing.assert_array_equal(closed, media.conducting(copy, key))


@pytest.mark.parametrize("beyond, line", [(0.0, 0), (0.3, 0), (0.7, 1), (1.0, 1)])
def test_a_flat_wall_between_two_grid_lines_is_at_the_nearest_one(beyond, line):
    """The edges along the wall of a block that ends at a part of a cell beyond a grid line: the
    outermost conducting ones lie on the line nearest to the wall, and no edge sticks out of it."""
    from openem import em
    from openem.scene import media

    cell, n = 0.25, 16
    block = em.Box.from_bounds((-9, -9, -9), ((2 + beyond) * cell, 9, 9))
    sim = em.Simulation(
        size=(n * cell, 1, 1), grid_spec=em.GridSpec.uniform(dl=cell), run_time=1e-12,
        structures=[em.Structure(geometry=block, medium=em.PECMedium())])
    ex, ey, ez = media.conducting_edges(media.pec_point_sample_sim(sim))
    wall = np.searchsorted(np.asarray(sim.grid.boundaries.x), (2 + line) * cell - 1e-9)
    for along in (ey, ez):
        assert along[:wall + 1].all() and not along[wall + 1:].any()
    assert ex[:wall].all() and not ex[wall:].any()
