# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The plan of the validation cases and the mesh one of them relies on; no solver runs here."""

import numpy as np
import pytest

from openem import spec as sp
from validation import circuits, conductors, report, run


def test_every_case_of_the_plan_is_known_and_named_once():
    labels = [label for label, _, _ in report.PLAN]
    assert len(labels) == len(set(labels))
    assert {case for _, case, _ in report.PLAN} <= set(run.CASES)


def test_flux_box_closes_a_box():
    faces = circuits.flux_box([-1, -2, -3], [1, 2, 5], [5, 10])
    assert [m["name"] for m in faces] == ["box_x0", "box_x1", "box_y0", "box_y1", "box_z0",
                                          "box_z1"]
    for m in faces:
        n, end = "xyz".index(m["name"][4]), int(m["name"][5])
        assert m["center"][n] == ([-1, -2, -3], [1, 2, 5])[end][n]
        assert [s == 0 for s in m["size"]] == [k == n for k in range(3)]
        assert m["type"] == "flux" and m["frequencies"] == [5, 10]
    assert faces[4]["center"] == [0, 0, -3] and faces[4]["size"] == [2, 4, 0]
    # a box that stands on a conducting wall has no face there
    standing = circuits.flux_box([-1, -2, 0], [1, 2, 5], [5], skip=("z0",))
    assert [m["name"] for m in standing] == ["box_x0", "box_x1", "box_y0", "box_y1", "box_z1"]


@pytest.mark.parametrize("cell", [0.2, 0.1])
def test_via_mesh_gives_the_strip_and_the_opening_an_edge_cell_each(cell):
    """The edge of the strip and the edge of the opening in the ground plane under it are
    0.31 mm apart. Each has to lie inside a cell of its own, a third of it in its conductor."""
    built = sp.build(circuits.via_transition(cell=cell))
    x = np.asarray(built.sim.grid.boundaries.x) / 1e3                  # um -> mm
    for edge, in_conductor in ((2.413 / 2, 1 / 3), (0.9, 2 / 3)):       # strip inside, ground outside
        assert not np.any(np.abs(np.abs(x) - edge) < 1e-6)             # no line on the edge
        i = int(np.searchsorted(x, edge))
        assert (edge - x[i - 1]) / (x[i] - x[i - 1]) == pytest.approx(in_conductor, abs=1e-6)
    assert built.ports[0].name == "1" and len(built.ports) == 2


def _trapezoid(y, x) -> float:
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def test_wall_loss_closed_forms_follow_from_the_fields_of_the_mode():
    """Power lost in the walls over the power carried (the waveguide) or the energy stored (the
    cavity), integrated from the fields of the mode."""
    a, b, d, rs = 22.86e-3, 10.16e-3, 22.86e-3, 0.0261
    mu0, c0 = conductors.MU0, conductors.C0
    x = np.linspace(0, a, 4001)
    for f in (8e9, 10e9, 12e9):
        w = 2 * np.pi * f
        beta = np.sqrt((w / c0) ** 2 - (np.pi / a) ** 2)
        # Ey = sin(pi x / a) carries the power with Hx; Hz is the other tangential H of the walls
        hx = beta / (w * mu0) * np.sin(np.pi * x / a)
        hz = np.pi / (w * mu0 * a) * np.cos(np.pi * x / a)
        carried = 0.5 * b * _trapezoid(np.sin(np.pi * x / a) * hx, x)
        lost = 0.5 * rs * (2 * _trapezoid(hx ** 2 + hz ** 2, x) + 2 * b * hz[0] ** 2)
        assert conductors.guide_attenuation(f, a, b, rs) == pytest.approx(lost / (2 * carried),
                                                                         rel=1e-6)

    # a coaxial line: E = 1 / r between the radii and H = E / eta0 around the rod
    inner, outer = 1.52e-3, 3.5e-3
    r = np.linspace(inner, outer, 4001)
    carried = 0.5 / conductors.ETA0 * _trapezoid(2 * np.pi * r / r ** 2, r)
    lost = 0.5 * rs / conductors.ETA0 ** 2 * 2 * np.pi * (1 / inner + 1 / outer)
    assert conductors.coax_attenuation(inner, outer, rs) == pytest.approx(lost / (2 * carried),
                                                                          rel=1e-6)
    assert conductors.ETA0 / (2 * np.pi) * np.log(outer / inner) == pytest.approx(50.0, abs=0.05)

    f = conductors.cavity_frequency(a, d)
    assert f == pytest.approx(9.2732e9, rel=1e-4)
    w = 2 * np.pi * f
    z = np.linspace(0, d, 4001)
    # Ey = sin(pi x / a) sin(pi z / d); every integral over the box is a product of two
    half_a = _trapezoid(np.sin(np.pi * x / a) ** 2, x)
    half_d = _trapezoid(np.sin(np.pi * z / d) ** 2, z)
    cos_a = _trapezoid(np.cos(np.pi * x / a) ** 2, x)
    cos_d = _trapezoid(np.cos(np.pi * z / d) ** 2, z)
    kx, kz = np.pi / a / (w * mu0), np.pi / d / (w * mu0)         # Hz and Hx over Ey
    stored = 0.5 / (mu0 * c0 ** 2) * b * half_a * half_d
    lost = 0.5 * rs * (2 * (kz ** 2 * half_a * cos_d + kx ** 2 * cos_a * half_d)   # y = 0 and b
                       + 2 * b * kx ** 2 * half_d                                  # x = 0 and a
                       + 2 * b * kz ** 2 * half_a)                                 # z = 0 and d
    assert conductors.cavity_q(a, b, d, rs) == pytest.approx(w * stored / lost, rel=1e-6)
    # a cube has the textbook value of 0.742 eta0 / Rs
    cube = conductors.cavity_q(a, a, a, rs) * rs / conductors.ETA0
    assert cube == pytest.approx(0.7405, abs=1e-4)

    # the TM010 mode of a cylinder: Ez = J0(k r) and H = J1(k r) / eta0 around the axis, with
    # the Bessel functions from their integrals over an angle
    radius, height = 12e-3, 10e-3
    f = conductors.round_cavity_frequency(radius)
    assert f == pytest.approx(9.5621e9, rel=1e-4)
    k = 2 * np.pi * f / c0
    r = np.linspace(0, radius, 2001)
    angle = np.linspace(0, np.pi, 2001)
    j0, j1 = (np.array([_trapezoid(np.cos(n * angle - k * at * np.sin(angle)), angle)
                        for at in r]) / np.pi for n in (0, 1))
    assert abs(j0[-1]) < 1e-9                                      # the wall is a zero of J0
    h = j1 / conductors.ETA0
    stored = 0.5 / (mu0 * c0 ** 2) * height * _trapezoid(j0 ** 2 * 2 * np.pi * r, r)
    lost = 0.5 * rs * (h[-1] ** 2 * 2 * np.pi * radius * height             # the side wall
                       + 2 * _trapezoid(h ** 2 * 2 * np.pi * r, r))         # the two ends
    assert conductors.round_cavity_q(radius, height, rs) == pytest.approx(
        2 * np.pi * f * stored / lost, rel=1e-6)

    # the TE111 mode of a cylinder three times as high, from Hz = J1(kc r) cos(phi)
    # sin(pi z / d): around the axis every square of a cosine or a sine integrates to pi, along
    # it to d / 2
    height = 30e-3
    f = conductors.round_cavity_frequency(radius, height, "te111")
    assert f == pytest.approx(8.8634e9, rel=1e-4)
    w, kc, beta = 2 * np.pi * f, conductors.P11 / radius, np.pi / height
    r = np.linspace(0, radius, 4001)[1:]                           # J1(x) / x is 1/2 at 0
    j0, j1 = (np.array([_trapezoid(np.cos(n * angle - kc * at * np.sin(angle)), angle)
                        for at in r]) / np.pi for n in (0, 1))
    slope = j0 - j1 / (kc * r)                                     # the derivative of J1
    assert abs(slope[-1]) < 1e-9                                   # the wall is a zero of it
    turn = j1 / (kc * r)
    across = np.pi * (_trapezoid((slope ** 2 + turn ** 2) * r, r) + 0.25 * r[0] ** 2)
    stored = 0.5 / (mu0 * c0 ** 2) * (w * mu0 / kc) ** 2 * across * 0.5 * height
    h_side = np.pi * radius * 0.5 * height * (j1[-1] ** 2 + (beta / kc) ** 2 * turn[-1] ** 2)
    lost = 0.5 * rs * (h_side + 2 * (beta / kc) ** 2 * across)     # the side wall, the two ends
    assert conductors.round_cavity_q(radius, height, rs, "te111") == pytest.approx(
        w * stored / lost, rel=1e-5)
    # the H along the axis on the side wall makes most of the loss, which is what this mode
    # is in the validation for
    assert np.pi * radius * 0.5 * height * j1[-1] ** 2 / (lost / (0.5 * rs)) == pytest.approx(
        0.714, abs=2e-3)


def test_the_loss_integral_of_a_strip_over_a_ground_plane():
    from validation import lines

    # the 50 ohm line on duroid with 35 um of foil: what the integral gives, to hold it there
    strip, ground, in_air = conductors.strip_with_thickness(2.413e-3, 0.794e-3, 35e-6)
    assert strip == pytest.approx(369.44, rel=2e-3)
    assert ground == pytest.approx(144.89, rel=2e-3)
    # the impedance of the same line in air, by the closed form for a strip without thickness
    assert in_air == pytest.approx(lines.hammerstad_jensen(2.413, 0.794, 1.0)[0], rel=0.02)
    # half the foil: more of the current at the rim, and the ground plane hardly notices
    thinner = conductors.strip_with_thickness(2.413e-3, 0.794e-3, 17.5e-6)
    assert thinner[0] == pytest.approx(394.64, rel=2e-3)
    assert thinner[1] == pytest.approx(ground, rel=0.01)

    # a wide strip close to the ground plane on an even grid: nearly two plates. The fringes
    # carry a tenth of the current, so less than all of it flows across the width, and the
    # strip loses more than the ground plane because it has a rim
    width, height = 40.0, 1.0
    x = np.arange(-60.0, 60.01, 0.5)
    z = np.arange(0.0, 4.01, 0.25)
    strip, ground, in_air = conductors.strip_on_lines(x, z, width, height)
    assert 0.8 / width < ground < strip < 0.9 / width
    assert 0.88 < in_air / (conductors.ETA0 * height / width) < 0.95
    with pytest.raises(ValueError, match="no grid line"):
        conductors.strip_on_lines(x, z + 0.1, width, height)


def test_the_runs_of_a_difference_take_their_whole_time():
    """The two runs whose difference is an attenuation end at the same step only so; what a case asks for
    itself is never loosened."""
    from validation import run

    assert "run" not in run.describe("microstrip")
    for case in ("microstrip", "coplanar", "stripline"):
        assert run.describe(case, end=run.SETTLED)["run"]["shutoff"] == 0
    for case in ("coplanar", "stripline"):
        asked = run.describe(case)["run"]
        assert 0 < asked["shutoff"] < 1e-6 and run.describe(case, end=1e-6)["run"] == asked


def test_the_rims_of_a_foil_in_the_loss_integral_of_a_strip():
    """The 50 ohm line on duroid on a mesh of the plan, 12 cells across the strip and 6 across
    the board: by the rule of the solver on its static field, the strip loses 37 % too little
    as a sheet without thickness, and 2 % too much when its rims are those of 35 um of foil."""
    options = {"width": 2.413, "thickness": 0.794, "permittivity": 2.2, "cells_w": 12,
               "cells_h": 6}
    grid = sp.build(run.describe("microstrip", **options)).sim.grid.boundaries.to_list
    x, z = 1e-6 * np.asarray(grid[0]), 1e-6 * np.asarray(grid[2])
    line = (x, z[z > -1e-12], 2.413e-3, 0.794e-3)
    sheet = conductors.strip_on_lines(*line)
    for foil, error in ((35e-6, 0.0215), (17.5e-6, 0.0101), (70e-6, 0.0406)):
        want = conductors.strip_with_thickness(2.413e-3, 0.794e-3, foil)
        got = conductors.strip_on_lines(*line, foil=foil)
        assert got[0] / want[0] - 1 == pytest.approx(error, abs=0.004)
        assert got[1:] == sheet[1:]            # the ground plane and the impedance are as before
        assert sheet[0] / want[0] < 0.70
    with pytest.raises(ValueError, match="one row of nodes"):
        block = np.zeros((x.size, line[1].size), dtype=bool)
        block[20:24, 3:5] = True
        conductors.static_loss(x, line[1], block, foil=35e-6)


def test_the_loss_integrals_of_two_strips_side_by_side():
    """Two strips of 2 mm, 0.4 mm apart on duroid, 35 um of foil: far apart each is the strip
    that stands alone; close together the odd mode crowds its current onto the rims on the gap.
    On a mesh of the plan the rule of the solver is within 3 % of the strips with thickness
    when two cells lie between them, and 43 % short in the odd mode with one cell, where
    neither strip has a rim on the gap."""
    from validation import lines

    width, height, foil = 2.0e-3, 0.794e-3, 35e-6
    alone = conductors.strip_with_thickness(width, height, foil)
    for mode in ("even", "odd"):
        apart = conductors.pair_with_thickness(width, 20e-3, height, foil, mode)
        assert apart == pytest.approx(alone, rel=6e-3)
    even = conductors.pair_with_thickness(width, 0.4e-3, height, foil, "even")
    odd = conductors.pair_with_thickness(width, 0.4e-3, height, foil, "odd")
    assert even == pytest.approx((440.44, 220.69, 91.19), rel=2e-3)
    assert odd == pytest.approx((585.92, 65.69, 56.75), rel=2e-3)
    # the impedances in air against strips without thickness: the foil lowers the odd one more,
    # because its walls on the gap face each other
    thin = lines.coupled_static(2.0, 0.4, 0.794, 1.0)
    assert 0.97 < even[2] / thin["z_even"] < 1.0
    assert 0.90 < odd[2] / thin["z_odd"] < even[2] / thin["z_even"]

    def on_mesh(**mesh):
        options = {"width": 2.0, "gap": 0.4, "thickness": 0.794, "permittivity": 2.2, **mesh}
        grid = sp.build(run.describe("coupled", **options)).sim.grid.boundaries.to_list
        x, z = 1e-6 * np.asarray(grid[0]), 1e-6 * np.asarray(grid[2])
        between = int(np.count_nonzero(np.abs(x) < 0.2e-3 * (1 - 1e-9))) + 1
        pair = (x, z[z > -1e-12], width, 0.4e-3, height)
        return between, {
            mode: (conductors.pair_on_lines(*pair, mode)[0] / want[0] - 1,
                   conductors.pair_on_lines(*pair, mode, foil=foil)[0] / want[0] - 1)
            for mode, want in (("even", even), ("odd", odd))}

    between, strip = on_mesh(cells_w=12, cells_h=6, gap_cells=2)
    assert between == 2
    assert strip["even"] == pytest.approx((-0.327, 0.024), abs=0.006)
    assert strip["odd"] == pytest.approx((-0.536, 0.002), abs=0.006)
    between, strip = on_mesh(cells_w=12, cells_h=6)          # an odd number: no line at x = 0
    assert between == 3
    assert strip["even"][1] == pytest.approx(0.021, abs=0.006)
    assert strip["odd"][1] == pytest.approx(-0.002, abs=0.006)
    between, strip = on_mesh(cells_w=6, cells_h=3, gap_cells=0)
    assert between == 1
    assert strip["even"] == pytest.approx((-0.376, -0.065), abs=0.006)
    assert strip["odd"] == pytest.approx((-0.516, -0.433), abs=0.006)


def test_the_static_field_and_the_loss_integrals_of_a_coplanar_line():
    """A strip of 1.6 mm between two sheets 0.2 mm away and 1.5 mm wide, on 0.794 mm of duroid
    over a ground plane, 35 um of foil. With the walls far away the static solution is within
    0.4 % of the closed form of Ghione and Naldi, whose sheets have no end. The foil lowers the
    impedance in air by 7 %, because its walls face each other across the gaps, and draws
    current from the ground plane to the sheets. On the meshes of the plan the rule of the
    solver has the strip within 1.2 % of the one with thickness; the sheets are 3 % short with
    two cells in a gap and 10 % with three."""
    from validation import lines

    width, gap, height, foil, side = 1.6e-3, 0.2e-3, 0.794e-3, 35e-6, 1.5e-3
    static = lines.coplanar_static(1.6, 0.2, 0.794, 2.2, 1.5)
    assert (static["z0"], static["eeff"]) == pytest.approx((51.220, 1.6986), rel=1e-3)
    assert static["bottom"] == pytest.approx(0.398, abs=2e-3)
    closed = lines.coplanar_closed_form(1.6, 0.2, 0.794, 2.2)
    assert closed == pytest.approx((51.836, 1.7081), rel=1e-4)
    far = lines.coplanar_static(1.6, 0.2, 0.794, 2.2, 12.0)
    assert (far["z0"], far["eeff"]) == pytest.approx(closed, rel=4e-3)
    built = conductors.coplanar_with_thickness(width, gap, height, foil, side)
    assert built == pytest.approx((717.81, 375.02, 55.40, 62.13), rel=2e-3)
    thin = lines.coplanar_static(1.6, 0.2, 0.794, 1.0, 1.5)
    assert built[3] / thin["z0"] == pytest.approx(0.931, abs=0.004)

    def on_mesh(**mesh):
        options = {"width": 1.6, "gap": 0.2, "thickness": 0.794, "permittivity": 2.2, **mesh}
        grid = sp.build(run.describe("coplanar", **options)).sim.grid.boundaries.to_list
        x, z = 1e-6 * np.asarray(grid[0]), 1e-6 * np.asarray(grid[2])
        between = int(np.count_nonzero((x > 0.5 * width * (1 + 1e-9))
                                       & (x < (0.5 * width + gap) * (1 - 1e-9)))) + 1
        line = (x, z[z > -1e-12], width, gap, height)
        return between, [tuple(got / want - 1 for got, want in zip(found, built[:3]))
                         for found in (conductors.coplanar_on_lines(*line),
                                       conductors.coplanar_on_lines(*line, foil=foil))]

    between, (faces, rims) = on_mesh(cells_w=12, cells_h=6)
    assert between == 2
    assert faces == pytest.approx((-0.523, -0.654, 0.127), abs=0.006)
    assert rims == pytest.approx((-0.005, -0.031, 0.127), abs=0.006)
    between, (faces, rims) = on_mesh(cells_w=24, cells_h=12)
    assert between == 3
    assert rims == pytest.approx((-0.012, -0.104, 0.129), abs=0.006)
    between, (faces, rims) = on_mesh(cells_w=6, cells_h=3, gap_cells=0)
    assert between == 1 and rims == faces                   # no rim on a gap of one cell
    assert faces == pytest.approx((-0.482, -0.253, -0.360), abs=0.006)


def test_the_static_field_and_the_loss_integrals_of_a_stripline():
    """A strip of 1.3 mm in the middle between two planes 1.588 mm apart, in duroid, with walls
    1 mm beside it, 35 um of foil. With the walls far away the static solution is within
    0.02 % of the closed form of Cohn, whose mapping is exact. The thickness of the foil lowers
    the impedance by 4.5 %, and that of half the foil by 2.5 %. On the meshes of the plan a
    strip without thickness loses 29 to 41 % less than the one with thickness, and with the
    rims of the solver 3.7 to 5.6 % more; the planes lose 0.7 to 1.2 % more."""
    from validation import lines

    width, height, foil, side = 1.3e-3, 0.794e-3, 35e-6, 1.0e-3
    closed = lines.stripline_closed_form(1.3, 0.794, 2.2)
    assert closed == pytest.approx(50.4173, rel=1e-5)
    assert lines.stripline_static(1.3, 0.794, 2.2, 1.0) == pytest.approx(
        {"z0": 49.9244, "eeff": 2.2}, rel=1e-4)
    assert lines.stripline_static(1.3, 0.794, 2.2, 12.0)["z0"] == pytest.approx(closed, rel=2e-4)
    built = conductors.stripline_with_thickness(width, height, foil, side)
    assert built == pytest.approx((620.01, 74.359, 74.359, 70.681), rel=1e-3)
    half = conductors.stripline_with_thickness(width, height, 0.5 * foil, side)
    assert half == pytest.approx((677.76, 74.680, 74.680, 72.171), rel=1e-3)
    thin = lines.stripline_static(1.3, 0.794, 1.0, 1.0)["z0"]
    assert (built[3] / thin, half[3] / thin) == pytest.approx((0.9545, 0.9746), abs=0.002)

    def on_mesh(**mesh):
        options = {"width": 1.3, "thickness": 0.794, "permittivity": 2.2, **mesh}
        grid = sp.build(run.describe("stripline", **options)).sim.grid.boundaries.to_list
        x, z = 1e-6 * np.asarray(grid[0]), 1e-6 * np.asarray(grid[2])
        line = (x, z[(z > -1e-12) & (z < 2 * height * (1 + 1e-9))], width, height)
        return [tuple(got / want - 1 for got, want in zip(found, built))
                for found in (conductors.stripline_on_lines(*line),
                              conductors.stripline_on_lines(*line, foil=foil))]

    faces, rims = on_mesh(cells_w=12, cells_h=12)
    assert faces == pytest.approx((-0.368, 0.012, 0.012, 0.048), abs=0.004)
    assert rims == pytest.approx((0.056, 0.012, 0.012, 0.048), abs=0.004)
    faces, rims = on_mesh(cells_w=24, cells_h=24)
    assert faces[0] == pytest.approx(-0.293, abs=0.004)
    assert rims == pytest.approx((0.055, 0.010, 0.010, 0.047), abs=0.004)
    faces, rims = on_mesh(cells_w=12, cells_h=6)
    assert faces[0] == pytest.approx(-0.406, abs=0.004)
    assert rims == pytest.approx((0.037, 0.007, 0.007, 0.035), abs=0.004)


def test_a_foil_drawn_as_a_box_in_the_loss_integral_of_a_strip():
    """The same line with the strip drawn as a box 35 um thick, one cell across it: by the rule
    of the solver on its static field the strip loses 39 % too little, no better than the
    sheet without thickness, and the line has 5 % less impedance than with the sheet."""
    from validation import lines

    options = {"width": 2.413, "thickness": 0.794, "permittivity": 2.2, "cells_w": 12,
               "cells_h": 6}
    grids = {}
    for name, more in (("sheet", {}), ("box", {"foil": 0.035, "block": 1})):
        grid = sp.build(run.describe("microstrip", **options, **more)).sim.grid.boundaries.to_list
        x, z = 1e-6 * np.asarray(grid[0]), 1e-6 * np.asarray(grid[2])
        grids[name] = (x, z[z > -1e-12], 2.413e-3, 0.794e-3)
    z = grids["box"][1]
    assert np.sum((z > 0.7939e-3) & (z < 0.8291e-3)) == 2          # the two faces of the box
    want = conductors.strip_with_thickness(2.413e-3, 0.794e-3, 35e-6)
    sheet = conductors.strip_on_lines(*grids["sheet"])
    box = conductors.strip_on_lines(*grids["box"], block=35e-6)
    assert box[0] / want[0] == pytest.approx(0.61, abs=0.03)
    assert sheet[0] / want[0] == pytest.approx(0.63, abs=0.03)
    assert box[2] / sheet[2] == pytest.approx(0.95, abs=0.02)      # the impedance in air
    # of which the thickness itself takes 1.7 %: the strip as it is built against a thin one
    thin = lines.hammerstad_jensen(2.413, 0.794, 1.0)[0]
    assert want[2] / thin == pytest.approx(0.983, abs=0.003)


def test_a_pole_is_found_in_a_response_and_the_grid_has_its_own_resonance():
    f = np.linspace(9.26e9, 9.27e9, 41)
    pole = 9.2652e9 * (1 - 0.5j / 8123.0)
    response = (0.3 - 0.7j) * 1e6 / (f - pole) + (0.2 + 0.1j) + 0.05j * (f - 9.265e9) / 5e6
    at, q, misfit = conductors.fit_pole(f, response)
    assert at == pytest.approx(9.2652e9, rel=1e-9) and q == pytest.approx(8123.0, rel=1e-6)
    assert misfit < 1e-9

    # an even grid has a closed dispersion relation
    n, side = 24, 22.86e-3
    lines = np.linspace(0, side, n + 1)
    dt = 0.9 * (side / n) / (conductors.C0 * np.sqrt(3))
    k2 = 2 * (2 * n / side * np.sin(np.pi / (2 * n))) ** 2
    want = np.arcsin(0.5 * conductors.C0 * dt * np.sqrt(k2)) / (np.pi * dt)
    assert conductors.grid_resonance(lines, lines, dt) == pytest.approx(want, rel=1e-12)
    assert want == pytest.approx(conductors.cavity_frequency(side, side), rel=1e-3)
    # an uneven grid resonates between the two even grids of its smallest and its largest cell
    uneven = np.concatenate([[0.0], np.cumsum(np.tile([0.8, 1.2], n // 2))]) * side / n
    got = conductors.grid_resonance(uneven, uneven, dt)
    assert want * (1 - 2e-3) < got < want


def test_the_static_fields_of_a_line_of_two_conductors():
    # Five grid lines by three: the wall around, and inside it the points 1, 2 and 3 of the
    # middle row. An edge across the line ties 1 and 2 into the inner conductor, and 3 is free:
    # its potential is 1/4, and the squares of the steps along the eight links add up to 23/4.
    x, y = np.arange(5.0), np.arange(3.0)
    across_x, across_y, along = (np.zeros((4, 2), dtype=bool) for _ in range(3))
    across_x[1, 1] = True
    along[1, 1] = along[2, 1] = True
    line = conductors.line_static(x, y, across_x, across_y, along)
    assert line["impedance"] == pytest.approx(conductors.ETA0 * 4 / 23, rel=1e-12)
    assert line["speed_over_c"] == pytest.approx(1.0, rel=1e-12)
    assert line["inductance"] * line["capacitance"] * conductors.C0 ** 2 == pytest.approx(1.0)
    # The edge along the line at 2 does not conduct: the magnetic field passes through 2, whose
    # potential is 4/15 with 1/15 at 3, and the squares add up to 56/15. More inductance with the
    # same capacitance: a higher impedance and a slower wave.
    along[2, 1] = False
    # three losses: on the link from the wall to 1, on the link from 2 to 3, and on a link from
    # 3 to the wall, which is the only one that belongs to the outer conductor
    loss = (np.array([1, 1, 0]), np.array([0, 2, 3]), np.array([1, 1, 0]),
            np.array([2.0, 5.0, 3.0]))
    line = conductors.line_static(x, y, across_x, across_y, along, loss)
    magnetic = 56 / 15
    assert line["inductance"] == pytest.approx(conductors.MU0 / magnetic, rel=1e-12)
    assert line["speed_over_c"] == pytest.approx(np.sqrt(magnetic / 5.75), rel=1e-12)
    assert line["impedance"] == pytest.approx(conductors.ETA0 / np.sqrt(5.75 * magnetic),
                                              rel=1e-12)
    assert line["resistance_inner"] == pytest.approx(
        (2.0 + 5.0 * (3 / 15) ** 2) / magnetic ** 2, rel=1e-12)
    assert line["resistance_outer"] == pytest.approx(3.0 * (1 / 15) ** 2 / magnetic ** 2,
                                                     rel=1e-12)
    assert line["attenuation"] == pytest.approx(
        (line["resistance_inner"] + line["resistance_outer"]) / (2 * line["impedance"]))
    # two rods, or none, are not a line of two conductors
    two, nothing = (np.zeros((7, 2), dtype=bool) for _ in range(2))
    two[1, 1] = two[4, 1] = True
    with pytest.raises(ValueError, match="3 conductors"):
        conductors.line_static(np.arange(8.0), y, two, nothing, nothing)
    with pytest.raises(ValueError, match="1 conductors"):
        conductors.line_static(np.arange(8.0), y, nothing, nothing, nothing)

    # a square rod in a square hole twice as wide, on walls that follow the grid: the two fields
    # are the same, the wave has the speed of light, and the impedance is 36.81 ohm
    x = np.linspace(-1.0, 1.0, 65)
    inside = np.abs(x) <= 0.5 + 1e-9
    edge = inside[:-1] & inside[1:]
    line = conductors.line_static(x, x, edge[:, None] & inside[None, :-1],
                                  inside[:-1, None] & edge[None, :],
                                  inside[:-1, None] & inside[None, :-1])
    assert line["speed_over_c"] == pytest.approx(1.0, rel=1e-12)
    assert line["impedance"] == pytest.approx(36.81, rel=5e-3)


def test_the_coaxial_line_as_the_grid_draws_it(monkeypatch):
    """The numbers the validation quotes for the coaxial line with 36 cells across the hole and
    16 across the rod, from the static fields on the grid of the run."""
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    description = conductors.coax(5.8e7)
    rs = float(conductors.surface_resistance(5.8e7, 6e9))
    line = run._coax_static(description, rs)
    assert line["impedance_closed_form_ohm"] == pytest.approx(50.0085, rel=1e-5)
    assert line["impedance_ohm"] == pytest.approx(49.881, rel=2e-4)
    # both fields see the same conductors, whose steps are closed: the speed of light
    assert line["speed_over_c"] == pytest.approx(1.0, abs=1e-6)
    assert line["inductance_ratio"] == pytest.approx(0.9974, abs=3e-4)
    assert line["capacitance_ratio"] == pytest.approx(1.0026, abs=3e-4)
    # the rod loses less than a smooth one and the hole more
    assert line["resistance_inner_ratio"] == pytest.approx(0.9312, abs=5e-4)
    assert line["resistance_outer_ratio"] == pytest.approx(1.0294, abs=5e-4)
    assert line["alpha_relative_error"] == pytest.approx(-0.0366, abs=3e-4)

    # the section between two walls: half a wavelength at the middle of the band, and a run
    # that lasts until the mode is gone
    section = conductors.coax_section(1e5)
    assert section["domain"]["size"][2] == 25.0 and section["boundaries"]["z"] == "pec"
    assert section["sources"][0]["center"][2] == 0.0
    q = np.pi / (2 * 25e-3 * conductors.coax_attenuation(1.52e-3, 3.5e-3, float(
        conductors.surface_resistance(1e5, 6e9))))
    assert q == pytest.approx(85.98, rel=1e-3)
    assert section["run"] == {"time": pytest.approx(np.log(1e10) * q / (2 * np.pi * 5.99585e9),
                                                    rel=1e-4), "shutoff": 0}


def test_the_walls_of_the_cavity_and_the_waveguide_lie_where_they_are_drawn(monkeypatch):
    """The air of both models is bounded by grid lines, the metal conducts on those lines and
    nowhere inside, and the walls lose power over their whole area."""
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    from openem.scene import from_simulation

    for description, air, cells in (
            (conductors.cavity(5.8e7), (22.86, 10.16, 22.86), (24, 12, 24)),
            (conductors.waveguide(5.8e7), (22.86, 10.16, None), (24, 12, None))):
        built = sp.build(description)
        assert not built.warnings
        sc = from_simulation(built.sim)
        shape = sc.grid.shape
        n = [c if c else shape[axis] for axis, c in enumerate(cells)]
        closed = [c is not None for c in cells]
        # E_c lies in a cell along c and on a grid line along the other two axes; a line of a
        # wall conducts, and along the waveguide every line is free
        for c, pec in enumerate((sc.pec_ex, sc.pec_ey, sc.pec_ez)):
            free = [n[axis] if axis == c or not closed[axis] else n[axis] - 1 for axis in range(3)]
            assert int(np.prod(shape)) - pec.size == int(np.prod(free))
        loss = sc.surface_loss
        dl = [np.asarray(axis.dl) for axis in sc.grid.axes]
        middle = 0.5e9 * (description["frequency"]["min"] + description["frequency"]["max"])
        rs = float(conductors.surface_resistance(5.8e7, middle))
        for c in range(3):
            u, v = (c + 1) % 3, (c + 2) % 3
            at = np.unravel_index(loss.cell[loss.comp == c], shape)
            sigma = loss.sigma[loss.comp == c]
            # the cells of H_c beside a wall, on the grid lines along c that are not walls
            beside = n[u] * n[v] - (n[u] - 2 * closed[u]) * (n[v] - 2 * closed[v])
            assert sigma.size == beside * (n[c] - 1)
            if not all(closed):
                continue
            # what a wall takes from H_c is its resistance times the area H_c stands for
            volume = np.ones(sigma.size)
            for axis in range(3):
                d = dl[axis][at[axis]]
                volume = volume * (0.5 * (d + dl[axis][at[axis] - 1]) if axis == c else d)
            side = [1e-3 * s for s in air]
            area = 2 * (side[c] - dl[c][at[c][0]]) * (side[u] + side[v])
            assert float(np.sum(sigma * volume)) == pytest.approx(rs * area, rel=1e-6)
