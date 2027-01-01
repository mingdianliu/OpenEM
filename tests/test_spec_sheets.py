# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Metal sheets of any outline and lumped elements in a description (openem.spec)."""

import numpy as np
import pytest

from openem import rf, scene, spec

NOTCHED = [[-6, -5], [-2, -5], [-2, -1], [2, -1], [2, -5], [6, -5], [6, 5], [-6, 5]]


def described(objects, **more):
    return {"unit": "mm", "frequency": {"min": 4, "max": 6, "unit": "GHz", "points": 3},
            "objects": [{"name": "board", "shape": "box", "center": [0, 0, -0.5], "size": [24, 24, 1],
                         "material": {"permittivity": 3.4}},
                        {"name": "ground", "shape": "box", "center": [0, 0, -1], "size": [24, 24, 0],
                         "material": "pec"}] + objects,
            "ports": [{"name": "p", "center": [4, 2, -0.5], "size": [0, 0, 1], "voltage_axis": "z"}],
            "mesh": {"cells_per_wavelength": 40}, **more}


def box(x, y, name):
    return {"name": name, "shape": "box", "center": [sum(x) / 2, sum(y) / 2, 0],
            "size": [x[1] - x[0], y[1] - y[0], 0], "material": "pec"}


def polygon(vertices, **more):
    return {"name": "patch", "shape": "polygon", "vertices": vertices, "range": [0, 0],
            "material": "pec", **more}


def lines_and_metal(objects, **more):
    built = spec.build(described(objects, **more))
    sim = built.sim
    sc = scene.from_simulation(rf.attach(sim, built.ports, "p", rf.default_source_time(built.freqs)))
    lines = [np.asarray(sim.grid.boundaries.to_dict[a]) for a in "xyz"]
    return lines, [getattr(sc, f"pec_{c}") for c in ("ex", "ey", "ez")]


def same(a, b):
    for u, v in zip(a[0] + list(a[1]), b[0] + list(b[1])):
        np.testing.assert_allclose(u, v, rtol=0, atol=1e-9)


def parts_at(lines, at):
    """How the cell that holds a position is divided by it."""
    i = np.searchsorted(lines, at)
    return (at - lines[i - 1]) / (lines[i] - lines[i - 1]), (lines[i] - at) / (lines[i] - lines[i - 1])


def test_a_rectangle_is_the_box():
    same(lines_and_metal([polygon([[-6, -5], [6, -5], [6, 5], [-6, 5]])]),
         lines_and_metal([box([-6, 6], [-5, 5], "patch")]))


def test_a_notched_outline_is_its_boxes():
    whole = lines_and_metal([polygon(NOTCHED)])
    parts = lines_and_metal([box([-6, 6], [-1, 5], "top"), box([-6, -2], [-5, -1], "left"),
                             box([2, 6], [-5, -1], "right")])
    same(whole, parts)


def test_a_line_that_runs_into_a_taper_has_no_edge_there():
    taper = polygon([[0, -1], [6, -4], [6, 4], [0, 1]])
    taper["name"] = "taper"
    line = box([-8, 0], [-1, 1], "line")
    (x, _, _), _ = lines_and_metal([line, taper])
    (alone, _, _), _ = lines_and_metal([line])
    assert parts_at(alone, 0.0) == pytest.approx((1 / 3, 2 / 3))
    assert parts_at(x, 0.0) != pytest.approx((1 / 3, 2 / 3), abs=1e-3)
    assert parts_at(x, 6000.0) == pytest.approx((1 / 3, 2 / 3))        # the far end of the taper


def test_a_hole_takes_its_area_out():
    square = [[-6, -6], [6, -6], [6, 6], [-6, 6]]
    hole = [[-1, -1], [1, -1], [1, 1], [-1, 1]]
    (x, y, z), marks = lines_and_metal([polygon(square, holes=[hole])])
    sim = spec.build(described([polygon(square, holes=[hole])])).sim
    ring = sim.structures[-1].geometry
    assert not ring.inside(0.0, 0.0, 0.0) and ring.inside(4000.0, 0.0, 0.0)
    for lines in (x, y):               # the one-third rule at the outer and at the inner sides
        for at, out in ((-6000, -1), (6000, 1), (-1000, 1), (1000, -1)):
            assert parts_at(lines, at)[::out] == pytest.approx((1 / 3, 2 / 3))
    shape = (len(x) - 1, len(y) - 1, len(z) - 1)
    at_z = int(np.argmin(np.abs(z)))
    i, j, k = np.unravel_index(marks[0], shape)                            # the Ex in the metal
    i, j = i[k == at_z], j[k == at_z]
    cells = np.sum((x[i + 1] - x[i]) * (y[np.minimum(j + 1, shape[1])] - y[j - 1]) / 2)
    assert cells == pytest.approx(140e6, rel=0.12)                         # square micrometres
    middle = (np.abs(x[i] + x[i + 1]) < 1900) & (np.abs(y[j]) < 900)
    assert not middle.any() and len(i) > 100


def turned(shape, degrees):
    from openem import em

    return em.Transformed(geometry=shape, transform=em.Transformed.rotation(np.radians(degrees), 2))


def test_sheets_made_of_other_shapes_are_marked():
    """A sheet keeps its metal as the difference of two sheets and when it is turned in its plane."""
    from openem import em
    from openem.scene import media

    margins = (1.0, 1.0, 1.0)
    sheet = em.Box(center=(0, 0, 0), size=(1000, 400, 0))
    for shape in (turned(sheet, 30), turned(sheet, 90),
                  em.ClipOperation(operation="difference", geometry_a=sheet,
                                   geometry_b=em.Box(center=(0, 0, 0), size=(100, 100, 0)))):
        thick = media.with_thickness(shape, margins)
        lo, hi = thick.bounds
        assert hi[2] - lo[2] == pytest.approx(4.0) and hi[0] - lo[0] == pytest.approx(
            shape.bounds[1][0] - shape.bounds[0][0], rel=0.02)


def test_a_disk_is_a_sheet():
    disk = {"name": "disk", "shape": "cylinder", "center": [0, 0, 0], "radius": 6, "length": 0,
            "axis": "z", "material": "pec"}
    (x, _, z), _ = lines_and_metal([disk], mesh={"max_step": {"disk": [0.5, 0.5, 5]}})
    assert np.diff(x)[(x[:-1] > -6000) & (x[1:] < 6000)].max() <= 500 * (1 + 1e-9)
    assert np.any(np.isclose(z, 0.0, atol=1e-9))


def test_the_largest_step_of_a_sheet_holds_for_the_cells_on_its_two_sides():
    strip = {"name": "strip", "shape": "box", "center": [0, 0, 0], "size": [12, 1, 0], "material": "pec"}
    for step in (0.2, 0.1):
        (_, _, z), _ = lines_and_metal([strip], mesh={"max_step": {"strip": step}})
        at = int(np.argmin(np.abs(z)))
        assert z[at] == pytest.approx(0.0, abs=1e-9)
        assert max(z[at + 1] - z[at], z[at] - z[at - 1]) <= 1e3 * step * (1 + 1e-9)
        assert np.diff(z).max() > 1e3 * step                          # coarser again farther away


@pytest.mark.parametrize("wrong, said", [
    ({"objects": [polygon(NOTCHED) | {"material": {"permittivity": 2}}]}, "only a metal"),
    ({"objects": [polygon(NOTCHED) | {"range": [1, 0]}]}, "lower to the higher"),
    ({"objects": [polygon(NOTCHED, holes=[[[0, 0], [1, 1]]])]}, "at least three"),
    ({"elements": [{"center": [0, 0, 0], "size": [1, 1, 0], "voltage_axis": "x"}]}, "resistance"),
    ({"elements": [{"center": [0, 0, 0], "size": [1, 1, 1], "voltage_axis": "x", "resistance": 1}]},
     "flat rectangle"),
    ({"elements": [{"center": [0, 0, 0], "size": [0, 1, 0], "voltage_axis": "x", "resistance": 1}]},
     "length of the element"),
    ({"mesh": {"max_step": {"nothing": 1}}}, "max_step names"),
])
def test_what_is_refused(wrong, said):
    described_ = described(wrong.pop("objects", []), **wrong)
    with pytest.raises(spec.SpecError, match=said):
        spec.normalize(described_)


def strip_line(end):
    """A strip on a board with a port at one end and ``end``, a port or an element, at the other."""
    place = {"name": "end", "center": [4, 0, 0.5], "size": [0, 2, 1], "voltage_axis": "z"}
    return {"unit": "mm", "frequency": {"min": 2, "max": 6, "unit": "GHz", "points": 5},
            "objects": [{"name": "board", "shape": "box", "center": [0, 0, 0.5], "size": [14, 8, 1],
                         "material": {"permittivity": 3}},
                        {"name": "ground", "shape": "box", "center": [0, 0, 0], "size": [14, 8, 0],
                         "material": "pec"},
                        {"name": "strip", "shape": "box", "center": [0, 0, 1], "size": [8, 2, 0],
                         "material": "pec"}],
            "ports": [{"name": "p", "center": [-4, 0, 0.5], "size": [0, 2, 1], "voltage_axis": "z"}]
            + ([place] if end is None else []),
            "elements": [] if end is None else [{**place, **end}],
            "domain": {"center": [0, 0, 2], "size": [14, 8, 4]}, "boundaries":
            {"x": ["pec", "pec"], "y": ["pec", "pec"], "z": ["pec", "pec"]},
            "run": {"shutoff": 1e-6},
            "mesh": {"cells_per_wavelength": 15, "min_cells": {"board": [0, 0, 2]}}}


def solved(end, drive=("p",)):
    built = spec.build(strip_line(end))
    return built.freqs, rf.solve(built.sim, built.ports, built.freqs, drive=list(drive))


@pytest.fixture(scope="module")
def two_ports():
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("OPENEM_ENGINE", "cpu")
        return solved(None, ("p", "end"))


@pytest.mark.parametrize("element, load", [
    ({"resistance": 20.0}, lambda s: 20.0),
    ({"inductance": 2e-9}, lambda s: s * 2e-9),
    ({"capacitance": 1e-12}, lambda s: 1 / (s * 1e-12)),
    ({"resistance": 30.0, "capacitance": 1e-12, "inductance": 2e-9},
     lambda s: 30 + s * 2e-9 + 1 / (s * 1e-12)),
    ({"resistance": 200.0, "capacitance": 1e-12, "connection": "parallel"},
     lambda s: 1 / (1 / 200 + s * 1e-12)),
])
def test_an_element_does_what_its_impedance_does_at_a_port(element, load, two_ports, monkeypatch):
    """The reflection with an element at the end of a line is that of the two-port with the
    impedance of the element at its second port. Not to the last digit: a port spreads its current
    over the width it is drawn with, an element over whole cells."""
    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    freqs, whole = two_ports
    z = load(2j * np.pi * freqs)
    end = (z - 50) / (z + 50)
    want = whole.s_param("p", "p") + (whole.s_param("p", "end") * whole.s_param("end", "p") * end
                                      / (1 - whole.s_param("end", "end") * end))
    got = solved(element)[1].s_param("p", "p")
    assert np.abs(got - want).max() < 0.035, (got, want)


def test_a_sheet_that_ends_on_a_metal_wall_has_no_edge_there():
    """A floor with a hole between two cavities of a block of metal: the lines stay on the walls."""
    def part(name, z, material):
        return {"name": name, "shape": "box", "center": [0, 0, sum(z) / 2],
                "size": [20, 10, z[1] - z[0]], "material": material}

    floor = polygon([[-10, -5], [10, -5], [10, 5], [-10, 5]], holes=[[[-2, -2], [2, -2], [2, 2], [-2, 2]]])
    wall = {"name": "block", "shape": "box", "center": [0, 0, 0], "size": [30, 20, 30], "material": "pec"}
    built = spec.build({
        "unit": "mm", "frequency": {"min": 10, "max": 20, "unit": "GHz"},
        "objects": [wall, part("below", (-10, 0), "air"), part("above", (0, 10), "air"), floor],
        "sources": [{"type": "dipole", "center": [3, 1, 4], "polarization": "z"}],
        "domain": {"center": [0, 0, 0], "size": [30, 20, 30]},
        "boundaries": {"x": "pec", "y": "pec", "z": "pec"}})
    x, y, z = (np.asarray(built.sim.grid.boundaries.to_dict[a]) for a in "xyz")
    for lines, at in ((x, 10000), (x, -10000), (y, 5000), (y, -5000), (z, 0)):
        assert np.any(np.isclose(lines, at, atol=1e-6))
    assert parts_at(x, 2000)[::-1] == pytest.approx((1 / 3, 2 / 3))
