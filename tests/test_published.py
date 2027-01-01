# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The examples that other programs publish (validation/published.py): the plan, the grids of
the descriptions, the comparison of two curves, the two parts of a circular polarization, the
notches of a curve and the mirror image of a model in its magnetic wall; no solver runs here."""

import json
import pathlib

import numpy as np
import pytest

from openem import farfield
from openem import spec as sp
from validation import crosscheck, examples, published, report, run, tutorials

STORED = pathlib.Path(published.__file__).parent / "results" / "published"


def test_every_published_case_is_known_and_named_once():
    labels = [label for label, _, _ in published.PLAN]
    assert len(labels) == len(set(labels)) == 64
    assert not set(labels) & {label for label, _, _ in report.PLAN}
    for _, case, options in published.PLAN:
        assert case in run.CASES
        assert callable(getattr(tutorials if case == "tutorial" else examples, options["which"]))


@pytest.mark.parametrize("label, cells", [
    ("tut_patch_20", 413_712), ("tut_notch_50", 514_176), ("tut_transition_60", 484_848),
    ("tut_monopole_20", 794_880), ("ex_patch_20", 1_072_500),
    ("ex_filter_published_40", 807_840), ("ex_filter_optimized_40", 835_380),
    ("ex_hybrid_20", 2_314_088), ("ex_circular_20", 4_225_296),
    ("ex_line_fence_20", 589_680), ("ex_line_open_20_thick", 504_600),
    ("ex_line_measured_20_round", 435_942), ("ex_line_measured_20_wide", 603_508)])
def test_the_descriptions_give_the_grids_of_the_stored_results(label, cells):
    case, options = next((c, o) for name, c, o in published.PLAN if name == label)
    built = sp.build(run.describe(case, **options))
    assert run._grid(built)["cells"] == cells
    # nothing about the mesh is left to say; a foil that is thick against a narrow strip is
    assert [w for w in built.warnings if "foil" not in w] == []


def test_the_strips_of_the_coupled_line_filter_lie_end_to_end():
    for design, size in (("published", (24.0, 10.8)), ("optimized", (26.0165, 11.0688))):
        strips, length, width = examples.filter_strips(design)
        assert (round(length, 4), round(width, 4)) == size and len(strips) == 8
        ends = sorted({x for x0, x1, _, _ in strips for x in (x0, x1)})
        assert len(ends) == 5 and ends[0] == -ends[-1] == -length / 2    # four sections
        for (x0, x1, y0, y1), (u0, u1, v0, v1) in zip(strips[0::2], strips[1::2]):
            assert (x0, x1) == (u0, u1) and y0 > v1 > v0                 # a pair, a gap apart


def test_two_curves_are_compared_over_the_band_both_have():
    f = np.linspace(1.0, 3.0, 201)
    mine = np.exp(1j * f)
    other_f = np.linspace(2.0, 4.0, 401)
    theirs = 0.5 * np.exp(1j * other_f)
    assert published._apart(f, mine, other_f, theirs) == pytest.approx(0.5, abs=1e-4)
    size = published._apart(f, mine, other_f, theirs, magnitude=True)
    assert size == pytest.approx(0.5, abs=1e-4)
    level = published._apart(f, mine, other_f, theirs, decibel=True)
    assert level == pytest.approx(20 * np.log10(2.0), abs=1e-3)
    # outside the common band nothing is compared: a curve that differs there only
    assert published._apart(f, np.where(f < 2.0, 9.0, 0.5 * np.exp(1j * f)), other_f,
                            theirs) == pytest.approx(0.0, abs=1e-4)


def test_a_field_that_turns_from_x_to_y_on_its_way_along_z_is_right_handed():
    # phasors with exp(-i w t): x + i y points along x first and along y a quarter period later
    right, left = run._circular(np.array([1.0, 1.0, 1.0]), np.array([1j, -1j, 0.0]))
    assert np.allclose(np.abs(right), [np.sqrt(2.0), 0.0, np.sqrt(0.5)])
    assert np.allclose(np.abs(left), [0.0, np.sqrt(2.0), np.sqrt(0.5)])
    ratio = run._axial_ratio_db(np.array([1.0, 1.0]), np.array([0.0, 0.5]))
    assert ratio[0] == pytest.approx(0.0, abs=1e-9)                       # a circle
    assert ratio[1] == pytest.approx(20.0 * np.log10(3.0))                # axes of 1.5 and 0.5
    # an opening in the plane z = 0 that such a wave leaves through: E = x + i y, H = z x E / eta
    x = np.linspace(-0.2, 0.2, 41)
    one = np.ones((x.size, x.size))
    face = {"axis": 2, "sign": 1, "position": 0.0, "u": x, "v": x,
            "bounds": ((-0.2, 0.2), (-0.2, 0.2)), "e": {"u": one, "v": 1j * one},
            "h": {"u": -1j * one / farfield.ETA0, "v": one / farfield.ETA0}}
    e_theta, e_phi = farfield.transform([face], 3e9, np.array([0.0, 0.2]), np.array([0.0, 1.0]))
    right, left = run._circular(e_theta, e_phi)
    assert np.abs(right).min() > 0.5 and np.abs(left).max() < 1e-9 * np.abs(right).max()


def test_the_largest_value_of_a_cut_lies_between_its_samples():
    angle = np.array([0.0, 1.0, 2.0, 3.0])
    assert run._lobe(angle, np.array([1.0, 3.0, 3.0, 1.0])) == pytest.approx(1.5)
    assert run._lobe(angle, 4.0 - (angle - 1.2) ** 2) == pytest.approx(1.2)


def test_a_notch_is_a_lowest_point_that_the_curve_leaves_by_3_db_on_both_hands():
    f = np.linspace(1e9, 100e9, 397)

    def dip(at, depth, width):
        return -depth / (1.0 + ((f - at) / width) ** 2)

    ripple = 0.5 * np.sin(f / 3e9)                                # 1 dB from top to bottom
    found = run._notches(f, -0.5 + dip(45.75e9, 20.0, 0.4e9) + dip(70.6e9, 8.0, 0.3e9) + ripple)
    assert [round(x / 1e9, 1) for x, _ in found] == [45.8, 70.6]
    assert [round(level) for _, level in found] == [-20, -8]
    assert run._notches(f, -0.01 * f / 1e9) == []                # a slope has no lowest point
    assert run._notches(f, -0.5 + ripple) == []
    # two dips close together count as two only if the curve comes up by 3 dB between them
    near = run._notches(f, dip(50e9, 20.0, 1e9) + dip(51.5e9, 18.0, 1e9))
    apart = run._notches(f, dip(50e9, 20.0, 1e9) + dip(56e9, 18.0, 1e9))
    assert (len(near), len(apart)) == (1, 2)


def test_the_vias_of_the_coplanar_line_stand_where_its_page_has_them():
    def vias(model, **options):
        return [o for o in examples.via_fence_line(model, **options)["objects"]
                if o["name"].startswith("via ")]

    def places(model):
        return [o["center"][:2] for o in vias(model)]

    assert vias("open") == []
    fence, measured = places("fence"), places("measured")
    assert (len(fence), fence[0], fence[-1]) == (21, [400.0, -2873.0], [400.0, 2873.0])
    assert (len(measured), measured[0], measured[-1]) == (11, [1212.7, -2540.0], [1212.7, 2540.0])
    # a square post that acts as the round via of the page, or that via in the steps of the grid
    post, via = vias("fence")[0], vias("fence", posts="round")[0]
    assert post["shape"] == "box" and post["size"] == [129.153, 129.153, 101.6]
    assert (via["shape"], via["radius"], via["length"]) == ("cylinder", 76.2, 101.6)
    assert post["center"] == via["center"] == [400.0, -2873.0, -50.8]
    # a port ends where the first round via of the fence does, 0.8 beyond the 50 of the page
    port = examples.via_fence_line("fence")["ports"][0]
    assert port["center"][1] + port["size"][1] / 2 == pytest.approx(fence[0][1] - 76.2)
    thick = examples.via_fence_line("open", conductor="pec", thick=True)
    assert [o["size"][2] for o in thick["objects"] if o["name"] in ("strip", "side", "gap")] \
        == [17.78] * 3 and "loss" not in thick


def test_the_posts_and_the_ground_of_the_measured_board_are_whole_on_the_grid():
    """The eleven posts stand on grid lines, and so does the ground plane on the lower wall,
    whose height and the wall's differ in the last bits. Every field component on a face of a
    post and on the ground is conducting: 49 lines through each of the six cells of the board
    for a post, and the whole lowest plane for the ground. Two of the posts once lacked the
    lines of two faces, and the ground was no conductor at all."""
    from openem import rf, scene

    built = sp.build(examples.via_fence_line("measured", conductor="pec"))
    drive = built.drive if isinstance(built.drive, str) else list(built.drive)[0]
    sim = rf.attach(built.sim, built.ports, drive=drive,
                    source_time=rf.default_source_time(built.freqs))
    sc = scene.from_simulation(sim)
    nx, ny, nz = sc.shape
    assert sc.pec_ez.size == 11 * 49 * 6
    ground = [np.count_nonzero(np.asarray(idx) % nz == 0) for idx in (sc.pec_ex, sc.pec_ey)]
    assert ground == [nx * ny, nx * ny]


def test_a_model_with_a_magnetic_wall_is_mirrored_in_it():
    model = {
        "grid": {"x": [0.0, 1.0, 3.0], "y": [-2.0, 0.0, 2.0], "z": [0.0, 1.0]},
        "boundaries": {"x": ["pmc", "pml"], "y": ["pml", "pml"], "z": ["pec", "pml"]},
        "pml_cells": [[0, 12], [12, 12], [0, 12]], "far_field": [],
        "objects": [
            {"shape": "box", "lo": [-1.0, -2.0, 0.0], "hi": [1.0, 2.0, 0.0], "pec": True},
            {"shape": "cylinder", "center": [2.0, 1.0, 0.5], "radius": 0.2, "length": 1.0,
             "axis": 2, "pec": True},
            {"shape": "polygon", "vertices": [[1.0, 0.0], [2.0, 0.0], [2.0, 1.0]], "axis": 2,
             "range": [0.0, 1.0], "permittivity": 2.0, "conductivity": 0.0}],
        "ports": [
            {"name": "1", "lo": [1.0, -2.0, 0.0], "hi": [2.0, -1.0, 0.0], "axis": 0,
             "impedance": 100.0},
            {"name": "2", "lo": [0.5, 0.0, 0.0], "hi": [0.5, 0.0, 1.0], "axis": 2,
             "impedance": 50.0}]}
    before = json.dumps(model)
    whole = crosscheck.unfold(model)
    assert json.dumps(model) == before                           # the model itself is left alone
    assert whole["grid"]["x"] == [-3.0, -1.0, 0.0, 1.0, 3.0] and whole["grid"]["y"] == [-2, 0, 2]
    assert whole["boundaries"]["x"] == ["pml", "pml"] and whole["pml_cells"][0] == [12, 12]
    # every object is followed by its image, so that the later one still wins where two overlap
    assert [o["shape"] for o in whole["objects"]] == [
        "box", "box", "cylinder", "cylinder", "polygon", "polygon"]
    assert whole["objects"][1]["lo"] == [-1.0, -2.0, 0.0]        # across the wall: its own image
    assert whole["objects"][3]["center"] == [-2.0, 1.0, 0.5]
    assert whole["objects"][5]["vertices"] == [[-1.0, 0.0], [-2.0, 0.0], [-2.0, 1.0]]
    # the ports first, then their images: a field across the wall turns round, one along it not
    assert [p["name"] for p in whole["ports"]] == ["1", "2", "1 image", "2 image"]
    across, along = whole["ports"][2:]
    assert (across["lo"][0], across["hi"][0], across["sign"], across["image_of"]) \
        == (-2.0, -1.0, -1.0, "1")
    assert (along["lo"][0], along["sign"], along["image_of"]) == (-0.5, 1.0, "2")
    assert crosscheck.unfold(whole) == whole                     # no magnetic wall is left


def test_the_measured_line_is_compared_with_the_curves_of_its_paper(tmp_path):
    done = report.results(STORED, published.PLAN)
    z = published._curves(STORED, "ex_line_measured_20")
    ghz, db = z["freq"] / 1e9, run._db(z["s21"])
    # two curves made from a stored run: beside it up to 30 GHz and far from it above
    points = np.linspace(2.0, 39.0, 38)
    for name, below in (("measured.csv", 0.1), ("simulated.csv", -0.25)):
        level = np.interp(points, ghz, db) - np.where(points <= 30.0, below, 5.0)
        np.savetxt(tmp_path / name, np.c_[points, level], delimiter=",", header="x, y",
                   comments="")
    rows = published.table_paper(done, STORED, tmp_path / "measured.csv",
                                 tmp_path / "simulated.csv")
    assert rows[1][0] == "paper: finite elements" and rows[1][4:] == ["0.35 / 0.35", "n/a"]
    row = next(r for r in rows if r[0] == "ex_line_measured_20")
    assert row[1:4] == ["copper, sheets", "square posts", "434,484"]
    assert row[4:] == ["0.10 / 0.10", "0.25 / 0.25"]
    # the board that was measured only: fourteen runs
    assert len(rows) - 2 == 14 and all(r[0].startswith("ex_line_measured") for r in rows[2:])


def test_the_tables_of_the_page_come_from_the_stored_results():
    done, refs = report.results(STORED, published.PLAN), published.references(STORED)
    assert len(done) == len(published.PLAN) and set(refs) == set(tutorials.SCRIPTS)
    tables = {title: make(done, refs, STORED) for title, make in published.TABLES.items()}
    # a heading, a row for every run, and the rows of what the scripts and the pages report
    assert [len(rows) - 1 for rows in tables.values()] == [8, 4, 5, 4, 6, 8, 5, 4, 32]
    same = published.table_same_grid(STORED)
    assert len(same) - 1 == 14
    # all but the horn, along whose flare OpenEM closes the steps of the grid and openEMS does not
    rows = [row for row in same[1:] if row[0] != "tut_horn_20"]
    assert max(float(row[2]) for row in rows) < 0.08           # complex S-parameters
    assert max(float(row[3]) for row in rows) < 0.03           # their magnitudes
    stored = json.loads((STORED / "summary.json").read_text())
    assert stored["tables"] == {**tables, "The same grids in openEMS": same}
