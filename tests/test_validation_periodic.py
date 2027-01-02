# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The validation of structures that repeat (validation/periodic.py): the plan, the grids of the
descriptions, the formulas the runs are compared with, and the tables of the page from the
stored results; no solver runs here."""

import json
import pathlib

import numpy as np
import pytest

from openem import spec as sp
from validation import periodic, published, report, run

STORED = pathlib.Path(periodic.__file__).parent / "results" / "periodic"
C0 = 299_792_458.0


def _plan(label: str) -> tuple:
    return next((case, options) for name, case, options in periodic.PLAN if name == label)


def test_every_periodic_case_is_known_and_named_once():
    labels = [label for label, _, _ in periodic.PLAN]
    assert len(labels) == len(set(labels)) == 42
    others = [label for plan in (report.PLAN, published.PLAN) for label, _, _ in plan]
    assert not set(labels) & set(others)
    for _, case, options in periodic.PLAN:
        assert run.CASES[case] is periodic.CASES[case]
        description = periodic.DESCRIPTIONS[case](**options)
        assert run.describe(case, **options) == description
        sp.normalize(description)                       # raises on what is not a description


@pytest.mark.parametrize("label", [
    "wave_empty_z_80p", "wave_wall_40s_20", "wave_slab_60s_40", "strips_30s_40",
    "array_150x_wide", "row_6", "row_cell_60", "walls_phase", "walls_wide"])
def test_the_descriptions_give_the_grids_of_the_stored_results(label):
    built = sp.build(run.describe(*_plan(label)[:1], **_plan(label)[1]))
    stored = json.loads((STORED / label / "result.json").read_text())
    assert run._grid(built)["cells"] == stored["cells"]


def test_the_builder_warns_of_the_orders_that_start_to_travel_next_to_a_band():
    """Five cells of the plan have such a frequency within reach of their pulse, and are the
    ones whose records ring longest; no other case has anything to be warned of."""
    warned = {}
    for label, case, options in periodic.PLAN:
        if "_40" in label and case == "periodic_wave":
            continue                                    # the fine grids of the same cells
        warnings = sp.build(run.describe(case, **options)).warnings
        if warnings:
            warned[label] = warnings
    assert sorted(warned) == ["array_120x", "array_150x_wide", "row_6", "row_cell_120",
                              "row_cell_180"]
    assert all(len(w) == 1 and "to travel at" in w[0] for w in warned.values())
    assert "12.49 GHz (order -1 along x, 0 along y)" in warned["array_120x"][0]
    assert "7.287 GHz (order -1 along x, 0 along y)" in warned["array_150x_wide"][0]
    assert "9.369 GHz (order -3 along x, 0 along y)" in warned["row_6"][0]


def test_a_row_of_cells_has_the_grid_and_the_step_of_the_single_cell():
    """What the comparison of the cell with the row rests on: the same cells six times over
    and the same time step, so that the two runs do the same arithmetic."""
    row = sp.build(run.describe(*_plan(f"row_{periodic.ROW}")[:1],
                                **_plan(f"row_{periodic.ROW}")[1]))
    cell = sp.build(run.describe("periodic_row", phase_x=60.0))
    lines = {a: [np.diff(getattr(b.sim.grid.boundaries, a)) for b in (row, cell)] for a in "xyz"}
    assert np.allclose(lines["x"][0].reshape(periodic.ROW, -1), lines["x"][1], rtol=1e-12)
    assert all(np.array_equal(*lines[a]) for a in "yz")
    assert row.sim.dt == cell.sim.dt and row.sim.num_time_steps == cell.sim.num_time_steps
    assert row.drive == ["feed0"] and len(row.ports) == periodic.ROW
    with pytest.raises(ValueError, match="no phase between them"):
        periodic.post_cell(phase_x=60.0, count=periodic.ROW)


def test_the_angle_of_a_wave_follows_the_frequency():
    assert periodic.angles(10e9, 10e9, 40.0) == pytest.approx(40.0)
    # at twice the frequency the sine is half
    assert periodic.angles(20e9, 10e9, 30.0) == pytest.approx(np.degrees(np.arcsin(0.25)))
    f = np.array([9.2e9, 10e9, 10.8e9])
    assert np.round(periodic.angles(f, 10e9, 40.0), 2).tolist() == [44.32, 40.0, 36.53]


def test_the_formula_of_a_slab_on_cases_with_a_known_answer():
    f0 = 10e9
    quarter = C0 / f0 / 2.0 / 4.0                       # of a wavelength in permittivity 4
    for pol in "sp":
        # head on, a slab of half a wavelength is not there and one of a quarter reflects most
        r, t = periodic.slab(f0, f0, 0.0, pol, 4.0, 2 * quarter)
        assert r == pytest.approx(0.0, abs=1e-12) and t == pytest.approx(1.0)
        r, t = periodic.slab(f0, f0, 0.0, pol, 4.0, quarter)
        assert r == pytest.approx(0.36) and t == pytest.approx(0.64)
        f = np.linspace(8e9, 12e9, 9)
        # without loss the two shares add up to the whole, and a wall sends everything back
        r, t = periodic.slab(f, f0, 40.0, pol, 4.0, 10e-3)
        assert np.allclose(r + t, 1.0, atol=1e-12) and 0.0 < r.min() < r.max() < 0.5
        r, t = periodic.slab(f, f0, 40.0, pol, 4.0, 10e-3, wall=True)
        assert np.allclose(r, 1.0, atol=1e-12) and not t.any()
        # with loss something is missing, more of it in front of a wall
        r, t = periodic.slab(f, f0, 40.0, pol, 4.0 * (1 + 0.05j), 10e-3)
        assert 0.1 < (1 - r - t).min() < (1 - r - t).max() < 0.3
        # away from f0 the wave has the angle that goes with its frequency
        there = periodic.slab(f[0], f[0], float(periodic.angles(f[0], f0, 40.0)), pol, 4.0, 10e-3)
        assert periodic.slab(f[:1], f0, 40.0, pol, 4.0, 10e-3)[0][0] == pytest.approx(there[0])
    # at Brewster's angle the p wave passes a slab of any thickness, and the s wave does not
    brewster = float(np.degrees(np.arctan(2.0)))
    assert periodic.slab(f0, f0, brewster, "p", 4.0, 3.3e-3)[0] == pytest.approx(0.0, abs=1e-12)
    assert periodic.slab(f0, f0, brewster, "s", 4.0, 3.3e-3)[0] > 0.3
    # a thick lossy slab reflects what its front face reflects (Fresnel, head on)
    r, t = periodic.slab(f0, f0, 0.0, "s", 4.0 * (1 + 0.5j), 1.0)
    face = abs((1 - np.sqrt(4.0 * (1 + 0.5j))) / (1 + np.sqrt(4.0 * (1 + 0.5j)))) ** 2
    assert r == pytest.approx(face) and t == pytest.approx(0.0, abs=1e-12)


def test_the_lossy_slab_is_compared_at_the_permittivity_its_loss_model_has():
    """A loss tangent held over a band is a causal model: its real part falls with the
    frequency. The reference of a lossy case is the formula at that permittivity."""
    from openem import wideband

    for label in ("wave_lossy_40s_40", "wave_wall_40p_20"):
        case, options = _plan(label)
        assert periodic.DESCRIPTIONS[case](**options)["loss"] == "wideband"
        stored = json.loads((STORED / label / "result.json").read_text())
        f = np.array(stored["freq_hz"])
        eps = np.conj(wideband.permittivity(f, 4.0, options["loss_tangent"], f[0], f[-1]))
        assert np.allclose(eps.imag / eps.real, options["loss_tangent"], rtol=0.01)
        assert eps.real[0] > 4.0 > eps.real[-1] and eps.real[0] - eps.real[-1] < 0.06
        want = periodic.slab(f, 10e9, 40.0, options["pol"], eps, 10e-3,
                             options.get("wall", False))
        assert np.allclose(stored["reflected_formula"], want[0], rtol=1e-12)
        fixed = periodic.slab(f, 10e9, 40.0, options["pol"],
                              4.0 * (1 + 1j * options["loss_tangent"]), 10e-3,
                              options.get("wall", False))
        assert 1e-3 < np.abs(fixed[0] - want[0]).max() < 2e-2


def test_the_angles_of_the_orders_of_a_cell():
    f = np.array([8e9, 10e9, 12e9])
    # 60 degrees between cells 16 mm apart: the beam, and an order that does not travel
    beam, other = periodic.order_angles(f, [(0, 0), (-1, 0)], (60.0, 0.0), 16e-3)
    assert beam == pytest.approx(np.degrees(np.arcsin(C0 / f / 16e-3 / 6.0)))
    assert np.isnan(other).all()
    # 150 degrees and 24 mm: order -1 travels from 7.287 GHz on, on the other side of the axis
    beam, other = periodic.order_angles(f, [(0, 0), (-1, 0)], (150.0, 0.0), 24e-3)
    assert np.isfinite(other).all() and (other > beam).all()
    start = C0 * (1 - 150 / 360) / 24e-3
    assert start == pytest.approx(7.287e9, rel=1e-4)
    assert np.isnan(periodic.order_angles(0.999 * start, [(-1, 0)], (150.0, 0.0), 24e-3)).all()
    assert periodic.order_angles(1.001 * start, [(-1, 0)], (150.0, 0.0), 24e-3)[0] > 85.0
    # a phase along both axes: the sines add up as the two sides of a right triangle
    both = periodic.order_angles(f, [(0, 0)], (60.0, 90.0), 16e-3)[0]
    assert np.sin(np.radians(both)) == pytest.approx(
        C0 / f / 16e-3 * np.hypot(60 / 360, 90 / 360))


def test_the_reflection_of_a_cell_from_the_couplings_of_a_row():
    """A row of N cells with periodic sides is a ring: its matrix depends on the distance
    between two ports only, and the waves with a phase step of 360 k / N degrees from port to
    port are its eigenvectors. The reflection of the cell with that phase is the eigenvalue."""
    rng = np.random.default_rng(3)
    n = 6
    cell = rng.normal(size=(5, n)) + 1j * rng.normal(size=(5, n))     # frequencies, phases
    step = 2 * np.pi * np.arange(n) / n
    # the coupling from port 0 to port m: the mean of the reflections, each turned back m steps
    coupling = np.array([(cell * np.exp(-1j * m * step)).mean(axis=1) for m in range(n)]).T
    for k in range(n):
        assert periodic.from_row(coupling, 360.0 * k / n) == pytest.approx(cell[:, k])
    # the same from the whole matrix of the ring, every port lagging the one before it
    ring = np.array([[coupling[0, (i - j) % n] for j in range(n)] for i in range(n)])
    wave = np.exp(-1j * step[2] * np.arange(n))
    assert ring @ wave == pytest.approx(cell[0, 2] * wave)
    # a reciprocal ring couples alike to both hands: a phase and its negative reflect the same
    cell[:, 4:] = cell[:, [2, 1]]
    coupling = np.array([(cell * np.exp(-1j * m * step)).mean(axis=1) for m in range(n)]).T
    assert coupling[:, 1:] == pytest.approx(coupling[:, :0:-1])
    assert periodic.from_row(coupling, -120.0) == pytest.approx(cell[:, 2])
    # and so does the row of the stored results, to the rounding of its run
    with np.load(STORED / f"row_{periodic.ROW}" / "curves.npz") as z:
        stored = z["coupling"]
    assert np.abs(stored[:, 1:] - stored[:, :0:-1]).max() < 2e-7


def test_the_tables_of_the_page_come_from_the_stored_results():
    done = periodic.results(STORED)
    assert len(done) == len(periodic.PLAN)
    assert {r["engine"] for r in done.values()} == {"gpu"}
    tables = periodic.tables(STORED)
    assert [len(rows) - 1 for rows in tables.values()] == [25, 2, 5, 5, 2, 5]
    assert json.loads((STORED / "summary.json").read_text())["tables"] == tables

    wave = {label: r for label, r in done.items() if r["case"] == "periodic_wave"}
    empty = {label: r for label, r in wave.items() if label.startswith("wave_empty")}
    assert len(empty) == 9 and all(r["orders"] == ["0,0"] for r in wave.values())
    assert max(r["reflected_off"] for r in empty.values()) < 4e-7
    # at 80 degrees what still travels at the end of the run counts: ended at 1e-8 it is 2e-5
    assert max(r["passed_off"] for label, r in empty.items() if label != "wave_empty_z_80p") < 4e-5
    assert empty["wave_empty_z_80p"]["passed_off"] < 2.4e-4
    steep = {"wave_empty_z_75s": 3.4e-4, "wave_empty_z_80p": 2.1e-3}
    for label, r in empty.items():
        assert r["orders_off_flux"] < steep.get(label, 2e-5)
    assert all(r["order_angle_off_deg"] == 0.0 for r in wave.values())

    def off(kind: str, cells: int) -> float:
        return max(max(r["reflected_off"], r["passed_off"] or 0.0) for label, r in wave.items()
                   if label.startswith(f"wave_{kind}") and label.endswith(f"_{cells}"))

    assert 4.8e-3 < off("slab", 20) < 4.9e-3 and off("slab", 40) < 1.4e-3
    assert off("lossy", 20) < 3.1e-3 and off("lossy", 40) < 8.1e-4
    assert off("wall", 20) < 1.62e-2 and off("wall", 40) < 4.5e-3
    assert max(r["balance_off"] for label, r in wave.items() if "slab" in label) < 3.0e-4

    coarse, fine = ([float(v) for v in row[2:]] for row in tables["Strips"][1:])
    assert max(coarse[:2]) < 3.8e-3 and max(fine[:2]) < 2.4e-3          # Babinet's principle
    assert coarse[2] < 1.2e-3 and fine[2] < 6.6e-4 and max(coarse[3], fine[3]) < 6.1e-5
    assert coarse[4] < 2.0e-4 and fine[4] < 6e-5 and max(coarse[5], fine[5]) < 7e-5

    cells = [r for r in done.values() if r["case"] == "periodic_array"]
    assert max(r["balance_off"] for r in cells) < 2.0e-3
    assert all(r["orders_travel_alike"] and r["order_angle_off_deg"] < 5.1e-7 for r in cells)
    assert sorted(len(r["orders"]) for r in cells) == [1, 1, 1, 1, 2]

    rows = tables["The cell against a row of cells"]
    assert [row[0] for row in rows[1:]] == ["0", "60", "120", "180", "row of 6"]
    assert max(float(row[4]) for row in rows[1:5]) < 6e-8
    assert rows[1][3] == "1.000 to 1.000" and len({row[2] for row in rows[1:]}) == 1

    column, wide = tables["Antiphase and the walls it leaves"][1:]
    assert float(column[3]) < 5e-9 and column[6] == "0.0021"
    assert column[4] == "1.0008 to 1.0010" and wide[4] == "0.9295 to 0.9601"
    check = json.loads((STORED / "crosscheck" / "walls_walls.json").read_text())
    assert check["cells"]["openem"] == check["cells"]["openems"] == done["walls_walls"]["cells"]
    assert check["s"]["S11"]["max_difference"] < 0.0022

    # the numpy solver: the same curves; what the page rounds can differ by one step of that
    assert [row[1] for row in tables["The two solvers"][1:]] == ["25", "4", "5", "5", "3"]
    worst = {"exact": 0.0, "rounded": 0.0}
    for label, r in done.items():
        assert json.loads((STORED / "cpu" / label / "result.json").read_text())["engine"] == "cpu"
        with np.load(STORED / label / "curves.npz") as a, \
                np.load(STORED / "cpu" / label / "curves.npz") as b:
            for key in a.files:
                kind = "exact" if key in ("s", "coupling") or (
                    r["case"] == "periodic_wave" and key in ("reflected", "passed")) else "rounded"
                worst[kind] = max(worst[kind], float(np.abs(a[key] - b[key]).max()))
    assert 0.0 < worst["exact"] < 6e-8 and worst["rounded"] < 1.01e-6
