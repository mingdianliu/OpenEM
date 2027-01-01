# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The tasks of the evaluation and the measures that grade them."""

import inspect
import json
import pathlib

import numpy as np
import pytest

from evaluation import grids
from evaluation import measure as ms
from evaluation import tasks as tk
from openem import rf

FAMILIES = {"antenna", "interconnect", "wave", "waveguide"}


def _measures(task):
    """Every measure a task names, with where it stands."""
    for c in task["checks"]:
        yield f"check {c['name']}", c["measure"], c["tolerance"]
    for q in task["questions"]:
        yield f"question {q['text'][:30]}", q["measure"], q["tolerance"]
    for key in ("tune", "converge"):
        if task.get(key):
            yield key, task[key]["measure"], task[key].get("tolerance", {"rel": 0.0})


def test_the_tasks_are_well_formed():
    """Every task says what the user wants and knows, and each of its measures exists, takes
    the arguments it is given and names only ports that the reference description has."""
    assert len({t["id"] for t in tk.TASKS}) == len(tk.TASKS) == len(tk.BY_ID)
    for task in tk.TASKS:
        where = task["id"]
        assert task["family"] in FAMILIES, where
        assert task["goal"].startswith("I want") and task["facts"].endswith("."), where
        assert task["checks"] and task["questions"], where
        ports = [p["name"] for p in task["reference"]().get("ports", [])]
        for at, spec, tolerance in _measures(task):
            where = f"{task['id']}, {at}"
            function = ms.MEASURES[spec["measure"]]
            given = {k for k in spec if k != "measure"}
            assert given <= set(inspect.signature(function).parameters) - {"run"}, where
            assert set(tolerance) <= {"rel", "abs", "below", "above"} and tolerance, where
            for key in ("out", "inp", "port"):
                assert spec.get(key) is None or spec[key] in ports, where
        for c in task["checks"]:
            assert "value" not in c or np.isfinite(c["value"]), task["id"]
        if task.get("tune"):
            target = task["tune"]["target"]
            assert ms.close(target, target, task["tune"]["tolerance"]), task["id"]


def test_the_tolerances_leave_room_for_the_default_grid():
    """From ``pifa`` on, the reference description itself uses at most half of each tolerance
    on the grid the builder leaves it with: the default grid, or the advised one where the
    builder warns (the stored runs of ``python -m evaluation.grids``)."""
    results = pathlib.Path(tk.__file__).parent / "results"
    reference = json.loads((results / "reference.json").read_text())
    stored = json.loads((results / "grids.json").read_text())
    names = [t["id"] for t in tk.TASKS]
    assert set(names) == set(reference) == set(stored)
    for task in tk.TASKS[names.index("pifa"):]:
        parts = grids.used(task, reference[task["id"]]["values"], stored[task["id"]])
        compared = [c["name"] for c in task["checks"] if {"rel", "abs"} & set(c["tolerance"])]
        assert sorted(parts) == sorted(compared), task["id"]
        for name, part in parts.items():
            assert part <= 0.5, f"{task['id']}, {name}: {part:.2f} of the tolerance"


def test_every_reference_builds_on_a_mesh_that_needs_no_advice():
    sp = pytest.importorskip("openem.spec")
    for task in tk.TASKS:
        built = sp.build(task["reference"]())
        advice = [w for w in built.warnings if w.startswith("mesh:")]
        if task["id"] in ("dipole", "monopole"):
            # the stored runs were judged by this grid, whose cells are 3.5 times as thick as the strip is wide
            assert len(advice) == 1 and "stands far from any conductor" in advice[0]
            continue
        assert not advice, task["id"]


def _two_port(folder, f, s21, s11=None):
    ports = [rf.LumpedPort(n, (0.0, 0.0, 0.0), (1e3, 0.0, 1e3), 2, 50.0) for n in ("1", "2")]
    s = np.full((f.size, 2, 2), np.nan, dtype=complex)
    s[:, 0, 0] = 0.1 if s11 is None else s11
    s[:, 1, 0] = s21
    data = rf.PortData(ports=ports, freqs=f, s=s)
    data.v["1"] = np.ones((2, f.size), dtype=complex)
    data.i["1"] = np.ones((2, f.size), dtype=complex) / 50.0
    data.voltage_time["1"] = (np.arange(4) * 1e-12, np.zeros((2, 4)))
    data.tail["1"], data.truncation["1"], data.decayed["1"] = 0.0, 0.0, True
    data.save(folder / "ports.npz")
    return ms.Run(folder)


def test_a_transmission_peak_is_measured_as_the_results_chat_finds_it(tmp_path):
    """Position, height and 3 dB width of a resonance; the first two are the very numbers that
    find_in_curve gives the assistant, also when the peak lies between two samples."""
    studio = pytest.importorskip("openem.ui.studio")
    f = np.linspace(4e9, 7e9, 301)
    f0, q, top = 5.1234e9, 70.0, 0.6
    run = _two_port(tmp_path, f, top / (1 + 2j * q * (f - f0) / f0))
    window = {"out": "2", "inp": "1", "f_lo": 4.5, "f_hi": 6.5}
    assert ms.max_ghz(run, **window) == pytest.approx(f0 / 1e9, rel=2e-4)
    assert ms.peak_db(run, **window) == pytest.approx(20 * np.log10(top), abs=0.02)
    assert ms.peak_width_mhz(run, **window) == pytest.approx(f0 / q / 1e6, rel=0.02)
    assert ms.max_db(run, **window) < ms.peak_db(run, **window)        # the largest sample
    found = studio.feature(tmp_path, "s_db", "1", "2", 4.5e9, 6.5e9, "maximum")
    assert found["frequency_hz"] / 1e9 == pytest.approx(ms.max_ghz(run, **window), rel=1e-12)
    assert found["value"] == pytest.approx(ms.peak_db(run, **window), abs=1e-9)
    # a window without the data, or a peak that never falls 3 dB within the sweep
    assert ms.max_ghz(run, out="2", inp="1", f_lo=8.0, f_hi=9.0) is None
    flat = _two_port(tmp_path, f, np.full(f.size, 0.5))
    assert ms.peak_width_mhz(flat, **window) is None


def _monitors(folder, entries, arrays):
    (folder / "monitors.json").write_text(json.dumps(entries))
    np.savez(folder / "monitors.npz", **arrays)
    return ms.Run(folder)


def test_the_front_to_back_ratio_of_a_pattern(tmp_path):
    """A pattern 10 dB stronger towards +x than towards -x and 6 dB stronger towards +z than
    towards -z."""
    theta, phi = np.linspace(0, 180, 61), np.linspace(0, 360, 121)
    t, p = np.meshgrid(np.radians(theta), np.radians(phi), indexing="ij")
    x, z = np.sin(t) * np.cos(p), np.cos(t)
    d = 10 ** (0.5 * x) * 10 ** (0.3 * z)
    run = _monitors(tmp_path, [{"type": "far_field", "monitor": "pattern", "run": "feed",
                                "key": "ff0", "summary": [{"frequency_hz": 1e9}]}],
                    {"ff0_theta": theta, "ff0_phi": phi, "ff0_d": d[None]})
    assert ms.front_to_back_db(run, f=1.0, plane="xy", angle_deg=0.0) == pytest.approx(10.0)
    assert ms.front_to_back_db(run, f=1.0, plane="xy", angle_deg=180.0) == pytest.approx(-10.0)
    assert ms.front_to_back_db(run, f=1.0, plane="xz", angle_deg=0.0) == pytest.approx(6.0)
    assert ms.front_to_back_db(run, f=1.0, plane="xz", angle_deg=90.0) == pytest.approx(10.0)
    assert ms.front_to_back_db(run, f=2.0, plane="xy") is None      # no pattern at 2 GHz


def test_the_frequency_at_which_the_least_power_passes(tmp_path):
    f = np.linspace(3e9, 10e9, 141)
    passed = 1 - 0.98 / (1 + ((f - 8.6e9) / 0.4e9) ** 2)
    entries = [{"type": "flux", "monitor": name, "key": key}
               for name, key in (("transmitted", "a"), ("reflected", "b"))]
    run = _monitors(tmp_path, entries, {"a_f": f, "a_v": 2.0 * passed, "b_f": f,
                                        "b_v": -2.0 * (1 - passed)})
    assert ms.stop_ghz(run, f_lo=4.0, f_hi=9.5) == pytest.approx(8.6, abs=0.01)
    assert ms.transmittance(run, f=8.6) == pytest.approx(0.02, abs=1e-3)
    assert ms.stop_ghz(run, through="absent") is None
