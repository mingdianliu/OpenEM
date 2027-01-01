# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Wave ports on a guide whose modes come in pairs, each with a polarization of its own.

The TE11 modes of a round guide, and TE10 and TE01 of a square one, have the same index. A port that is told a
polarization takes the mixture whose mean electric field points that way, so from one end of a straight
guide to the other the S-parameters of two such ports are the cosine of the angle between them: -3.01 dB at 45
degrees. Two modes a quarter of a period apart make a wave that turns, which any pair of ports splits into
halves a quarter of a period apart.
"""
import numpy as np
import pytest

from openem import em, rf, spec
from openem.nb import backend
from openem.scene import boundaries, guided

C0 = 299792458.0


@pytest.fixture(autouse=True, params=["gpu", "cpu"])
def engine(request, monkeypatch, tmp_path):
    """The solver a test runs on."""
    if request.param == "gpu":
        pytest.importorskip("cupy")
    monkeypatch.setenv("OPENEM_ENGINE", request.param)
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path / "work")
    return request.param


def guide(axis="z", first=(0, 90), last=(45, 135), drive="all", round_one=True, **more) -> dict:
    """A piece of 24 mm of a guide of 24 mm across, with two ports on either end, at 1.3 times the cut-off of
    its first pair of modes."""
    w = "xyz".index(axis)
    low = C0 * (1.8411838 / (np.pi * 24e-3) if round_one else 1 / 48e-3)

    def box(across, along):
        size = [float(across)] * 3
        size[w] = float(along)
        return size

    bore = ({"shape": "cylinder", "axis": axis, "radius": 12, "length": 60} if round_one else
            {"shape": "box", "size": box(24, 60)})
    ports = []
    for k, (side, turns) in enumerate((("+", first), ("-", last))):
        at = [0.0, 0.0, 0.0]
        at[w] = -12.0 if side == "+" else 12.0
        ports += [{"name": str(2 * k + n + 1), "type": "wave", "center": at, "size": box(25, 0),
                   "direction": side, "polarization": turn} for n, turn in enumerate(turns)]
    return {"unit": "mm",
            "frequency": {"min": 1.25 * low / 1e9, "max": 1.35 * low / 1e9, "unit": "GHz", "points": 3},
            "objects": [{"name": "block", "shape": "box", "center": [0, 0, 0], "size": box(60, 60),
                         "material": "pec"},
                        {"name": "bore", "center": [0, 0, 0], "material": "air", **bore}],
            "ports": ports, "drive": drive, "domain": {"center": [0, 0, 0], "size": box(25, 24)},
            "boundaries": {a: "pml" if a == axis else "pec" for a in "xyz"},
            "mesh": {"cells_per_wavelength": 10, "max_step": {"bore": 1.5}, "conformal": round_one}, **more}


def solved(description):
    built = spec.build(description)
    solve = rf.solve_together if built.feeds else rf.solve
    return solve(built.sim, built.ports, built.freqs, drive=built.drive, verbose=False,
                 **built.feeds), built


@pytest.mark.parametrize("axis, turn", [("z", 0.0), ("z", 27.0), ("x", 100.0), ("y", 27.0), ("y", -160.0)])
def test_the_field_of_a_pair_points_where_it_is_told(axis, turn):
    """TE11 of a round guide: in the middle the field is strongest, and it points as the mean does. The other
    mode of the pair carries no power with the first."""
    w = "xyz".index(axis)
    built = spec.build(guide(axis, (turn, turn + 90)))
    port, other = built.ports[:2]
    this = guided.cut(built.sim, boundaries.build_grid(built.sim), em.Box(center=port.center, size=port.size))
    f = float(built.freqs[1])
    modes = guided.solve(this, port.mode_spec(em), f)
    beside = guided.solve(this, other.mode_spec(em), f)
    e, h = guided.at_crossings(modes)
    at = tuple(int(np.argmin(np.abs(x - x.mean()))) for x in (modes.u, modes.v))
    first, second = [a for a in range(3) if a != w]
    for n, angle in ((0, turn), (1, turn + 90)):
        here = np.zeros(3, dtype=complex)
        here[list(this.section.axes)] = e[:2, at[0], at[1], n]
        assert here[first] / np.abs(here).max() == pytest.approx(
            np.cos(np.radians(angle)) * np.linalg.norm(here) / np.abs(here).max(), abs=5e-3)
        assert here[second].real == pytest.approx(np.sin(np.radians(angle)) * np.linalg.norm(here), rel=1e-2,
                                                  abs=5e-3 * np.linalg.norm(here))
    cross = np.sum(e[0, ..., 0] * h[1, ..., 1].conj() - e[1, ..., 0] * h[0, ..., 1].conj())
    own = np.sum(e[0, ..., 0] * h[1, ..., 0].conj() - e[1, ..., 0] * h[0, ..., 0].conj())
    assert abs(cross) < 1e-3 * abs(own)
    assert np.allclose(beside.E[..., 0], modes.E[..., 1], atol=1e-6 * np.abs(modes.E).max())


@pytest.mark.parametrize("axis, round_one, last", [
    ("z", True, (45, 135)), ("y", True, (30, 120)), ("x", False, (-60, 30))])
def test_two_ports_see_the_cosine_of_the_angle_between_them(axis, round_one, last):
    data, built = solved(guide(axis, last=last, round_one=round_one))
    a = np.radians(last[0])
    want = {("3", "1"): np.cos(a), ("4", "1"): -np.sin(a), ("3", "2"): np.sin(a), ("4", "2"): np.cos(a)}
    first = data.s_param("3", "1") / np.cos(a)
    assert np.allclose(np.abs(first), 1.0, atol=5e-3)
    for (out, into), value in want.items():
        assert np.allclose(data.s_param(out, into) / first, value, atol=0.01)
    for out in "12":
        for into in "12":
            assert np.max(np.abs(data.s_param(out, into))) < 0.01
    assert any("of the pair 0 and 1" in note for note in built.notes)


@pytest.mark.parametrize("last", [(0, 90), (70, 160)])
def test_a_wave_that_turns_is_split_into_halves_at_every_angle(last):
    together = {"together": [{"port": "1"}, {"port": "2", "phase": -90}]}
    data, _ = solved(guide(last=last, drive=together))
    a, b = (data.s_param(name, "1") for name in "34")
    assert np.allclose(np.abs(a), np.abs(b), rtol=0.01)
    assert np.allclose(b / a, -1j, atol=0.01)                       # with exp(+j w t), as the S-parameters


def test_what_is_no_pair():
    flat = guide(round_one=False)
    flat["objects"][1]["size"] = [24, 20, 60]
    with pytest.raises(spec.SpecError, match="no pair that can be turned"):
        spec.build(flat)
    second = guide()
    for port in second["ports"]:
        port["mode"] = 1
    with pytest.raises(spec.SpecError, match="no pair that can be turned|does not travel|cut off"):
        spec.build(second)
    for bad in ("z", "q", [0, 1]):
        d = guide()
        d["ports"][0]["polarization"] = bad
        with pytest.raises(spec.SpecError, match="polarization"):
            spec.build(d)
    d = guide()
    d["ports"][0]["closed"] = True
    with pytest.raises(spec.SpecError, match="lets out one mode only"):
        spec.build(d)
    with pytest.raises(ValueError, match="turned_pair"):
        em.ModeSpec(num_modes=1, turned_pair=(0, 0.0))


def test_an_axis_is_an_angle():
    d = guide("y", ("x", "z"), ("x", "z"))
    built = spec.build(d)
    assert [p.polarization for p in built.ports] == [0.0, 90.0, 0.0, 90.0]
    assert built.spec["ports"][1]["polarization"] == "z"
