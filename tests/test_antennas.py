# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Design formulas against the worked examples of the textbooks they come from, and the dips of
a reflection coefficient."""

import numpy as np
import pytest

from openem import antennas, rf
from openem import spec as sp


def test_microstrip_line_of_the_textbook():
    # Pozar, Microwave Engineering, example 3.7: 50 ohm on 1.27 mm of permittivity 2.2
    w = antennas.microstrip_width(50.0, 2.2, 1.27e-3)
    assert w / 1.27e-3 == pytest.approx(3.081, abs=2e-3)
    assert antennas.effective_permittivity(2.2, w, 1.27e-3) == pytest.approx(1.87, abs=0.01)
    # a narrow line takes the other branch of the formula, and the two meet without a jump
    assert antennas.microstrip_width(100.0, 2.2, 1e-3) < 1e-3
    near = [antennas.microstrip_width(z, 2.2, 1e-3) for z in (66.0, 66.5, 67.0, 67.5)]
    assert np.all(np.diff(near) < 0) and abs(np.diff(near)).max() < 0.03e-3


def test_patch_of_the_textbook():
    # Balanis, Antenna Theory, examples 14.1 to 14.3: 10 GHz on 1.588 mm of permittivity 2.2
    d = antennas.patch_dimensions(10e9, 2.2, 1.588e-3)
    assert d["width"] == pytest.approx(11.86e-3, rel=1e-3)
    assert d["eps_eff"] == pytest.approx(1.972, abs=1e-3)
    assert d["extension"] == pytest.approx(0.81e-3, rel=5e-3)
    assert d["length"] == pytest.approx(9.06e-3, rel=2e-3)
    assert d["edge_resistance"] == pytest.approx(228.35, rel=5e-3)
    assert d["feed_offset"] == pytest.approx(3.126e-3, rel=5e-3)
    with pytest.raises(ValueError, match="too thick"):
        antennas.patch_dimensions(10e9, 2.2, 30e-3)


def test_the_patch_description_is_a_valid_one():
    out = antennas.patch_antenna(2.45e9, 4.4, 1.6e-3, loss_tangent=0.02)
    d, design = out["description"], out["design"]
    norm = sp.normalize(d)
    assert norm["frequency"] == {"min": 1.47, "max": 3.43, "points": 201, "unit": "GHz"}
    assert norm["materials"]["board"] == {"permittivity": 4.4, "loss_tangent": 0.02}
    patch = norm["objects"][2]
    assert patch["size"] == [design["width"], design["length"], 0.0]
    assert 27 < design["length"] < 30 and 36 < design["width"] < 38.5      # mm
    port = norm["ports"][0]
    # the feed sits under the patch, between its edge and its middle
    assert -design["length"] / 2 < port["center"][1] < 0
    assert port["center"][1] == pytest.approx(-design["length"] / 2 + design["feed_offset"],
                                              abs=1e-3)
    assert port["size"] == [0.0, 0.0, 1.6] and port["center"][2] == 0.8
    assert design["board"][1] == pytest.approx(2 * design["length"], abs=1e-3)


def test_the_patch_is_built():
    from openem.scene import meshing

    built = sp.build(antennas.patch_antenna(2.45e9, 4.4, 1.6e-3)["description"])
    x, y, z = meshing.domain_lines(built.sim)
    port = built.ports[0]
    # a grid line through the feed, and lines on both sheets
    assert np.any(np.abs(x - port.center[0]) < 1e-6) and np.any(np.abs(y - port.center[1]) < 1e-6)
    assert np.any(np.abs(z) < 1e-9) and np.any(np.abs(z - 1600.0) < 1e-9)
    rep = meshing.describe(built.sim)
    assert rep["total_cells_with_absorber"] < 5_000_000


def _dip(f, f0, q, depth):
    """Reflection of a series resonator of quality q whose match leaves ``depth`` at f0."""
    x = 2j * q * (f - f0) / f0
    return (depth + x) / (1 + x)


def _ladder(f):
    """S-parameters between 50 ohm of two series resonators with a parallel one between them."""
    w, f0 = 2j * np.pi * f, 2.4e9
    series = w * 400e-9 + 1 / (w / (400e-9 * (2 * np.pi * f0) ** 2))
    across = w * 200e-12 + 1 / (w / (200e-12 * (2 * np.pi * f0) ** 2)) + 1e-5
    a, b = 1 + series * across, series * (2 + series * across)
    total = 2 * a + b / 50 + 50 * across
    s11, s21 = (b / 50 - 50 * across) / total, 2 / total
    return np.stack([s11, s21, s21, s11], axis=1).reshape(-1, 2, 2)


def test_a_response_between_its_samples():
    """A filter with a pass band narrower than the distance of two samples, against its closed form."""
    f, fine = np.linspace(2.2e9, 2.6e9, 12), np.linspace(2.2e9, 2.6e9, 3001)
    exact, mine = _ladder(fine), rf.between(f, _ladder(f), fine)
    assert np.sum(np.abs(exact[:, 1, 0]) ** 2 > 0.5) * (fine[1] - fine[0]) < f[1] - f[0]
    assert mine.shape == exact.shape and np.abs(mine - exact).max() < 1e-5
    # a line is no ratio of polynomials, but close to one; the samples themselves come back as they are
    line = np.exp(-2j * np.pi * f / 1e9)
    assert np.abs(rf.between(f, line, fine) - np.exp(-2j * np.pi * fine / 1e9)).max() < 1e-6
    assert np.array_equal(rf.between(f, line, f[3:5]), line[3:5])
    # too few samples for the poles of the filter: still a curve without jumps at the samples
    few = f[::2]
    beside = rf.between(few, _ladder(few), np.stack([few[1:-1] - 1, few[1:-1], few[1:-1] + 1]).ravel())
    assert np.abs(np.diff(beside.reshape(3, -1, 4), axis=0)).max() < 1e-6
    # noise of 1e-4 does not become a pole between the samples
    noisy = line + 1e-4 * np.random.default_rng(0).normal(size=len(f))
    assert np.abs(rf.between(f, noisy, fine, 1e-3) - np.exp(-2j * np.pi * fine / 1e9)).max() < 2e-3
    with pytest.raises(ValueError, match="wider band"):
        rf.between(f, line, [2.7e9])
    with pytest.raises(ValueError, match="three or more"):
        rf.between(f[:2], line[:2], [f[0]])


def test_dips_of_a_reflection():
    f = np.linspace(1e9, 4e9, 601)
    alone = rf.resonances(f, _dip(f, 2.4012e9, 30.0, 0.05))
    assert len(alone) == 1
    first = alone[0]
    assert first["frequency"] == pytest.approx(2.4012e9, rel=2e-4)
    assert first["level_db"] < -20
    # |s|^2 = 0.1 where (0.05^2 + x^2) / (1 + x^2) = 0.1
    half = np.sqrt((0.1 - 0.05 ** 2) / 0.9) * 2.4012e9 / (2 * 30.0)
    assert first["band_lo"] == pytest.approx(2.4012e9 - half, abs=0.02 * half)
    assert first["band_hi"] == pytest.approx(2.4012e9 + half, abs=0.02 * half)
    assert first["bandwidth"] == pytest.approx(2 * half, rel=0.02)
    assert first["fractional_bandwidth"] == pytest.approx(2 * half / 2.4012e9, rel=0.02)
    # with a second dip that only reaches -6 dB: it is listed, without a band
    s = _dip(f, 2.4012e9, 30.0, 0.05) * _dip(f, 3.3e9, 20.0, 0.5)
    found = rf.resonances(f, s)
    assert [round(r["frequency"] / 1e9, 2) for r in found] == [2.40, 3.30]
    second = found[1]
    assert -7 < second["level_db"] < -5 and second["band_lo"] is None and second["bandwidth"] is None
    # a band that runs past the end of the sweep has an open side; a minimum at the end is no dip
    cut = f < 2.41e9
    one = rf.resonances(f[cut], s[cut])
    assert len(one) == 1 and one[0]["band_hi"] is None and one[0]["band_lo"] is not None
    assert rf.resonances(f[f < 2.39e9], s[f < 2.39e9]) == []
    assert rf.resonances(f, np.full(f.size, 0.9)) == []


def test_port_data_survives_a_file(tmp_path):
    ports = [rf.LumpedPort("a", (0, 0, 0), (0, 0, 1), 2, 50.0),
             rf.LumpedPort("b", (5, 0, 0), (1, 0, 1), 2, 75.0)]
    f = np.linspace(1e9, 2e9, 5)
    rng = np.random.default_rng(1)
    data = rf.PortData(ports=ports, freqs=f, s=np.full((5, 2, 2), np.nan, dtype=complex))
    data.s[:, :, 0] = rng.normal(size=(5, 2)) + 1j * rng.normal(size=(5, 2))
    data.v["a"] = rng.normal(size=(2, 5)) + 0j
    data.i["a"] = rng.normal(size=(2, 5)) + 0j
    data.voltage_time["a"] = (np.arange(7) * 1e-12, rng.normal(size=(2, 7)))
    data.tail["a"] = 3e-4
    data.truncation["a"] = 2e-3
    data.decayed["a"] = True
    back = rf.PortData.load(data.save(tmp_path / "ports.npz"))
    assert back.names == ["a", "b"] and back.ports[1] == ports[1]
    np.testing.assert_array_equal(back.s, data.s)
    np.testing.assert_array_equal(back.z_in("a"), data.z_in("a"))
    np.testing.assert_array_equal(back.voltage_time["a"][1], data.voltage_time["a"][1])
    assert back.tail == {"a": 3e-4} and back.decayed == {"a": True} and list(back.v) == ["a"]
    assert back.truncation == {"a": 2e-3}
