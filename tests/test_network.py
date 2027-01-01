# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Networks of lines and parts against closed forms (Pozar, Microwave Engineering)."""
import numpy as np
import pytest

from openem import rf
from openem.network import C_0, Network, capacitor, inductor, line_constants, read_touchstone, resistor

F = np.linspace(0.1e9, 8e9, 80)
QUARTER = C_0 / 2e9 / 4                                            # of the wavelength at 2 GHz


def test_a_quarter_wave_transformer():
    net = Network()
    net.line("in", "out", QUARTER, impedance=70.0)
    s = net.s(F, {"in": 50, "out": 98})
    t = np.tan(np.pi / 2 * F / 2e9)
    z = 70 * (98 + 70j * t) / (70 + 98j * t)
    assert s[:, 0, 0] == pytest.approx((z - 50) / (z + 50), abs=1e-12)
    assert np.abs(s[:, 0, 0]) ** 2 + np.abs(s[:, 1, 0]) ** 2 == pytest.approx(1)
    assert s[:, 1, 0] == pytest.approx(s[:, 0, 1])
    assert net.s(2e9, {"in": 50, "out": 98})[0, 0, 0] == pytest.approx(0, abs=1e-12)


def test_half_a_wave_changes_nothing():
    """Where the admittance of the line is infinite."""
    net = Network()
    net.line("in", "out", 2 * QUARTER, impedance=20.0)
    assert net.s(2e9, {"in": 50, "out": 50})[0] == pytest.approx(np.array([[0, -1], [-1, 0]]), abs=1e-9)


@pytest.mark.parametrize("end, of", [("open", lambda t: -30j / t), ("ground", lambda t: 30j * t)])
def test_stubs(end, of):
    net = Network()
    net.line("in", "out", 0.0)
    net.line("in", end, QUARTER, impedance=30.0, index=1.3)
    s = net.s(F, {"in": 50, "out": 50})
    z = of(np.tan(np.pi / 2 * 1.3 * F / 2e9))
    assert s[:, 1, 0] == pytest.approx(2 * z / (2 * z + 50), abs=1e-9)
    assert s[:, 0, 0] == pytest.approx(-50 / (2 * z + 50), abs=1e-9)


def test_a_filter_of_lumped_parts():
    """The maximally flat low-pass filter of the third order: 1 / (1 + (f / fc)^6)."""
    net, w, r = Network(), 2 * np.pi * 1e9, 50.0
    net.part("in", "ground", capacitor(1 / (w * r)))
    net.part("in", "out", inductor(2 * r / w))
    net.part("out", "ground", capacitor(1 / (w * r)))
    s = net.s(F, {"in": r, "out": r})
    assert np.abs(s[:, 1, 0]) ** 2 == pytest.approx(1 / (1 + (F / 1e9) ** 6), rel=1e-9)


def test_a_line_with_losses():
    net = Network()
    net.line("in", "out", 3e5, **line_constants(40.0, 250e-9, 0.01, 100e-12))
    z, y = 40 + 2j * np.pi * F * 250e-9, 0.01 + 2j * np.pi * F * 100e-12
    zc, a = np.sqrt(z / y), np.sqrt(z * y) * 0.3
    whole = 2 * np.cosh(a) + (zc / 50 + 50 / zc) * np.sinh(a)
    s = net.s(F, {"in": 50, "out": 50})
    assert s[:, 1, 0] == pytest.approx(2 / whole, rel=1e-9)
    assert np.all(np.abs(s[:, 0, 0]) ** 2 + np.abs(s[:, 1, 0]) ** 2 < 1)


def test_a_power_divider():
    """Wilkinson's: in the middle of the band all ports are matched and nothing goes between the outputs."""
    net = Network()
    for out in ("a", "b"):
        net.line("in", out, QUARTER, impedance=50 * np.sqrt(2))
    net.part("a", "b", resistor(100.0))
    half = -1j / np.sqrt(2)
    want = np.array([[0, half, half], [half, 0, 0], [half, 0, 0]])
    assert net.s(2e9, {"in": 50, "a": 50, "b": 50})[0] == pytest.approx(want, abs=1e-9)


def test_a_block_stands_for_what_it_was_made_of():
    def first(net):
        net.line("in", "m", 2e4, impedance=35)
        net.part("m", "ground", capacitor(1e-12))

    def second(net):
        net.line("m", "out", 3e4, impedance=80, index=1.2)
        net.line("m", "open", 1e4)

    whole, one, both = Network(), Network(), Network()
    first(whole), second(whole), first(one), second(both)
    both.block(["in", "m"], F, one.s(F, {"in": 50, "m": 75}), [50, 75])
    ports = {"in": 50, "out": 60}
    assert both.s(F, ports) == pytest.approx(whole.s(F, ports), abs=1e-9)
    assert both.voltages(F, ports)["m"] == pytest.approx(whole.voltages(F, ports)["m"], abs=1e-9)


def test_what_is_refused():
    net = Network()
    net.line("in", "out", 1.0)
    with pytest.raises(ValueError, match="no node 'a'"):
        net.s(1e9, {"a": 50})
    with pytest.raises(ValueError, match="length"):
        net.line("a", "b", -1)
    with pytest.raises(ValueError, match="shape"):
        net.block(["a", "b"], F, np.zeros((3, 2, 2)))
    net.block(["out"], F, np.zeros((F.size, 1, 1)))
    with pytest.raises(ValueError, match="other than"):
        net.s(1e9, {"in": 50})


def test_a_file_written_by_a_run_is_read_back(tmp_path):
    """And a block of it behaves as the line and the resistor whose S-parameters it holds."""
    net = Network()
    net.line("in", "m", 3e4, impedance=80, index=1.5)
    net.part("m", "out", resistor(20.0))
    ports = [rf.LumpedPort(name=n, center=(0, 0, 0), size=(1, 0, 1), voltage_axis=2, impedance=50)
             for n in "12"]
    s = net.s(F, {"in": 50, "out": 50})
    path = rf.PortData(ports=ports, freqs=F, s=s).to_touchstone(tmp_path / "two.s2p")
    freqs, got, ohm = read_touchstone(path)
    assert ohm == 50 and np.allclose(freqs, F) and np.allclose(got, s, atol=1e-8)
    assert not np.allclose(got[:, 0, 0], got[:, 1, 1], atol=1e-2)                # the two sides differ
    again = Network()
    again.block(["in", "out"], *read_touchstone(path))
    assert again.s(F, {"in": 50, "out": 50}) == pytest.approx(s, abs=1e-7)


@pytest.mark.parametrize("form", ["MA", "DB", "RI"])
def test_the_formats(tmp_path, form):
    s = np.array([[0.1 + 0.2j, 0.3j], [-0.5, 0.4 - 0.1j]])
    order = s.T.ravel()                                                          # S11 S21 S12 S22
    pairs = {"MA": (np.abs(order), np.degrees(np.angle(order))),
             "DB": (20 * np.log10(np.abs(order)), np.degrees(np.angle(order))),
             "RI": (order.real, order.imag)}[form]
    row = " ".join(f"{a:.12g} {b:.12g}" for a, b in zip(*pairs))
    path = tmp_path / "x.S2P"
    path.write_text(f"! a comment\n# MHz S {form} R 75\n100 {row} ! more\n200 {row}\n"
                    "! noise\n50 1.2 0.5 30 0.3\n150 1.3 0.5 30 0.3\n")
    freqs, got, ohm = read_touchstone(path)
    assert ohm == 75 and np.allclose(freqs, [1e8, 2e8]) and np.allclose(got, [s, s], atol=1e-11)


def test_three_ports_go_row_by_row_over_several_lines(tmp_path):
    s = np.arange(1, 10).reshape(3, 3) * (0.05 + 0.02j)
    rows = [" ".join(f"{v.real} {v.imag}" for v in row) for row in s]
    path = tmp_path / "x.s3p"
    path.write_text("# GHz S RI R 50\n" + "1.0 " + "\n".join(rows) + "\n2.0 " + "\n".join(rows))
    freqs, got, _ = read_touchstone(path)
    assert np.allclose(freqs, [1e9, 2e9]) and np.allclose(got, [s, s])


@pytest.mark.parametrize("name, text, error, words", [
    ("x.txt", "", ValueError, "ending"), ("x.s1p", "# GHz Z RI\n1 2 3", NotImplementedError, "Z-param"),
    ("x.s1p", "[Version] 2.0\n", NotImplementedError, "version 2"),
    ("x.s1p", "# GHz S RI\n1 2 3 4", ValueError, "numbers")])
def test_files_that_are_refused(tmp_path, name, text, error, words):
    (tmp_path / name).write_text(text)
    with pytest.raises(error, match=words):
        read_touchstone(tmp_path / name)
