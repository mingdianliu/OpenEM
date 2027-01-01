# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The characteristic impedance of a line from its mode, and S-parameters for another reference."""
import numpy as np
import pytest

from openem import rf, spec
from openem.network import Network, renormalize
from openem.waveports import monitor_name

ETA = 376.730313668


def _modes(objects, size, freq, step, eps=1.0, conformal=False, symmetry=(0, 0, 0), number=1):
    """The impedances of the modes of a cross-section normal to z."""
    from openem import em

    built = spec.build({
        "title": "line", "unit": "mm",
        "frequency": {"min": 0.9 * freq, "max": 1.1 * freq, "unit": "GHz", "points": 3},
        "materials": {"fill": {"permittivity": eps}}, "objects": objects,
        "ports": [{"name": "a", "type": "wave", "center": [0, 0, -4], "size": [*size, 0], "direction": "+"}],
        "domain": {"center": [0, 0, 0], "size": [*size, 12]},
        "boundaries": {"x": "pec", "y": "pec", "z": "pml"}, "run": {"time": 1e-10},
        "mesh": {"cells_per_wavelength": 10, "max_step": step, "conformal": conformal}})
    sim = built.sim.updated_copy(symmetry=symmetry)
    solver = em.ModeSolver(simulation=sim, plane=em.Box(size=(*(1e3 * v for v in size), 0)),
                           freqs=[freq * 1e9], mode_spec=em.ModeSpec(num_modes=number))
    return solver.solve()


def _cable(a, b, eps):
    long = 60.0
    return [{"name": "block", "shape": "box", "center": [0, 0, 0], "size": [4 * b, 4 * b, long], "material": "pec"},
            {"name": "bore", "shape": "cylinder", "axis": "z", "center": [0, 0, 0], "radius": b,
             "length": long, "material": "fill"},
            {"name": "wire", "shape": "cylinder", "axis": "z", "center": [0, 0, 0], "radius": a,
             "length": long, "material": "pec"}]


@pytest.mark.parametrize("symmetry", [(0, 0, 0), (1, 1, 0), (1, 0, 0)])
def test_a_round_cable(symmetry):
    a, b, eps = 1.0, 3.0, 2.25
    data = _modes(_cable(a, b, eps), (6.4, 6.4), 10.0, {"bore": 0.15}, eps, True, symmetry)
    want = ETA / (2 * np.pi * np.sqrt(eps)) * np.log(b / a)
    got = complex(data.line_impedance.values[0, 0])
    assert got.real == pytest.approx(want, rel=0.01) and abs(got.imag) < 1e-6 * want


def test_two_plates_as_a_line():
    """Between two wide plates the field is uniform in the middle; a pair of plates that do not reach
    the edge has current one way in one and back in the other."""
    wide, gap = 8.0, 0.4
    plates = [{"name": n, "shape": "box", "center": [0, s * (gap / 2 + 0.2), 0], "size": [wide, 0.4, 60],
               "material": "pec"} for n, s in (("top", 1), ("bottom", -1))]
    data = _modes(plates, (20.0, 12.0), 3.0, {"top": 0.1, "bottom": 0.1}, number=1)
    got = complex(data.line_impedance.values[0, 0]).real
    plain = ETA * gap / wide                              # without the field at the sides, which lowers it
    assert 0.8 * plain < got < plain


def test_a_guide_has_none():
    slab = {"name": "slab", "shape": "box", "center": [0, 0, 0], "size": [5, 20, 60], "material": "fill"}
    data = _modes([slab], (22.86, 10.16), 10.0, {}, 2.0)
    assert data.line_impedance is None


def test_another_reference_of_a_line():
    """A line of 80 ohm seen from 50: once from its own waves, once from the network of it."""
    freqs, length = np.linspace(1e9, 9e9, 9), 7000.0
    turn = np.exp(-2j * np.pi * freqs * length * 1.5 / 299792458e6)
    own = np.zeros((9, 2, 2), dtype=complex)
    own[:, 0, 1] = own[:, 1, 0] = turn
    net = Network()
    net.line("1", "2", length, impedance=80.0, index=1.5)
    for ends in ((50.0, 50.0), (50.0, 75.0)):
        want = net.s(freqs, dict(zip("12", ends)))
        assert np.allclose(renormalize(own, 80.0, ends), want, atol=1e-12)
        assert np.allclose(renormalize(want, ends, 80.0), own, atol=1e-12)


def test_a_complex_reference():
    """One port: the reflection of a load against any impedance is (Z - Z0) / (Z + Z0)."""
    load, z0 = np.array([30 + 10j, 200 - 50j]), np.array([48 - 3j, 52 - 1j])
    s = ((load - z0) / (load + z0))[:, None, None]
    assert np.allclose(renormalize(s, z0[:, None], 50.0)[:, 0, 0], (load - 50) / (load + 50))
    with pytest.raises(ValueError, match="positive real part"):
        renormalize(s, 50.0, 1j)


def test_the_ports_of_a_cable(tmp_path, monkeypatch):
    """A cable between two ports: nothing comes back in its own impedance, and in another one what the
    formula of a line says."""
    from openem.nb import backend

    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    a, b, eps = 1.0, 3.0, 2.25
    built = spec.build({
        "title": "cable", "unit": "mm", "frequency": {"min": 4, "max": 8, "unit": "GHz", "points": 5},
        "materials": {"fill": {"permittivity": eps}}, "objects": _cable(a, b, eps),
        "ports": [{"name": n, "type": "wave", "center": [0, 0, z], "size": [6.4, 6.4, 0], "direction": d}
                  for n, z, d in (("1", -5, "+"), ("2", 5, "-"))],
        "domain": {"center": [0, 0, 0], "size": [6.4, 6.4, 20]},
        "boundaries": {"x": "pec", "y": "pec", "z": "pml"}, "run": {"time": 3e-9},
        "mesh": {"cells_per_wavelength": 12, "max_step": {"bore": 0.4}, "conformal": True}})
    data = rf.solve(built.sim, built.ports, built.freqs, verbose=False)
    want = ETA / (2 * np.pi * np.sqrt(eps)) * np.log(b / a)
    line = data.reference_impedance("1")
    assert np.allclose(line.real, want, rtol=0.03) and np.allclose(data.line["2"], line, rtol=1e-6)
    assert np.max(np.abs(data.s_param("1", "1"))) < 0.01
    seen = data.s_referred_to(50.0)
    net = Network()
    k = 2 * np.pi * data.freqs / 299792458e6
    net.line("1", "2", 10000.0, impedance=float(line[0].real), index=lambda f: -np.unwrap(
        np.angle(data.s_param("2", "1"))) / (k * 10000.0))
    assert np.max(np.abs(seen - net.s(data.freqs, {"1": 50, "2": 50}))) < 0.01
    assert np.allclose(data.s_referred_to({"1": 50.0})[:, 1, 1], seen[:, 1, 1], atol=0.2)
    back = rf.PortData.load(data.save(tmp_path / "s.npz"))
    assert np.allclose(back.s_referred_to(75.0), data.s_referred_to(75.0))
    with pytest.raises(ValueError, match="no ports"):
        data.s_referred_to({"3": 50.0})
    assert data.sim_data["1"][monitor_name("1")].line_impedance.shape == (5, 1)
