# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Lumped ports on lines that run across the axes."""
import numpy as np
import pytest

from openem import rf, spec
from openem.ports import LumpedPort, locate

UM = 1e-6


def _grid(n=40, d=1.0):
    from openem import em
    from openem.scene import boundaries

    return boundaries.build_grid(em.Simulation(size=(n * d,) * 3, run_time=1e-12, grid_spec=em.GridSpec.uniform(d)))


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("turn", [20.0, 45.0, -70.0, 130.0])
def test_the_columns_fill_the_port(axis, turn):
    size = [0.0, 0.0, 0.0]
    size[axis], size[(axis + 1) % 3], size[(axis + 2) % 3] = 3.0, 14.0, 6.0
    center = (0.3, -0.2, 0.4)
    port = LumpedPort("p", center, tuple(size), axis, turn=turn)
    grid = _grid()
    on = locate(grid, port)
    one = np.take(on.frac, 0, axis=axis)
    assert one.sum() == pytest.approx(1) and np.allclose(on.frac, np.expand_dims(one, axis))
    # its middle and how far it reaches along and across itself
    at = on.indices()
    weight = on.frac[on.taken]
    x = np.stack([grid.axes[d].edges[at[:, d]] for d in range(3)], axis=1) / UM - center
    u, v = ((axis + k) % 3 for k in (1, 2))
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    along, over = c * x[:, u] + s * x[:, v], -s * x[:, u] + c * x[:, v]
    assert abs(np.average(along, weights=weight)) < 0.3 and abs(np.average(over, weights=weight)) < 0.3
    assert np.average(along ** 2, weights=weight) == pytest.approx(14 ** 2 / 12, rel=0.1)
    assert np.average(over ** 2, weights=weight) == pytest.approx(6 ** 2 / 12, rel=0.15)


def test_right_angles_and_wires():
    grid = _grid()
    plain = locate(grid, LumpedPort("p", (0, 0, 0), (4, 8, 2), 2))
    for turn, size in ((90, (8, 4, 2)), (180, (4, 8, 2)), (-90, (8, 4, 2)), (360, (4, 8, 2))):
        other = locate(grid, LumpedPort("p", (0, 0, 0), size, 2, turn=turn))
        assert other.lo == plain.lo and np.array_equal(other.frac, plain.frac)
    wire = locate(grid, LumpedPort("p", (0, 0, 0), (0, 0, 2), 2, turn=33))
    assert wire.frac.shape == (1, 1, 2)
    again = LumpedPort.from_dict(LumpedPort("p", (0, 0, 0), (4, 8, 2), 2, turn=33).as_dict())
    assert again.turn == 33 and "turn" not in LumpedPort("p", (0, 0, 0), (4, 8, 2), 2).as_dict()


def test_what_does_not_fit():
    grid = _grid()
    with pytest.raises(ValueError, match="narrower than one cell"):
        locate(grid, LumpedPort("p", (0.5, 0.5, 0), (0.1, 0.1, 2), 2, turn=30))
    with pytest.raises(ValueError, match="outside the simulation domain|outer boundary"):
        locate(grid, LumpedPort("p", (31, 0, 0), (6, 4, 2), 2, turn=30))


def _line(turn, along, tmp_path, monkeypatch):
    """A strip of 50 ohm on a board between two lumped ports, turned as a whole."""
    from openem.nb import backend

    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))

    def at(x, y):
        return [c * x - s * y, s * x + c * y]

    strip = [at(x, y) for x, y in ((-8, -1.2), (8, -1.2), (8, 1.2), (-8, 1.2))]
    built = spec.build({
        "title": "line", "unit": "mm", "frequency": {"min": 2, "max": 8, "unit": "GHz", "points": 13},
        "materials": {"board": {"permittivity": 2.2}},
        "objects": [{"name": "board", "shape": "box", "center": [0, 0, 0.4], "size": [40, 40, 0.8],
                     "material": "board"},
                    {"name": "strip", "shape": "polygon", "axis": "z", "range": [0.8, 0.8],
                     "vertices": strip, "material": "pec"}],
        "ports": [{"name": n, "center": [*at(x, 0), 0.4], "size": [along, 2.0, 0.8], "voltage_axis": "z",
                   "turn": turn} for n, x in (("1", -7), ("2", 7))],
        "domain": {"center": [0, 0, 4], "size": [24, 24, 8]},
        "boundaries": {"x": "pml", "y": "pml", "z": ["pec", "pml"]}, "run": {"time": 2.5e-9},
        "mesh": {"cells_per_wavelength": 15, "max_step": {"strip": [0.3, 0.3, 0.3]}}})
    assert not [w for w in built.warnings if "conductor" in w]
    data = rf.solve(built.sim, built.ports, built.freqs, verbose=False)
    back = rf.PortData.load(data.save(tmp_path / f"s{turn}.npz"))
    assert [p.turn for p in back.ports] == [turn, turn]
    return data


@pytest.mark.parametrize("along", [0.0, 0.8])
def test_a_line_across_the_axes(along, tmp_path, monkeypatch):
    """The same line along x and at 30 degrees. Its edges run in steps there, which makes it a little
    longer for the wave: the magnitudes agree, and the phase to a few degrees."""
    plain, turned = (_line(t, along, tmp_path, monkeypatch) for t in (0.0, 30.0))
    assert np.max(np.abs(np.abs(turned.s) - np.abs(plain.s))) < 0.04
    late = np.degrees(np.angle(plain.s_param("2", "1") / turned.s_param("2", "1")))
    assert np.all((late > -1) & (late < 9))
    assert np.max(np.abs(turned.s_param("1", "2") - turned.s_param("2", "1"))) < 2e-3
