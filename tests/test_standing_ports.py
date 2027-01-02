# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Lumped ports on conductors whose edges run in steps on the grid: every column of cells of a port has to end
on metal, or the resistor of the port takes power that its voltage and current do not tell."""
import numpy as np
import pytest

from openem import em, rf, spec
from openem.ports import LumpedPort
from openem.scene import ports as scene_ports


def _line(turn, conformal, thick):
    """A strip of 50 ohm between two lumped ports at its very ends, turned as a whole, in a closed metal box:
    nothing but the ports can take power."""
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))

    def at(x, y):
        return [c * x - s * y, s * x + c * y]

    strip = [at(x, y) for x, y in ((-4, -1.2), (4, -1.2), (4, 1.2), (-4, 1.2))]
    return {
        "title": "line", "unit": "mm", "frequency": {"min": 1, "max": 8, "unit": "GHz", "points": 8},
        "materials": {"board": {"permittivity": 2.2}},
        "objects": [{"name": "board", "shape": "box", "center": [0, 0, 0.4], "size": [30, 30, 0.8],
                     "material": "board"},
                    {"name": "strip", "shape": "polygon", "axis": "z", "range": [0.8, 0.8 + thick],
                     "vertices": strip, "material": "pec"}],
        "ports": [{"name": n, "center": [*at(x, 0), 0.4], "size": [0, 2.4, 0.8], "voltage_axis": "z",
                   "turn": turn} for n, x in (("1", -4), ("2", 4))],
        "domain": {"center": [0, 0, 2.5], "size": [14, 14, 5]}, "drive": ["1"],
        "boundaries": {"x": "pec", "y": "pec", "z": "pec"}, "run": {"time": 4e-9},
        "mesh": {"cells_per_wavelength": 15, "conformal": conformal,
                 "max_step": {"strip": [0.33, 0.33, 0.4], "board": [1, 1, 0.4]}}}


@pytest.mark.parametrize("conformal", (False, True), ids=("steps", "conformal"))
@pytest.mark.parametrize("thick", (0.0, 0.4), ids=("sheet", "block"))
def test_a_port_at_the_end_of_a_turned_line_loses_no_power(thick, conformal, tmp_path, monkeypatch):
    """The powers at the two ports add up to what goes in. Where they are drawn, some of the columns of cells
    of both hang in the air, and with ``m`` of ``n`` there a port loses about ``m / n`` of the power: with up
    to 20 columns here that is 0.05 or more, and the limit is a fifth of it."""
    from openem.nb import backend

    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    with monkeypatch.context() as unmoved:
        unmoved.setattr(scene_ports, "seated", lambda sim, ports: list(ports))
        drawn = spec.build(_line(30.0, conformal, thick))
    assert all(0 < good < many for many, good in scene_ports.standing(drawn.sim, drawn.ports))
    built = spec.build(_line(30.0, conformal, thick))
    counts = scene_ports.standing(built.sim, built.ports)
    assert all(many == good for many, good in counts) and max(many for many, _ in counts) <= 20
    data = rf.solve(built.sim, built.ports, built.freqs, drive="1", verbose=False)
    power = (np.abs(data.s[:, :, 0]) ** 2).sum(axis=1)
    assert np.max(np.abs(power - 1)) < 0.01, power
    assert rf.balance_note(data, "1") is None


def _sheet(vertices):
    """A sheet of metal 1 mm above a ground plane, in cells of half a millimetre."""
    points = [(x * 1e3, y * 1e3) for x, y in vertices]
    pec = em.PECMedium()
    return em.Simulation(
        size=(20e3,) * 3, run_time=1e-12, grid_spec=em.GridSpec.uniform(500.0),
        structures=[em.Structure(geometry=em.Box(center=(0, 0, 0), size=(em.inf, em.inf, 0)), medium=pec),
                    em.Structure(geometry=em.PolySlab(vertices=points, axis=2, slab_bounds=(1e3, 1e3)),
                                 medium=pec)])


def _port(x, y, size, turn=0.0):
    return LumpedPort("p", (x * 1e3, y * 1e3, 500.0), (size[0] * 1e3, size[1] * 1e3, 1e3), 2, turn=turn)


SLANTED = [(-6, -4), (4, -4), (8, 4), (-6, 4)]                 # its right edge leans by 27 degrees


def test_a_straight_port_on_a_stepped_edge_moves_onto_the_metal():
    sim = _sheet(SLANTED)
    port = _port(6.0, 0.0, (0.0, 2.0))
    (many, good), = scene_ports.standing(sim, [port])
    assert 0 < good < many
    moved, = scene_ports.seated(sim, [port])
    (many, good), = scene_ports.standing(sim, [moved])
    assert good == many
    shift = np.subtract(moved.center, port.center)
    assert shift[0] < 0 and abs(shift[0]) <= 500 * np.sqrt(2) and shift[1] == shift[2] == 0


def test_ports_that_stay_where_they_are():
    sim = _sheet(SLANTED)
    stands = _port(0.0, 0.0, (0.0, 4.0))
    hangs = _port(8.5, 0.0, (0.0, 2.0))
    wide = _port(0.0, 0.0, (0.0, 12.0))                       # wider than the metal: no place helps
    wire = _port(1.2, 0.3, (0.0, 0.0))
    ports = [stands, hangs, wide, wire]
    assert all(a is b for a, b in zip(scene_ports.seated(sim, ports), ports))
    assert [good == many for many, good in scene_ports.standing(sim, ports)] == [True, False, False, True]
    assert scene_ports.standing(sim, [hangs])[0][1] == 0


def test_a_cut_edge_is_no_end_for_a_port():
    """With the conformal treatment the edges of the grid that leave a body are cut, and the field on them is
    that of the part outside: a port has to stand farther in than on the steps."""
    pec, slab = em.PECMedium(), em.PolySlab(vertices=[(x * 1e3, y * 1e3) for x, y in SLANTED], axis=2,
                                            slab_bounds=(1e3, 2e3))
    sim = _sheet(SLANTED).updated_copy(structures=[
        em.Structure(geometry=em.Box(center=(0, 0, 0), size=(em.inf, em.inf, 0)), medium=pec),
        em.Structure(geometry=slab, medium=pec)])
    places = [_port(x, 0.0, (0.0, 2.0)) for x in np.arange(4.0, 7.1, 0.5)]
    steps = [good for _, good in scene_ports.standing(sim, places)]
    conformal = sim.updated_copy(attrs={"openem": {"conformal": True}})
    cut = [good for _, good in scene_ports.standing(conformal, places)]
    assert all(c <= s for c, s in zip(cut, steps)) and sum(cut) < sum(steps)


def test_the_builder_says_where_a_port_stands():
    """Moved by a part of a cell it is a note; what still hangs in the air is a warning."""
    built = spec.build(_line(30.0, False, 0.0))
    assert sum("moved by" in n and "no more than a cell" in n for n in built.notes) == 2
    assert not [w for w in built.warnings if w.startswith("port")]
    d = _line(0.0, False, 0.0)
    d["objects"][1].update(shape="polygon", vertices=[[-4, -1.2], [4, -1.2], [4, 1.0], [-4, 1.2]])
    wide = spec.build(d)
    assert [w for w in wide.warnings if w.startswith("port '2'")]


def _data(sim, sums):
    """Results of one port that returns the power ``sums``."""
    s = np.sqrt(np.array(sums, float)).astype(complex)[:, None, None]
    port = LumpedPort("p", (0, 0, 500.0), (0, 0, 1e3), 2)
    run = type("Run", (), {"simulation": sim})()
    return rf.PortData(ports=[port], freqs=np.linspace(1e9, 2e9, len(sums)), s=s, tail={"p": 0.0},
                       truncation={"p": 1e-4}, sim_data={"p": run})


def test_the_powers_are_held_against_what_goes_in():
    sim = em.Simulation(size=(1e4,) * 3, run_time=1e-12, grid_spec=em.GridSpec.uniform(500.0),
                        boundary_spec=em.BoundarySpec.all_sides(boundary=em.PECBoundary()),
                        structures=[
                            em.Structure(geometry=em.Box(size=(1e3,) * 3), medium=em.Medium(permittivity=2)),
                            em.Structure(geometry=em.Box(size=(5e2,) * 3), medium=em.PECMedium())])
    assert rf.balance_note(_data(sim, [1.0, 0.97, 1.02]), "p") is None
    said = rf.balance_note(_data(sim, [1.0, 0.8, 0.9]), "p")
    assert "0.8 times" in said and "1.5 GHz" in said and "nothing else" in said
    # where something else can take power only a surplus is wrong
    lossy = sim.updated_copy(structures=[em.Structure(geometry=em.Box(size=(1e3,) * 3),
                                                      medium=em.Medium(permittivity=2, conductivity=1e-8))])
    opened = sim.updated_copy(boundary_spec=em.BoundarySpec.all_sides(boundary=em.PML()))
    for other in (lossy, opened):
        assert rf.balance_note(_data(other, [1.0, 0.5, 0.9]), "p") is None
        assert "passive" in rf.balance_note(_data(other, [1.0, 1.2, 0.9]), "p")
