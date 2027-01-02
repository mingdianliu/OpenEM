# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Wave ports (openem.waveports): what is known in closed form of guides and cables."""
from dataclasses import replace

import numpy as np
import pytest

from openem import em, rf, spec, waveports
from openem.scene import build

C0 = em.C_0
A, B = 22860.0, 10160.0                     # WR-90, um
FREQS = np.linspace(8.5e9, 11.5e9, 13)


@pytest.fixture(autouse=True)
def a_solver(monkeypatch, tmp_path):
    """The solver on the processor where there is no CuPy, and the raw files of the runs out of the way."""
    from openem.nb import backend
    try:
        import cupy  # noqa: F401
    except ImportError:
        monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)


def _walls():
    pec = em.Boundary(minus=em.PECBoundary(), plus=em.PECBoundary())
    pml = em.Boundary(minus=em.PML(), plus=em.PML())
    return em.BoundarySpec(x=pec, y=pec, z=pml)


def _guide(structures=(), cells=16, length=56000.0, high=7):
    d = A / cells
    return em.Simulation(
        size=(A, B, length), structures=list(structures), run_time=20e-9, shutoff=1e-7,
        boundary_spec=_walls(), grid_spec=em.GridSpec(
            grid_x=em.UniformGrid(dl=d), grid_y=em.UniformGrid(dl=B / high), grid_z=em.UniformGrid(dl=d)))


def _two(z=18000.0):
    return [rf.WavePort(name="in", center=(0, 0, -z), size=(A, B, 0), direction="+"),
            rf.WavePort(name="out", center=(0, 0, z), size=(A, B, 0), direction="-")]


def _slab(freq, eps, thickness, distance):
    """S11 and S21 (exp(+j w t)) of a slab across the guide, from planes ``distance`` in front of its
    middle to the same distance behind it."""
    k = 2 * np.pi * freq / C0
    b0, b1 = np.sqrt(k ** 2 - (np.pi / A) ** 2), np.sqrt(eps * k ** 2 - (np.pi / A) ** 2)
    g = (b0 - b1) / (b0 + b1)
    p = np.exp(-1j * b1 * thickness)
    there = np.exp(-1j * b0 * (distance - thickness / 2))
    down = 1 - g ** 2 * p ** 2
    return g * (1 - p ** 2) / down * there ** 2, (1 - g ** 2) * p / down * there ** 2


def test_a_plate_across_a_hollow_guide():
    plate = em.Structure(geometry=em.Box(size=(em.inf, em.inf, 5715.0)), medium=em.Medium(permittivity=2.5))
    data = rf.solve(_guide([plate], cells=24), _two(), FREQS, verbose=False)
    want = _slab(FREQS, 2.5, 5715.0, 18000.0)
    assert np.max(np.abs(np.abs(data.s_param("in", "in")) - np.abs(want[0]))) < 0.02
    assert np.max(np.abs(data.s_param("out", "in") - want[1])) < 0.1                  # the phase: the grid's
    assert np.max(np.abs(np.abs(data.s_param("out", "in")) - np.abs(want[1]))) < 0.01
    # nothing is lost, the two ends are alike, and the two ways through are one
    assert np.max(np.abs(np.sum(np.abs(data.s) ** 2, axis=1) - 1)) < 2e-3
    assert np.max(np.abs(data.s_param("in", "out") - data.s_param("out", "in"))) < 1e-3
    assert np.max(np.abs(data.s_param("in", "in") - data.s_param("out", "out"))) < 2e-3
    assert all(data.decayed.values()) and max(data.truncation.values()) < 0.01


def test_an_empty_guide_and_its_file(tmp_path):
    data = rf.solve(_guide(), _two(), FREQS, drive="in", verbose=False)
    assert np.max(np.abs(data.s_param("in", "in"))) < 3e-3
    assert np.max(np.abs(np.abs(data.s_param("out", "in")) - 1)) < 1e-3
    assert np.all(np.isnan(data.s_param("in", "out")))
    assert np.allclose(data.power_available("in"), 1.0, atol=0.02)
    back = rf.PortData.load(data.save(tmp_path / "s.npz"))
    assert back.ports == data.ports and np.allclose(back.s, data.s, equal_nan=True)
    assert np.allclose(back.power_accepted("in"), data.power_accepted("in"))
    assert back.where == data.where == {"in": ()}
    some = replace(data, where={"in": (1e9, 2e9)}).save(tmp_path / "w.npz")
    assert rf.PortData.load(some).where == {"in": (1e9, 2e9)}


@pytest.mark.parametrize("high", [2, 3])
def test_a_guide_of_a_few_cells_of_height(high):
    """The height does not matter to the first mode, so a plane problem is a low guide."""
    data = rf.solve(_guide(high=high), _two(), FREQS, drive="in", verbose=False)
    assert np.max(np.abs(data.s_param("in", "in"))) < 3e-3
    assert np.max(np.abs(np.abs(data.s_param("out", "in")) - 1)) < 1e-3
    assert all(data.decayed.values())


@pytest.mark.parametrize("conformal", [False, True])
def test_a_round_guide_near_its_cut_off(conformal):
    """TE11 of a round guide of 12 mm of radius from 5 % above its cut-off on: the modes of the ports are
    those of the guide on this very grid, also where its wall is cut out of the cells."""
    radius = 12.0
    low = 1.8411838 * C0 * 1e-6 / (2 * np.pi * radius * 1e-3)
    built = spec.build({
        "title": "guide", "unit": "mm",
        "frequency": {"min": 1.05 * low / 1e9, "max": 1.3 * low / 1e9, "unit": "GHz", "points": 9},
        "objects": [{"name": "block", "shape": "box", "center": [0, 0, 0], "size": [60, 60, 200],
                     "material": "pec"},
                    {"name": "bore", "shape": "cylinder", "axis": "z", "center": [0, 0, 0], "radius": radius,
                     "length": 200.0, "material": "air"}],
        "ports": [{"name": name, "type": "wave", "center": [0, 0, z], "size": [25, 25, 0], "direction": d}
                  for name, z, d in (("1", -12, "+"), ("2", 12, "-"))],
        "domain": {"center": [0, 0, 0], "size": [25, 25, 24]},
        "boundaries": {"x": "pec", "y": "pec", "z": "pml"}, "run": {"time": 12e-9},
        "mesh": {"cells_per_wavelength": 10, "max_step": {"bore": 2.0}, "conformal": conformal}})
    data = rf.solve(built.sim, built.ports, built.freqs, verbose=False)
    assert np.max(np.abs(data.s_param("1", "1"))) < 0.02
    through = data.s_param("2", "1")
    assert np.max(np.abs(np.abs(through) - 1)) < 5e-3
    if conformal:
        beta = np.sqrt((2 * np.pi * built.freqs / C0 * 1e6) ** 2 - (1.8411838 / radius * 1e3) ** 2)
        assert np.max(np.abs(np.angle(through * np.exp(1j * beta * 24e-3)))) < 0.05


def _cable_with_a_load():
    """A square coaxial line, 1 mm in 3 mm, from a wave port to a resistor in the gap of a cell at its end."""
    metal = em.PECMedium()
    line = em.Structure(geometry=em.Box.from_bounds((-500, -500, -30000), (500, 500, 11750)), medium=metal)
    d = 250.0
    sim = em.Simulation(
        center=(0, 0, 0), size=(3000, 3000, 24000), structures=[line], run_time=3e-9, shutoff=1e-7,
        boundary_spec=em.BoundarySpec(
            x=em.Boundary(minus=em.PECBoundary(), plus=em.PECBoundary()),
            y=em.Boundary(minus=em.PECBoundary(), plus=em.PECBoundary()),
            z=em.Boundary(minus=em.PML(), plus=em.PECBoundary())), grid_spec=em.GridSpec.uniform(dl=d))
    ports = [rf.WavePort(name="cable", center=(0, 0, -9000), size=(3000, 3000, 0), direction="+"),
             rf.LumpedPort(name="load", center=(0, 0, 11875), size=(1000, 1000, 250), voltage_axis=2,
                           impedance=60.0)]
    return sim, ports, np.linspace(2e9, 10e9, 9)


def test_a_cable_with_a_lumped_port_at_its_end(monkeypatch):
    """The two kinds of ports see each other alike both ways, and no power is lost. The lumped port beside the
    driven wave port stores its voltage every few steps when that of every step would take too much."""
    from openem.scene import boundaries, monitors
    sim, ports, freqs = _cable_with_a_load()
    data = rf.solve(sim, ports, freqs, verbose=False)
    assert np.max(np.abs(data.s_param("cable", "load") - data.s_param("load", "cable"))) < 5e-3
    assert np.max(np.abs(np.sum(np.abs(data.s) ** 2, axis=1) - 1)) < 5e-3
    assert np.min(np.abs(data.s_param("load", "cable"))) > 0.9
    assert waveports.cutoffs(data.sim_data["cable"], ports[:1]) == []                  # a cable has none
    run = data.sim_data["cable"].simulation
    load, = (m for m in run.monitors if m.name.endswith("load_voltage"))
    assert load.interval == 1
    monkeypatch.setattr(monitors, "TIME_BUFFER_LIMIT_BYTES",
                        monitors.time_buffer_bytes(run, load, boundaries.build_grid(run), 4))
    pulse = rf.default_source_time(freqs, None, ports)
    thin = rf.solve(sim, ports, freqs, drive=["cable"], source_time=pulse, verbose=False)
    load, = (m for m in thin.sim_data["cable"].simulation.monitors if m.name.endswith("load_voltage"))
    assert load.interval == 4
    assert np.max(np.abs(thin.s_param("load", "cable") - data.s_param("load", "cable"))) < 1e-4


def _open_line(kind, along, half=None):
    """A strip on a board: with its ground below, or between two sheets with the walls of the domain far away
    (coplanar). In mm, straight from one end to the other, with cells ``along`` it; ``half``: the side of it
    that a magnetic wall through its middle leaves."""
    def block(name, x, y, z, material="pec"):
        return {"name": name, "shape": "box", "center": [sum(v) / 2 for v in (x, y, z)],
                "size": [v[1] - v[0] for v in (x, y, z)], "material": material}
    wide, high, top = (9.0, 5.0, 1.5) if kind == "microstrip" else (13.0, 8.0, 1.5)
    low = 0.0 if kind == "microstrip" else -12.0
    window = (0.0, high) if kind == "microstrip" else (top - high / 2, top + high / 2)
    y = {None: (-10, 10), "upper": (0, 10), "lower": (-10, 0)}[half]
    port = [max(y[0], -wide / 2), min(y[1], wide / 2)]
    strip = 1.5 if kind == "microstrip" else 1.2
    objects = [block("board", (0, 20), (-10, 10), (0, top), "board"),
               block("strip", (0, 20), (-strip, strip), (top, top))]
    if kind == "coplanar":
        objects += [block(f"ground {s}", (0, 20), sorted((s * 1.5, s * 10)), (top, top)) for s in (-1, 1)]
    return {"unit": "mm", "frequency": {"min": 1, "max": 10, "unit": "GHz", "points": 10}, "objects": objects,
            "materials": {"board": {"permittivity": 4.3}}, "drive": "1",
            "ports": [{"name": name, "type": "wave", "center": [x, sum(port) / 2, sum(window) / 2],
                       "size": [0, port[1] - port[0], high], "direction": d}
                      for name, x, d in (("1", 4, "+"), ("2", 16, "-"))],
            "domain": {"center": [10, sum(y) / 2, (low + 12) / 2], "size": [20, y[1] - y[0], 12 - low]},
            "boundaries": {"x": "pml", "y": ["pmc" if half == side else "pml" for side in ("upper", "lower")],
                           "z": ["pec" if kind == "microstrip" else "pml", "pml"]},
            "mesh": {"cells_per_wavelength": 15, "max_step": {"board": [along, 0.75, 100]}}}


@pytest.mark.parametrize("along", [1.0, 0.5])
@pytest.mark.parametrize("kind", ["microstrip", "coplanar"])
def test_a_straight_open_line_sends_nothing_back(kind, along):
    """The source of its port ends at the rim of the window, where the line is open: without charges there,
    which would show as a reflection that grows as 1 / f and with shorter cells along the line."""
    _sends_nothing_back(_open_line(kind, along, "upper"))


def _sends_nothing_back(d):
    built = spec.build(d)
    data = rf.solve(built.sim, built.ports, built.freqs, drive=built.drive, verbose=False)
    back, through = (np.abs(data.s_param(name, "1")) for name in "12")
    assert np.max(back) < 0.01 and np.min(through) > 0.98
    assert np.max(back ** 2 + through ** 2) < 1.001


def test_an_open_line_between_absorbing_layers():
    """The window ends where the layers begin, at the side and on top; one that goes further is refused."""
    d = _open_line("microstrip", 0.5, "upper")
    d["domain"].update(center=[10, 2.25, 2.5], size=[20, 4.5, 5])
    _sends_nothing_back(d)
    d["domain"].update(center=[10, 2, 2.5], size=[20, 4, 5])
    with pytest.raises(spec.SpecError, match="outside the domain"):
        spec.build(d)


def _sent(d, **change):
    """What the source of the first port of a description has across the guide, on the crossings of the grid:
    the cross-section, its fields and the sum of the currents that flow into a crossing."""
    from openem.scene import boundaries, guided, modes
    built = spec.build(d)
    sim = built.sim.updated_copy(**change)
    pulse = rf.default_source_time(built.freqs, em, built.ports)
    (source,), _ = waveports.objects(sim, built.ports[0], built.freqs, pulse, em)
    grid = boundaries.build_grid(sim)
    this = guided.cut(sim, grid, source)
    got = {closed: modes.mode_source(sim, source.updated_copy(closed_rim=closed), grid)
           for closed in (True, False)}
    u, v = (grid.axes[a] for a in this.section.axes)
    along_u, along_v = -got[True].hz_inc * v.dl_inside, got[True].hy_inc * u.dl_inside[:, None]
    into = -along_u - along_v
    into[1:] += along_u[:-1]
    into[:, 1:] += along_v[:, :-1]
    if u.is_periodic:
        into[0] += along_u[-1]
    return this, got, into / np.abs(along_v).max()


@pytest.mark.parametrize("half", [None, "upper", "lower"])
def test_the_currents_of_a_port_close_along_its_rim(half):
    this, got, into = _sent(_open_line("microstrip", 1.0, half))
    (u0, u1), (_, v1) = this.section.whole
    sides = [u for u, wall in ((u0, half == "upper"), (u1, half == "lower")) if not wall]
    rim = np.zeros(into.shape, dtype=bool)                        # above the ground, which takes any current
    rim[sides, 1:v1 + 1] = rim[u0:u1 + 1, v1] = True
    assert not this.metal[rim].any() and np.abs(into[rim]).max() < 1e-12
    within = np.zeros(into.shape, dtype=bool)
    within[u0 + 1:u1, 1:v1] = True
    for name in ("ey_inc", "ez_inc", "hy_inc", "hz_inc"):
        new, old = getattr(got[True], name), getattr(got[False], name)
        assert np.array_equal(new[within], old[within])
        change = np.abs(new - old).max() / np.abs(old).max()
        assert change == 0 if name[0] == "e" else change > 0.1


def test_the_rim_of_half_a_port_is_that_of_the_whole():
    """A magnetic wall through the middle of a line takes no current: what it leaves of the line has half the
    power, and the same currents but for that."""
    whole, mirrored, part = (_sent(_open_line("microstrip", 1.0, half), symmetry=(0, sign, 0))[1][True]
                             for half, sign in ((None, 0), (None, 1), ("upper", 0)))
    for name in ("hy_inc", "hz_inc"):
        full, here = getattr(whole, name), getattr(part, name) / np.sqrt(2)
        assert np.allclose(full[-len(here):], here, rtol=0, atol=1e-9 * np.abs(full).max())
        assert np.allclose(full, getattr(mirrored, name), rtol=0, atol=1e-9 * np.abs(full).max())


def test_a_closed_guide_keeps_the_source_it_had():
    """To the last digit: a cable in a block, one whose window ends in its shield, and a hollow guide."""
    def rod(name, radius, material):
        return {"name": name, "shape": "cylinder", "axis": "x", "center": [10, 0, 0], "radius": radius,
                "length": 20, "material": material}
    guides = [_described()]
    for window in (7.0, 8.5):
        cable = {**_open_line("coplanar", 1.0), "objects": [
            rod("shield", 4.5, "pec"), rod("hole", 3.5, "air"), rod("wire", 1.5, "pec")]}
        cable["mesh"] = {"cells_per_wavelength": 15, "max_step": {"hole": 0.7}}
        for p in cable["ports"]:
            p["center"][1:], p["size"] = [0, 0], [0, window, window]
        guides.append(cable)
    for d in guides:
        _, got, _ = _sent(d)
        assert all(np.array_equal(getattr(got[True], name), getattr(got[False], name))
                   for name in ("ey_inc", "ez_inc", "hy_inc", "hz_inc"))


def _periodic_line(cells):
    """The open microstrip once in every 12 mm, or one without an end to the side, in a cell of one grid cell;
    the window goes over the whole cell."""
    d = _open_line("microstrip", 1.0)
    d["domain"].update(center=[10, 0, 4], size=[20, 12, 8])
    d["boundaries"]["y"] = "periodic"
    for p in d["ports"]:
        p["center"][1], p["size"][1] = 0, 12
    if cells == 1:
        for o in d["objects"]:
            o["size"][1] = 30
        d["mesh"] = {"cells_per_wavelength": 15, "one_cell": "y"}
    return d


@pytest.mark.parametrize("phase", [0, 0.1])
@pytest.mark.parametrize("cells", [1, "several"])
def test_the_rim_of_a_port_over_a_whole_period(cells, phase):
    """Nothing changes along an axis of one cell: the line where its period ends is no rim. Along several
    cells the mode has walls there, which the structure has not, and the currents close. With a phase
    between the periods the source stays as it was."""
    d, change = _periodic_line(cells), {}
    if phase:
        bounds = spec.build(d).sim.boundary_spec
        change["boundary_spec"] = bounds.updated_copy(y=em.Boundary.bloch(bloch_vec=phase))
    this, got, into = _sent(d, **change)
    (_, n), (_, top) = this.section.whole
    assert n == len(into) and (n == 1) == (cells == 1)
    if cells == 1 or phase:
        assert all(np.array_equal(getattr(got[True], name), getattr(got[False], name))
                   for name in ("ey_inc", "ez_inc", "hy_inc", "hz_inc"))
    else:
        assert not this.metal[0, 1:].any()
        assert np.abs(into[0, 1:top + 1]).max() < 1e-12 and np.abs(into[:, top]).max() < 1e-12


def test_a_line_in_a_periodic_cell_sends_nothing_back():
    """Its window goes over the whole period, where the mode has walls and the structure has none. They stand
    far enough from the strip: in a cell of 6 mm the line between them is not that of the structure."""
    _sends_nothing_back(_periodic_line("several"))


def test_what_is_refused():
    with pytest.raises(ValueError, match="a plane"):
        rf.WavePort(name="p", center=(0, 0, 0), size=(1, 1, 1))
    with pytest.raises(ValueError, match="direction"):
        rf.WavePort(name="p", center=(0, 0, 0), size=(1, 1, 0), direction="in")
    pulse = rf.default_source_time(FREQS)
    sim = _guide()
    with pytest.raises(ValueError, match="cells of the domain behind it"):
        rf.attach(sim, _two(z=27000.0), drive="in", source_time=pulse, freqs=FREQS)
    with pytest.raises(ValueError, match="freqs"):
        rf.attach(sim, _two(), drive="in", source_time=pulse)


def _described(**more):
    """A plate across a WR-90 guide, whose ends are the two wave ports."""
    return {"unit": "mm", "frequency": {"min": 8.5, "max": 11.5, "points": 7, "unit": "GHz"},
            "materials": {"plate": {"permittivity": 2.5}},
            "objects": [{"name": "walls", "shape": "box", "center": [0, 0, 0], "size": [30, 16, 36],
                         "material": "pec"},
                        {"name": "hollow", "shape": "box", "center": [0, 0, 0], "size": [22.86, 10.16, 36],
                         "material": "air"},
                        {"name": "plate", "shape": "box", "center": [0, 0, 0], "size": [22.86, 10.16, 5.715],
                         "material": "plate"}],
            "ports": [{"name": "1", "type": "wave", "center": [0, 0, -18], "size": [22.86, 10.16, 0],
                       "direction": "+"},
                      {"name": "2", "type": "wave", "center": [0, 0, 18], "size": [22.86, 10.16, 0],
                       "direction": "-"}],
            "boundaries": {"x": "pec", "y": "pec", "z": "pml"}, "domain": {"padding": 0}, **more}


def test_a_description_with_wave_ports():
    built = spec.build(_described(drive="all"))
    assert built.spec["objects"][0]["size"] == [30.0, 16.0, 36.0]                 # as it was given
    lo, hi = built.sim.bounds
    assert lo[2] < -18000 - 3000 and hi[2] > 18000 + 3000 and lo[0] == -15000.0
    assert all(s.geometry.bounds[0][2] < lo[2] - 20000 for s in built.sim.structures[:2])
    assert any("effective index is 0.63" in n for n in built.notes)
    data = rf.solve(built.sim, built.ports, built.freqs, drive=built.drive, verbose=False)
    want = _slab(built.freqs, 2.5, 5715.0, 18000.0)
    assert np.max(np.abs(np.abs(data.s_param("1", "1")) - np.abs(want[0]))) < 0.02
    assert np.max(np.abs(np.abs(data.s_param("2", "1")) - np.abs(want[1]))) < 0.01


def test_an_absorber_stands_behind_a_wave_port_as_a_pml_does():
    """"absorber" on the sides where the guide leaves gives the same plate."""
    ends = {"boundaries": {"x": "pec", "y": "pec", "z": "absorber"}}
    built = spec.build(_described(**ends))
    edge = built.sim.boundary_spec.z
    assert edge.minus == edge.plus == em.PML(num_layers=30, loss=0.02 / 30)
    data = rf.solve(built.sim, built.ports, built.freqs, drive="1", verbose=False)
    want = _slab(built.freqs, 2.5, 5715.0, 18000.0)
    assert np.max(np.abs(np.abs(data.s_param("1", "1")) - np.abs(want[0]))) < 0.02
    assert np.max(np.abs(np.abs(data.s_param("2", "1")) - np.abs(want[1]))) < 0.01
    mixed = spec.build(_described(boundaries={"x": "pec", "y": "pec", "z": ["absorber", "pml"]}))
    assert mixed.sim.boundary_spec.z.minus == edge.minus and mixed.sim.boundary_spec.z.plus == em.PML()
    with pytest.raises(spec.SpecError, match='has to be "pml" or "absorber"'):
        spec.build(_described(boundaries={"x": "pec", "y": "pec", "z": ["pec", "pml"]}))
    with pytest.raises(spec.SpecError, match='an "absorber": take "pml"'):
        spec.normalize(_described(**ends, solver="fem"))


def test_what_a_description_refuses():
    for change, words in (
            ({"boundaries": {"x": "pec", "y": "pec", "z": "pec"}}, "pml"),
            ({"frequency": {"min": 5, "max": 6, "points": 3, "unit": "GHz"}}, "cut off")):
        with pytest.raises(spec.SpecError, match=words):
            spec.build(_described(**change))
    bad = _described()
    bad["ports"][0]["size"] = [22.86, 10.16, 1]
    with pytest.raises(spec.SpecError, match="a plane across the guide"):
        spec.build(bad)


def test_a_polygon_goes_on_behind_a_port():
    line = {"shape": "polygon", "vertices": [[-1, 0], [1, 0], [1, 5], [3, 9], [-3, 9], [-1, 5]], "axis": "z",
            "range": [0, 0], "material": "pec"}
    more = spec._further(line, 1, 0, 0.0, 50.0)
    lo, hi = spec.bounds(more)
    assert lo.tolist() == [-3, -50, 0] and hi.tolist() == [3, 9, 0]
    assert spec._further(line, 1, 1, 9.0, 50.0)["vertices"][-2:] == [[-3, 9], [-1, 5]]
    assert spec._further(line, 0, 0, -3.0, 50.0) == line                # a corner there is no end of a guide


def test_a_guide_that_ends_behind_its_port_goes_on_too():
    """A cable drawn a little past the port, but not through the absorber, is no open end there."""
    for rod in ({"shape": "cylinder", "center": [0, 0, 1], "radius": 1, "length": 8, "axis": "z"},
                {"shape": "box", "center": [0, 0, 1], "size": [2, 2, 8]}):
        rod["material"] = "pec"
        lo, hi = spec.bounds(spec._further(rod, 2, 1, 4.0, 50.0))
        assert lo[2] == -3 and hi[2] == 55
        for at in (-4.0, 6.0):                      # one that lies behind the port, one that ends before it
            assert spec._further(rod, 2, 1, at, 50.0) == rod


def _open_end(**more):
    """The open end of a WR-90 guide, in mm."""
    def block(name, size, low, high, material):
        return {"name": name, "shape": "box", "center": [0, 0, (low + high) / 2], "size": [*size, high - low],
                "material": material}
    return {"unit": "mm", "frequency": {"min": 9.5, "max": 10.5, "unit": "GHz", "points": 3},
            "objects": [block("metal", (25.4, 12.7), -20, 0, "pec"), block("hollow", (22.86, 10.16), -20, 0, "air")],
            "ports": [{"name": "in", "type": "wave", "center": [0, 0, -12], "size": [22.86, 10.16, 0],
                       "direction": "+"}],
            "monitors": [{"name": "pattern", "type": "far_field", "frequencies": [10]}],
            "domain": {"padding": 12}, "boundaries": {a: "pml" for a in "xyz"},
            "mesh": {"cells_per_wavelength": 18}, "run": {"shutoff": 1e-5}, **more}


def test_the_far_field_of_an_antenna_that_a_guide_feeds():
    """What the guide does not get back goes through the guide and is radiated, and the wave in the guide
    is no part of the pattern."""
    from openem import farfield
    built = spec.build(_open_end())
    (record,) = built.far_fields
    assert record["low"][2] == -12e3 and len(record["faces"]) == 6
    assert record["guides"] == [["pattern__far_zm", [-11430.0, 11430.0], [-5080.0, 5080.0]]]
    inside = em.FluxMonitor(name="inside", center=(0, 0, -6e3), size=(25.4e3, 12.7e3, 0), freqs=[10e9])
    data = rf.solve(built.sim.updated_copy(monitors=[*built.sim.monitors, inside]), built.ports, built.freqs,
                    verbose=False)
    s11 = np.interp(10e9, data.freqs, np.abs(data.s_param("in", "in")))
    available = np.interp(10e9, data.freqs, data.power_available("in"))
    (pattern,) = farfield.from_data(data.sim_data["in"], record)
    assert 0.25 < s11 < 0.3
    assert data.sim_data["in"]["inside"].flux.item() / available == pytest.approx(1 - s11 ** 2, abs=0.003)
    assert pattern.radiated_power / available == pytest.approx(1 - s11 ** 2, abs=0.02)
    assert pattern.directivity[np.argmin(pattern.theta), 0] == pytest.approx(pattern.directivity.max(), rel=0.01)
    (wrong,) = farfield.from_data(data.sim_data["in"], {**record, "guides": []})
    assert abs(wrong.radiated_power / pattern.radiated_power - 1) > 0.05


def test_the_box_of_a_far_field_and_what_leaves_it():
    """The box ends behind everything that ends inside the domain, and only the guide may go through it."""
    plate = {"name": "plate", "shape": "box", "center": [30, 0, 0], "size": [20, 20, 60], "material": "pec"}
    given = _open_end(domain={"center": [10, 0, 0], "size": [90, 50, 100]})
    given["objects"].append(plate)
    (record,) = spec.build(given).far_fields
    assert record["low"][2] == pytest.approx(-40e3) and record["high"][2] == pytest.approx(40e3)
    plate["center"][2], plate["size"][2] = -20, 100
    with pytest.raises(spec.SpecError, match="Only the guide of a wave port may leave"):
        spec.build(given)


def test_a_plate_between_closed_ports():
    """Ports whose guide ends at them give the same S-parameters, with the phase at their own planes."""
    plate = em.Structure(geometry=em.Box(size=(em.inf, em.inf, 5715.0)), medium=em.Medium(permittivity=2.5))
    ports = [replace(p, closed=True) for p in _two()]
    sim = _guide([plate], cells=24)
    assert [a.direction for a in rf.attach(sim, ports, freqs=FREQS).internal_absorbers] == ["-", "+"]
    data = rf.solve(sim, ports, FREQS, verbose=False)
    for name, exact in zip(("in", "out"), _slab(FREQS, 2.5, 5715.0, 18000.0)):
        s = data.s_param(name, "in")
        assert np.max(np.abs(np.abs(s) - np.abs(exact))) < 0.02
        assert np.max(np.abs(s - exact)) < 0.08
    with pytest.raises(ValueError, match="more than 6 cells of its guide"):
        rf.attach(sim, [replace(ports[0], center=(0, 0, 26500.0))], freqs=FREQS)


def test_an_antenna_on_a_closed_port():
    """An open end of a guide in open space that is fed from inside the model: the same reflection as from a
    guide that goes on, and everything it does not send back is radiated, through a box without openings."""
    from openem import farfield
    given = _open_end()
    there = rf.solve(*_run(spec.build(given)), verbose=False).s_param("in", "in")
    given["ports"][0]["closed"] = True
    built = spec.build(given)
    (record,) = built.far_fields
    assert len(record["faces"]) == 6 and not record["guides"] and record["low"][2] < -12e3
    data = rf.solve(*_run(built), verbose=False)
    s11, available = data.s_param("in", "in"), np.interp(10e9, data.freqs, data.power_available("in"))
    assert np.max(np.abs(np.abs(s11) - np.abs(there))) < 0.02 and np.max(np.abs(s11 - there)) < 0.05
    (pattern,) = farfield.from_data(data.sim_data["in"], record)
    lost = np.interp(10e9, data.freqs, np.abs(s11)) ** 2
    assert pattern.radiated_power / available == pytest.approx(1 - lost, abs=0.02)
    given["ports"][0]["closed"] = "yes"
    with pytest.raises(spec.SpecError, match="closed is true or false"):
        spec.build(given)


def _run(built):
    return built.sim, built.ports, built.freqs


def _prism(outline, z):
    """A body with this outline from z[0] to z[1], as triangles that share no corners, like an STL file."""
    n, (low, high) = len(outline), z
    faces = []
    for k in range(n):
        (a, b), (c, d) = outline[k], outline[(k + 1) % n]
        faces += [[(a, b, low), (c, d, low), (c, d, high)], [(a, b, low), (c, d, high), (a, b, high)]]
    for k in range(1, n - 1):
        (a, b), (c, d), (e, f) = outline[0], outline[k], outline[k + 1]
        faces += [[(a, b, low), (e, f, low), (c, d, low)], [(a, b, high), (c, d, high), (e, f, high)]]
    return {"shape": "mesh", "name": "body", "material": "pec",
            "vertices": [list(p) for t in faces for p in t],
            "faces": [[3 * i, 3 * i + 1, 3 * i + 2] for i in range(len(faces))]}


def _volume(o):
    a, b, c = np.moveaxis(np.array(o["vertices"])[np.array(o["faces"])], 1, 0)
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6)


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("past", [0.0, 1.5])
def test_a_mesh_goes_on_behind_a_port(side, past):
    body = _prism([(0, 0), (4, 0), (4, 1), (2, 3), (0, 1)], (-3.0, 5.0))
    more = spec._further(body, 2, side, (-3.0 + past, 5.0 - past)[side], 50.0)
    lo, hi = spec.bounds(more)
    assert (lo[2], hi[2]) == ((-53, 5), (-3, 55))[side]
    assert _volume(more) == pytest.approx(_volume(body) * 58 / 8)
    spec._surface(more["vertices"], more["faces"], "objects[0]")                        # it is closed
    assert spec._further(body, 2, 1, 6.0, 50.0) == body and spec._further(body, 2, 0, 6.0, 50.0) == body


def test_a_mesh_without_a_clean_cut_at_a_port_is_refused():
    body = _prism([(0, 0), (4, 0), (4, 1), (2, 3), (0, 1)], (-3.0, 5.0))
    for axis, at in ((0, 3.0), (1, 2.0)):                   # slanted sides behind the plane
        with pytest.raises(spec.SpecError, match="cut it off flat"):
            spec._further(body, axis, 1, at, 50.0)
    assert spec._further(body, 1, 1, 3.0, 50.0) == body     # an edge that only touches the plane


@pytest.mark.parametrize("outline, past", [
    ([(5, -2), (8, -2), (8, 2), (5, 2)], True),                 # beside the window
    ([(1.3, 0), (4, -3), (4, 3)], True),
    ([(3, -3), (4, -3), (4, 4), (-3, 4), (-3, 3), (3, 3)], True),  # an angle around a corner of it
    ([(1, -2), (4, -2), (4, 2), (1, 2)], False),                # touches its side
    ([(1.05, 0), (4, -3), (4, 3)], False),                      # hardly misses it
    ([(-9, -3), (9, 2), (9, 3), (-9, -2)], False),              # goes through it
    ([(-5, -5), (5, -5), (5, 5), (-5, 5)], False),              # holds all of it
    ([(-3, -3), (3, -3), (3, 1), (2, 1), (2, -2), (-2, -2), (-2, 2), (2, 2), (2, 1.5), (3, 1.5), (3, 3),
      (-3, 3)], False)])                                        # goes round it, all but a slit
@pytest.mark.parametrize("d", [0, 1, 2])
def test_whether_a_mesh_has_to_do_with_the_guide_of_a_port(outline, past, d):
    across = [a for a in range(3) if a != d]
    port = {"center": [0.0] * 3, "size": [6.0 if a == across[0] else 1.0 if a == across[1] else 0.0
                                          for a in range(3)]}
    for low, high in ((-3.0, 5.0), (-3.0, 0.0), (0.0, 5.0)):    # through the plane, and with an end in it
        body = _prism([(3 * u, v / 2) for u, v in outline], (low, high))
        body["vertices"] = [[p[2] if a == d else p[across.index(a)] for a in range(3)]
                            for p in body["vertices"]]
        assert spec._passes_by(body, d, 0.0, 1e-6, port) is past


def test_a_mesh_beside_the_window_stays_as_it_is():
    given = _described()
    port = given["ports"][0]
    d = port["size"].index(0.0)
    u, v = (a for a in range(3) if a != d)
    at, out = port["center"][d], -1 if port["direction"] == "+" else 1

    def slanted(shift):
        """A body that leans outwards through the plane of the port."""
        ends, size = [], port["size"]
        for along, wide in ((at - out * size[u], 0.2), (at + out * 0.05 * size[u], 0.3)):
            for p, q in ((-wide, -wide), (wide, -wide), (wide, wide), (-wide, wide)):
                corner = list(port["center"])
                corner[d], corner[u], corner[v] = along, corner[u] + (shift + p) * size[u], q * size[v]
                ends.append(corner)
        faces = [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]]
        for i, j in ((0, 1), (1, 2), (2, 3), (3, 0)):
            faces += [[i, i + 4, j], [j, i + 4, j + 4]]
        return {"name": "horn", "shape": "mesh", "material": "pec", "vertices": ends, "faces": faces}

    beside, before = slanted(2.0), slanted(0.6)
    built = spec.build({**given, "objects": [*given["objects"], beside]})
    low, high = built.sim.structures[-1].geometry.bounds
    np.testing.assert_allclose(low, 1e3 * np.min(beside["vertices"], axis=0))
    np.testing.assert_allclose(high, 1e3 * np.max(beside["vertices"], axis=0))
    with pytest.raises(spec.SpecError, match="'horn' bounds the guide of a wave port"):
        spec.build({**given, "objects": [*given["objects"], before]})


def test_a_guide_drawn_as_a_mesh_is_the_guide_drawn_as_a_box():
    wanted = _described()
    size, center = wanted["objects"][1]["size"], wanted["objects"][1].get("center", [0, 0, 0])
    x, y, z = ([c - s / 2, c + s / 2] for c, s in zip(center, size))
    body = {**_prism([(x[0], y[0]), (x[1], y[0]), (x[1], y[1]), (x[0], y[1])], z),
            **{k: wanted["objects"][1][k] for k in ("name", "material") if k in wanted["objects"][1]}}
    meshed = {**wanted, "objects": [wanted["objects"][0], body, *wanted["objects"][2:]]}
    a, b = (spec.build(d) for d in (wanted, meshed))
    np.testing.assert_allclose(a.sim.structures[1].geometry.bounds, b.sim.structures[1].geometry.bounds)
    pulse = rf.default_source_time(a.freqs, ports=a.ports)
    a, b = (build.from_simulation(rf.attach(one.sim, one.ports, "1", pulse, freqs=one.freqs))
            for one in (a, b))
    for key in ("pec_ex", "pec_ey", "pec_ez"):
        np.testing.assert_array_equal(np.sort(getattr(a, key)), np.sort(getattr(b, key)))


def _on_silver(**port) -> dict:
    """Air over a metal at 400 nm: a model of two dimensions, with a port at each end."""
    def end(name, x, way):
        return {"name": name, "type": "wave", "center": [x, 0, 0], "size": [0, 2400, 20], "direction": way,
                **port}

    return {"unit": "nm", "wavelength": {"min": 400, "max": 400, "points": 1},
            "objects": [{"name": "metal", "shape": "box", "center": [0, -700, 0], "size": [1500, 1400, 20],
                         "material": {"permittivity": -4.4223, "permittivity_imag": 0.21035}}],
            "ports": [end("1", -750, "+"), end("2", 750, "-")], "drive": ["1"],
            "domain": {"center": [0, 0, 0], "size": [1500, 2400, 20]},
            "boundaries": {"x": "pml", "y": "pec", "z": "periodic"},
            "mesh": {"one_cell": "z", "cells_per_wavelength": 60}}


def test_a_port_across_periodic_sides():
    """Its modes are found between walls, which one cell does not feel and several do."""
    built = spec.build(_on_silver())
    assert built.sim.grid.num_cells[2] == 1 and min(built.sim.grid.num_cells[:2]) > 50
    assert not any("one_cell" in w for w in built.warnings)
    several = _on_silver()
    del several["mesh"]["one_cell"]
    assert any("mesh.one_cell" in w for w in spec.build(several).warnings)


def test_what_an_axis_of_one_cell_refuses():
    with pytest.raises(spec.SpecError, match='has "periodic" sides'):
        spec.normalize({**_on_silver(), "mesh": {"one_cell": "y"}})
    short = _on_silver()
    short["objects"][0]["size"][2] = 10
    with pytest.raises(spec.SpecError, match="does not go through the domain"):
        spec.build(short)


def test_a_port_on_a_wave_bound_to_a_metal():
    """Its index, sqrt(e / (1 + e)), lies above those of the air and of the metal, where counting from the
    highest index of the transparent materials does not look."""
    exact = np.sqrt((-4.4223 + 0.21035j) / (-3.4223 + 0.21035j))
    built = spec.build(_on_silver(near_index=1.13))
    assert any("closest to the index 1.13" in n for n in built.notes)
    _, (mode,) = waveports.modes_at(built.sim, built.ports[0], built.freqs, built.ports[0].mode_spec(em))
    assert complex(mode.n_eff[0]) == pytest.approx(exact, abs=5e-3)
    built = spec.build(_on_silver())
    _, (mode,) = waveports.modes_at(built.sim, built.ports[0], built.freqs, built.ports[0].mode_spec(em))
    assert mode.n_eff[0].real < 1


def test_what_is_refused_of_an_index_to_look_near(tmp_path):
    with pytest.raises(ValueError, match="takes the place of mode_index"):
        replace(_two()[0], near_index=0.7, mode_index=1)
    with pytest.raises(ValueError, match="above 0"):
        replace(_two()[0], near_index=-1.0)
    with pytest.raises(spec.SpecError, match="not both"):
        spec.normalize(_on_silver(mode=0, near_index=1.13))
    near = [replace(p, near_index=0.7) for p in _two()]
    data = rf.solve(_guide(), near, FREQS[:2], drive="in", verbose=False)
    assert np.max(np.abs(np.abs(data.s_param("out", "in")) - 1)) < 1e-3
    assert rf.PortData.load(data.save(tmp_path / "s.npz")).ports == near
    first, second = _two()
    mixed = [replace(first, polarization=30.0), replace(second, closed=True)]
    assert rf.PortData.load(replace(data, ports=mixed).save(tmp_path / "m.npz")).ports == mixed
    with pytest.raises(ValueError, match="number of its first one"):
        replace(first, near_index=0.7, polarization=30.0)
    with pytest.raises(spec.SpecError, match="number of its first one"):
        spec.normalize(_on_silver(near_index=1.13, polarization=30))
