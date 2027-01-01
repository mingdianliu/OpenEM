# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Lumped elements as sheets on the grid, and run times worked out from the simulation."""

import numpy as np
import pytest

import openem.em as em

F0 = 5e12
FREQS = np.array([2e12, F0, 8e12])

# values whose reactances at F0 are some ten ohms: 5 THz, sheets of some um
NETWORKS = {
    "R": dict(resistance=50),
    "C": dict(capacitance=1e-15),
    "L": dict(inductance=1e-12),
    "RL": dict(resistance=50, inductance=1e-12),
    "RC": dict(resistance=50, capacitance=1e-15),
    "LC": dict(inductance=1e-12, capacitance=1e-15),
    "RLC": dict(resistance=50, inductance=1e-12, capacitance=1e-15),
    "RLC, overdamped": dict(resistance=500, inductance=1e-12, capacitance=1e-15),
    "R || L": dict(resistance=50, inductance=1e-12, network_topology="parallel"),
    "R || C": dict(resistance=50, capacitance=1e-15, network_topology="parallel"),
    "L || C": dict(inductance=1e-12, capacitance=1e-15, network_topology="parallel"),
    "R || L || C": dict(resistance=50, inductance=1e-12, capacitance=1e-15, network_topology="parallel"),
}
RATIOS = {
    "resistor": dict(a=(1,), b=(50,)),
    "two resistors and an inductor": dict(a=(1, 1e-12), b=(50, 2e-11)),
    "one more capacitor": dict(a=(1, 1e-12, 1e-25), b=(50, 2e-11)),
    # 50 ohm and 1 pH, and then 25 ohm beside 1 fF
    "ladder": dict(a=(1, 2.5e-14), b=(75, 2.25e-12, 2.5e-26)),
}


def _by_hand(name: str) -> np.ndarray:
    """The admittance from the impedances of the parts."""
    s, values = -2j * np.pi * FREQS, NETWORKS[name]
    parts = []
    if "resistance" in values:
        parts.append(np.full(3, values["resistance"], dtype=complex))
    if "inductance" in values:
        parts.append(s * values["inductance"])
    if "capacitance" in values:
        parts.append(1 / (s * values["capacitance"]))
    return sum(1 / z for z in parts) if "||" in name else 1 / sum(parts)


def _element(lib, network, **fields):
    fields = {**dict(center=(0.1, 0, 0.02), size=(2, 1, 0), voltage_axis=0, name="element"), **fields}
    return lib.LinearLumpedElement(network=network, **fields)


def _simulation(lib, elements, **fields):
    pulse = lib.GaussianPulse(freq0=F0, fwidth=F0 / 2)
    return lib.Simulation(
        **{
            **dict(
                size=(10, 8, 6),
                run_time=1e-12,
                grid_spec=lib.GridSpec.uniform(dl=0.3),
                lumped_elements=elements,
                sources=[lib.PointDipole(polarization="Ex", source_time=pulse)],
            ),
            **fields,
        }
    )


@pytest.mark.parametrize("name", NETWORKS)
def test_the_admittance_of_a_circuit(name):
    element = _element(em, em.RLCNetwork(**NETWORKS[name]))
    np.testing.assert_allclose(element.admittance(FREQS), _by_hand(name), rtol=1e-12)
    np.testing.assert_allclose(element.impedance(FREQS), 1 / _by_hand(name), rtol=1e-12)


@pytest.mark.parametrize("name", [*NETWORKS, *RATIOS])
def test_the_sheet_of_a_network_has_its_admittance(name):
    """An inductance has a small loss, one part in 1e4 at these frequencies."""
    network = em.RLCNetwork(**NETWORKS[name]) if name in NETWORKS else em.AdmittanceNetwork(**RATIOS[name])
    squares = 1.7
    surface = (network._sheet(squares).eps_model(FREQS) - 1) * -2j * np.pi * FREQS * em.EPSILON_0
    wanted = _element(em, network).admittance(FREQS)
    size = np.abs(wanted) if "L ||" not in name and "|| L" not in name else np.abs(wanted).max()
    assert np.max(np.abs(surface / squares - wanted) / size) < (2e-4 if "L" in name else 1e-11)


@pytest.mark.parametrize(
    "ratio, text",
    [
        (dict(a=(1,), b=(0, 0, 1)), "without end under a constant voltage"),
        (dict(a=(1, 1, 1), b=(1,)), "may be larger than that of b by 1"),
        (dict(a=(1,), b=(1, 2, 1)), "critically"),
        (dict(a=(1,), b=(6, 1, 1, 1)), "grows without end"),
        (dict(a=(0,), b=(1,)), "not 0"),
    ],
)
def test_networks_that_no_sheet_stands_for(ratio, text):
    with pytest.raises(ValueError, match=text):
        _element(em, em.AdmittanceNetwork(**ratio))


def test_elements_that_make_no_sense():
    with pytest.raises(ValueError, match="needs a resistance"):
        em.RLCNetwork()
    for size in ((0, 1, 0), (1, 1, 1)):
        with pytest.raises(ValueError, match="must be flat"):
            em.LumpedResistor(size=size, voltage_axis=0, resistance=50, name="r")
    with pytest.raises(ValueError, match="below outer_diameter"):
        em.CoaxialLumpedResistor(inner_diameter=2, outer_diameter=1, normal_axis=2, resistance=1, name="r")
    resistor = em.LumpedResistor(size=(2, 1, 0), voltage_axis=0, resistance=50, name="r")
    with pytest.raises(ValueError, match="names of the lumped elements"):
        _simulation(em, [resistor, resistor])
    short = resistor.updated_copy(size=(0.05, 1, 0), center=(0.02, 0, 0))
    with pytest.raises(ValueError, match="shorter than a cell"):
        _simulation(em, [short]).volumetric_structures


def test_the_resistance_of_a_sheet_is_that_of_the_element():
    """Length over width over surface conductivity, on the rectangle that the grid has."""
    resistor = em.LumpedResistor(
        center=(0.1, 0, 0.02), size=(2, 1, 0), voltage_axis=0, resistance=50, name="r"
    )
    sim = _simulation(em, [resistor])
    sheet = resistor.to_structure(sim.grid)
    length, width, _ = sheet.geometry.size
    sigma = (sheet.medium.ss.eps_model(F0) - 1) * -2j * np.pi * F0 * em.EPSILON_0
    assert length / width / sigma == pytest.approx(50)
    assert sheet.medium.tt.eps_model(F0) == 1
    assert resistor.to_geometry().size == (2, 1, 0) and length != 2


def _elements(lib) -> dict:
    """Elements that both libraries put on the same cells."""
    net = lib.RLCNetwork(resistance=50, inductance=1e-12)
    out = {name: _element(lib, lib.RLCNetwork(**values)) for name, values in NETWORKS.items()}
    # "one more capacitor" is left out: where a has more terms than b, the sheet of the client does
    # not have the admittance that its own ``admittance`` gives
    for name in ("resistor", "two resistors and an inductor", "ladder"):
        out[name] = _element(lib, lib.AdmittanceNetwork(**RATIOS[name]))
    for dist in ("laterally_only", "off"):
        out[dist] = _element(lib, net, dist_type=dist)
        out[dist + ", as drawn"] = _element(lib, net, dist_type=dist, snap_perimeter_to_grid=False)
        out[dist + ", one cell long"] = _element(lib, net, dist_type=dist, size=(0.1, 1, 0))
    out["without a width"] = _element(lib, net, size=(2, 0, 0))
    out["narrow"] = _element(lib, net, size=(2, 0.05, 0))
    out["upright"] = _element(lib, net, size=(0, 1.3, 2.2), center=(0.3, 0.1, -0.2), voltage_axis=2)
    out["along y"] = _element(lib, net, size=(1.3, 2.2, 0), center=(0.3, 0.1, -0.2), voltage_axis=1)
    plain = dict(center=(0.1, 0, 0.02), size=(2, 1, 0), voltage_axis=0, resistance=75, name="r")
    out["plain resistor"] = lib.LumpedResistor(**plain)
    out["plain resistor as drawn"] = lib.LumpedResistor(**plain, snap_perimeter_to_grid=False)
    out["coaxial"] = lib.CoaxialLumpedResistor(
        center=(0.1, 0, 0.02), outer_diameter=4, inner_diameter=1.2, normal_axis=1, resistance=75, name="r"
    )
    return out


@pytest.mark.parametrize("name", _elements(em))
def test_elements_are_the_sheets_that_the_client_makes(name):
    """The same boxes on the grid, with the same permittivity in them. The client gives an inductor
    without a resistance a small one; ours has none."""
    td = pytest.importorskip("tidy3d")
    ours, theirs = (_simulation(lib, [_elements(lib)[name]]).volumetric_structures for lib in (em, td))
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs):
        np.testing.assert_allclose(a.geometry.bounds, b.geometry.bounds, atol=1e-9)
        for part in ("xx", "yy", "zz"):
            pair = [getattr(s.medium, part) for s in (a, b)]
            assert [type(m).__name__ == "PECMedium" for m in pair] in ([True] * 2, [False] * 2)
            if type(pair[0]).__name__ != "PECMedium":
                values = [m.eps_model(FREQS) for m in pair]
                np.testing.assert_allclose(*values, rtol=1e-4, atol=0.01)


@pytest.mark.parametrize("name", ["R", "without a width", "upright", "coaxial"])
@pytest.mark.parametrize("cells", [None, 1, 4])
def test_the_grid_that_elements_ask_for(name, cells):
    td = pytest.importorskip("tidy3d")
    ours, theirs = (_elements(lib)[name].updated_copy(num_grid_cells=cells) for lib in (em, td))
    assert [tuple(p) for p in ours.to_snapping_points()] == [tuple(p) for p in theirs.to_snapping_points()]
    assert ours.updated_copy(enable_snapping_points=False).to_snapping_points() == []
    ours, theirs = ours.to_mesh_overrides(), theirs.to_mesh_overrides()
    assert len(ours) == len(theirs) == (cells is not None)
    for a, b in zip(ours, theirs):
        np.testing.assert_allclose(a.geometry.bounds, b.geometry.bounds)
        np.testing.assert_allclose(a.dl, b.dl)
        assert (a.shadow, a.enforce, a.priority) == (b.shadow, b.enforce, b.priority)


def test_an_automatic_grid_has_lines_at_the_ends():
    resistor = em.LumpedResistor(
        center=(0.1, 0, 0.02), size=(2, 1, 0), voltage_axis=0, resistance=50, name="r", num_grid_cells=4
    )
    x, y, z = _simulation(em, [resistor], grid_spec=em.GridSpec.auto()).grid.boundaries.to_list
    for lines, at in ((x, -0.9), (x, 1.1), (z, 0.02)):
        assert np.min(np.abs(lines - at)) < 1e-12
    for lines, middle in ((x, 0.1), (y, 0), (z, 0.02)):
        assert np.diff(lines)[np.searchsorted(lines, middle) - 1] <= 0.5 + 1e-12


@pytest.mark.parametrize("library", ["openem", "tidy3d"])
@pytest.mark.parametrize("dist", ["on", "laterally_only", "off"])
def test_a_resistor_between_conductors(library, dist, monkeypatch):
    """In the arrays of the solver: free cells between two strips, with 60 ohm from one to the other
    whatever part of the gap they fill."""
    lib = em if library == "openem" else pytest.importorskip("tidy3d")
    from openem import scene

    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    strips = [
        lib.Structure(geometry=lib.Box(center=(x, 0, 0), size=(3, 1.2, 0)), medium=lib.PEC2D)
        for x in (-2.1, 2.1)
    ]
    resistor = _element(
        lib, lib.RLCNetwork(resistance=60), center=(0, 0, 0), size=(1.2, 1.1, 0), dist_type=dist
    )
    sc = scene.from_simulation(_simulation(lib, [resistor], structures=strips))
    assert sc.dispersion is None and sc.pec_ex is not None
    i, j, k = np.nonzero(sc.sigma_ex > 1e-3 * sc.sigma_ex.max())
    assert set(np.ravel_multi_index((i, j, k), sc.sigma_ex.shape)).isdisjoint(sc.pec_ex)
    dx, dy, dz = (np.asarray(axis.dl) for axis in sc.grid.axes)
    # Ex lies on lines along y and z, with half of either cell beside it
    area = ((dy[j] + dy[j - 1]) / 2) * ((dz[k] + dz[k - 1]) / 2)
    along = [np.sum((sc.sigma_ex[i, j, k] * area)[i == n]) / dx[n] for n in np.unique(i)]
    assert np.sum(1 / np.array(along)) == pytest.approx(60, rel=1e-6)
    assert len(along) == {"on": 4, "laterally_only": 1, "off": 1}[dist]
    assert len(set(j)) == (1 if dist == "off" else 4)


@pytest.mark.parametrize("library", ["openem", "tidy3d"])
def test_one_simulation_after_another_has_its_own_element(library, monkeypatch):
    """What is kept of the cells of one simulation must not serve the next, when nothing but the
    element or the order of the structures is different."""
    monkeypatch.setenv("OPENEM_SUBPIXEL", "native")
    lib = em if library == "openem" else pytest.importorskip("tidy3d")
    from openem.scene import media

    def permittivity(ohm):
        sim = _simulation(lib, [_element(lib, lib.RLCNetwork(resistance=ohm), center=(0, 0, 0))])
        return media.epsilon_complex(sim, "Ex", F0)

    first, second = permittivity(60), permittivity(30)
    assert np.max(second.imag) == pytest.approx(2 * np.max(first.imag), rel=1e-6)

    blocks = [
        lib.Structure(geometry=lib.Box(size=(2, 2, 2)), medium=lib.PECMedium()),
        lib.Structure(geometry=lib.Box(size=(1, 1, 1)), medium=lib.Medium(permittivity=4)),
    ]
    keys = {
        media.mix_key(_simulation(lib, [], structures=blocks, structure_priority_mode=mode))
        for mode in ("equal", "conductor")
    }
    assert len(keys) == 2


@pytest.mark.parametrize("engine", ["cpu", "gpu"])
@pytest.mark.parametrize("name", ["R", "LC", "RLC"])
def test_current_and_voltage_of_an_element_between_conductors(name, engine, monkeypatch, tmp_path):
    """A run with an element in the gap between two strips. The magnetic field around the element is
    the current in it, less the displacement current of the empty space of its cells; the electric
    field along it is the voltage. Their ratio is the admittance of the circuit."""
    if engine == "gpu":
        pytest.importorskip("cupy")
    pytest.importorskip("xarray")
    import openem
    from openem.nb import backend

    monkeypatch.setenv("OPENEM_ENGINE", engine)
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    values = dict(NETWORKS[name], **({"resistance": 60} if name == "R" else {}))
    network, freqs = em.RLCNetwork(**values), np.linspace(3e12, 7e12, 5)
    strips = [
        em.Structure(geometry=em.Box(center=(x, 0, 0), size=(3, 1.2, 0)), medium=em.PEC2D)
        for x in (-2.1, 2.1)
    ]
    element = _element(em, network, center=(0, 0, 0), size=(1.2, 1.1, 0))
    pulse = em.GaussianPulse(freq0=F0, fwidth=F0 / 3)
    sim = _simulation(
        em,
        [element],
        size=(9, 6, 6),
        run_time=6e-12,
        structures=strips,
        sources=[em.PointDipole(center=(0, 0, 1.5), polarization="Ex", source_time=pulse)],
        monitors=[em.FieldMonitor(name="near", size=(1.8, 2.4, 1.2), freqs=freqs, colocate=False)],
        shutoff=1e-8,
    )
    data = openem.run(sim, verbose=False)["near"]
    (x0, y0, z0), (x1, y1, _) = element.to_geometry(sim.grid).bounds

    def field(component, x, y, z):
        """The samples at these places, frequency last."""
        array = getattr(data, component)
        at = {a: np.atleast_1d(v) for a, v in zip("xyz", (x, y, z))}
        return array.sel(**at, method="nearest", tolerance=1e-4).transpose("x", "y", "z", "f").values

    lines = {a: np.asarray(getattr(sim.grid.boundaries, a)) for a in "xyz"}
    middles = {a: np.asarray(getattr(sim.grid.centers, a)) for a in "xyz"}
    xs = middles["x"][(middles["x"] > x0) & (middles["x"] < x1)]
    ys = lines["y"][(lines["y"] > y0) & (lines["y"] < y1)]
    below, above = middles["z"][np.searchsorted(middles["z"], z0) + np.array([-1, 0])]
    dy, dz = np.diff(lines["y"])[0], above - below
    electric = field("Ex", xs, ys, z0)[:, :, 0]
    around = (field("Hz", xs, y1, z0) - field("Hz", xs, y0, z0))[:, 0, 0] * dz
    around -= np.sum(field("Hy", xs, ys, above) - field("Hy", xs, ys, below), axis=1)[:, 0] * dy
    current = around + 2j * np.pi * freqs * em.EPSILON_0 * np.sum(electric, axis=1) * dy * dz
    voltage = np.mean(electric, axis=1) * (x1 - x0)
    exact = element.admittance(freqs)
    assert len(xs) == 4 and len(ys) == 5
    np.testing.assert_allclose(current / voltage, np.broadcast_to(exact, current.shape), rtol=1e-2)


def _block(lib, eps):
    return lib.Structure(geometry=lib.Box(size=(1, 1, 1)), medium=lib.Medium(permittivity=eps))


def test_a_run_time_from_a_quality_factor():
    """The formula of the documentation, with the highest refractive index."""
    spec = em.RunTimeSpec(quality_factor=20, source_factor=4)
    sim = _simulation(em, [], run_time=spec, structures=[_block(em, 9), _block(em, 4)])
    pulse = sim.sources[0].source_time.end_time()
    expected = 4 * pulse + 20 * 3 * 10 / em.C_0
    assert sim.tmesh[-1] == pytest.approx(expected, abs=2 * sim.dt)
    metal = em.Structure(geometry=em.Box(size=(1, 1, 1)), medium=em.PECMedium())
    assert sim.updated_copy(structures=[metal]).tmesh[-1] == pytest.approx(
        4 * pulse + 20 * 10 / em.C_0, abs=2 * sim.dt
    )
    assert em.Simulation.from_dict(sim.to_dict()) == sim
    endless = em.PointDipole(polarization="Ex", source_time=em.ContinuousWave(freq0=F0, fwidth=F0 / 5))
    with pytest.raises(ValueError, match="needs a source that ends"):
        _simulation(em, [], run_time=spec, sources=[endless])


def test_a_run_time_agrees_with_the_client_in_empty_space():
    """With structures the client takes a mean of the refractive indices, which is shorter."""
    td = pytest.importorskip("tidy3d")
    ours, theirs = (_simulation(lib, [], run_time=lib.RunTimeSpec(quality_factor=20)) for lib in (em, td))
    assert ours.num_time_steps == theirs.num_time_steps


@pytest.mark.parametrize("engine", ["cpu", "gpu"])
def test_a_run_counts_what_an_element_holds(engine):
    """An inductor and a capacitor between two strips in a closed box without any loss. The energy goes
    back and forth between them and the field, and the sum that decides on the end of a run stays."""
    if engine == "gpu":
        pytest.importorskip("cupy")
        from openem import solver
    else:
        from openem import cpu_solver as solver
    from openem import scene, shutoff

    strips = [em.Structure(geometry=em.Box(center=(x, 0, 0), size=(3, 1.2, 0)), medium=em.PEC2D)
              for x in (-2.1, 2.1)]
    element = _element(em, em.RLCNetwork(inductance=5e-12, capacitance=2e-16), center=(0, 0, 0),
                       size=(1.2, 1.1, 0))
    pulse = em.GaussianPulse(freq0=F0, fwidth=F0 / 3)
    sim = _simulation(
        em, [element], size=(8, 6, 6), structures=strips, run_time=4e-12, shutoff=0,
        sources=[em.PointDipole(center=(0, 0, 1.5), polarization="Ex", source_time=pulse)],
        boundary_spec=em.BoundarySpec.all_sides(boundary=em.PECBoundary()))
    sc = scene.from_simulation(sim)
    rule = shutoff.default_policy(1e-12, interval=20)
    seen, update = [], rule.energy_decay.update
    rule.energy_decay.update = lambda step, energy: (seen.append((step, energy)), update(step, energy))[1]
    solver.run(sc, policy=rule, use_shutoff=True)
    step, energy = np.array(seen).T
    after = energy[step > 2 * shutoff.source_end_step(sc)]
    assert sc.stores and len(after) > 50
    assert np.ptp(after) < 0.03 * after.mean(), np.ptp(after) / after.mean()


@pytest.mark.parametrize("engine", ["cpu", "gpu"])
def test_an_inductor_beside_a_capacitor_has_no_loss(engine, monkeypatch, tmp_path):
    """Both across a strip line next to a port. Their admittance near the resonance, from what the port
    sees through the line."""
    if engine == "gpu":
        pytest.importorskip("cupy")
    pytest.importorskip("xarray")
    from openem import rf
    from openem.nb import backend

    monkeypatch.setenv("OPENEM_ENGINE", engine)
    monkeypatch.setattr(backend, "WORK_DIR", tmp_path)
    mm, w0, quality = 1e3, 2 * np.pi * 5e9, 20
    # two plates 1 mm apart, over 1 mm of their width
    line, distance = em.ETA_0, 3 * mm
    plates = [em.Structure(geometry=em.Box(center=(0, 0, s * mm), size=(em.inf, em.inf, mm)), medium=em.PEC)
              for s in (-1, 1)]
    tank = em.LinearLumpedElement(
        center=(distance, 0, 0), size=(0, mm, mm), voltage_axis=2, name="tank", network=em.RLCNetwork(
            inductance=line / quality / w0, capacitance=quality / (line * w0), network_topology="parallel"))
    grid = em.GridSpec(grid_x=em.UniformGrid(dl=mm / 2), grid_y=em.UniformGrid(dl=mm / 8),
                       grid_z=em.UniformGrid(dl=mm / 2))
    sim = em.Simulation(
        size=(10 * mm, mm, 2 * mm), run_time=2e-7, grid_spec=grid, shutoff=1e-8, structures=plates,
        lumped_elements=[tank],
        boundary_spec=em.BoundarySpec(x=em.Boundary.pml(), y=em.Boundary.periodic(), z=em.Boundary.pec()))
    port = rf.LumpedPort(name="p", center=(0, 0, 0), size=(0, mm, mm), voltage_axis=2, impedance=line)
    freqs = np.linspace(4.85e9, 5.15e9, 13)
    s = rf.solve(sim, [port], freqs, task_name="tank", verbose=False).s[:, 0, 0]
    ahead = 1 / ((1 - s) / (1 + s) / line - 1 / line)
    turned = 1j * np.tan(2 * np.pi * freqs / em.C_0 * distance)
    behind = line * (ahead - line * turned) / (line - ahead * turned)
    admittance = line / behind - 1
    np.testing.assert_allclose(admittance, line * np.conj(tank.admittance(freqs)), atol=0.003)


def _on_two_boards(axis: int, conformal: bool, loads: str = "elements") -> dict:
    """A resistor whose sheet lies half in one board and half in another, beside a round conductor whose
    surface crosses that of a round dielectric. Lengths along the three axes are turned in a circle by
    ``axis``."""
    def turned(v):
        return [v[(d - axis) % 3] for d in range(3)]

    def box(name, center, size, material):
        return {"name": name, "shape": "box", "center": turned(center), "size": turned(size),
                "material": material}

    load = {"name": "load", "center": turned([0, 0, -6]), "size": turned([4, 4, 0]),
            "voltage_axis": "xyz"[axis]}
    load["resistance" if loads == "elements" else "impedance"] = 50
    port = {"name": "p", "center": turned([0, 0, 6]), "size": turned([4, 4, 0]), "voltage_axis": "xyz"[axis],
            "impedance": 50}
    return {
        "unit": "mm", "frequency": {"min": 1, "max": 5, "points": 5, "unit": "GHz"},
        "materials": {"one": {"permittivity": 2.2}, "two": {"permittivity": 6.0}},
        "objects": [box("left", [0, -5, -1], [4, 10, 18], "one"),
                    box("right", [0, 5, -1], [4, 10, 18], "two"),
                    box("low", [-2.5, 0, 0], [1, 4, 16], "pec"), box("high", [2.5, 0, 0], [1, 4, 16], "pec"),
                    {"name": "bead", "shape": "sphere", "center": turned([0.3, 5.9, 0.4]), "radius": 3.1,
                     "material": "one"},
                    {"name": "ball", "shape": "sphere", "center": turned([0.3, 7.2, 0.4]), "radius": 3.1,
                     "material": "pec"}],
        "ports": [port] if loads == "elements" else [port, load],
        **({"elements": [load]} if loads == "elements" else {}), "drive": ["p"],
        "domain": {"center": [0, 0, 0], "size": turned([14, 26, 26])},
        "boundaries": {a: "pec" for a in "xyz"},
        "mesh": {"cells_per_wavelength": 15, "conformal": conformal,
                 "max_step": {n: [1, 1, 1] for n in ("left", "right", "ball")}},
        "run": {"time": 3e-9, "shutoff": 1e-6}}


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_resistor_on_two_boards_beside_a_conformal_conductor(axis, monkeypatch, tmp_path):
    """A resistor has no poles but one at 0, which is a conductivity: it is no dispersive medium, in whichever
    direction it lies and whatever is around it, and gives what a port with its resistance gives."""
    from openem import rf, spec
    from openem.scene import build

    monkeypatch.setenv("OPENEM_ENGINE", "cpu")
    monkeypatch.chdir(tmp_path)
    got = []
    for loads in ("elements", "ports"):
        built = spec.build(_on_two_boards(axis, True, loads))
        pulse = rf.default_source_time(built.freqs)
        scene = build.from_simulation(rf.attach(built.sim, built.ports, "p", pulse))
        assert scene.conformal.n_edge and scene.dispersion is None and scene.dispersion_mix is None
        data = rf.solve(built.sim, built.ports, built.freqs, drive=["p"], verbose=False)
        got.append(data.s_param("p", "p"))
    np.testing.assert_allclose(got[0], got[1], atol=0.03)     # the two share the current out differently


def test_mixed_cells_without_poles_go_back_to_the_ordinary_update():
    from openem.model import DispersionMix
    from openem.scene import dispersion

    one = np.ones(1, dtype=complex)
    mix = DispersionMix(
        comp=np.array([0, 2, 2], np.int32), cell=np.array([1, 3, 5], np.int32), p_ofs=np.array([0, 0, 1, 1]),
        pa=-0.1 * one, pb=0.2 * one, q_ofs=np.zeros(4, int), qa=one[:0], qb=one[:0],
        beta=np.array([0.0, 0.5, 0.25]), eps_inf=np.array([3.0, 4.0, 5.0]),
        zeta_inf=np.array([0.5, 0.5, 0.4]))
    eps = {key: np.full((2, 2, 2), 7.0) for key in ("ex", "ey", "ez")}
    left = dispersion.settled(eps, mix)
    assert left.cell.tolist() == [3] and left.pa.tolist() == mix.pa.tolist() and left.p_ofs.tolist() == [0, 1]
    assert eps["ex"].ravel()[1] == 3.0 and eps["ez"].ravel()[5] == pytest.approx(0.75 * 5 + 0.25 / 0.4)
    assert eps["ez"].ravel()[3] == 7.0 and np.all(eps["ey"] == 7.0)
    assert dispersion.settled(eps, left) is left
